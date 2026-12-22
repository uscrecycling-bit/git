"""MCP 2026-07-28 HTTP contract, OHLCV date integrity, multi-provider schema,
license-gating, multi-Agent consistency, and 6-ticker quality acceptance tests.

Compatible with both `pytest` (GitHub Actions CI) and `python -m unittest`.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apps.sqrc_data_mcp.schemas import (  # noqa: E402
    SCHEMA_VERSION,
    assess_freshness_and_stream,
    normalize_alpaca_ohlcv,
    normalize_alpaca_quote,
    normalize_schwab_ohlcv,
    normalize_schwab_quote,
    normalize_yahoo_ohlcv,
    normalize_yahoo_quote,
    validate_ohlcv_bars,
)
from apps.sqrc_data_mcp.server import (  # noqa: E402
    AccessControl,
    AgentGrant,
    DataTools,
    LicenseDeniedError,
    LicensePolicy,
    UnifiedMarketDataClient,
    make_handler,
)
from scripts import verify_mcp_data_quality as acceptance  # noqa: E402

V = "2026-07-28"
FIXED_NOW = datetime(2026, 12, 21, 15, 30, 0, tzinfo=timezone.utc)


def post(server, token, method, params=None, headers_extra=None):
    conn = HTTPConnection("127.0.0.1", server.server_port, timeout=10)
    body = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": method,
        "params": {"_meta": {"io.modelcontextprotocol/protocolVersion": V}, **(params or {})},
    }
    headers = {
        "Authorization": "Bearer " + token,
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
        "MCP-Protocol-Version": V,
        "Mcp-Method": method,
    }
    if method == "tools/call":
        headers["Mcp-Name"] = body["params"].get("name", "")
    headers.update(headers_extra or {})
    conn.request("POST", "/mcp", json.dumps(body), headers)
    resp = conn.getresponse()
    raw = resp.read()
    conn.close()
    return resp.status, json.loads(raw) if raw else {}


@dataclass(frozen=True)
class _FakeDataset:
    frame: Any
    source: str
    as_of: str | None
    status: str
    detail: str = ""
    provider: str = "alpaca"
    license_id: str | None = None
    is_streaming: bool = False
    last_heartbeat_at: str | None = None
    is_daily_snapshot: bool = True


class _BasicReader:
    def __init__(self, bars=None, *, source="data/kline/SPY.csv", as_of="2026-12-18", status="fresh", license_id=None):
        self.bars = bars if bars is not None else [
            {"Date": "2026-12-17", "Open": 715.0, "High": 720.0, "Low": 714.0, "Close": 719.0, "Volume": 40_000_000},
            {"Date": "2026-12-18", "Open": 719.5, "High": 722.0, "Low": 718.0, "Close": 721.2, "Volume": 42_000_000},
        ]
        self.source = source
        self.as_of = as_of
        self.status = status
        self.license_id = license_id

    def history(self, ticker: str):
        return _FakeDataset(
            frame=self.bars,
            source=self.source,
            as_of=self.as_of,
            status=self.status,
            detail="test_snapshot",
            license_id=self.license_id,
        )

    def flow(self, ticker: str):
        return _FakeDataset(
            frame=[{"日期": "2026-12-18", "收盘": 721.2, "大单净买": 50_000_000.0}],
            source=f"data/flow/{ticker}.csv",
            as_of="2026-12-18",
            status="fresh",
            detail="daily_flow",
        )


class TestMCPHttpAndAuthContracts(unittest.TestCase):
    def test_stateless_discover_list_call_and_route_headers(self):
        class BareReader:
            pass

        server = ThreadingHTTPServer(
            ("127.0.0.1", 0),
            make_handler(DataTools(BareReader(), now_fn=lambda: FIXED_NOW), AccessControl({"a": "muse"})),
        )
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            s, p = post(server, "a", "server/discover")
            self.assertEqual(s, 200)
            self.assertEqual(p["result"]["protocolVersions"], [V])
            s, p = post(server, "a", "tools/list")
            self.assertEqual(s, 200)
            self.assertEqual(len(p["result"]["tools"]), 7)
            s, p = post(server, "a", "tools/call", {"name": "option_chain", "arguments": {"ticker": "SPY"}})
            self.assertEqual(s, 200)
            self.assertEqual(p["result"]["structuredContent"]["quality"], "unavailable")
            self.assertIn("option_chain_volume", p["result"]["structuredContent"]["inference_boundary"])
            # Missing reader.history must return clean unavailable, NEVER AttributeError or dropped HTTP!
            s, p = post(server, "a", "tools/call", {"name": "quote", "arguments": {"ticker": "SPY"}})
            self.assertEqual(s, 200)
            self.assertEqual(p["result"]["structuredContent"]["quality"], "unavailable")
            self.assertIn("provider_method_unavailable", p["result"]["structuredContent"]["detail"])
            # Mismatched header vs body method
            s, _ = post(server, "a", "tools/list", headers_extra={"Mcp-Method": "tools/call"})
            self.assertEqual(s, 400)
        finally:
            server.shutdown()
            server.server_close()
            t.join()

    def test_version_header_body_mismatch_and_auth_fail_closed(self):
        class BareReader:
            pass

        server = ThreadingHTTPServer(
            ("127.0.0.1", 0),
            make_handler(DataTools(BareReader(), now_fn=lambda: FIXED_NOW), AccessControl({"a": "muse", "b": "codex"}, limit=5)),
        )
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            s, _ = post(server, "bad", "tools/list")
            self.assertEqual(s, 401)
            s, _ = post(server, "a", "tools/list", headers_extra={"MCP-Protocol-Version": "2025-03-26"})
            self.assertEqual(s, 400)
            s, _ = post(server, "b", "server/discover")
            self.assertEqual(s, 200)
            s, _ = post(server, "a", "tools/call", {"name": "ohlcv", "arguments": {"ticker": "SPY", "limit": 1000}})
            self.assertEqual(s, 400)
            s, _ = post(server, "a", "tools/call", {"name": "quote", "arguments": {"ticker": "../etc/passwd"}})
            self.assertEqual(s, 400)
        finally:
            server.shutdown()
            server.server_close()
            t.join()

    def test_revoke_and_rate_limit(self):
        now = [0.0]
        a = AccessControl({"a": "muse"}, limit=1, window=60, clock=lambda: now[0])
        self.assertEqual(a.authorize("a"), "muse")
        self.assertIsNone(a.authorize("a"))
        now[0] = 61.0
        a.revoke("a")
        self.assertIsNone(a.authorize("a"))

    def test_invalid_inputs_rejected_before_provider_access(self):
        class SpyReader:
            called = False

            def history(self, ticker):
                self.called = True
                raise AssertionError("invalid request must not touch provider")

        reader = SpyReader()
        tools = DataTools(reader, now_fn=lambda: FIXED_NOW)
        for name, args in (
            ("ohlcv", {"ticker": "SPY", "limit": 1000}),
            ("ohlcv", {"ticker": "SPY", "limit": True}),
            ("quote", {"ticker": "BAD TICKER!"}),
            ("quote", {"ticker": "SPY", "provider": "unknown_vendor"}),
            ("quote", {"ticker": "SPY", "unexpected": 1}),
        ):
            with self.assertRaises(ValueError):
                tools.call(name, args)
        self.assertFalse(reader.called)

    def test_provider_exception_returns_500_without_dropping_connection_or_leaking_internals(self):
        class BoomReader:
            def history(self, ticker):
                raise RuntimeError("SECRET_PATH=/opt/antigravity/tokens/secret")

        server = ThreadingHTTPServer(
            ("127.0.0.1", 0),
            make_handler(DataTools(BoomReader(), now_fn=lambda: FIXED_NOW), AccessControl({"tok": "muse"})),
        )
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            s, p = post(server, "tok", "tools/call", {"name": "quote", "arguments": {"ticker": "SPY"}})
            self.assertEqual(s, 500)
            self.assertEqual(p["error"]["message"], "internal_error")
            self.assertNotIn("SECRET_PATH", json.dumps(p))
        finally:
            server.shutdown()
            server.server_close()
            t.join()


class TestOHLCVDateIntegrityAndMetadataOnlyStatus(unittest.TestCase):
    def test_ohlcv_preserves_explicit_date_and_event_time_and_detects_order_dups_gaps(self):
        tools = DataTools(_BasicReader(), now_fn=lambda: FIXED_NOW)
        res = tools.call("ohlcv", {"ticker": "SPY", "limit": 5})
        self.assertEqual(len(res["data"]), 2)
        for bar in res["data"]:
            self.assertIn("date", bar)
            self.assertIn("event_time", bar)
            self.assertRegex(bar["date"], r"^\d{4}-\d{2}-\d{2}$")
        self.assertTrue(res["ohlcv_integrity"]["valid"])
        self.assertTrue(res["ohlcv_integrity"]["ordered"])
        self.assertFalse(res["ohlcv_integrity"]["has_duplicates"])

        # Out-of-order + duplicate detection
        bad_bars = [
            {"date": "2026-12-18", "event_time": "2026-12-18T16:00:00-05:00", "open": 10, "high": 12, "low": 9, "close": 11, "volume": 100},
            {"date": "2026-12-17", "event_time": "2026-12-17T16:00:00-05:00", "open": 10, "high": 12, "low": 9, "close": 11, "volume": 100},
            {"date": "2026-12-17", "event_time": "2026-12-17T16:00:00-05:00", "open": 10, "high": 12, "low": 9, "close": 11, "volume": 100},
        ]
        chk = validate_ohlcv_bars(bad_bars)
        self.assertFalse(chk.valid)
        self.assertFalse(chk.ordered)
        self.assertTrue(chk.has_duplicates)

        # Gap detection (> 1 weekday missing)
        gappy = [
            {"date": "2026-12-10", "event_time": "2026-12-10T16:00:00-05:00", "open": 10, "high": 12, "low": 9, "close": 11, "volume": 100},
            {"date": "2026-12-16", "event_time": "2026-12-16T16:00:00-05:00", "open": 10, "high": 12, "low": 9, "close": 11, "volume": 100},
        ]
        chk_gap = validate_ohlcv_bars(gappy)
        self.assertGreater(chk_gap.gap_count, 0)

    def test_pandas_datetime_index_preserves_dates_in_ohlcv(self):
        try:
            import pandas as pd
        except ImportError:
            self.skipTest("pandas not installed in standalone sandbox; verified in CI")

        idx = pd.to_datetime(["2026-12-17", "2026-12-18"])
        df = pd.DataFrame(
            {"Open": [370.0, 374.0], "High": [376.0, 378.0], "Low": [369.0, 373.0], "Close": [375.0, 376.03], "Volume": [10_000_000, 11_000_000]},
            index=pd.Index(idx, name="Date"),
        )
        reader = _BasicReader(bars=df, source="data/kline/TSLA.csv")
        res = DataTools(reader, now_fn=lambda: FIXED_NOW).call("ohlcv", {"ticker": "TSLA", "limit": 2})
        self.assertEqual([b["date"] for b in res["data"]], ["2026-12-17", "2026-12-18"])
        self.assertTrue(all(b["event_time"] for b in res["data"]))

    def test_real_repository_reader_preserves_dates_and_redacts_status(self):
        try:
            from apps.sqrc_quant_bot.data import RepositoryReader
        except ImportError:
            self.skipTest("RepositoryReader/pandas not available in standalone sandbox; verified in CI")

        if not (ROOT / "data" / "kline" / "SPY.csv").is_file():
            self.skipTest("data/kline/SPY.csv not present in standalone sandbox; verified in CI")

        tools = DataTools(RepositoryReader(ROOT), now_fn=lambda: FIXED_NOW)
        ohlcv = tools.call("ohlcv", {"ticker": "SPY", "limit": 5}, agent="muse")
        self.assertEqual(len(ohlcv["data"]), 5)
        for bar in ohlcv["data"]:
            self.assertRegex(bar["date"], r"^\d{4}-\d{2}-\d{2}$")
            self.assertTrue(bar["event_time"])
        self.assertTrue(ohlcv["ohlcv_integrity"]["ordered"])
        self.assertFalse(ohlcv["ohlcv_integrity"]["has_duplicates"])

        status = tools.call("data_status", {"ticker": "SPY"}, agent="muse")
        self.assertIsNone(status["data"])
        self.assertTrue(status["metadata"]["rows_redacted"])
        self.assertFalse(status["is_realtime"])

        quote = tools.call("quote", {"ticker": "SPY"}, agent="muse")
        self.assertFalse(quote["is_realtime"])
        self.assertIsNotNone(quote["data"]["close"])
        self.assertRegex(quote["data"]["date"], r"^\d{4}-\d{2}-\d{2}$")

    def test_data_status_returns_metadata_only_and_snapshot_id_changes_with_data(self):
        r1 = _BasicReader()
        res1 = DataTools(r1, now_fn=lambda: FIXED_NOW).call("data_status", {"ticker": "SPY"})
        self.assertIsNone(res1["data"])
        self.assertTrue(res1["metadata"]["rows_redacted"])
        self.assertEqual(res1["metadata"]["bar_count"], 2)
        self.assertNotIn("Close", json.dumps(res1))
        self.assertTrue(res1["snapshot_id"].startswith(SCHEMA_VERSION + ":"))

        # Mutate underlying close price on the same date -> snapshot_id MUST change!
        bars_mutated = [dict(r1.bars[0]), dict(r1.bars[1], Close=725.99)]
        r2 = _BasicReader(bars=bars_mutated)
        res2 = DataTools(r2, now_fn=lambda: FIXED_NOW).call("data_status", {"ticker": "SPY"})
        self.assertNotEqual(res1["snapshot_id"], res2["snapshot_id"])


class TestLicenseGateMultiProviderAndFreshness(unittest.TestCase):
    def test_unknown_license_denied_by_default_and_per_agent_grants_enforced(self):
        # Unknown source license MUST be denied even for authenticated agent
        unknown_reader = _BasicReader(source="unverified_vendor_blob", license_id="unknown")
        tools_unknown = DataTools(unknown_reader, now_fn=lambda: FIXED_NOW)
        with self.assertRaises(LicenseDeniedError):
            tools_unknown.call("quote", {"ticker": "SPY"}, agent="muse")

        # Per-agent grant isolation via HTTP returns 403 without leaking rows
        policy = LicensePolicy(
            grants={
                "muse": AgentGrant(
                    allowed_tools=frozenset({"quote", "ohlcv", "data_status"}),
                    allowed_licenses=frozenset({"repository_snapshot_private"}),
                ),
                "status_only": AgentGrant(
                    allowed_tools=frozenset({"data_status"}),
                    allowed_licenses=frozenset(),
                ),
            }
        )
        reader = _BasicReader()
        server = ThreadingHTTPServer(
            ("127.0.0.1", 0),
            make_handler(DataTools(reader, license_policy=policy, now_fn=lambda: FIXED_NOW), AccessControl({"m": "muse", "s": "status_only"})),
        )
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            s_ok, p_ok = post(server, "m", "tools/call", {"name": "quote", "arguments": {"ticker": "SPY"}})
            self.assertEqual(s_ok, 200)
            self.assertEqual(p_ok["result"]["structuredContent"]["data"]["close"], 721.2)
            s_deny, p_deny = post(server, "s", "tools/call", {"name": "quote", "arguments": {"ticker": "SPY"}})
            self.assertEqual(s_deny, 403)
            self.assertEqual(p_deny["error"]["code"], -32003)
            self.assertNotIn("721.2", json.dumps(p_deny))
            s_stat, p_stat = post(server, "s", "tools/call", {"name": "data_status", "arguments": {"ticker": "SPY"}})
            self.assertEqual(s_stat, 200)
            self.assertIsNone(p_stat["result"]["structuredContent"]["data"])
        finally:
            server.shutdown()
            server.server_close()
            t.join()

    def test_unified_format_for_yahoo_alpaca_and_schwab_without_oauth(self):
        alpaca_bars, int_a = normalize_alpaca_ohlcv([{"t": "2026-12-18T21:00:00Z", "o": 135.0, "h": 139.0, "l": 134.5, "c": 137.77, "v": 50_000_000}])
        yahoo_bars, int_y = normalize_yahoo_ohlcv([{"Date": "2026-12-18", "Open": 135.0, "High": 139.0, "Low": 134.5, "Close": 137.77, "Volume": 50_000_000}])
        # Epoch ms for 2026-12-18T21:00:00Z = 1797627600000
        schwab_bars, int_s = normalize_schwab_ohlcv({"candles": [{"datetime": 1797627600000, "open": 135.0, "high": 139.0, "low": 134.5, "close": 137.77, "volume": 50_000_000}]})

        self.assertTrue(int_a.valid and int_y.valid and int_s.valid)
        required_keys = {"date", "event_time", "open", "high", "low", "close", "volume", "adjusted", "source_provider"}
        for b in (alpaca_bars[0], yahoo_bars[0], schwab_bars[0]):
            self.assertEqual(set(b.keys()), required_keys)
            self.assertEqual(b["date"], "2026-12-18")
            self.assertEqual(b["close"], 137.77)

        q_a = normalize_alpaca_quote("NVDA", {"c": 137.77, "bp": 137.70, "ap": 137.80, "t": "2026-12-18T21:00:00Z"}, received_at="2026-12-21T15:30:00Z")
        q_y = normalize_yahoo_quote("NVDA", {"regularMarketPrice": 137.77, "regularMarketTime": 1797627600, "marketState": "CLOSED"}, received_at="2026-12-21T15:30:00Z")
        q_s = normalize_schwab_quote("NVDA", {"quote": {"lastPrice": 137.77, "bidPrice": 137.70, "askPrice": 137.80, "tradeTime": 1797627600000}}, received_at="2026-12-21T15:30:00Z")
        self.assertEqual(set(q_a.keys()), set(q_y.keys()))
        self.assertEqual(set(q_y.keys()), set(q_s.keys()))
        self.assertFalse(q_y["is_realtime"])
        self.assertFalse(q_s["is_realtime"])

        # Live Schwab queries via DataTools stay default-denied pending Codex #156
        res = DataTools(_BasicReader(), now_fn=lambda: FIXED_NOW).call("quote", {"ticker": "NVDA", "provider": "schwab"})
        self.assertEqual(res["quality"], "unavailable")
        self.assertIsNone(res["data"])

    def test_freshness_delay_and_stream_disconnect_detection(self):
        # Stale snapshot can NEVER be marked realtime
        stale = assess_freshness_and_stream(
            as_of="2026-12-11",
            quality_status="stale",
            received_at="2026-12-21T15:30:00Z",
            is_streaming=False,
            is_daily_snapshot=True,
        )
        self.assertFalse(stale["is_realtime"])
        self.assertEqual(stale["stream_status"], "stale_snapshot")
        self.assertGreater(stale["delay_seconds"], 86400)

        # Streaming feed with expired heartbeat -> disconnected
        dropped = assess_freshness_and_stream(
            as_of="2026-12-21T15:20:00Z",
            quality_status="fresh",
            received_at="2026-12-21T15:30:00Z",
            is_streaming=True,
            last_heartbeat_at="2026-12-21T15:25:00Z",
            max_heartbeat_gap_seconds=90.0,
            is_daily_snapshot=False,
        )
        self.assertEqual(dropped["stream_status"], "disconnected")
        self.assertFalse(dropped["is_realtime"])

    def test_multi_agent_http_clients_get_identical_snapshot_id(self):
        tools = DataTools(_BasicReader(), now_fn=lambda: FIXED_NOW)
        access = AccessControl({"t_muse": "muse", "t_chatgpt": "chatgpt", "t_codex": "codex"})
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(tools, access))
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            client = UnifiedMarketDataClient(host="127.0.0.1", port=server.server_port)
            r_muse = client.query(token="t_muse", tool="ohlcv", arguments={"ticker": "SPY", "limit": 2})
            r_gpt = client.query(token="t_chatgpt", tool="ohlcv", arguments={"ticker": "SPY", "limit": 2})
            r_codex = client.query(token="t_codex", tool="ohlcv", arguments={"ticker": "SPY", "limit": 2})
            self.assertEqual(r_muse["snapshot_id"], r_gpt["snapshot_id"])
            self.assertEqual(r_gpt["snapshot_id"], r_codex["snapshot_id"])
        finally:
            server.shutdown()
            server.server_close()
            t.join()

    def test_six_ticker_acceptance_matrix_TSLA_NVDA_SPY_QQQ_SPCX_VST(self):
        with tempfile.TemporaryDirectory() as tmp:
            j_out = Path(tmp) / "health.json"
            m_out = Path(tmp) / "health.md"
            report = acceptance.run_acceptance_matrix(json_out=j_out, md_out=m_out)
            self.assertTrue(report["all_passed"], report["checks"])
            self.assertEqual(report["tickers"], ["TSLA", "NVDA", "SPY", "QQQ", "SPCX", "VST"])
            self.assertTrue(j_out.is_file() and m_out.is_file())
            by_tk = {r["ticker"]: r for r in report["matrix"]}
            self.assertEqual(by_tk["TSLA"]["freshness"], "fresh")
            self.assertFalse(by_tk["TSLA"]["flow_institutional_inferred"])
            self.assertEqual(by_tk["SPY"]["source_provider"], "yahoo_finance")
            self.assertFalse(by_tk["QQQ"]["is_realtime"])
            self.assertEqual(by_tk["QQQ"]["stream_status"], "stale_snapshot")
            self.assertEqual(by_tk["SPCX"]["stream_status"], "gap_detected")
            self.assertEqual(by_tk["VST"]["stream_status"], "disconnected")


if __name__ == "__main__":
    unittest.main()
