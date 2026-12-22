"""MCP 2026-07-28 HTTP contract, future-timestamp/clock-skew rejection, true default-deny
pre-reader policy, provider binding anti-spoofing, NYSE exchange calendar single-day/
half-day/halt/listing validation, delivery-independent snapshot_id, unknown adjustment,
and 6-ticker quality acceptance tests.

Compatible with both `pytest` (GitHub Actions CI) and `python -m unittest`.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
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
    ProviderBinding,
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
    license_id: str | None = None
    is_streaming: bool = False
    realtime_entitled: bool = False
    last_heartbeat_at: str | None = None
    is_daily_snapshot: bool = True
    adjustment_status: str | None = None
    frequency: str = "1d"
    halted_dates: tuple[str, ...] = ()
    listing_date: str | None = None


class _BasicReader:
    def __init__(
        self,
        bars=None,
        *,
        source="data/kline/SPY.csv",
        as_of="2026-12-18",
        status="fresh",
        license_id=None,
        adjustment_status=None,
        is_streaming=False,
        realtime_entitled=False,
        last_heartbeat_at=None,
        is_daily_snapshot=True,
    ):
        self.called = False
        self.bars = bars if bars is not None else [
            {"Date": "2026-12-17", "Open": 715.0, "High": 720.0, "Low": 714.0, "Close": 719.0, "Volume": 40_000_000},
            {"Date": "2026-12-18", "Open": 719.5, "High": 722.0, "Low": 718.0, "Close": 721.2, "Volume": 42_000_000},
        ]
        self.source = source
        self.as_of = as_of
        self.status = status
        self.license_id = license_id
        self.adjustment_status = adjustment_status
        self.is_streaming = is_streaming
        self.realtime_entitled = realtime_entitled
        self.last_heartbeat_at = last_heartbeat_at
        self.is_daily_snapshot = is_daily_snapshot

    def history(self, ticker: str):
        self.called = True
        return _FakeDataset(
            frame=self.bars,
            source=self.source,
            as_of=self.as_of,
            status=self.status,
            detail="test_snapshot",
            license_id=self.license_id,
            adjustment_status=self.adjustment_status,
            is_streaming=self.is_streaming,
            realtime_entitled=self.realtime_entitled,
            last_heartbeat_at=self.last_heartbeat_at,
            is_daily_snapshot=self.is_daily_snapshot,
        )

    def flow(self, ticker: str):
        self.called = True
        return _FakeDataset(
            frame=[{"日期": "2026-12-18", "收盘": 721.2, "大单净买": 50_000_000.0}],
            source=f"data/flow/{ticker}.csv",
            as_of="2026-12-18",
            status="fresh",
            detail="daily_flow",
        )


def _policy(*agents: str, extra_sources=None, extra_licenses=None, status_only=None) -> LicensePolicy:
    return LicensePolicy.repository_readonly(
        set(agents),
        extra_sources=extra_sources,
        extra_licenses=extra_licenses,
        status_only_agents=status_only,
    )


class TestP0FutureTimestampsClockSkewAndRealtimeGuard(unittest.TestCase):
    def test_future_as_of_and_future_heartbeat_are_rejected_never_realtime(self):
        # ChatGPT repro: as_of & heartbeat 1 hour in the future -> MUST NOT be realtime!
        res = assess_freshness_and_stream(
            as_of="2026-12-21T16:30:00Z",
            quality_status="fresh",
            provider="alpaca",
            received_at="2026-12-21T15:30:00Z",
            is_streaming=True,
            realtime_entitled=True,
            last_heartbeat_at="2026-12-21T16:30:00Z",
            is_daily_snapshot=False,
        )
        self.assertFalse(res["is_realtime"])
        self.assertTrue(res["future_timestamp_rejected"])
        self.assertEqual(res["freshness"], "future")
        self.assertEqual(res["stream_status"], "clock_anomaly_future_event")
        self.assertLess(res["delay_seconds"], 0.0)

        # Future heartbeat alone with current event
        res_hb = assess_freshness_and_stream(
            as_of="2026-12-21T15:29:59Z",
            quality_status="fresh",
            provider="alpaca",
            received_at="2026-12-21T15:30:00Z",
            is_streaming=True,
            realtime_entitled=True,
            last_heartbeat_at="2026-12-21T16:00:00Z",
            is_daily_snapshot=False,
        )
        self.assertFalse(res_hb["is_realtime"])
        self.assertTrue(res_hb["future_timestamp_rejected"])
        self.assertEqual(res_hb["stream_status"], "clock_anomaly_future_heartbeat")
        self.assertLess(res_hb["heartbeat_age_seconds"], 0.0)

        # End-to-end DataTools drops future rows instead of serving unverified future quote
        reader = _BasicReader(
            as_of="2026-12-21T16:30:00Z",
            is_streaming=True,
            realtime_entitled=True,
            last_heartbeat_at="2026-12-21T16:30:00Z",
            is_daily_snapshot=False,
        )
        tools = DataTools(reader, license_policy=_policy("muse"), now_fn=lambda: FIXED_NOW)
        out = tools.call("quote", {"ticker": "SPY"}, agent="muse")
        self.assertFalse(out["is_realtime"])
        self.assertTrue(out["future_timestamp_rejected"])
        self.assertIsNone(out["data"])

    def test_minor_clock_skew_tolerated_but_never_marked_realtime(self):
        res = assess_freshness_and_stream(
            as_of="2026-12-21T15:30:01Z",  # 1s ahead, within 2s skew tolerance
            quality_status="fresh",
            provider="alpaca",
            received_at="2026-12-21T15:30:00Z",
            is_streaming=True,
            realtime_entitled=True,
            last_heartbeat_at="2026-12-21T15:29:59Z",
            max_clock_skew_seconds=2.0,
            is_daily_snapshot=False,
        )
        self.assertTrue(res["clock_skew_detected"])
        self.assertFalse(res["future_timestamp_rejected"])
        self.assertFalse(res["is_realtime"])

    def test_yahoo_and_unentitled_or_after_hours_never_marked_realtime(self):
        # Yahoo Finance is structurally non-realtime even if streaming/entitled flags are passed
        yahoo_rt = assess_freshness_and_stream(
            as_of="2026-12-21T15:29:58Z",
            quality_status="fresh",
            provider="yahoo_finance",
            received_at="2026-12-21T15:30:00Z",
            is_streaming=True,
            realtime_entitled=True,
            last_heartbeat_at="2026-12-21T15:29:59Z",
            is_daily_snapshot=False,
        )
        self.assertFalse(yahoo_rt["is_realtime"])

        # Entitled Alpaca stream during regular NYSE hours (10:30 ET = 15:30 UTC) -> valid realtime
        alpaca_rt = assess_freshness_and_stream(
            as_of="2026-12-21T15:29:58Z",
            quality_status="fresh",
            provider="alpaca",
            received_at="2026-12-21T15:30:00Z",
            is_streaming=True,
            realtime_entitled=True,
            last_heartbeat_at="2026-12-21T15:29:59Z",
            is_daily_snapshot=False,
        )
        self.assertTrue(alpaca_rt["is_realtime"])
        self.assertEqual(alpaca_rt["session"], "regular")

        # Same stream after NYSE close (17:00 ET = 22:00 UTC) -> NOT regular realtime!
        after_hours = assess_freshness_and_stream(
            as_of="2026-12-21T21:59:58Z",
            quality_status="fresh",
            provider="alpaca",
            received_at="2026-12-21T22:00:00Z",
            is_streaming=True,
            realtime_entitled=True,
            last_heartbeat_at="2026-12-21T21:59:59Z",
            is_daily_snapshot=False,
        )
        self.assertFalse(after_hours["is_realtime"])
        self.assertEqual(after_hours["session"], "after_hours")

        # Without realtime_entitled=True -> NEVER realtime
        unentitled = assess_freshness_and_stream(
            as_of="2026-12-21T15:29:58Z",
            quality_status="fresh",
            provider="alpaca",
            received_at="2026-12-21T15:30:00Z",
            is_streaming=True,
            realtime_entitled=False,
            last_heartbeat_at="2026-12-21T15:29:59Z",
            is_daily_snapshot=False,
        )
        self.assertFalse(unentitled["is_realtime"])


class TestP0DefaultDenyPreReaderGateAndProviderBinding(unittest.TestCase):
    def test_empty_license_policy_denies_new_agent_by_default_and_never_calls_reader(self):
        # ChatGPT repro: LicensePolicy().check(new-agent, quote, ...) MUST be False!
        ok, reason = LicensePolicy().check(
            agent="new-agent",
            tool="quote",
            source="repository_snapshot",
            dataset="kline",
            source_license="alpaca_sip_derived_snapshot",
            usage="internal_research",
        )
        self.assertFalse(ok)
        self.assertEqual(reason, "agent_not_granted")

        # Must block BEFORE invoking reader.history()!
        reader = _BasicReader()
        tools = DataTools(reader, license_policy=LicensePolicy(), now_fn=lambda: FIXED_NOW)
        with self.assertRaises(LicenseDeniedError):
            tools.call("quote", {"ticker": "SPY"}, agent="new-agent")
        self.assertFalse(reader.called)

        # Explicitly approved status-only agent can ONLY query data_status, never quote
        status_policy = LicensePolicy(status_only_agents={"monitor_bot"})
        tools_st = DataTools(reader, license_policy=status_policy, now_fn=lambda: FIXED_NOW)
        with self.assertRaises(LicenseDeniedError):
            tools_st.call("quote", {"ticker": "SPY"}, agent="monitor_bot")
        self.assertFalse(reader.called)
        st = tools_st.call("data_status", {"ticker": "SPY"}, agent="monitor_bot")
        self.assertIsNone(st["data"])

    def test_disallowed_usage_and_unknown_license_denied_before_reader(self):
        reader = _BasicReader()
        tools = DataTools(reader, license_policy=_policy("muse"), now_fn=lambda: FIXED_NOW)
        with self.assertRaises(LicenseDeniedError):
            tools.call("quote", {"ticker": "SPY", "usage": "third_party_redistribution"}, agent="muse")
        self.assertFalse(reader.called)

        # Unknown license on ProviderBinding denied before reader access
        bad_binding = ProviderBinding(
            provider="repository",
            reader=reader,
            source_id="repository_snapshot",
            license_id="unknown",
        )
        tools_bad = DataTools(providers={"repository": bad_binding}, license_policy=_policy("muse"), now_fn=lambda: FIXED_NOW)
        with self.assertRaises(LicenseDeniedError):
            tools_bad.call("quote", {"ticker": "SPY"}, agent="muse")
        self.assertFalse(reader.called)

    def test_provider_spoofing_blocked_when_provider_not_bound(self):
        # Only `repository` is bound; requesting `provider="yahoo_finance"` or `provider="alpaca"`
        # must return unavailable WITHOUT touching the repository reader or spoofing source_provider!
        repo_reader = _BasicReader()
        tools = DataTools(repo_reader, license_policy=_policy("muse"), now_fn=lambda: FIXED_NOW)
        res = tools.call("quote", {"ticker": "SPY", "provider": "yahoo_finance"}, agent="muse")
        self.assertEqual(res["quality"], "unavailable")
        self.assertEqual(res["detail"], "provider_not_bound:yahoo_finance")
        self.assertIsNone(res["data"])
        self.assertFalse(repo_reader.called)

    def test_yahoo_bound_quote_never_upgraded_to_realtime_even_if_dataset_claims_streaming(self):
        yahoo_reader = _BasicReader(
            source="yahoo_finance:SPY",
            as_of="2026-12-21T15:29:58Z",
            is_streaming=True,
            realtime_entitled=True,
            last_heartbeat_at="2026-12-21T15:29:59Z",
            is_daily_snapshot=False,
        )
        binding = ProviderBinding(
            provider="yahoo_finance",
            reader=yahoo_reader,
            source_id="yahoo_finance_delayed",
            license_id="yahoo_unofficial_delayed",
            realtime_entitled=True,  # even misconfigured binding cannot make Yahoo realtime!
            connection_mode="simulated_format_binding",
        )
        policy = _policy("muse", extra_sources={"yahoo_finance_delayed"}, extra_licenses={"yahoo_unofficial_delayed"})
        tools = DataTools(providers={"yahoo_finance": binding}, license_policy=policy, now_fn=lambda: FIXED_NOW)
        out = tools.call("quote", {"ticker": "SPY", "provider": "yahoo_finance"}, agent="muse")
        self.assertFalse(out["is_realtime"])
        self.assertFalse(out["data"]["is_realtime"])


class TestP1CalendarGapsHalfDaySnapshotIdAndAdjustment(unittest.TestCase):
    def test_single_day_missing_nyse_session_fails_valid_and_holiday_is_not_a_gap(self):
        # ChatGPT repro: Monday 2026-12-14 -> Wednesday 2026-12-16 missing Tuesday 2026-12-15!
        bars_missing_tue = [
            {"Date": "2026-12-14", "Open": 100, "High": 102, "Low": 99, "Close": 101, "Volume": 1000},
            {"Date": "2026-12-16", "Open": 101, "High": 103, "Low": 100, "Close": 102, "Volume": 1000},
        ]
        norm, chk = normalize_alpaca_ohlcv(bars_missing_tue)
        self.assertFalse(chk.valid)
        self.assertEqual(chk.gap_count, 1)
        self.assertEqual(chk.gaps, ("2026-12-15",))

        # NYSE Thanksgiving holiday (2026-11-26) between 2026-11-25 and 2026-11-27 is NOT a gap,
        # AND 2026-11-27 (Black Friday) is a 13:00 ET half-day early close!
        bars_holiday = [
            {"Date": "2026-11-25", "Open": 100, "High": 102, "Low": 99, "Close": 101, "Volume": 1000},
            {"Date": "2026-11-27", "Open": 101, "High": 103, "Low": 100, "Close": 102, "Volume": 1000},
        ]
        norm_h, chk_h = normalize_alpaca_ohlcv(bars_holiday)
        self.assertTrue(chk_h.valid)
        self.assertEqual(chk_h.gap_count, 0)
        self.assertTrue(norm_h[1]["is_half_day"])
        self.assertTrue(norm_h[1]["event_time_inferred"])
        self.assertEqual(norm_h[1]["event_time_basis"], "inferred_nyse_early_close")
        self.assertIn("13:00:00", norm_h[1]["event_time"])
        self.assertEqual(norm_h[0]["event_time_basis"], "inferred_nyse_regular_close")

    def test_halted_and_pre_listing_sessions_separated_from_missing_gaps(self):
        bars_halted = [
            {"Date": "2026-12-14", "Open": 100, "High": 102, "Low": 99, "Close": 101, "Volume": 1000},
            {"Date": "2026-12-16", "Open": 101, "High": 103, "Low": 100, "Close": 102, "Volume": 1000},
        ]
        _, chk_halt = normalize_alpaca_ohlcv(bars_halted, halted_dates={"2026-12-15"})
        self.assertTrue(chk_halt.valid)
        self.assertEqual(chk_halt.gap_count, 0)
        self.assertEqual(chk_halt.halted_sessions, ("2026-12-15",))

        _, chk_ipo = normalize_alpaca_ohlcv(bars_halted, listing_date="2026-12-16")
        self.assertTrue(chk_ipo.valid)
        self.assertEqual(chk_ipo.gap_count, 0)
        self.assertGreaterEqual(chk_ipo.pre_listing_excluded, 1)

    def test_snapshot_id_is_identical_across_different_receive_times_and_changes_on_mutation(self):
        # ChatGPT repro: two agents querying the EXACT same quote 5 seconds apart MUST get identical snapshot_id!
        now_box = [FIXED_NOW]
        reader = _BasicReader(adjustment_status="adjusted")
        policy = _policy("muse", "chatgpt")
        tools = DataTools(reader, license_policy=policy, now_fn=lambda: now_box[0])
        access = AccessControl({"t_muse": "muse", "t_gpt": "chatgpt"}, policy=policy)
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(tools, access))
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            client = UnifiedMarketDataClient(host="127.0.0.1", port=server.server_port)
            q1 = client.query(token="t_muse", tool="quote", arguments={"ticker": "SPY"})
            now_box[0] = FIXED_NOW + timedelta(seconds=5)
            q2 = client.query(token="t_gpt", tool="quote", arguments={"ticker": "SPY"})
            self.assertNotEqual(q1["received_at"], q2["received_at"])
            self.assertEqual(q1["snapshot_id"], q2["snapshot_id"])
            self.assertNotIn("received_at", q1["data"])

            # Mutate quote close by 0.01 -> snapshot_id MUST change!
            reader.bars[1]["Close"] = 721.21
            q3 = client.query(token="t_gpt", tool="quote", arguments={"ticker": "SPY"})
            self.assertNotEqual(q1["snapshot_id"], q3["snapshot_id"])
        finally:
            server.shutdown()
            server.server_close()
            t.join()

    def test_unknown_adjustment_never_defaults_to_true(self):
        a_bars, _ = normalize_alpaca_ohlcv([{"t": "2026-12-18T21:00:00Z", "o": 135.0, "h": 139.0, "l": 134.5, "c": 137.77, "v": 50_000_000}])
        y_bars, _ = normalize_yahoo_ohlcv([{"Date": "2026-12-18", "Open": 135.0, "High": 139.0, "Low": 134.5, "Close": 137.77, "Volume": 50_000_000}])
        s_bars, _ = normalize_schwab_ohlcv({"candles": [{"datetime": 1797627600000, "open": 135.0, "high": 139.0, "low": 134.5, "close": 137.77, "volume": 50_000_000}]})
        for bar in (a_bars[0], y_bars[0], s_bars[0]):
            self.assertIsNone(bar["adjusted"])
            self.assertEqual(bar["adjustment_status"], "unknown")
        self.assertFalse(a_bars[0]["event_time_inferred"])
        self.assertTrue(y_bars[0]["event_time_inferred"])

        q_a = normalize_alpaca_quote("NVDA", {"c": 137.77, "t": "2026-12-18T21:00:00Z"})
        q_y = normalize_yahoo_quote("NVDA", {"regularMarketPrice": 137.77, "regularMarketTime": 1797627600, "marketState": "CLOSED"})
        q_s = normalize_schwab_quote("NVDA", {"quote": {"lastPrice": 137.77, "tradeTime": 1797627600000}})
        for q in (q_a, q_y, q_s):
            self.assertIsNone(q["adjusted"])
            self.assertEqual(q["adjustment_status"], "unknown")
        self.assertEqual(set(q_a.keys()), set(q_y.keys()))
        self.assertEqual(set(q_y.keys()), set(q_s.keys()))


class TestMCPHttpRepoAndAcceptanceMatrix(unittest.TestCase):
    def test_stateless_http_discover_list_errors_and_no_connection_drop(self):
        class BoomReader:
            def history(self, ticker):
                raise RuntimeError("SECRET_TOKEN_LEAK_GUARD")

        policy = _policy("muse")
        server = ThreadingHTTPServer(
            ("127.0.0.1", 0),
            make_handler(DataTools(BoomReader(), license_policy=policy, now_fn=lambda: FIXED_NOW), AccessControl({"a": "muse", "u": "ungranted"}, policy=policy)),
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
            # Ungranted agent -> 403 before reader
            s, p = post(server, "u", "tools/call", {"name": "quote", "arguments": {"ticker": "SPY"}})
            self.assertEqual(s, 403)
            self.assertEqual(p["error"]["code"], -32003)
            # Provider exception -> 500 without leaking internals or dropping connection
            s, p = post(server, "a", "tools/call", {"name": "quote", "arguments": {"ticker": "SPY"}})
            self.assertEqual(s, 500)
            self.assertEqual(p["error"]["message"], "internal_error")
            self.assertNotIn("SECRET_TOKEN_LEAK_GUARD", json.dumps(p))
            # Bad token -> 401; wrong protocol version -> 400
            s, _ = post(server, "bad", "tools/list")
            self.assertEqual(s, 401)
            s, _ = post(server, "a", "tools/list", headers_extra={"MCP-Protocol-Version": "2025-03-26"})
            self.assertEqual(s, 400)
        finally:
            server.shutdown()
            server.server_close()
            t.join()

    def test_pandas_datetime_index_and_real_repository_reader_in_ci(self):
        try:
            import pandas as pd
            from apps.sqrc_quant_bot.data import RepositoryReader
        except ImportError:
            self.skipTest("pandas/RepositoryReader not installed in standalone sandbox; verified in CI")

        idx = pd.to_datetime(["2026-12-17", "2026-12-18"])
        df = pd.DataFrame(
            {"Open": [370.0, 374.0], "High": [376.0, 378.0], "Low": [369.0, 373.0], "Close": [375.0, 376.03], "Volume": [10_000_000, 11_000_000]},
            index=pd.Index(idx, name="Date"),
        )
        res = DataTools(_BasicReader(bars=df), license_policy=_policy("muse"), now_fn=lambda: FIXED_NOW).call(
            "ohlcv", {"ticker": "TSLA", "limit": 2}, agent="muse"
        )
        self.assertEqual([b["date"] for b in res["data"]], ["2026-12-17", "2026-12-18"])
        self.assertTrue(all(b["event_time_inferred"] for b in res["data"]))

        if (ROOT / "data" / "kline" / "SPY.csv").is_file():
            tools = DataTools(RepositoryReader(ROOT), license_policy=_policy("muse"), now_fn=lambda: FIXED_NOW)
            ohlcv = tools.call("ohlcv", {"ticker": "SPY", "limit": 5}, agent="muse")
            self.assertEqual(len(ohlcv["data"]), 5)
            self.assertTrue(all(b["date"] and b["event_time"] for b in ohlcv["data"]))
            status = tools.call("data_status", {"ticker": "SPY"}, agent="muse")
            self.assertIsNone(status["data"])
            self.assertTrue(status["metadata"]["rows_redacted"])
            self.assertFalse(status["is_realtime"])

    def test_six_ticker_acceptance_matrix_all_checks_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            j_out = Path(tmp) / "health.json"
            m_out = Path(tmp) / "health.md"
            report = acceptance.run_acceptance_matrix(json_out=j_out, md_out=m_out)
            self.assertTrue(report["all_passed"], report["checks"])
            self.assertEqual(report["tickers"], ["TSLA", "NVDA", "SPY", "QQQ", "SPCX", "VST"])
            self.assertTrue(j_out.is_file() and m_out.is_file())


if __name__ == "__main__":
    unittest.main()
