"""MCP 2026-07-28 HTTP contract, Round-3 ChatGPT adversarial regression tests,
connection_mode/entitlement gates, real event_time priority, delivery-free snapshot_id,
provider quote vs history fallback, zero-row status_metadata, calendar bounds,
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

from apps.sqrc_data_mcp import schemas as sc  # noqa: E402
from apps.sqrc_data_mcp.schemas import (  # noqa: E402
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
    quote: dict[str, Any] | None = None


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
        frequency="1d",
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
        self.frequency = frequency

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
            frequency=self.frequency,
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


def _policy(*agents: str, extra_sources=None, extra_licenses=None, status_only=None, status_only_grants=None) -> LicensePolicy:
    return LicensePolicy.repository_readonly(
        set(agents),
        extra_sources=extra_sources,
        extra_licenses=extra_licenses,
        status_only_agents=status_only,
        status_only_grants=status_only_grants,
    )


class TestP0ConnectionModeEntitlementAndEventTimePriority(unittest.TestCase):
    def test_simulated_binding_can_never_claim_realtime_or_source_verified(self):
        # ChatGPT Round-3 #1 repro: simulated_format_binding + streaming/fresh/heartbeat -> MUST be False!
        class SimLiveReader:
            def quote(self, ticker: str):
                return _FakeDataset(
                    frame=None,
                    quote={"p": 137.77, "bp": 137.70, "ap": 137.80, "t": "2026-12-21T15:29:58Z"},
                    source="alpaca:sim",
                    as_of="2026-12-21T15:29:58Z",
                    status="fresh",
                    is_streaming=True,
                    realtime_entitled=True,
                    last_heartbeat_at="2026-12-21T15:29:59Z",
                    is_daily_snapshot=False,
                    frequency="1m",
                )

        binding = ProviderBinding(
            provider="alpaca",
            reader=SimLiveReader(),
            source_id="alpaca_sim",
            license_id="alpaca_sip_derived_snapshot",
            realtime_entitled=True,
            entitlement_verified=True,
            connection_mode="simulated_format_binding",  # simulated -> MUST NOT be realtime or verified!
        )
        policy = _policy("muse", extra_sources={"alpaca_sim"}, extra_licenses={"alpaca_sip_derived_snapshot"})
        tools = DataTools(providers={"alpaca": binding}, license_policy=policy, now_fn=lambda: FIXED_NOW)
        out = tools.call("quote", {"ticker": "NVDA", "provider": "alpaca"}, agent="muse")
        self.assertFalse(out["is_realtime"])
        self.assertFalse(out["source_verified"])
        self.assertFalse(out["data"]["is_realtime"])

    def test_missing_dataset_realtime_entitled_fails_closed(self):
        class MissingEntitleAttrDataset:
            quote = {"p": 137.77, "t": "2026-12-21T15:29:58Z"}
            frame = None
            source = "alpaca:live"
            as_of = "2026-12-21T15:29:58Z"
            status = "fresh"
            detail = "live"
            is_streaming = True
            last_heartbeat_at = "2026-12-21T15:29:59Z"
            is_daily_snapshot = False
            frequency = "1m"
            # Deliberately NO `realtime_entitled` attribute -> must fail closed!

        class LiveReader:
            def quote(self, ticker: str):
                return MissingEntitleAttrDataset()

        binding = ProviderBinding(
            provider="alpaca",
            reader=LiveReader(),
            source_id="alpaca_live",
            license_id="alpaca_sip_live_private",
            realtime_entitled=True,
            entitlement_verified=True,
            connection_mode="live_verified_stream",
        )
        policy = _policy("muse", extra_sources={"alpaca_live"}, extra_licenses={"alpaca_sip_live_private"})
        tools = DataTools(providers={"alpaca": binding}, license_policy=policy, now_fn=lambda: FIXED_NOW)
        out = tools.call("quote", {"ticker": "NVDA", "provider": "alpaca"}, agent="muse")
        self.assertFalse(out["is_realtime"])

    def test_real_bar_event_time_takes_precedence_and_rejects_future_1m_bar(self):
        # ChatGPT Round-3 #2 repro: 1m bar has date=2026-12-21 AND future event_time=16:30Z,
        # while dataset.as_of=15:29:58Z and now=15:30:00Z!
        bars = [{
            "date": "2026-12-21",
            "event_time": "2026-12-21T16:30:00Z",
            "open": 135.0, "high": 138.0, "low": 134.5, "close": 137.77, "volume": 1000,
        }]
        reader = _BasicReader(
            bars=bars,
            source="alpaca:live:NVDA",
            as_of="2026-12-21T15:29:58Z",
            status="fresh",
            is_streaming=True,
            realtime_entitled=True,
            last_heartbeat_at="2026-12-21T15:29:59Z",
            is_daily_snapshot=False,
            frequency="1m",
        )
        binding = ProviderBinding(
            provider="alpaca",
            reader=reader,
            source_id="alpaca_live",
            license_id="alpaca_sip_live_private",
            realtime_entitled=True,
            entitlement_verified=True,
            connection_mode="live_verified_stream",
            frequency="1m",
        )
        policy = _policy("muse", extra_sources={"alpaca_live"}, extra_licenses={"alpaca_sip_live_private"})
        tools = DataTools(providers={"alpaca": binding}, license_policy=policy, now_fn=lambda: FIXED_NOW)
        out = tools.call("ohlcv", {"ticker": "NVDA", "limit": 5, "provider": "alpaca"}, agent="muse")
        self.assertFalse(out["is_realtime"])
        self.assertTrue(out["future_timestamp_rejected"])
        self.assertTrue(out["timestamp_mismatch"])
        self.assertIsNone(out["data"])

    def test_unparseable_event_time_and_inferred_intraday_rejected_by_validator(self):
        # ChatGPT Round-3 #2 repro: event_time='not-a-time' MUST fail valid=False!
        bad_ev = [{
            "date": "2026-12-18",
            "event_time": "not-a-time",
            "open": 100, "high": 102, "low": 99, "close": 101, "volume": 1000,
        }]
        chk = validate_ohlcv_bars(bad_ev, frequency="1d")
        self.assertFalse(chk.valid)
        self.assertEqual(chk.invalid_rows, 1)

        # Intraday 1m bar with pure date only MUST NOT infer 16:00 close
        intraday_date_only = [{"Date": "2026-12-21", "Open": 100, "High": 102, "Low": 99, "Close": 101, "Volume": 1000}]
        bars, chk_1m = normalize_alpaca_ohlcv(intraday_date_only, frequency="1m")
        self.assertIsNone(bars[0]["event_time"])
        self.assertFalse(chk_1m.valid)
        self.assertEqual(chk_1m.invalid_rows, 1)


class TestP1DeliveryFreeSnapshotIdProvidersAndStatusOnly(unittest.TestCase):
    def test_snapshot_id_invariant_across_realtime_delay_threshold_and_session_change(self):
        # ChatGPT Round-3 #3 repro: identical quote received at 15:30:00Z (realtime, regular),
        # 15:30:20Z (delayed >15s, is_realtime=False), and 22:05:00Z (after_hours) -> SAME snapshot_id!
        class LiveQuoteReader:
            def __init__(self, price=137.77):
                self.price = price

            def quote(self, ticker: str):
                return _FakeDataset(
                    frame=None,
                    quote={"p": self.price, "bp": 137.70, "ap": 137.80, "t": "2026-12-21T15:29:58Z"},
                    source="alpaca:live",
                    as_of="2026-12-21T15:29:58Z",
                    status="fresh",
                    is_streaming=True,
                    realtime_entitled=True,
                    last_heartbeat_at="2026-12-21T15:29:59Z",
                    is_daily_snapshot=False,
                    adjustment_status="unadjusted",
                    frequency="1m",
                )

        reader = LiveQuoteReader()
        binding = ProviderBinding(
            provider="alpaca",
            reader=reader,
            source_id="alpaca_live",
            license_id="alpaca_sip_live_private",
            realtime_entitled=True,
            entitlement_verified=True,
            connection_mode="live_verified_stream",
            frequency="1m",
        )
        policy = _policy("muse", "chatgpt", extra_sources={"alpaca_live"}, extra_licenses={"alpaca_sip_live_private"})
        now_box = [datetime(2026, 12, 21, 15, 30, 0, tzinfo=timezone.utc)]
        tools = DataTools(providers={"alpaca": binding}, license_policy=policy, now_fn=lambda: now_box[0])

        q_rt = tools.call("quote", {"ticker": "NVDA", "provider": "alpaca"}, agent="muse")
        self.assertTrue(q_rt["is_realtime"])
        self.assertEqual(q_rt["session"], "regular")

        # Cross 15s realtime threshold -> delayed (is_realtime=False)
        now_box[0] = datetime(2026, 12, 21, 15, 30, 20, tzinfo=timezone.utc)
        q_delayed = tools.call("quote", {"ticker": "NVDA", "provider": "alpaca"}, agent="chatgpt")
        self.assertFalse(q_delayed["is_realtime"])
        self.assertEqual(q_rt["snapshot_id"], q_delayed["snapshot_id"])

        # Cross session boundary into after-hours (22:05Z = 17:05 ET) -> STILL same snapshot_id!
        now_box[0] = datetime(2026, 12, 21, 22, 5, 0, tzinfo=timezone.utc)
        q_after = tools.call("quote", {"ticker": "NVDA", "provider": "alpaca"}, agent="chatgpt")
        self.assertEqual(q_after["session"], "after_hours")
        self.assertEqual(q_rt["snapshot_id"], q_after["snapshot_id"])

        # Mutate price -> snapshot_id MUST change!
        reader.price = 137.78
        q_mut = tools.call("quote", {"ticker": "NVDA", "provider": "alpaca"}, agent="chatgpt")
        self.assertNotEqual(q_rt["snapshot_id"], q_mut["snapshot_id"])

    def test_provider_quote_endpoint_vs_history_close_fallback_all_three_providers(self):
        # End-to-end raw provider fixtures for Alpaca, Yahoo, and Schwab (offline mock only)
        class RawQuoteReader:
            def __init__(self, payload, source, as_of):
                self._payload = payload
                self._source = source
                self._as_of = as_of

            def quote(self, ticker: str):
                return _FakeDataset(
                    frame=None,
                    quote=self._payload,
                    source=self._source,
                    as_of=self._as_of,
                    status="fresh",
                    is_daily_snapshot=False,
                    frequency="1m",
                )

        providers = {
            "alpaca": ProviderBinding(
                provider="alpaca",
                reader=RawQuoteReader({"p": 137.77, "bp": 137.70, "ap": 137.80, "t": "2026-12-21T15:29:58Z"}, "alpaca:raw", "2026-12-21T15:29:58Z"),
                source_id="alpaca_raw",
                license_id="alpaca_sip_derived_snapshot",
                connection_mode="simulated_format_binding",
            ),
            "yahoo_finance": ProviderBinding(
                provider="yahoo_finance",
                reader=RawQuoteReader({"regularMarketPrice": 137.77, "regularMarketTime": 1797866998, "marketState": "REGULAR"}, "yahoo:raw", "2026-12-21T15:29:58Z"),
                source_id="yahoo_raw",
                license_id="yahoo_unofficial_delayed",
                connection_mode="simulated_format_binding",
            ),
            "schwab": ProviderBinding(
                provider="schwab",
                reader=RawQuoteReader({"quote": {"lastPrice": 137.77, "bidPrice": 137.70, "askPrice": 137.80, "tradeTime": 1797866998000}}, "schwab:raw", "2026-12-21T15:29:58Z"),
                source_id="schwab_raw",
                license_id="schwab_private_test",
                connection_mode="simulated_format_binding",
            ),
            "repository": ProviderBinding(
                provider="repository",
                reader=_BasicReader(),
                source_id="repository_snapshot",
                license_id="repository_snapshot_private",
                connection_mode="repository_snapshot",
            ),
        }
        policy = _policy(
            "muse",
            extra_sources={"alpaca_raw", "yahoo_raw", "schwab_raw"},
            extra_licenses={"alpaca_sip_derived_snapshot", "yahoo_unofficial_delayed", "schwab_private_test"},
        )
        # Note: schwab_enabled=True ONLY inside this offline mock test to verify raw schema normalization
        tools = DataTools(providers=providers, license_policy=policy, now_fn=lambda: FIXED_NOW, schwab_enabled=True)
        for prov in ("alpaca", "yahoo_finance", "schwab"):
            out = tools.call("quote", {"ticker": "NVDA", "provider": prov}, agent="muse")
            self.assertEqual(out["quote_source_mode"], "provider_quote_endpoint")
            self.assertEqual(out["data"]["price"], 137.77)
            self.assertFalse(out["data"]["event_time_inferred"])
            self.assertFalse(out["is_realtime"])  # simulated_format_binding -> NEVER realtime

        # Repository reader has NO `.quote()` -> explicit `history_close_fallback` and non-realtime
        fb = tools.call("quote", {"ticker": "SPY", "provider": "repository"}, agent="muse")
        self.assertEqual(fb["quote_source_mode"], "history_close_fallback")
        self.assertEqual(fb["data"]["close"], 721.2)
        self.assertFalse(fb["is_realtime"])

    def test_status_only_agent_never_calls_reader_history_and_uses_metadata_endpoint(self):
        # ChatGPT Round-3 #5 repro: status_only agent MUST NOT call reader.history!
        class RowOnlyReader:
            history_called = False

            def history(self, ticker: str):
                self.history_called = True
                raise AssertionError("status_only agent must never read OHLCV rows")

        row_reader = RowOnlyReader()
        status_policy = LicensePolicy(status_only_grants={"monitor_bot": frozenset({"repository_snapshot"})})
        tools_no_meta = DataTools(row_reader, license_policy=status_policy, now_fn=lambda: FIXED_NOW)
        res = tools_no_meta.call("data_status", {"ticker": "SPY"}, agent="monitor_bot")
        self.assertFalse(row_reader.history_called)
        self.assertEqual(res["quality"], "unavailable")
        self.assertEqual(res["detail"], "metadata_only_endpoint_unavailable_row_read_blocked")

        # When reader DOES provide `status_metadata`, status_only reads ONLY metadata!
        class MetadataReader:
            history_called = False
            status_called = False

            def history(self, ticker: str):
                self.history_called = True
                raise AssertionError("should not read rows")

            def status_metadata(self, ticker: str):
                self.status_called = True
                return {
                    "source": "data/kline/SPY.csv",
                    "as_of": "2026-12-18",
                    "status": "fresh",
                    "bar_count": 250,
                    "first_date": "2025-12-18",
                    "last_date": "2026-12-18",
                    "content_digest": "abc123",
                }

        meta_reader = MetadataReader()
        tools_meta = DataTools(meta_reader, license_policy=status_policy, now_fn=lambda: FIXED_NOW)
        res_ok = tools_meta.call("data_status", {"ticker": "SPY"}, agent="monitor_bot")
        self.assertTrue(meta_reader.status_called)
        self.assertFalse(meta_reader.history_called)
        self.assertIsNone(res_ok["data"])
        self.assertTrue(res_ok["metadata"]["metadata_only_endpoint"])

        # Ungranted source denied even for status_only agent
        other_binding = ProviderBinding(
            provider="alpaca", reader=meta_reader, source_id="unapproved_source", license_id="alpaca_sip_derived_snapshot"
        )
        tools_other = DataTools(providers={"alpaca": other_binding}, license_policy=status_policy, now_fn=lambda: FIXED_NOW)
        with self.assertRaises(LicenseDeniedError):
            tools_other.call("data_status", {"ticker": "SPY", "provider": "alpaca"}, agent="monitor_bot")

    def test_calendar_out_of_range_and_intraday_completeness_honesty(self):
        # Intraday valid bars MUST explicitly report completeness_verified=False!
        bars_1m = [
            {"event_time": "2026-12-21T15:28:00Z", "open": 100, "high": 101, "low": 99, "close": 100.5, "volume": 500},
            {"event_time": "2026-12-21T15:29:00Z", "open": 100.5, "high": 102, "low": 100, "close": 101.0, "volume": 600},
        ]
        _, chk_1m = normalize_alpaca_ohlcv(bars_1m, frequency="1m")
        self.assertFalse(chk_1m.completeness_verified)
        self.assertEqual(chk_1m.gap_check_status, "intraday_gap_check_not_implemented")

        # Built-in fallback calendar outside 2024–2027 MUST report calendar_range_unknown (not weekday guess!)
        orig_sched = sc._nyse_schedule_map
        try:
            sc._nyse_schedule_map = lambda s, e: ({}, "calendar_range_unknown")
            old_bars = [
                {"Date": "2019-01-02", "Open": 100, "High": 102, "Low": 99, "Close": 101, "Volume": 1000},
                {"Date": "2019-01-03", "Open": 101, "High": 103, "Low": 100, "Close": 102, "Volume": 1000},
            ]
            _, chk_old = normalize_alpaca_ohlcv(old_bars, frequency="1d")
            self.assertFalse(chk_old.valid)
            self.assertFalse(chk_old.completeness_verified)
            self.assertEqual(chk_old.calendar_source, "calendar_range_unknown")
        finally:
            sc._nyse_schedule_map = orig_sched


class TestExistingRegressionsCalendarPolicyAndAcceptance(unittest.TestCase):
    def test_empty_policy_denies_before_reader_and_provider_spoofing_blocked(self):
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

        reader = _BasicReader()
        with self.assertRaises(LicenseDeniedError):
            DataTools(reader, license_policy=LicensePolicy(), now_fn=lambda: FIXED_NOW).call("quote", {"ticker": "SPY"}, agent="new-agent")
        self.assertFalse(reader.called)

        res = DataTools(reader, license_policy=_policy("muse"), now_fn=lambda: FIXED_NOW).call(
            "quote", {"ticker": "SPY", "provider": "yahoo_finance"}, agent="muse"
        )
        self.assertEqual(res["quality"], "unavailable")
        self.assertFalse(reader.called)

    def test_single_day_gap_holiday_half_day_halt_listing_and_unknown_adjustment(self):
        bars_gap = [
            {"Date": "2026-12-14", "Open": 100, "High": 102, "Low": 99, "Close": 101, "Volume": 1000},
            {"Date": "2026-12-16", "Open": 101, "High": 103, "Low": 100, "Close": 102, "Volume": 1000},
        ]
        norm, chk = normalize_alpaca_ohlcv(bars_gap)
        self.assertFalse(chk.valid)
        self.assertEqual(chk.gap_count, 1)
        self.assertEqual(chk.gaps, ("2026-12-15",))
        self.assertIsNone(norm[0]["adjusted"])
        self.assertEqual(norm[0]["adjustment_status"], "unknown")

        _, chk_halt = normalize_alpaca_ohlcv(bars_gap, halted_dates={"2026-12-15"})
        self.assertTrue(chk_halt.valid)
        self.assertEqual(chk_halt.halted_sessions, ("2026-12-15",))

        _, chk_ipo = normalize_alpaca_ohlcv(bars_gap, listing_date="2026-12-16")
        self.assertTrue(chk_ipo.valid)

        bars_half = [
            {"Date": "2026-11-25", "Open": 100, "High": 102, "Low": 99, "Close": 101, "Volume": 1000},
            {"Date": "2026-11-27", "Open": 101, "High": 103, "Low": 100, "Close": 102, "Volume": 1000},
        ]
        norm_h, chk_h = normalize_alpaca_ohlcv(bars_half)
        self.assertTrue(chk_h.valid)
        self.assertTrue(norm_h[1]["is_half_day"])
        self.assertIn("13:00:00", norm_h[1]["event_time"])

    def test_stateless_http_auth_errors_and_real_repo_in_ci(self):
        policy = _policy("muse")
        server = ThreadingHTTPServer(
            ("127.0.0.1", 0),
            make_handler(DataTools(_BasicReader(), license_policy=policy, now_fn=lambda: FIXED_NOW), AccessControl({"a": "muse", "u": "ungranted"}, policy=policy)),
        )
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            s, p = post(server, "a", "server/discover")
            self.assertEqual(s, 200)
            self.assertEqual(p["result"]["protocolVersions"], [V])
            s, _ = post(server, "u", "tools/call", {"name": "quote", "arguments": {"ticker": "SPY"}})
            self.assertEqual(s, 403)
            s, _ = post(server, "bad", "tools/list")
            self.assertEqual(s, 401)
            s, _ = post(server, "a", "tools/call", {"name": "ohlcv", "arguments": {"ticker": "SPY", "limit": 1000}})
            self.assertEqual(s, 400)
        finally:
            server.shutdown()
            server.server_close()
            t.join()

        try:
            import pandas as pd
            from apps.sqrc_quant_bot.data import RepositoryReader
        except ImportError:
            return
        if (ROOT / "data" / "kline" / "SPY.csv").is_file():
            tools = DataTools(RepositoryReader(ROOT), license_policy=_policy("muse"))
            ohlcv = tools.call("ohlcv", {"ticker": "SPY", "limit": 5}, agent="muse")
            self.assertEqual(len(ohlcv["data"]), 5)
            self.assertFalse(ohlcv["future_timestamp_rejected"])
            self.assertTrue(all(b["date"] and b["event_time"] for b in ohlcv["data"]))
            st = tools.call("data_status", {"ticker": "SPY"}, agent="muse")
            self.assertIsNone(st["data"])
            self.assertFalse(st["is_realtime"])

    def test_six_ticker_acceptance_matrix_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            j_out = Path(tmp) / "health.json"
            m_out = Path(tmp) / "health.md"
            report = acceptance.run_acceptance_matrix(json_out=j_out, md_out=m_out)
            self.assertTrue(report["all_passed"], report["checks"])
            self.assertTrue(j_out.is_file() and m_out.is_file())


if __name__ == "__main__":
    unittest.main()
