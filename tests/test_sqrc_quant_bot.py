from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from apps.sqrc_quant_bot.alerts import AlertEngine
from apps.sqrc_quant_bot.analysis import indicators
from apps.sqrc_quant_bot.data import RepositoryReader, _quality_status, expected_last_session, normalize_symbol
from apps.sqrc_quant_bot.discord_adapter import _allowed, parse_chinese_query
from apps.sqrc_quant_bot.stream import FEEDS, AlpacaWebSocket, FlowAccumulator, probe_feed


def test_normalize_symbol_and_reject_invalid():
    assert normalize_symbol("brk.b") == "BRK-B"
    with pytest.raises(ValueError):
        normalize_symbol("../token")


def test_reader_marks_freshness_and_missing_rows(tmp_path: Path):
    (tmp_path / "data/kline").mkdir(parents=True)
    pd.DataFrame([{"Date": "2026-12-18", "Open": 10, "High": 11, "Low": 9,
                   "Close": 10.5, "Volume": 100}]).to_csv(tmp_path / "data/kline/MU.csv", index=False)
    (tmp_path / "data/flow").mkdir(parents=True)
    pd.DataFrame([{"日期": "2026-12-18", "主动净流入": 123}]).to_csv(tmp_path / "data/flow/MU.csv", index=False)
    reader = RepositoryReader(tmp_path)
    assert reader.history("MU").as_of == "2026-12-18"
    assert reader.flow("MU").detail.startswith("每日派生")
    assert reader.history("NOPE").status == "missing"


def test_flow_accumulator_labels_auction_and_off_exchange_separately():
    flow = FlowAccumulator()
    # A regular eligible trade establishes tick direction.
    flow.add({"p": 10, "s": 100, "t": "2026-12-18T20:59:59.000Z", "c": [], "x": "P"})
    flow.add({"p": 10.1, "s": 100, "t": "2026-12-18T20:59:59.500Z", "c": [], "x": "P"})
    before = flow.snapshot()["active_tick_estimate"]
    closing = flow.add({"p": 10.2, "s": 1000, "t": "2026-12-18T21:00:00.000Z", "c": [], "x": "P"})
    assert closing["closing_auction_turnover"] == pytest.approx(10200)
    assert closing["active_tick_estimate"] == before
    dark = flow.add({"p": 10.3, "s": 100, "t": "2026-12-18T21:00:01.000Z", "c": [], "x": "D"})
    assert dark["off_exchange_turnover"] == pytest.approx(1030)
    assert dark["status"] == "provisional_tick_rule_estimate"


def test_flow_accumulator_uses_new_york_trading_date():
    flow = FlowAccumulator()
    first = flow.add({"p": 2, "s": 2, "t": "2026-12-19T01:00:00Z", "c": [], "x": "P"})
    assert first["session"] == "2026-12-18"


def test_flow_rejects_nonfinite_duplicate_and_out_of_order_trades():
    flow = FlowAccumulator()
    base = "2026-12-18T15:00:00Z"
    accepted = flow.add({"p": 10, "s": 100, "i": 7, "t": base, "c": [], "x": "P"})
    assert accepted["trade_count"] == 1
    duplicate = flow.add({"p": 99, "s": 100, "i": 7, "t": "2026-12-18T15:00:01Z", "c": [], "x": "P"})
    assert duplicate["trade_count"] == 1
    older = flow.add({"p": 9, "s": 10, "i": 8, "t": "2026-12-18T14:59:59Z", "c": [], "x": "P"})
    assert older["trade_count"] == 1 and older["out_of_order_count"] == 1
    invalid = flow.add({"p": float("nan"), "s": 100, "i": 9, "t": "2026-12-18T15:00:02Z", "c": [], "x": "P"})
    assert invalid["trade_count"] == 1


def test_flow_does_not_call_offhours_tick_rule_institutional_flow():
    flow = FlowAccumulator()
    assert flow.snapshot()["turnover"] is None
    flow.add({"p": 10, "s": 100, "t": "2026-12-18T14:29:00Z", "c": [], "x": "P"})
    snap = flow.add({"p": 11, "s": 100, "t": "2026-12-18T14:29:01Z", "c": [], "x": "P"})
    assert snap["active_tick_estimate"] is None
    assert "not institutional net flow" in snap["direction_rule"]


def test_rvol_uses_prior_twenty_completed_sessions_only():
    idx = pd.bdate_range("2026-01-01", periods=21)
    frame = pd.DataFrame({"Open": [10.0] * 21, "High": [11.0] * 21, "Low": [9.0] * 21,
                          "Close": [10.0] * 21, "Volume": [100.0] * 20 + [400.0]}, index=idx)
    _, values = indicators(frame)
    assert values["RVOL20"] == pytest.approx(4.0)
    assert values["coverage"]["RVOL20"] is True
    _, short = indicators(frame.iloc[:20])
    assert short["RVOL20"] is None
    zero = frame.copy()
    zero["Volume"] = 0
    zero.loc[idx[-1], "Volume"] = 100
    _, zero_values = indicators(zero)
    assert zero_values["RVOL20"] is None


def test_nyse_session_freshness_distinguishes_stale_future_and_gaps():
    now = datetime(2026, 12, 20, 20, 0, tzinfo=timezone.utc)  # Sunday evening ET
    assert expected_last_session(now) == pd.Timestamp("2026-12-18").date()
    assert _quality_status([pd.Timestamp("2026-12-18").date()], now)[0] == "fresh"
    assert _quality_status([pd.Timestamp("2026-12-17").date()], now)[0] == "stale"
    assert _quality_status([pd.Timestamp("2026-12-16").date(), pd.Timestamp("2026-12-18").date()], now)[0] == "gappy"
    assert _quality_status([pd.Timestamp("2026-12-21").date()], now)[0] == "future"


def test_chinese_query_routes_without_external_ai():
    assert parse_chinese_query("看 MU 波浪") == ("wave", "MU")
    assert parse_chinese_query("分析MU") == ("analyze", "MU")
    assert parse_chinese_query("MU现在处于第几浪？") == ("wave", "MU")
    assert parse_chinese_query("TSLA 海龟 S2") == ("turtle", "TSLA")
    assert parse_chinese_query("MU最新报价") == ("quote", "MU")
    assert parse_chinese_query("查看状态") == ("status", "")
    assert parse_chinese_query("看 MU 主力资金和情绪") == ("flow", "MU")


def test_allowlist_requires_both_when_both_configured():
    class User:
        def __init__(self, user_id):
            self.id = user_id
    class Interaction:
        def __init__(self, user_id, channel_id):
            self.user, self.channel_id = User(user_id), channel_id
    assert _allowed(Interaction(1, 2), {1}, {2}) is True
    assert _allowed(Interaction(1, 3), {1}, {2}) is False
    assert _allowed(Interaction(4, 2), {1}, {2}) is False


def test_websocket_auth_subscription_delay_and_disconnect(monkeypatch):
    monkeypatch.setenv("APCA_API_KEY_ID", "test-key")
    monkeypatch.setenv("APCA_API_SECRET_KEY", "test-secret")
    received = []
    client = AlpacaWebSocket(["MU"], received.append, feed="delayed_sip")
    class FakeSocket:
        def __init__(self):
            self.sent, self.closed = [], False
        def send(self, data):
            self.sent.append(json.loads(data))
        def close(self):
            self.closed = True
    ws = FakeSocket()
    client._on_open(ws)
    assert ws.sent[0]["action"] == "auth"
    client._on_message(ws, '[{"T":"success","msg":"authenticated"}]')
    assert client.status.authenticated is True
    assert client.status.subscription_acknowledged is False
    assert ws.sent[1]["action"] == "subscribe"
    client._on_message(ws, '[{"T":"subscription","bars":["MU"],"trades":["MU"]}]')
    now = datetime.now(timezone.utc)
    def bar(ts, close):
        return json.dumps({"T": "b", "S": "MU", "t": ts.isoformat().replace("+00:00", "Z"), "c": close})
    client._on_message(ws, bar(now, 100))  # per-symbol baseline, intentionally not delivered
    client._on_message(ws, bar(now + timedelta(minutes=1), 101))
    assert len(received) == 2 and received[0]["_backfill"] is True and received[1]["_gap_clear"] is True
    assert client.snapshot()["realtime_claim_allowed"] is False
    client._on_close(ws, 1006, "disconnect")
    assert client.status.authenticated is False
    assert client.status.subscription_acknowledged is False
    assert client.snapshot()["realtime_claim_allowed"] is False


def test_websocket_old_event_never_counts_as_realtime():
    client = AlpacaWebSocket(["MU"], lambda _: None, feed="sip")
    client.status.authenticated = True
    client.status.subscription_acknowledged = True
    client.status.subscribed_symbols = {"MU"}
    client.status.baseline_established = True
    client.status.state = "streaming"
    client.status.last_event_at = "2020-01-01T00:00:00Z"
    client.status.last_received_at = datetime.now(timezone.utc).isoformat()
    assert client.snapshot()["data_delayed"] is True
    assert client.snapshot()["realtime_claim_allowed"] is False


def test_websocket_reconnect_gap_is_detected_and_blocks_directional_events(monkeypatch):
    monkeypatch.setenv("APCA_API_KEY_ID", "test-key")
    monkeypatch.setenv("APCA_API_SECRET_KEY", "test-secret")
    events = []
    client = AlpacaWebSocket(["MU"], events.append, feed="sip")
    class FakeSocket:
        def send(self, _data): pass
        def close(self): pass
    ws = FakeSocket()
    now = datetime.now(timezone.utc)
    def authenticate():
        client._on_open(ws)
        client._on_message(ws, '[{"T":"success","msg":"authenticated"}]')
        client._on_message(ws, '[{"T":"subscription","bars":["MU"],"trades":["MU"]}]')
    def bar(ts, close):
        return json.dumps({"T": "b", "S": "MU", "t": ts.isoformat().replace("+00:00", "Z"), "c": close})
    authenticate()
    client._on_message(ws, bar(now, 100))
    client._on_message(ws, bar(now + timedelta(minutes=1), 101))
    assert events[-1]["_gap_clear"] is True
    client._on_close(ws, 1006, "disconnect")
    client.status.reconnects += 1
    authenticate()
    client._on_message(ws, bar(now + timedelta(minutes=7), 102))
    client._on_message(ws, bar(now + timedelta(minutes=8), 103))
    assert client.status.gap_status == "gap_detected_backfill_required"
    assert events[-1]["_gap_clear"] is False


def test_websocket_reconnect_uses_bounded_mock_minute_backfill(monkeypatch):
    monkeypatch.setenv("APCA_API_KEY_ID", "test-key")
    monkeypatch.setenv("APCA_API_SECRET_KEY", "test-secret")
    events, calls = [], []
    def recover(ticker, start, end, feed):
        calls.append((ticker, feed, end - start))
        return [{"t": (end - timedelta(minutes=1)).isoformat().replace("+00:00", "Z"), "c": 101}]
    client = AlpacaWebSocket(["MU"], events.append, feed="sip", gap_recovery=recover)
    class FakeSocket:
        def send(self, _data): pass
        def close(self): pass
    ws = FakeSocket()
    now = datetime.now(timezone.utc)
    def authenticate():
        client._on_open(ws)
        client._on_message(ws, '[{"T":"success","msg":"authenticated"}]')
        client._on_message(ws, '[{"T":"subscription","bars":["MU"],"trades":["MU"]}]')
    def bar(ts, close):
        return json.dumps({"T": "b", "S": "MU", "t": ts.isoformat().replace("+00:00", "Z"), "c": close})
    authenticate()
    client._on_message(ws, bar(now, 100))
    client._on_message(ws, bar(now + timedelta(minutes=1), 101))
    client._on_close(ws, 1006, "disconnect")
    client.status.reconnects += 1
    authenticate()
    client._on_message(ws, bar(now + timedelta(minutes=7), 102))
    assert calls and calls[0][0:2] == ("MU", "sip")
    assert client.status.gap_status == "none"
    assert any(row.get("_backfill") for row in events)


def _alert_event(price: float, timestamp: datetime, **extra):
    return {"T": "b", "S": "MU", "c": price,
            "t": timestamp.isoformat().replace("+00:00", "Z"),
            "_received_at": datetime.now(timezone.utc).isoformat(),
            "_feed": "sip", "_gap_clear": True, **extra}


class _AlertService:
    def __init__(self, units: int = 0, support: float = 130, entry: float = 155, stop: float = 145):
        self.units, self.support, self.entry, self.stop = units, support, entry, stop
    def analyze(self, ticker):
        return {"result_status": "snapshot", "data_quality": "fresh",
                "indicators": {"support": self.support, "resistance": 170},
                "turtle": {"S1": {"units": self.units, "entry_high": self.entry, "exit_low": 120, "stop": self.stop},
                           "S2": {"units": self.units, "entry_high": 160, "exit_low": 115, "stop": self.stop}}}


def test_alert_turtle_crossings_are_directional_and_position_gated(tmp_path):
    now = datetime.now(timezone.utc)
    no_position = AlertEngine(_AlertService(units=0), tmp_path, ["MU"], feed="sip")
    assert no_position.on_event(_alert_event(160, now)) == []
    assert no_position.on_event(_alert_event(150, now + timedelta(seconds=1))) == []  # falling through entry is not breakout
    in_position = AlertEngine(_AlertService(units=1), tmp_path / "second", ["MU"], feed="sip")
    assert in_position.on_event(_alert_event(140, now)) == []
    assert in_position.on_event(_alert_event(150, now + timedelta(seconds=1))) == []  # rising through stop is not stop
    alert = in_position.on_event(_alert_event(140, now + timedelta(seconds=2)))
    assert {x["event"] for x in alert} == {"S1止损观察", "S2止损观察"}
    assert all(x["feed"] == "sip" and x["latency_seconds"] <= 120 for x in alert)


def test_alert_dedup_persists_and_stale_events_are_suppressed(tmp_path):
    now = datetime.now(timezone.utc)
    service = _AlertService(support=135)
    first = AlertEngine(service, tmp_path, ["MU"], feed="sip")
    assert first.on_event(_alert_event(140, now)) == []
    fired = first.on_event(_alert_event(130, now + timedelta(seconds=1)))
    assert [x["event"] for x in fired] == ["支撑下破"]
    restarted = AlertEngine(service, tmp_path, ["MU"], feed="sip")
    restarted.on_event(_alert_event(140, now))
    assert restarted.on_event(_alert_event(130, now + timedelta(seconds=1))) == []
    stale = {"T": "b", "S": "MU", "c": 100, "t": "2020-01-01T00:00:00Z",
             "_received_at": datetime.now(timezone.utc).isoformat(), "_feed": "sip", "_gap_clear": True}
    assert restarted.on_event(stale) == []


def test_feed_probe_requires_credentials(monkeypatch):
    monkeypatch.delenv("APCA_API_KEY_ID", raising=False)
    monkeypatch.delenv("APCA_API_SECRET_KEY", raising=False)
    assert probe_feed("overnight")["state"] == "credentials_missing"
    with pytest.raises(ValueError):
        probe_feed("unsupported")


@pytest.mark.parametrize("ticker", ["MU", "SPCX", "TSLA", "VST"])
def test_real_repository_snapshot_cards(ticker):
    root = Path(__file__).resolve().parents[1]
    reader = RepositoryReader(root)
    dataset = reader.history(ticker)
    if dataset.frame is None:
        pytest.skip(f"real historical file unavailable in checkout: {ticker}")
    from apps.sqrc_quant_bot.analysis import AnalysisService

    card = AnalysisService(reader).analyze(ticker)
    assert card["result_status"] == "snapshot"
    assert card["data_source"] == f"data/kline/{ticker}.csv"
    assert card["as_of"] == dataset.as_of
    assert card["formal_weight"] == 0
    assert card["validated_status"] == "观察"
    assert "status" in card["flow"] and "status" in card["sentiment"]
    assert "S1" in card["turtle"] and "S2" in card["turtle"]
    assert isinstance(card["elliott"], dict)


@pytest.mark.parametrize("ticker", ["MU", "SPCX", "TSLA", "VST"])
def test_real_snapshot_chart_rendering(ticker: str, tmp_path: Path):
    from apps.sqrc_quant_bot.analysis import AnalysisService
    from apps.sqrc_quant_bot.charting import render_card

    root = Path(__file__).resolve().parents[1]
    result = render_card(AnalysisService(RepositoryReader(root)), ticker, tmp_path)
    if result["card"].get("result_status") != "snapshot":
        pytest.skip(f"{ticker} snapshot unavailable in checkout")
    assert len(result["charts"]) == 3
    assert all(Path(chart).is_file() and Path(chart).stat().st_size > 1000 for chart in result["charts"])


def test_probe_feed_table_is_explicit():
    assert {"sip", "iex", "boats", "overnight"}.issubset(FEEDS)

