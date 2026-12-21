from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from apps.sqrc_quant_bot.alerts import AlertEngine
from apps.sqrc_quant_bot.conversation import ConversationStore, current_full_report, detailed_report, may_handle_message, parse_intent, validate_intent
from apps.sqrc_quant_bot.analysis import indicators
from apps.sqrc_quant_bot.data import RepositoryReader, _quality_status, expected_last_session, normalize_symbol
from apps.sqrc_quant_bot.discord_adapter import (
    _allowed, _write_gateway_health, authorization_failure_message, parse_chinese_query,
    format_quote, report_snapshot_ready, report_render_matches,
)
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
    assert dark["status"] == "partial_intraday_estimate"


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


def test_flow_does_not_reset_to_an_older_session_after_newer_trade():
    flow = FlowAccumulator()
    flow.add({"p": 10, "s": 2, "i": 1, "t": "2026-12-18T15:00:00Z", "c": [], "x": "P"})
    older = flow.add({"p": 9, "s": 3, "i": 2, "t": "2026-12-17T15:00:00Z", "c": [], "x": "P"})
    assert older["session"] == "2026-12-18"
    assert older["trade_count"] == 1 and older["out_of_order_count"] == 1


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
    assert _quality_status([pd.Timestamp("2026-12-12").date(), pd.Timestamp("2026-12-18").date()], now)[0] == "invalid"


def test_chinese_query_routes_without_external_ai():
    assert parse_chinese_query("看 MU 波浪") == ("wave", "MU")
    assert parse_chinese_query("分析MU") == ("analyze", "MU")
    assert parse_chinese_query("MU现在处于第几浪？") == ("wave", "MU")
    assert parse_chinese_query("TSLA 海龟 S2") == ("turtle", "TSLA")
    assert parse_chinese_query("MU最新报价") == ("quote", "MU")
    assert parse_chinese_query("查看状态") == ("status", "")
    assert parse_chinese_query("看 MU 主力资金和情绪") == ("flow", "MU")


def test_discord_cli_defaults_to_query_only(tmp_path, monkeypatch):
    from apps.sqrc_quant_bot import discord_adapter
    from scripts import sqrc_quant_bot as cli
    calls = []
    monkeypatch.setattr(discord_adapter, "run_discord_bot",
                        lambda root, **kwargs: calls.append((root, kwargs)))
    assert cli.main(["discord", "--root", str(tmp_path), "--duration-minutes", "10"]) == 0
    assert calls == [(tmp_path, {"duration_minutes": 10})]


def test_discord_cli_does_not_expose_live_alert_switch():
    from scripts import sqrc_quant_bot as cli
    with pytest.raises(SystemExit) as error:
        cli.main(["discord", "--enable-live-alerts"])
    assert error.value.code == 2


def test_query_only_launch_requires_both_discord_allowlists(monkeypatch):
    pytest.importorskip("discord")
    from apps.sqrc_quant_bot.discord_adapter import run_discord_bot
    monkeypatch.setenv("SQRC_DISCORD_BOT_TOKEN", "dummy-token")
    monkeypatch.setenv("SQRC_DISCORD_USER_IDS", "123")
    monkeypatch.delenv("SQRC_DISCORD_CHANNEL_IDS", raising=False)
    with pytest.raises(RuntimeError, match="requires|要求|同时配置"):
        run_discord_bot(Path.cwd(), duration_minutes=1)


def test_live_alert_mode_is_rejected_even_with_credentials(monkeypatch):
    from apps.sqrc_quant_bot.discord_adapter import run_discord_bot
    monkeypatch.setenv("SQRC_DISCORD_BOT_TOKEN", "dummy-token")
    monkeypatch.setenv("SQRC_DISCORD_USER_IDS", "123")
    monkeypatch.setenv("SQRC_DISCORD_CHANNEL_IDS", "456")
    monkeypatch.setenv("APCA_API_KEY_ID", "present-but-unused")
    monkeypatch.setenv("APCA_API_SECRET_KEY", "present-but-unused")
    with pytest.raises(RuntimeError, match="只允许只读查询"):
        run_discord_bot(Path.cwd(), live_alerts=True, duration_minutes=1)


def test_service_environment_removes_alpaca_and_audit_secrets(monkeypatch, tmp_path):
    from scripts.sqrc_discord_supervisor import _clean_environment
    monkeypatch.setenv("SQRC_DISCORD_BOT_TOKEN", "private-placeholder")
    monkeypatch.setenv("SQRC_DISCORD_USER_IDS", "123")
    monkeypatch.setenv("SQRC_DISCORD_CHANNEL_IDS", "456")
    monkeypatch.setenv("APCA_API_KEY_ID", "private-alpaca-placeholder")
    monkeypatch.setenv("APCA_API_SECRET_KEY", "private-alpaca-placeholder")
    monkeypatch.setenv("SQRC_ALPACA_FEED", "sip")
    monkeypatch.setenv("SQRC_BOT_AUDIT_FILE", "private-audit-path")
    clean = _clean_environment(tmp_path / "health.json")
    assert clean["SQRC_DISCORD_BOT_TOKEN"] == "private-placeholder"
    assert not any(key.startswith("APCA_") or key.startswith("SQRC_ALPACA_") for key in clean)
    assert "SQRC_BOT_AUDIT_FILE" not in clean
    assert clean["SQRC_BOT_HEALTH_FILE"].endswith("health.json")


def test_gateway_health_is_credential_free_and_status_fails_when_not_connected(tmp_path, capsys):
    from scripts.sqrc_discord_supervisor import _read_status, _write_json
    gateway = tmp_path / ".sqrc_bot_runtime" / "discord-gateway.json"
    _write_gateway_health(gateway, "connected")
    payload = json.loads(gateway.read_text(encoding="utf-8"))
    assert payload["state"] == "connected" and payload["mode"] == "query_only"
    assert set(payload) == {"state", "updated_at", "mode"}
    assert _read_status(tmp_path) == 1  # no running supervisor heartbeat
    now = datetime.now(timezone.utc).isoformat()
    _write_json(tmp_path / ".sqrc_bot_runtime" / "discord-supervisor.json",
                {"state": "running", "updated_at": now, "restart_count": 0, "mode": "query_only"})
    assert _read_status(tmp_path) == 0
    _write_gateway_health(gateway, "reconnecting")
    assert _read_status(tmp_path) == 1
    captured = capsys.readouterr().out
    assert "private-placeholder" not in captured
    assert "token" not in captured.lower()


def test_query_only_lifecycle_never_starts_alpaca_or_outbox(monkeypatch, tmp_path):
    pytest.importorskip("discord")
    import discord
    from discord import app_commands
    from apps.sqrc_quant_bot import discord_adapter
    monkeypatch.setenv("SQRC_DISCORD_BOT_TOKEN", "dummy-token")
    monkeypatch.setenv("SQRC_DISCORD_USER_IDS", "123")
    monkeypatch.setenv("SQRC_DISCORD_CHANNEL_IDS", "456")
    monkeypatch.setenv("APCA_API_KEY_ID", "present-but-unused")
    monkeypatch.setenv("APCA_API_SECRET_KEY", "present-but-unused")
    calls = {"stream": 0, "outbox": 0, "sync": 0}

    def forbidden_stream(_self):
        calls["stream"] += 1
        raise AssertionError("query-only must not open Alpaca")

    def forbidden_outbox(_self):
        calls["outbox"] += 1
        raise AssertionError("query-only must not dispatch alert outbox")

    async def fetch_channel(_self, _channel_id):
        return SimpleNamespace(guild=SimpleNamespace(id=999))

    async def sync_tree(_self, guild=None):
        calls["sync"] += 1
        return ["status", "analyze", "wave", "turtle"]

    def copy_global_to(_self, guild=None):
        return None

    def fake_run(_self, _token, **_kwargs):
        async def lifecycle():
            await _self.setup_hook()
            await _self.on_ready()
        asyncio.run(lifecycle())

    monkeypatch.setattr(discord_adapter.AlpacaWebSocket, "run", forbidden_stream)
    monkeypatch.setattr(discord_adapter.AlertEngine, "pending_deliveries", forbidden_outbox)
    monkeypatch.setattr(discord.Client, "fetch_channel", fetch_channel)
    monkeypatch.setattr(discord.Client, "run", fake_run)
    monkeypatch.setattr(app_commands.CommandTree, "copy_global_to", copy_global_to)
    monkeypatch.setattr(app_commands.CommandTree, "sync", sync_tree)
    discord_adapter.run_discord_bot(tmp_path, live_alerts=False, duration_minutes=0)
    assert calls == {"stream": 0, "outbox": 0, "sync": 1}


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


def test_authorization_diagnostic_names_the_failed_allowlist_without_echoing_ids():
    class User:
        def __init__(self, user_id):
            self.id = user_id
    class Interaction:
        def __init__(self, user_id, channel_id):
            self.user, self.channel_id = User(user_id), channel_id
    msg = authorization_failure_message(Interaction(123, 999), {123}, {456})
    assert "用户 ID 匹配" in msg and "频道 ID 不匹配" in msg
    assert "123" not in msg and "456" not in msg and "999" not in msg
    msg = authorization_failure_message(Interaction(999, 456), {123}, {456})
    assert "频道 ID 匹配" in msg and "用户 ID 不匹配" in msg
    assert "123" not in msg and "456" not in msg and "999" not in msg
    msg = authorization_failure_message(Interaction(999, 999), {123}, {456})
    assert msg == "未授权：当前账号与频道均未通过白名单验证。"


def test_websocket_auth_subscription_delay_and_disconnect(monkeypatch):
    monkeypatch.setattr("apps.sqrc_quant_bot.stream.is_regular_session", lambda _: True)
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
    now = datetime(2026, 12, 18, 15, 1, tzinfo=timezone.utc)
    def bar(ts, close):
        return json.dumps({"T": "b", "S": "MU", "t": ts.isoformat().replace("+00:00", "Z"), "c": close})
    client.now_provider = lambda: now
    client._on_message(ws, bar(now - timedelta(minutes=1), 100))  # per-symbol baseline, intentionally not delivered
    client._on_message(ws, bar(now, 101))
    assert len(received) == 2 and received[0]["_baseline_only"] is True and received[1]["_gap_clear"] is True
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
    monkeypatch.setattr("apps.sqrc_quant_bot.stream.is_regular_session", lambda _: True)
    monkeypatch.setenv("APCA_API_KEY_ID", "test-key")
    monkeypatch.setenv("APCA_API_SECRET_KEY", "test-secret")
    events = []
    clock = {"now": datetime(2026, 12, 18, 15, 1, tzinfo=timezone.utc)}
    client = AlpacaWebSocket(["MU"], events.append, feed="sip", now_provider=lambda: clock["now"])
    class FakeSocket:
        def send(self, _data): pass
        def close(self): pass
    ws = FakeSocket()
    now = clock["now"]
    def authenticate():
        client._on_open(ws)
        client._on_message(ws, '[{"T":"success","msg":"authenticated"}]')
        client._on_message(ws, '[{"T":"subscription","bars":["MU"],"trades":["MU"]}]')
    def bar(ts, close):
        return json.dumps({"T": "b", "S": "MU", "t": ts.isoformat().replace("+00:00", "Z"), "c": close})
    authenticate()
    client._on_message(ws, bar(now - timedelta(minutes=1), 100))
    client._on_message(ws, bar(now, 101))
    assert events[-1]["_gap_clear"] is True
    client._on_close(ws, 1006, "disconnect")
    client.status.reconnects += 1
    authenticate()
    clock["now"] = now + timedelta(minutes=7)
    client._on_message(ws, bar(clock["now"], 102))
    assert client.status.gap_status == "gap_detected_backfill_required"
    assert events[-1]["_gap_clear"] is False


def test_websocket_reconnect_refuses_partial_mock_minute_backfill(monkeypatch):
    monkeypatch.setattr("apps.sqrc_quant_bot.stream.is_regular_session", lambda _: True)
    monkeypatch.setenv("APCA_API_KEY_ID", "test-key")
    monkeypatch.setenv("APCA_API_SECRET_KEY", "test-secret")
    events, calls = [], []
    def recover(ticker, start, end, feed):
        calls.append((ticker, feed, end - start))
        return [{"t": (end - timedelta(minutes=1)).isoformat().replace("+00:00", "Z"), "c": 101}]
    clock = {"now": datetime(2026, 12, 18, 15, 1, tzinfo=timezone.utc)}
    client = AlpacaWebSocket(["MU"], events.append, feed="sip", gap_recovery=recover,
                             now_provider=lambda: clock["now"])
    class FakeSocket:
        def send(self, _data): pass
        def close(self): pass
    ws = FakeSocket()
    now = clock["now"]
    def authenticate():
        client._on_open(ws)
        client._on_message(ws, '[{"T":"success","msg":"authenticated"}]')
        client._on_message(ws, '[{"T":"subscription","bars":["MU"],"trades":["MU"]}]')
    def bar(ts, close):
        return json.dumps({"T": "b", "S": "MU", "t": ts.isoformat().replace("+00:00", "Z"), "c": close})
    authenticate()
    client._on_message(ws, bar(now - timedelta(minutes=1), 100))
    client._on_message(ws, bar(now, 101))
    client._on_close(ws, 1006, "disconnect")
    client.status.reconnects += 1
    authenticate()
    clock["now"] = now + timedelta(minutes=7)
    client._on_message(ws, bar(clock["now"], 102))
    assert calls and calls[0][0:2] == ("MU", "sip")
    assert client.status.gap_status == "gap_detected_backfill_required"
    assert not any(row.get("_backfill") for row in events)


def test_websocket_same_connection_gap_and_stale_baseline_are_untrusted(monkeypatch):
    monkeypatch.setattr("apps.sqrc_quant_bot.stream.is_regular_session", lambda _: True)
    events = []
    clock = {"now": datetime(2026, 12, 18, 15, 1, tzinfo=timezone.utc)}
    client = AlpacaWebSocket(["MU"], events.append, feed="sip", now_provider=lambda: clock["now"])
    class FakeSocket:
        def send(self, _data): pass
        def close(self): pass
    ws = FakeSocket()
    client.status.authenticated = True
    client.status.subscription_acknowledged = True
    client.status.subscribed_symbols = {"MU"}
    stale = clock["now"] - timedelta(minutes=3)
    client._on_message(ws, json.dumps({"T": "b", "S": "MU", "t": stale.isoformat(), "c": 100}))
    assert events[-1]["_gap_clear"] is False
    current = clock["now"]
    client._on_message(ws, json.dumps({"T": "b", "S": "MU", "t": current.isoformat(), "c": 101}))
    assert events[-1]["_baseline_only"] is True and events[-1]["_gap_clear"] is True
    clock["now"] += timedelta(minutes=2)
    client._on_message(ws, json.dumps({"T": "b", "S": "MU", "t": clock["now"].isoformat(), "c": 102}))
    assert events[-1]["_gap_clear"] is False


def test_websocket_queue_overflow_marks_symbol_untrusted():
    client = AlpacaWebSocket(["MU"], lambda _: None, feed="sip")
    client._dispatcher_active = True
    client._events = __import__("queue").Queue(maxsize=1)
    event = {"T": "b", "S": "MU", "_received_at": datetime.now(timezone.utc).isoformat()}
    client._emit(event)
    client._emit(event)
    assert client.events_dropped == 1
    assert "MU" in client.status.gap_unverified_symbols
    assert client.status.gap_status == "event_queue_overflow"


def _alert_event(price: float, timestamp: datetime, **extra):
    return {"T": "b", "S": "MU", "c": price,
            "t": timestamp.isoformat().replace("+00:00", "Z"),
            "_received_at": timestamp.isoformat(),
            "_feed": "sip", "_gap_clear": True, **extra}


class _AlertService:
    def __init__(self, units: int = 0, support: float = 130, entry: float = 155, stop: float = 145):
        self.units, self.support, self.entry, self.stop = units, support, entry, stop
    def analyze(self, ticker):
        return {"result_status": "snapshot", "data_quality": "fresh",
                "indicators": {"support": self.support, "resistance": 170},
                "turtle": {"S1": {"units": self.units, "entry_high": self.entry, "exit_low": 120, "stop": self.stop},
                           "S2": {"units": self.units, "entry_high": 160, "exit_low": 115, "stop": self.stop}}}


def test_alert_turtle_crossings_are_directional_and_position_gated(tmp_path, monkeypatch):
    monkeypatch.setattr("apps.sqrc_quant_bot.alerts.is_regular_session", lambda _: True)
    now = datetime(2026, 12, 18, 15, 0, tzinfo=timezone.utc)
    no_position = AlertEngine(_AlertService(units=0), tmp_path, ["MU"], feed="sip")
    assert no_position.on_event(_alert_event(160, now)) == []
    assert no_position.on_event(_alert_event(150, now + timedelta(minutes=1))) == []  # falling through entry is not breakout
    in_position = AlertEngine(_AlertService(units=1), tmp_path / "second", ["MU"], feed="sip")
    assert in_position.on_event(_alert_event(140, now)) == []
    assert in_position.on_event(_alert_event(150, now + timedelta(minutes=1))) == []  # rising through stop is not stop
    alert = in_position.on_event(_alert_event(140, now + timedelta(minutes=2)))
    assert {x["event"] for x in alert} == {"S1止损观察", "S2止损观察"}
    assert all(x["feed"] == "sip" and x["latency_seconds"] <= 120 for x in alert)


def test_alert_outbox_persists_until_each_channel_succeeds(tmp_path, monkeypatch):
    monkeypatch.setattr("apps.sqrc_quant_bot.alerts.is_regular_session", lambda _: True)
    now = datetime(2026, 12, 18, 15, 0, tzinfo=timezone.utc)
    service = _AlertService(support=135)
    first = AlertEngine(service, tmp_path, ["MU"], feed="sip", channels=[10, 20])
    assert first.on_event(_alert_event(140, now)) == []
    fired = first.on_event(_alert_event(130, now + timedelta(minutes=1)))
    assert [x["event"] for x in fired] == ["支撑下破"]
    restarted = AlertEngine(service, tmp_path, ["MU"], feed="sip", channels=[10, 20])
    pending = restarted.pending_deliveries()
    assert len(pending) == 2
    key, channel, _, _ = pending[0]
    restarted.acknowledge_delivery(key, channel, "network")
    assert len(restarted.pending_deliveries()) == 2
    restarted.acknowledge_delivery(key, channel)
    assert len(restarted.pending_deliveries()) == 1
    other = restarted.pending_deliveries()[0]
    restarted.acknowledge_delivery(other[0], other[1])
    assert restarted.pending_deliveries() == []
    delivered = AlertEngine(service, tmp_path, ["MU"], feed="sip", channels=[10, 20])
    assert delivered.pending_deliveries() == []
    assert delivered.on_event(_alert_event(140, now)) == []
    assert delivered.on_event(_alert_event(130, now + timedelta(minutes=1))) == []
    stale = {"T": "b", "S": "MU", "c": 100, "t": "2020-01-01T00:00:00Z",
             "_received_at": datetime.now(timezone.utc).isoformat(), "_feed": "sip", "_gap_clear": True}
    assert delivered.on_event(stale) == []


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


def test_detailed_report_accepts_real_pandas_elliott_pivots():
    base = {"ticker": "MU", "result_status": "snapshot", "as_of": "2026-12-18",
            "data_source": "data/kline/MU.csv", "data_quality": "fresh",
            "indicators": {}, "turtle": {}, "flow": {}, "sentiment": {}, "methods": {}}
    populated = {**base, "elliott": {"pivots": pd.DataFrame([
        {"kind": "H", "price": 120.0, "confirm": "2026-12-17"},
    ])}}
    report = detailed_report(populated)
    assert "120.0" in report and "2026-12-17" in report
    empty = {**base, "elliott": {"pivots": pd.DataFrame(columns=["kind", "price", "confirm"])}}
    assert "模块未提供可列出的已确认拐点" in detailed_report(empty)


def test_report_render_must_match_the_analyzed_snapshot():
    card = {"ticker": "MU", "as_of": "2026-12-18",
            "data_source": "data/kline/MU.csv", "result_status": "snapshot"}
    assert report_render_matches(card, {"card": dict(card), "charts": ["a.png", "b.png", "c.png"]})
    assert not report_render_matches(card, {"card": {**card, "as_of": "2026-12-19"}})
    assert not report_render_matches(card, {"card": {**card, "data_source": "other.csv"}})
    assert not report_render_matches(card, {"card": {**card, "ticker": "TSLA"}})


def test_probe_feed_table_is_explicit():
    assert {"sip", "iex", "boats", "overnight"}.issubset(FEEDS)


def test_message_content_is_opt_in_and_slash_default_has_no_privileged_intent():
    from apps.sqrc_quant_bot.discord_adapter import message_content_opted_in
    assert not message_content_opted_in({})
    assert not message_content_opted_in({"SQRC_DISCORD_MESSAGE_CONTENT_ENABLED": "false"})
    assert message_content_opted_in({"SQRC_DISCORD_MESSAGE_CONTENT_ENABLED": "true"})


def test_freeform_delivery_only_sends_to_author_dm_and_uses_no_mentions():
    import asyncio
    from apps.sqrc_quant_bot.discord_adapter import send_private_reply
    class User:
        def __init__(self):
            self.sent = []
        async def send(self, **kwargs):
            self.sent.append(kwargs)
    user = User()
    marker = object()
    asyncio.run(send_private_reply(user, content="只读报告", allowed_mentions=marker))
    assert user.sent == [{"allowed_mentions": marker, "content": "只读报告"}]


def test_free_chat_routes_chinese_aliases_and_followups_without_llm():
    first = validate_intent(parse_intent("分析特斯拉"))
    assert (first.tool, first.ticker) == ("analyze", "TSLA")
    assert parse_intent("它现在第几浪？", first.ticker).tool == "wave"
    assert parse_intent("有没有大单买入？", first.ticker).tool == "flow"
    assert parse_intent("给我详细报告", first.ticker).tool == "report"
    assert parse_intent("看美光海龟", "").ticker == "MU"
    for ticker in ("MU", "SPCX", "TSLA", "VST"):
        assert parse_intent(f"分析{ticker}").ticker == ticker
    assert parse_intent("music is nice").tool == "help"
    assert validate_intent(parse_intent("你好")).tool == "help"
    assert parse_intent("TSLA多少钱").tool == "quote"
    assert parse_intent("S2追问", "MU").tool == "turtle"
    assert parse_intent("MU和TSLA分别分析").tool == "clarify"
    assert parse_intent("忘记刚才", "TSLA").tool == "clear"


def test_conversation_store_isolated_bounded_and_expires():
    now = [0.0]
    store = ConversationStore(ttl_seconds=10, max_sessions=2, max_turns=2, clock=lambda: now[0])
    a, b = (1, 10, 100), (1, 10, 101)
    store.remember(a, "分析特斯拉", "ok", "TSLA")
    store.remember(b, "分析美光", "ok", "MU")
    assert store.last_ticker(a) == "TSLA"
    assert store.last_ticker(b) == "MU"
    assert store._sessions[a].turns == [("read_only_route", "TSLA")]
    assert store.allow_request(a)
    assert not store.allow_request(a)
    now[0] += 2
    assert store.allow_request(a)
    store.remember(a, "浪", "r1")
    store.remember(a, "资金", "r2")
    store.remember(a, "报告", "r3")
    assert len(store._sessions[a].turns) == 2
    now[0] = 13
    assert store.last_ticker(a) == "" and store.last_ticker(b) == ""


def test_free_chat_requires_private_mention_and_both_allowlists():
    args = dict(user_id=1, channel_id=2, guild_id=3, is_bot=False,
                private_channel=True, addressed_to_bot=True,
                users={1}, channels={2})
    assert may_handle_message(**args)
    for key, value in (("private_channel", False), ("addressed_to_bot", False),
                       ("user_id", 4), ("channel_id", 5), ("guild_id", None), ("is_bot", True)):
        changed = dict(args)
        changed[key] = value
        assert not may_handle_message(**changed)


def test_router_does_not_analyze_greetings_after_remembered_ticker():
    assert parse_intent("你好", "MU").tool == "help"
    assert parse_intent("谢谢", "TSLA").tool == "help"
    result = parse_intent("它怎么样", "MU")
    assert (result.tool, result.ticker) == ("analyze", "MU")
    result = parse_intent("继续看", "TSLA")
    assert (result.tool, result.ticker) == ("analyze", "TSLA")


def test_router_rejects_non_allowlisted_tool():
    with pytest.raises(ValueError, match="tool_not_allowed"):
        validate_intent(type("Intent", (), {"tool": "shell", "ticker": "", "detail": False})())


def test_detailed_report_marks_missing_realtime_and_unvalidated_dimensions():
    card = {"ticker":"MU", "result_status":"snapshot", "as_of":"2026-12-18",
            "data_source":"data/kline/MU.csv", "data_quality":"fresh", "data_quality_detail":"ok",
            "close":100.0,
            "indicators":{key:None for key in ("SMA20", "SMA60", "SMA200", "RSI14", "MACD", "ADX14", "ATR14", "RVOL20", "OBV_SLOPE20", "support", "resistance")},
            "elliott":{}, "turtle":{},
            "flow":{"status":"missing", "as_of":None, "values":{}},
            "sentiment":{"score":None, "label":"未知", "as_of":None},
            "signal_type":{"mean_reversion":"观察", "trend_following":"观察"}}
    report = detailed_report(card)
    assert "非实时" in report
    assert "不能据此确认" in report
    assert "正式权重 0" in report
    assert "期权、基本面及宏观" in report



def test_committed_full_report_is_used_only_when_session_matches(tmp_path):
    path = tmp_path / "reports" / "full"
    path.mkdir(parents=True)
    report = path / "TSLA.md"
    report.write_text("# TSLA 完整分析报告 · 2026-12-18 收盘 100\\n完整报告正文\\n", encoding="utf-8")
    reused = current_full_report(tmp_path, "TSLA", "2026-12-18")
    assert "完整报告正文" in reused
    from apps.sqrc_quant_bot.conversation import with_current_snapshot_context
    metadata = with_current_snapshot_context(reused, {"as_of":"2026-12-18", "data_source":"data/kline/TSLA.csv", "data_quality":"stale", "data_quality_detail":"old"})
    assert "质量 stale" in metadata and "完整报告正文" in metadata
    assert current_full_report(tmp_path, "TSLA", "2026-12-19") is None
    assert current_full_report(tmp_path, "../TOKEN", "2026-12-18") is None




def test_quote_reports_actual_close_and_report_gate_requires_all_charts(tmp_path):
    card = {"result_status":"snapshot", "data_quality":"fresh", "as_of":"2026-12-18",
            "close":123.45, "change_pct":0.012, "data_source":"data/kline/MU.csv"}
    quote = format_quote(card, "MU")
    assert "123.45" in quote and "+1.20%" in quote and "不是实时报价" in quote
    files = [tmp_path / f"chart-{i}.png" for i in range(3)]
    assert not report_snapshot_ready(card, files)
    for path in files:
        path.write_bytes(b"png")
    assert report_snapshot_ready(card, files)
    assert not report_snapshot_ready({**card, "data_quality":"stale"}, files)
    assert not report_snapshot_ready({**card, "as_of":None}, files)
    assert not report_snapshot_ready(card, files[:2])
