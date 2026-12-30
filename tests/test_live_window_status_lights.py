"""SQRC看盘状态灯：延迟 / 积压 / 断线原因。#415 未合并时延迟和积压显示未知。"""
from __future__ import annotations

import json
import sys
import threading
import time
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import live_window as lw  # noqa: E402
from quant_lab import alpaca_data as ad  # noqa: E402
from quant_lab import live_tape as lt  # noqa: E402
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT  # noqa: E402
from quant_lab.stream_health import (  # noqa: E402
    STREAM_CRYPTO,
    STREAM_OPRA_QUOTES,
    STREAM_OPRA_TRADES,
    STREAM_SIP_EQUITY,
    StreamHealth,
    build_status_lights,
    format_backlog_zh,
    format_latency_zh,
    pick_backlog,
    pick_latency_s,
    reset_backlog_watch,
    reset_page_age_watch,
    translate_error_zh,
)

DAY = "2026-12-23"
BOUNDS = (pd.Timestamp(f"{DAY} 09:30", tz=ad.NY), pd.Timestamp(f"{DAY} 16:00", tz=ad.NY))
HTML = (ROOT / "scripts" / "live_window.html").read_text(encoding="utf-8")


def make_tape() -> lt.Tape:
    tape = lt.Tape(["SPY", "QQQ", "NVDA"])
    tape.reset_stock(DAY, BOUNDS)
    tape.reset_option(DAY, BOUNDS)
    return tape


def _get(port: int, path: str):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        headers={"Host": f"127.0.0.1:{port}"},
    )
    with opener.open(req, timeout=2) as resp:
        return resp.status, json.loads(resp.read())


def test_production_weight_stays_zero():
    assert PRODUCTION_WEIGHT == 0.0
    from quant_lab.stream_health import PRODUCTION_WEIGHT as HEALTH_WEIGHT
    assert HEALTH_WEIGHT == 0.0


def test_missing_latency_and_backlog_are_unknown_not_faked():
    health = StreamHealth()
    health.note_ok(STREAM_OPRA_QUOTES)
    health.note_messages(STREAM_OPRA_QUOTES, 4)
    snap = health.snapshot(option_live=True, equity_live=True)
    snap["streams"][STREAM_OPRA_QUOTES]["age_ms"] = 80
    assert pick_latency_s(snap, snap["streams"][STREAM_OPRA_QUOTES]) is None
    assert pick_backlog(snap, snap["streams"][STREAM_OPRA_QUOTES]) is None
    reset_backlog_watch()
    lights = {row["name"]: row for row in build_status_lights(snap)["lights"]}
    quotes = lights[STREAM_OPRA_QUOTES]
    assert quotes["latency_s"] is None and quotes["backlog"] is None
    assert quotes["latency_text"] == "延迟 未知"
    assert quotes["backlog_text"] == "积压 未知"
    assert quotes["level"] == "unk"
    assert "80" not in quotes["latency_text"]
    assert format_latency_zh(None) == "延迟 未知"
    assert format_backlog_zh(None) == "积压 未知"


def test_future_415_fields_are_shown_when_present():
    reset_backlog_watch()
    snap = StreamHealth().snapshot()
    snap["latency_s"] = 1.2
    snap["backlog"] = 3200
    lights = {row["name"]: row for row in build_status_lights(snap)["lights"]}
    for name in (STREAM_OPRA_TRADES, STREAM_OPRA_QUOTES):
        assert lights[name]["latency_text"] == "延迟 1.2 秒"
        assert lights[name]["backlog_text"] == "积压 3,200 条"
        assert lights[name]["latency_s"] == 1.2
        assert lights[name]["backlog"] == 3200
    for name in (STREAM_SIP_EQUITY, STREAM_CRYPTO):
        assert lights[name]["latency_text"] == "延迟 未知"
        assert lights[name]["backlog_text"] == "积压 未知"
        assert lights[name]["latency_s"] is None
        assert lights[name]["backlog"] is None


def test_disconnect_reason_is_plain_chinese():
    assert translate_error_zh("Connection refused") == "服务器拒绝连接"
    health = StreamHealth()
    health.note_error(STREAM_OPRA_QUOTES, "Connection refused")
    snap = health.snapshot(option_live=True)
    lights = {row["name"]: row for row in build_status_lights(snap)["lights"]}
    quotes = lights[STREAM_OPRA_QUOTES]
    assert quotes["connected"] is False
    assert quotes["level"] == "down"
    assert quotes["link_text"] == "盘口断线：服务器拒绝连接"
    assert "延迟 未知" in quotes["reason"]
    assert "积压 未知" in quotes["reason"]


def test_header_bar_has_lights_and_keeps_five_pages():
    assert 'id="streamlights"' in HTML
    assert HTML.index('id="streamlights"') < HTML.index("</header>")
    assert HTML.index("</header>") < HTML.index('id="streamlightdetail"') < HTML.index('id="stickynav"')
    assert 'id="streamlightsum"' in HTML
    assert 'id="streamlightdetail" hidden' in HTML
    assert "lightsOpen=!lightsOpen" in HTML
    assert "/api/stream_health" in HTML
    assert "function tickHealth(" in HTML
    assert "function paintLights(" in HTML
    assert "延迟未知" in HTML
    assert "延迟 未知" in HTML and "积压 未知" in HTML
    assert "画面 " in HTML and "最新大单" in HTML
    assert "page_age_text" in HTML and "bad_orders_text" in HTML and "pack.alert" in HTML
    assert HTML.count('data-t="o"') >= 2
    assert HTML.count('data-t="r"') >= 2
    assert HTML.count('data-t="d"') >= 2
    assert HTML.count('data-t="c"') >= 2
    assert HTML.count('data-t="a"') >= 2
    assert 'data-t="t"' not in HTML
    tick = HTML.split("async function tick(){")[1].split("const LIGHT_ORDER")[0]
    assert "/api/stream_health" not in tick
    assert "tickHealth" not in tick


def test_lights_endpoint_reads_cache_and_does_not_rebuild_data(tmp_path, monkeypatch):
    monkeypatch.setenv("LIVE_WINDOW_WATCHLIST_PATH", str(tmp_path / "watchlist.json"))
    lw.reset_watchlist_cache()
    lw.reset_stream_health_cache()
    tape = make_tape()
    tape.health.note_ok(STREAM_OPRA_TRADES)
    tape.health.note_ok(STREAM_OPRA_QUOTES)
    tape.health.note_error(STREAM_SIP_EQUITY, "HTTP 429")
    srv = lw.server(tape, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        t0 = time.perf_counter()
        status, payload = _get(srv.server_port, "/api/stream_health")
        elapsed_ms = (time.perf_counter() - t0) * 1000
        assert status == 200
        assert elapsed_ms < 200
        assert payload["production_weight"] == 0.0
        lights = {row["name"]: row for row in payload["lights"]["lights"]}
        assert set(lights) == {STREAM_OPRA_TRADES, STREAM_OPRA_QUOTES, STREAM_SIP_EQUITY, STREAM_CRYPTO}
        # #422 已合并：没有报价引擎时 processing_lag_s / backlog_count 为 0，不再冒充未知。
        assert "processing_lag_s" in payload
        assert lights[STREAM_OPRA_TRADES]["latency_s"] == payload["streams"][STREAM_OPRA_TRADES].get("processing_lag_s", payload.get("processing_lag_s"))
        assert lights[STREAM_OPRA_TRADES]["latency_text"] != ""
        assert "page_age_s" in payload and "page_error" in payload and "bad_orders" in payload
        assert payload["lights"]["page_age_text"]
        assert payload["lights"]["bad_orders_text"]
        assert lights[STREAM_SIP_EQUITY]["link_text"].startswith("暗池断线：请求太频繁")
        assert payload["lights"]["summary"]
        assert "page_now" in payload
        assert "latest_large_time" in payload
        assert "page_lag_s" in payload
        t1 = time.perf_counter()
        status2, payload2 = _get(srv.server_port, "/api/stream_health")
        cached_ms = (time.perf_counter() - t1) * 1000
        assert status2 == 200
        assert cached_ms < 200
        assert payload2["lights"]["lights"][0]["name"] == STREAM_OPRA_TRADES
        page = urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
            urllib.request.Request(
                f"http://127.0.0.1:{srv.server_port}/",
                headers={"Host": f"127.0.0.1:{srv.server_port}"},
            ),
            timeout=2,
        ).read().decode("utf-8")
        assert 'id="streamlights"' in page
        assert "<h1>SQRC看盘</h1>" in page
    finally:
        srv.shutdown()
        srv.server_close()
        lw.stop_data_publisher()
        lw.reset_stream_health_cache()


def _connected_snap(**extra):
    health = StreamHealth()
    for name in (STREAM_OPRA_TRADES, STREAM_OPRA_QUOTES, STREAM_SIP_EQUITY):
        health.note_ok(name)
        health.note_messages(name, 3)
    snap = health.snapshot(option_live=True, equity_live=True)
    snap["streams"][STREAM_CRYPTO] = snap["streams"][STREAM_CRYPTO] | {
        "connected": True, "present": True, "age_ms": 200, "status": "live",
    }
    snap.update(extra)
    return snap


def test_unknown_latency_is_not_green_and_page_stall_is_flagged():
    reset_backlog_watch()
    snap = _connected_snap()
    got = build_status_lights(snap)
    assert got["worst"] == "unk"
    assert all(row["level"] == "unk" for row in got["lights"] if row["name"] in {STREAM_OPRA_TRADES, STREAM_OPRA_QUOTES})
    assert got["summary"] == "延迟未知"


def test_option_latency_two_seconds_turns_overall_green():
    reset_backlog_watch()
    got = build_status_lights(_connected_snap(latency_s=2.0))
    assert got["worst"] == "ok"
    assert got["summary"] == "正常，慢 2 秒"
    lights = {row["name"]: row for row in got["lights"]}
    assert lights[STREAM_OPRA_TRADES]["level"] == "ok"
    assert lights[STREAM_OPRA_QUOTES]["level"] == "ok"
    assert lights[STREAM_SIP_EQUITY]["level"] == "unk"
    assert lights[STREAM_CRYPTO]["level"] == "unk"

    reset_page_age_watch()
    stopped = build_status_lights(_connected_snap(
        page_age_s=16, page_error="", bad_orders=0, option_live=True,
        page_now="15:40:10", latest_large_time="15:37:48", processing_lag_s=2.0,
    ))
    assert stopped["worst"] == "down"
    assert stopped["summary"] == "画面停了 16 秒"
    assert stopped["alert"] == "画面停了 16 秒"
    assert stopped["page_now"] == "15:40:10"
    assert stopped["latest_large_time"] == "15:37:48"
    assert all("画面停了 16 秒" in row["link_text"] for row in stopped["lights"])


def test_top_level_latency_does_not_paint_dark_or_crypto():
    reset_backlog_watch()
    snap = _connected_snap(latency_s=45, backlog=90000)
    lights = {row["name"]: row for row in build_status_lights(snap)["lights"]}
    assert lights[STREAM_OPRA_TRADES]["latency_s"] == 45
    assert lights[STREAM_OPRA_QUOTES]["backlog"] == 90000
    assert lights[STREAM_SIP_EQUITY]["latency_s"] is None
    assert lights[STREAM_CRYPTO]["backlog"] is None
    assert lights[STREAM_SIP_EQUITY]["latency_text"] == "延迟 未知"
    assert lights[STREAM_CRYPTO]["backlog_text"] == "积压 未知"


def test_yellow_only_after_latency_backlog_rise_or_coverage_alert():
    reset_backlog_watch()
    ok = _connected_snap(latency_s=2.0, backlog=1, coverage_total_pct=98.0, coverage_alert=False)
    first = {row["name"]: row for row in build_status_lights(ok)["lights"]}
    assert first[STREAM_OPRA_TRADES]["level"] == "ok"
    assert first[STREAM_OPRA_QUOTES]["level"] == "ok"

    still = {row["name"]: row for row in build_status_lights(ok)["lights"]}
    assert still[STREAM_OPRA_TRADES]["level"] == "ok"

    rising = _connected_snap(latency_s=2.0, backlog=4, coverage_alert=False)
    risen = {row["name"]: row for row in build_status_lights(rising)["lights"]}
    assert risen[STREAM_OPRA_TRADES]["level"] == "warn"

    slow = {row["name"]: row for row in build_status_lights(_connected_snap(latency_s=3.2))["lights"]}
    assert slow[STREAM_OPRA_TRADES]["level"] == "warn"

    covered = {row["name"]: row for row in build_status_lights(_connected_snap(latency_s=1.0, coverage_alert=True))["lights"]}
    assert covered[STREAM_OPRA_QUOTES]["level"] == "warn"
    assert covered[STREAM_OPRA_TRADES]["level"] == "ok"


def test_opra_406_is_translated_before_generic_connection_error():
    assert translate_error_zh("ConnectionError: opra_error_406") == "期权连接被别的程序占用"
    assert translate_error_zh("opra_error_406") == "期权连接被别的程序占用"
    assert translate_error_zh("opra_error_405") == "期权订阅数量超限"
    assert translate_error_zh("opra_error_407") == "期权连接收得太慢"
    assert "代码 411" in translate_error_zh("opra_error_411")
    health = StreamHealth()
    health.note_error(STREAM_OPRA_TRADES, "ConnectionError: opra_error_406")
    snap = health.snapshot(option_live=True)
    lights = {row["name"]: row for row in build_status_lights(snap)["lights"]}
    assert lights[STREAM_OPRA_TRADES]["link_text"] == "期权成交断线：期权连接被别的程序占用"


def test_page_clock_reads_cached_snapshot_without_rebuild(tmp_path, monkeypatch):
    monkeypatch.setenv("LIVE_WINDOW_WATCHLIST_PATH", str(tmp_path / "watchlist.json"))
    lw.reset_watchlist_cache()
    lw.reset_stream_health_cache()
    tape = make_tape()
    tape.health.note_ok(STREAM_OPRA_TRADES)
    srv = lw.server(tape, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        deadline = time.time() + 2
        while time.time() < deadline and not lw._data_snapshot:
            time.sleep(0.05)
        assert lw._data_snapshot
        lw._page_clock["at"] = time.time() - 42
        lw._data_cache["at"] = lw._page_clock["at"]
        lw.reset_stream_health_cache()
        status, payload = _get(srv.server_port, "/api/stream_health")
        assert status == 200
        assert payload["page_now"]
        assert payload["page_lag_s"] >= 40
        loads = {"n": 0}
        original_loads = json.loads

        def wrapped_loads(*a, **k):
            loads["n"] += 1
            return original_loads(*a, **k)

        monkeypatch.setattr(lw.json, "loads", wrapped_loads)
        clock = lw.attach_page_clock({})
        assert loads["n"] == 0
        assert clock["page_now"]
        t0 = time.perf_counter()
        for _ in range(20):
            lw.attach_page_clock({})
        assert (time.perf_counter() - t0) < 0.05
    finally:
        srv.shutdown()
        srv.server_close()
        lw.stop_data_publisher()
        lw.reset_stream_health_cache()


def test_pr419_processing_lag_s_and_backlog_count_are_read():
    """#419 writes processing_lag_s and backlog_count. Lights must not stay 延迟未知."""
    reset_backlog_watch()
    snap = _connected_snap()
    snap["processing_lag_s"] = 2.0
    snap["backlog_count"] = 12
    snap["streams"][STREAM_OPRA_TRADES]["processing_lag_s"] = 2.0
    snap["streams"][STREAM_OPRA_TRADES]["backlog_count"] = 12
    snap["streams"][STREAM_OPRA_QUOTES]["processing_lag_s"] = 1.5
    snap["streams"][STREAM_OPRA_QUOTES]["backlog_count"] = 8
    assert pick_latency_s(snap, snap["streams"][STREAM_OPRA_TRADES], allow_top_level=True) == 2.0
    assert pick_backlog(snap, snap["streams"][STREAM_OPRA_QUOTES], allow_top_level=True) == 8
    got = build_status_lights(snap)
    lights = {row["name"]: row for row in got["lights"]}
    assert lights[STREAM_OPRA_TRADES]["latency_text"] == "延迟 2 秒"
    assert lights[STREAM_OPRA_TRADES]["backlog_text"] == "积压 12 条"
    assert lights[STREAM_OPRA_QUOTES]["latency_text"] == "延迟 1.5 秒"
    assert lights[STREAM_OPRA_QUOTES]["backlog_text"] == "积压 8 条"
    assert lights[STREAM_OPRA_TRADES]["level"] == "ok"
    assert lights[STREAM_OPRA_QUOTES]["level"] == "ok"
    assert got["worst"] == "ok"
    assert got["summary"] == "正常，慢 2 秒"
    assert "延迟未知" not in got["summary"]
    assert lights[STREAM_SIP_EQUITY]["latency_text"] == "延迟 未知"
    assert lights[STREAM_CRYPTO]["backlog_text"] == "积压 未知"

    top_only = _connected_snap(processing_lag_s=2.0, backlog_count=3)
    top = build_status_lights(top_only)
    top_lights = {row["name"]: row for row in top["lights"]}
    assert top_lights[STREAM_OPRA_TRADES]["latency_s"] == 2.0
    assert top_lights[STREAM_OPRA_QUOTES]["backlog"] == 3
    assert top["summary"] == "正常，慢 2 秒"
    assert top_lights[STREAM_SIP_EQUITY]["latency_text"] == "延迟 未知"


def test_publish_without_payload_updates_page_clock_at():
    """#419 calls _publish_data_snapshot(body) with no payload. Clock at must still move."""
    lw._page_clock.update(
        now="15:40:10", live=True, option_live=True,
        latest_large_time="15:37:48", at=time.time() - 45,
    )
    lw._data_cache["at"] = lw._page_clock["at"]
    stale = lw.attach_page_clock({})
    assert stale["page_lag_s"] >= 40
    lw._publish_data_snapshot(b'{"now":"15:41:00"}')
    fresh = lw.attach_page_clock({})
    assert fresh["page_lag_s"] is not None and fresh["page_lag_s"] < 2
    assert fresh["page_now"] == "15:40:10"
    assert fresh["latest_large_time"] == "15:37:48"
    reset_backlog_watch()
    got = build_status_lights(_connected_snap(
        processing_lag_s=2.0,
        page_lag_s=fresh["page_lag_s"],
        option_live=True,
        page_now=fresh["page_now"],
        latest_large_time=fresh["latest_large_time"],
    ))
    assert "画面停了" not in got["summary"]
    assert got["summary"] == "正常，慢 2 秒"


def test_page_age_growth_turns_red_immediately():
    reset_backlog_watch()
    reset_page_age_watch()
    first = build_status_lights(_connected_snap(
        processing_lag_s=2.0, page_age_s=4.0, page_error="", bad_orders=0, option_live=True,
    ))
    assert first["worst"] == "ok"
    assert first["alert"] == ""
    grown = build_status_lights(_connected_snap(
        processing_lag_s=2.0, page_age_s=12.0, page_error="", bad_orders=0, option_live=True,
    ))
    assert grown["worst"] == "down"
    assert grown["summary"] == "画面停了 12 秒"
    assert grown["alert"] == "画面停了 12 秒"


def test_page_error_turns_red_and_missing_page_fields_are_unknown():
    reset_backlog_watch()
    reset_page_age_watch()
    broken = build_status_lights(_connected_snap(
        processing_lag_s=2.0, page_age_s=1.0, page_error="主进程 RuntimeError: 整理失败",
        bad_orders=2, option_live=True,
    ))
    assert broken["worst"] == "down"
    assert broken["alert"].startswith("画面停了：")
    assert "整理失败" in broken["summary"]
    assert broken["bad_orders_text"] == "坏单 2"
    assert broken["page_error_text"].startswith("画面错误 ")

    reset_page_age_watch()
    missing = build_status_lights(_connected_snap(processing_lag_s=2.0, option_live=True))
    assert missing["page_age_text"] == "画面 未知"
    assert missing["page_error_text"] == "画面错误 未知"
    assert missing["bad_orders_text"] == "坏单 未知"
    assert missing["alert"] == ""
    assert "画面停了" not in missing["summary"]


def test_status_lights_do_not_run_on_trade_ingest():
    src = (ROOT / "quant_lab" / "live_tape.py").read_text(encoding="utf-8")
    assert "build_status_lights" not in src
    html = HTML
    draw = html.split("function draw(s,fresh){")[1].split("async function tick(){")[0]
    assert "stream_health" not in draw
    assert "paintLights" not in draw
