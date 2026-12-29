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
    lights = {row["name"]: row for row in build_status_lights(snap)["lights"]}
    quotes = lights[STREAM_OPRA_QUOTES]
    assert quotes["latency_s"] is None and quotes["backlog"] is None
    assert quotes["latency_text"] == "延迟 未知"
    assert quotes["backlog_text"] == "积压 未知"
    assert "80" not in quotes["latency_text"]
    assert format_latency_zh(None) == "延迟 未知"
    assert format_backlog_zh(None) == "积压 未知"


def test_future_415_fields_are_shown_when_present():
    snap = StreamHealth().snapshot()
    snap["latency_s"] = 1.2
    snap["backlog"] = 3200
    lights = {row["name"]: row for row in build_status_lights(snap)["lights"]}
    for name in (STREAM_OPRA_TRADES, STREAM_OPRA_QUOTES, STREAM_SIP_EQUITY, STREAM_CRYPTO):
        assert lights[name]["latency_text"] == "延迟 1.2 秒"
        assert lights[name]["backlog_text"] == "积压 3,200 条"
        assert lights[name]["latency_s"] == 1.2
        assert lights[name]["backlog"] == 3200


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
    assert HTML.index("</header>") < HTML.index('id="streamlights"') < HTML.index('id="stickynav"')
    assert "/api/stream_health" in HTML
    assert "function tickHealth(" in HTML
    assert "function paintLights(" in HTML
    assert "延迟 未知" in HTML and "积压 未知" in HTML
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
        assert lights[STREAM_OPRA_TRADES]["latency_text"] == "延迟 未知"
        assert lights[STREAM_OPRA_QUOTES]["backlog_text"] == "积压 未知"
        assert lights[STREAM_SIP_EQUITY]["link_text"] == "暗池断线：请求太频繁"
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


def test_status_lights_do_not_run_on_trade_ingest():
    src = (ROOT / "quant_lab" / "live_tape.py").read_text(encoding="utf-8")
    assert "build_status_lights" not in src
    html = HTML
    draw = html.split("function draw(s,fresh){")[1].split("async function tick(){")[0]
    assert "stream_health" not in draw
    assert "paintLights" not in draw
