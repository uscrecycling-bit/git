"""SQRC看盘专业版：4 个底栏标签、排行 Top 5、Call/Put Wall 只读已有 OI、AI 对话层。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

HTML = (ROOT / "scripts" / "live_window.html").read_text(encoding="utf-8")


def test_five_tabs_and_rank_keeps_top5_and_totals():
    assert HTML.count("<script") == 1
    for label in (">Options<", ">排行<", ">Dark Pool<", ">Crypto<"):
        assert label in HTML
    assert 'data-t="r"' in HTML and 'data-t="a"' not in HTML and ">报警<" not in HTML
    assert 'id="aibtn"' in HTML and 'id="aisheet"' in HTML and "SQRC BOT 未连接" in HTML
    assert 'id="opin"' in HTML and HTML.index('id="opin"') < HTML.index('id="qchips"')
    assert 'data-tab="o"' in HTML
    assert 'id="top5"' in HTML
    assert HTML.index('id="srank"') < HTML.index('id="top5"')
    assert "今日合计" in HTML and "偏多" in HTML and "偏空" in HTML
    assert "期权净流入 Top 5" in HTML and "暗池净流出 Top 5" in HTML
    assert "数据来源: Alpaca OPRA" in HTML
    assert 'data-q="dir"' in HTML and "明确方向" in HTML and "&gt;=$5M" in HTML
    assert "Largest OI · nearest 60 days" in HTML
    assert "get('chart')==='1'" in HTML
    assert "function paintTape(" in HTML and "vpad" in HTML
    assert "large_trades" in HTML and ".slice(0,10)" not in HTML.split("large_trades")[1][:400]
    assert "共 '+rows.length+' 笔'" in HTML


def test_oi_walls_use_chain_csv_and_leave_missing_blank():
    import live_window as lw

    got = lw.oi_walls_payload(["SPY", "ZZZZ"])
    assert got["scope"] == "nearest_60d"
    spy = got["walls"]["SPY"]
    assert spy["call_wall"] and spy["put_wall"] and spy["as_of"]
    miss = got["walls"]["ZZZZ"]
    assert miss["call_wall"] is None and miss["put_wall"] is None


def test_demo_data_includes_oi_walls_and_zero_dte():
    import live_window as lw

    src = lw.Demo()
    live = lw.live_state_payload(src)
    assert "oi_walls" in live and live["oi_walls"]["walls"]["QQQ"]["call_wall"]
    today = __import__("time").strftime("%Y-%m-%d")
    assert any(any(str(leg.get("exp") or "")[:10] == today for leg in (r.get("legs") or [])) for r in live["options"])


def test_bot_proxy_fails_soft_and_data_still_works():
    import json
    import threading
    import urllib.error
    import urllib.request
    import live_window as lw

    code, kind, body = lw.bot_proxy("GET", "/api/health")
    assert code == 502 and "SQRC BOT 未连接" in body.decode()
    src = lw.Demo()
    srv = lw.server(src, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_port}"
    try:
        with urllib.request.urlopen(base + "/data", timeout=20) as r:
            assert r.status == 200
        try:
            urllib.request.urlopen(base + "/bot/api/health", timeout=8)
            raise AssertionError("bot proxy should fail soft")
        except urllib.error.HTTPError as e:
            assert e.code == 502
            doc = json.loads(e.read())
            assert doc["error"] == "SQRC BOT 未连接"
    finally:
        srv.shutdown()
        srv.server_close()
