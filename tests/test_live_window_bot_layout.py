"""SQRC看盘：对齐 SQRC BOT 的全宽暗池 / 期权桌面，默认画出全部大单。"""
from __future__ import annotations

import json
import sys
import threading
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import live_window as lw  # noqa: E402

HTML = (ROOT / "scripts" / "live_window.html").read_text(encoding="utf-8")


def test_bot_desk_layout_markup():
    assert "#0a0f18" in HTML and "#111827" in HTML and "#1e293b" in HTML and "#2dd4bf" in HTML
    assert 'id="sidenav"' in HTML and ">Options<" in HTML and ">Dark Pool<" in HTML and ">Crypto<" in HTML
    assert 'id="index"' in HTML and "自选股" in HTML
    assert "异常大单" in HTML and "笔数 B/S" in HTML and "买/卖" in HTML and ">异常</th>" in HTML
    for col in ("Symbol", "Side", "Notional", "Time", "Date", "Price", "Size", "Session"):
        assert col in HTML, col
    for col in ("Contract", "Tone", "Premium", "Tags"):
        assert col in HTML, col
    assert "加载更多" not in HTML and ">显示全部</button>" not in HTML
    assert "function fillTape(" in HTML and "共 " in HTML
    assert "亿" not in HTML.split("<script>")[1].split("const money=")[1][:240]
    assert 'data-tab="o"' in HTML
    assert "sqrc_kanpan_tab" in HTML


def test_live_and_history_return_full_session_orders(tmp_path, monkeypatch):
    monkeypatch.setenv("LIVE_WINDOW_WATCHLIST_PATH", str(tmp_path / "watchlist.json"))
    lw.reset_watchlist_cache()
    lw.reset_history_cache()
    lw.bind_watchlist_source(None)
    src = lw.Demo()
    live = lw.live_state_payload(src)
    allow = set(lw.current_watchlist())
    assert live["options"] and live["dark"]
    assert all(str(r.get("ticker") or "").upper() in allow for r in live["options"])
    assert all(str(r.get("ticker") or "").upper() in allow for r in live["dark"])
    assert live["option_count"] >= len(live["options"])
    assert live["dark_count"] >= len(live["dark"])
    tape_src = (ROOT / "quant_lab" / "live_tape.py").read_text(encoding="utf-8")
    assert "最新 300 笔" not in tape_src
    assert "for o in list(self.orders):" in tape_src and "packed_options.append(pack_option(o))" in tape_src  # 全天大单都给页面，不截断
    assert "加载更多" not in HTML

    srv = lw.server(src, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        data = json.loads(op.open(f"http://127.0.0.1:{srv.server_port}/data").read())
        assert data["options"] and data["dark"]
        assert data.get("option_count", 0) >= len(data["options"])
        import time
        day = time.strftime("%Y-%m-%d")
        hist = json.loads(op.open(f"http://127.0.0.1:{srv.server_port}/api/history?day={day}").read())
        deadline = time.time() + 5
        while hist.get("filling") and time.time() < deadline:
            time.sleep(0.05)
            hist = json.loads(op.open(f"http://127.0.0.1:{srv.server_port}/api/history?day={day}").read())
        assert hist.get("history") is True
        assert hist["options"] and hist["dark"]
        assert hist.get("option_count", len(hist["options"])) >= len(hist["options"])
    finally:
        srv.shutdown()
        srv.server_close()
