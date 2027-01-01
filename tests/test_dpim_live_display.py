"""看盘暗池：四类前端标签、五级证据、独立属性；? 不隐藏；合计不重复记账。"""
from __future__ import annotations

import json
import sys
import threading
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import live_window as lw  # noqa: E402
from quant_lab.dpim_resolve import attach_dpim  # noqa: E402

HTML = (ROOT / "scripts" / "live_window_new.html").read_text(encoding="utf-8")


def test_html_four_front_labels_and_no_hidden_prints():
    assert "function darkDir(" in HTML
    assert "BUY" in HTML and "SELL" in HTML and "MID" in HTML
    assert "主买倾向" in HTML and "主卖倾向" in HTML and "中间价成交" in HTML and "方向未知" in HTML
    assert "darkDir(r)!=='?'" not in HTML
    assert "filter(r=>darkDir" not in HTML
    assert "共 ${l.length} 笔" in HTML
    assert "r.dpim" in HTML
    assert "tick↑" in HTML
    assert "AFTER HOURS" in HTML or "attributes" in HTML
    assert "tg.MID" in HTML and "tr.MID" in HTML and "tr.UNK" in HTML
    assert "特殊条件" in HTML and "盘前盘后" in HTML and "报价过时" in HTML and "价差外" in HTML
    old = (ROOT / "scripts" / "live_window.html").read_text(encoding="utf-8")
    assert "d-mid" in old and "d-unk" in old and "darkDir(r)!=='unk'" not in old
    assert "BUY/SELL/MID/?" in HTML
    assert "严格净额只计 A" in HTML


def test_attach_dpim_does_not_change_existing_side_fields():
    row = {"price": 100.10, "bid": 100.00, "ask": 100.10, "ns": 1_767_000_000_500_000_000,
           "quote_ts": 1_767_000_000_200_000_000, "conditions": ["@"], "when": "",
           "side": "bull", "dark": {"dir": "buy", "badge": "BUY"}}
    attach_dpim(row)
    assert row["side"] == "bull" and row["dark"]["dir"] == "buy"
    assert row["dpim"]["grade"] in ("A", "B", "C", "U", "X")
    assert row["dpim"]["front"] in ("BUY", "SELL", "MID", "?")
    assert "reason" in row["dpim"] and "position" in row["dpim"]


def test_data_lists_every_dark_print_including_unknown(monkeypatch):
    monkeypatch.delenv("SQRC_DPIM_SHADOW", raising=False)
    monkeypatch.setattr(lw, "kick_market_refresh", lambda: None)
    src = lw.Demo()
    payload = lw.live_state_payload(src)
    dark = payload["dark"]
    assert dark
    assert all(r.get("money", 0) >= 1e6 for r in dark)
    assert all("dpim" in r for r in dark)
    assert all("side" in r and "dark" in r for r in dark)
    unknown = [r for r in dark if (r.get("dark") or {}).get("dir") not in ("buy", "sell")
               or (r.get("dpim") or {}).get("front") in ("?", "MID")]
    assert unknown, "方向不明的 ? 也必须出现在列表里"
    watch = [r for r in src.tape.dark.all() if float(r.get("money") or 0) >= 1e6]
    allow = set(lw.current_watchlist())
    visible_src = [r for r in watch if str(r.get("ticker") or "").upper() in allow]
    assert len(dark) == len(visible_src)
    assert payload.get("dpim_shadow") is False
    # ≥$1M 且方向不明的单必须出现，这一项不受 SQRC_DPIM_SHADOW 控制
    assert any((r.get("dark") or {}).get("badge") == "?" or (r.get("dark") or {}).get("dir") not in ("buy", "sell") for r in dark)


def test_totals_partition_buy_sell_mid_unknown_without_double_count():
    rows = [
        {"ticker": "SPY", "money": 3e6, "dpim": {"grade": "A", "side": 1, "front": "BUY"}},
        {"ticker": "SPY", "money": 2e6, "dpim": {"grade": "B", "side": -1, "front": "SELL"}},
        {"ticker": "SPY", "money": 4e6, "dpim": {"grade": "U", "side": 0, "front": "?"}},
        {"ticker": "SPY", "money": 5e6, "dpim": {"grade": "C", "side": 0, "front": "MID", "tick_side": 1}},
        {"ticker": "SPY", "money": 1e6, "dpim": {"grade": "X", "side": 0, "front": "?"}},
    ]
    buckets = {"BUY": 0.0, "SELL": 0.0, "MID": 0.0, "?": 0.0}
    for r in rows:
        buckets[r["dpim"]["front"]] += r["money"]
    assert buckets == {"BUY": 3e6, "SELL": 2e6, "MID": 5e6, "?": 5e6}
    assert sum(buckets.values()) == sum(r["money"] for r in rows)
    # C 的 tick 不得计入 BUY/SELL
    assert buckets["BUY"] + buckets["SELL"] == 5e6


def test_demo_http_data_has_dpim(monkeypatch):
    monkeypatch.setenv("SQRC_DPIM_SHADOW", "1")
    monkeypatch.setattr(lw, "kick_market_refresh", lambda: None)
    src = lw.Demo()
    srv = lw.server(src, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{srv.server_port}/data",
                                     headers={"Host": f"127.0.0.1:{srv.server_port}"})
        data = json.loads(urllib.request.urlopen(req, timeout=20).read())
        assert data["dark"] and all("dpim" in r and r["dpim"].get("front") in ("BUY", "SELL", "MID", "?") for r in data["dark"])
        assert len(data["dark"]) == len([r for r in data["dark"] if r.get("money", 0) >= 1e6])
    finally:
        srv.shutdown()
        srv.server_close()
        lw.stop_data_publisher()
