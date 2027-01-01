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
    assert ".tg.BUY" in HTML and "#22b573" in HTML
    assert ".tg.SELL" in HTML and "#f0544f" in HTML
    assert ".tg.MID" in HTML and "#6b7280" in HTML
    assert ".tg.unkq" in HTML and "dashed" in HTML
    assert "tag.title=darkTip(r)" in HTML
    assert "特殊条件" in HTML and "盘前盘后" in HTML and "报价过时" in HTML and "价差外" in HTML
    old = (ROOT / "scripts" / "live_window.html").read_text(encoding="utf-8")
    assert "d-mid" in old and "d-unk" in old and "darkDir(r)!=='unk'" not in old
    assert "#dlist .sb.buy{color:#052e16;background:var(--bull)}" in old
    assert "#dlist .sb.sell{color:#450a0a;background:var(--bear)}" in old
    assert "#dlist .sb.mid{color:#f3f4f6;background:#6b7280}" in old
    assert "#dlist .sb.unk{color:#fafafa;background:#3f3f46;border:1px dashed #d4d4d8}" in old
    assert "badge.title=" in old
    assert "特殊条件" in old and "盘前盘后" in old and "报价过时" in old and "价差外" in old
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
    src_py = (ROOT / "scripts" / "live_window.py").read_text(encoding="utf-8")
    worker = (ROOT / "quant_lab" / "snapshot_worker.py").read_text(encoding="utf-8")
    assert "fv.dark_big_enough(r)" in src_py and "fv.dark_row_visible(r)" not in src_py
    assert "fv.dark_big_enough(r)" in worker and "fv.dark_row_visible(r)" not in worker


def test_unknown_million_print_visible_with_shadow_on_and_off(monkeypatch):
    monkeypatch.setattr(lw, "kick_market_refresh", lambda: None)
    src = lw.Demo()
    for flag in (None, "1"):
        if flag is None:
            monkeypatch.delenv("SQRC_DPIM_SHADOW", raising=False)
        else:
            monkeypatch.setenv("SQRC_DPIM_SHADOW", flag)
        payload = lw.live_state_payload(src)
        dark = payload["dark"]
        assert any(float(r.get("money") or 0) >= 1e6 and (
            (r.get("dark") or {}).get("dir") not in ("buy", "sell")
            or (r.get("dpim") or {}).get("front") in ("?", "MID")
        ) for r in dark)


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


def test_api_dpim_agg_splits_unknown_reasons(tmp_path, monkeypatch):
    from quant_lab import dpim_store as st
    day = "2026-12-31"
    st.merge_prints(tmp_path, day, [
        {"symbol": "SPY", "ns": 1, "trade_id": "x", "price": 100.0, "size": 20000, "notional": 2_000_000,
         "front": "?", "grade": "X", "reason": "outside_spread"},
        {"symbol": "SPY", "ns": 2, "trade_id": "s", "price": 100.0, "size": 20000, "notional": 2_000_000,
         "front": "?", "grade": "U", "reason": "stale_quote"},
        {"symbol": "SPY", "ns": 3, "trade_id": "u", "price": 100.0, "size": 20000, "notional": 2_000_000,
         "front": "?", "grade": "U", "reason": "missing_quote"},
    ])
    monkeypatch.setenv("SQRC_DPIM_STORE", str(tmp_path))
    monkeypatch.setattr(lw, "kick_market_refresh", lambda: None)
    srv = lw.server(lw.Demo(), 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{srv.server_port}/api/dpim/agg?day={day}",
            headers={"Host": f"127.0.0.1:{srv.server_port}"})
        data = json.loads(urllib.request.urlopen(req, timeout=20).read())
        row = next(r for r in data["rows"] if r["symbol"] == "SPY")
        assert row["X"] == 2_000_000 and row["stale"] == 2_000_000 and row["U"] == 2_000_000
    finally:
        srv.shutdown()
        srv.server_close()
        lw.stop_data_publisher()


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
