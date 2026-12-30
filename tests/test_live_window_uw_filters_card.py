"""GB45：UW 快捷筛选标签、单票透视卡 /api/ticker_overview、手机视觉精修。"""
from __future__ import annotations

import json
import re
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from quant_lab import live_flow_view as fv  # noqa: E402

HTML_PATH = ROOT / "scripts" / "live_window.html"


NS = 10_000_000_000
Q_NS = NS - 80_000_000


def _bull_call(t="TSLA", money=6_000_000):
    return {"ticker": t, "money": money, "multi": False, "side": "bull", "ns": NS,
            "legs": [{"right": "C", "bid": 1.3, "ask": 1.4, "price": 1.4, "ns": NS, "quote_ts": Q_NS}]}


def test_ticker_summaries_and_levels():
    orders = [_bull_call(), {"ticker": "TSLA", "money": 2_000_000, "multi": False, "side": "bear", "ns": NS,
                             "legs": [{"right": "C", "bid": 1.3, "ask": 1.4, "price": 1.3, "ns": NS, "quote_ts": Q_NS}]},
              _bull_call("NVDA")]
    s = fv.ticker_flow_summary(orders, "tsla")
    assert s["order_count"] == 2 and s["net_call"] == 6_000_000 and s["net_put"] == 2_000_000
    assert s["net_flow"] == 4_000_000 and s["bull_share"] == 50.0 and s["bear_share"] == 50.0
    dark = [{"ticker": "TSLA", "price": 10.0, "bid": 9.9, "ask": 10.0, "money": 3_000_000, "time": "10:00:00"},
            {"ticker": "TSLA", "price": 9.9, "bid": 9.9, "ask": 10.0, "money": 1_000_000, "time": "10:05:00"},
            {"ticker": "NVDA", "price": 1, "money": 5, "time": "10:00:00"}]
    d = fv.ticker_dark_summary(dark, "TSLA")
    assert d["print_count"] == 2 and d["dark_buy"] == 3_000_000 and d["dark_sell"] == 1_000_000 and d["net_flow"] == 2_000_000
    assert fv.ticker_dark_summary(dark, "AAPL")["print_count"] == 0
    lv = fv.ticker_levels({"call_wall": 450, "put_wall": 400, "gamma_flip": 420, "spot": 430}, 430)
    assert lv == {"call_wall": 450.0, "put_wall": 400.0, "gamma_flip": 420.0}
    far = fv.ticker_levels({"call_wall": 450, "gamma_flip": 200, "spot": 430}, 430)
    assert "gamma_flip" not in far and "put_wall" not in far  # 离现价 >25% 的 Gamma Flip 不给；缺失不返回占位
    assert fv.ticker_overview(ROOT, "../x", [], [], {}) == {"error": "bad symbol"}


def test_overview_hides_missing_sma(tmp_path):
    fv._sma_cache.clear()
    o = fv.ticker_overview(tmp_path, "ZZZZ", [], [], {}, spot=10.0)
    assert o["symbol"] == "ZZZZ" and o["spot"] == 10.0
    assert not any(k.startswith("sma") for k in o)
    assert "call_wall" not in o and "expected_move_pct" not in o


def test_demo_endpoint_uses_memory_only():
    import live_window as lw
    src = lw.Demo()
    srv = lw.server(src, 0)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{srv.server_port}"
    try:
        with urllib.request.urlopen(base + "/api/ticker_overview?symbol=TSLA", timeout=20) as r:
            doc = json.loads(r.read())
        assert doc["symbol"] == "TSLA" and doc["options"]["order_count"] >= 1
        assert "dark" in doc and "print_count" in doc["dark"]
        try:
            urllib.request.urlopen(base + "/api/ticker_overview?symbol=", timeout=20)
            raise AssertionError("empty symbol should be 400")
        except urllib.error.HTTPError as e:
            assert e.code == 400
        with urllib.request.urlopen(base + "/data", timeout=20) as r:
            assert r.status == 200
    finally:
        srv.shutdown()
        srv.server_close()


def test_page_markup_filters_card_polish():
    raw = HTML_PATH.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    html = raw.decode("utf-8")
    assert len(re.findall(r"<script\b", html)) == 1
    for q in ("dir", "sweep", "week"):
        assert f'data-q="{q}"' in html
    for label in ("明确方向", "SWEEP", ">0DTE<"):
        assert label in html
    assert html.index('id="qchips"') < html.index('<tbody id="o">')
    assert "chipKeep(r)" in html and "/api/ticker_overview?symbol=" in html
    assert "只看这只票" in html and 'id="ov"' in html
    assert "tkLink(r.ticker)" in html
    assert "position:sticky" in html and 'id="stickynav"' in html
    assert "tabular-nums" in html
    # Unusual rows replaced the legacy big10 class; keep both market highlights.
    assert "#olist tr.orow.unusual td" in html and "#dlist tr.drow.unusual td" in html
    assert "(r.unusual?' unusual':'')" in html
    assert "(unusual?' unusual':'')" in html
    assert "<\\/script>" not in html
