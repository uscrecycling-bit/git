"""顶部大盘条 SPY / QQQ / IWM / VIX：1-Day Expected Move、/data 里的 market_bar、页面结构、同步清单。"""
from __future__ import annotations

import json
import math
import re
import sys
import threading
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import live_window as lw  # noqa: E402

HTML = (ROOT / "scripts" / "live_window.html").read_text(encoding="utf-8")
KEYS = {"symbol", "price", "change_pct", "gamma_regime", "call_wall", "put_wall", "gamma_flip",
        "expected_move_pct", "expected_move_low", "expected_move_high", "em_source"}


# ---------- 1-Day Expected Move ----------
def test_expected_move_from_iv():
    got = lw.expected_move(600.0, iv=0.13)
    frac = 0.13 / math.sqrt(252)
    assert got["em_source"] == "iv"
    assert got["expected_move_pct"] == round(frac * 100, 2)
    assert got["expected_move_low"] == round(600 * (1 - frac), 2)
    assert got["expected_move_high"] == round(600 * (1 + frac), 2)


def test_expected_move_vix_fallback():
    got = lw.expected_move(6000.0, iv=None, vix=21.4)
    frac = 21.4 / 100 / math.sqrt(252)
    assert got["em_source"] == "vix_est"
    assert got["expected_move_pct"] == round(frac * 100, 2)
    assert got["expected_move_low"] == round(6000 * (1 - frac), 2)


def test_expected_move_null_when_missing_or_not_allowed():
    for got in (lw.expected_move(600.0), lw.expected_move(600.0, iv=0, vix=None),
                lw.expected_move(500.0, iv=None, vix=20.0, allow_vix=False),
                lw.expected_move(600.0, iv="bad", vix="bad")):
        assert got == {"expected_move_pct": None, "expected_move_low": None, "expected_move_high": None, "em_source": None}


def test_expected_move_without_price_keeps_pct_only():
    got = lw.expected_move(None, iv=0.12)
    assert got["expected_move_pct"] is not None and got["expected_move_low"] is None and got["expected_move_high"] is None


def test_qqq_iwm_do_not_use_vix_fallback_but_spy_does():
    rows = {r["symbol"]: r for r in lw.build_market_bar({}, {}, {}, 20.0)}
    assert rows["QQQ"]["em_source"] is None and rows["IWM"]["em_source"] is None
    assert rows["SPY"]["em_source"] == "vix_est"
    assert rows["VIX"]["em_source"] is None and rows["VIX"]["gamma_regime"] is None


# ---------- Yahoo 行情解析 ----------
def _doc(price, closes, prev=None):
    meta = {"regularMarketPrice": price}
    if prev is not None:
        meta["chartPreviousClose"] = prev
    return {"chart": {"result": [{"meta": meta, "indicators": {"quote": [{"close": closes}]}}]}}


def test_parse_yahoo_chart_change_vs_previous_session():
    got = lw.parse_yahoo_chart(_doc(740.23, [728.7, 734.44, 740.23]))
    assert got == {"price": 740.23, "change_pct": round((740.23 / 734.44 - 1) * 100, 2)}
    # 最新一根日线为空（休市日占位）：最后有效收盘就是现价，和它前一根比
    got = lw.parse_yahoo_chart(_doc(14.82, [17.35, 15.68, 14.82, None]))
    assert got["change_pct"] == round((14.82 / 15.68 - 1) * 100, 2)
    assert lw.parse_yahoo_chart({"chart": {"result": []}}) is None


# ---------- /data 里的 market_bar ----------
def _get_data(source):
    srv = lw.server(source, 0)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        return json.loads(op.open(f"http://127.0.0.1:{srv.server_port}/data", timeout=20).read().decode("utf-8"))
    finally:
        srv.shutdown()
        srv.server_close()


def test_demo_market_bar_payload_exercises_every_state():
    data = _get_data(lw.Demo())
    rows = data["market_bar"]
    assert [r["symbol"] for r in rows] == ["SPY", "QQQ", "IWM", "VIX"]
    for r in rows:
        assert KEYS <= set(r), r
    by = {r["symbol"]: r for r in rows}
    assert by["SPY"]["gamma_regime"] == "pos" and by["QQQ"]["gamma_regime"] == "neg"
    assert by["SPY"]["change_pct"] > 0 and by["QQQ"]["change_pct"] < 0
    assert by["VIX"]["price"] >= 20
    assert by["SPY"]["em_source"] == "iv" and by["IWM"]["em_source"] == "iv"
    for s in ("SPY", "QQQ", "IWM"):
        assert by[s]["call_wall"] and by[s]["put_wall"] and by[s]["gamma_flip"]
        assert by[s]["expected_move_low"] < by[s]["price"] < by[s]["expected_move_high"]


class _Offline:
    """假装是真实 Tape，但没有任何数据。"""

    def state(self):
        return {"day": "2026-12-24", "option_day": "2026-12-24", "now": "16:00:00", "top": [], "live": False, "index": [],
                "options": [], "dark": [], "option_total": [], "dark_total": [], "errors": [], "gex_walls": {}}


def test_offline_fetch_failure_returns_graceful_nulls(monkeypatch):
    def boom(*a, **k):
        raise OSError("offline")
    monkeypatch.setattr(lw, "fetch_yahoo_quote", boom)
    monkeypatch.setattr(lw, "kick_market_refresh", lambda: lw.refresh_market_quotes())
    lw._market.update(quotes={}, attempt=0.0, busy=False, ok_at=0.0, error="")
    data = _get_data(_Offline())
    rows = data["market_bar"]
    assert [r["symbol"] for r in rows] == ["SPY", "QQQ", "IWM", "VIX"]
    assert all(r["price"] is None and r["change_pct"] is None for r in rows)
    assert lw._market["error"]


def test_refresh_keeps_last_good_quote_on_failure(monkeypatch):
    lw._market.update(quotes={}, attempt=0.0, busy=True, ok_at=0.0, error="")
    lw.refresh_market_quotes(lambda y: {"price": 100.0, "change_pct": 1.0})
    assert lw._market["quotes"]["SPY"]["price"] == 100.0

    def boom(y):
        raise TimeoutError
    lw.refresh_market_quotes(boom)
    assert lw._market["quotes"]["SPY"]["price"] == 100.0 and not lw._market["busy"]


def test_live_market_bar_uses_walls_and_local_iv(monkeypatch):
    monkeypatch.setattr(lw, "kick_market_refresh", lambda: None)
    monkeypatch.setattr(lw, "atm_iv_cached", lambda: {"SPY": {"iv": 0.12, "as_of": "2026-12-25"}})
    lw._market["quotes"] = {"SPY": {"price": 740.0, "change_pct": 0.5}, "VIX": {"price": 15.0, "change_pct": -1.0}}
    state = {"gex_walls": {"SPY": {"net_gex": 1e9, "call_wall": 750.0, "put_wall": 650.0, "gamma_flip": 740.0},
                           "QQQ": {"net_gex": -1e9}}}
    by = {r["symbol"]: r for r in lw.market_bar(_Offline(), state)}
    assert by["SPY"]["gamma_regime"] == "pos" and by["SPY"]["call_wall"] == 750.0 and by["SPY"]["em_source"] == "iv"
    assert by["QQQ"]["gamma_regime"] == "neg" and by["QQQ"]["price"] is None
    assert by["IWM"]["gamma_regime"] is None and by["IWM"]["em_source"] is None  # IWM 不用 VIX 估算


def test_local_atm_iv_reads_repo_files():
    ivs = lw.load_atm_iv(ROOT)
    assert isinstance(ivs, dict)
    for v in ivs.values():
        assert 0 < v["iv"] < 5


# ---------- 页面 ----------
def test_html_market_bar_below_toolbar_and_english_terms():
    assert HTML.index("</header>") < HTML.index('id="mkt"') < HTML.index('id="tabs"')
    nav = HTML[HTML.index("<nav>"):HTML.index("</nav>")]
    assert "mkt" not in nav
    for word in ("Call Wall", "Put Wall", "Gamma Flip", "1-Day Expected Move"):
        assert word in HTML, word
    # GB52：手机上一行 4 格（SPY / QQQ / IWM / VIX），不再折成 2 列
    assert "#mktpills{grid-template-columns:repeat(4,minmax(0,1fr))" in HTML
    assert "grid-template-columns:repeat(2,minmax(0,1fr))" not in HTML[HTML.index("#mktpills"):HTML.index("#mktpills") + 2000]
    assert "noidx" not in HTML  # 「排除指数」按钮已删除，看大单 不再引用它
    assert not (ROOT / "scripts" / "live_window.html").read_bytes().startswith(b"\xef\xbb\xbf")
    assert len(re.findall(r"<script>(.*?)</script>", HTML, re.S)) == 1


def test_window_files_sync_covers_imports():
    files = (ROOT / "windows" / "window-files.txt").read_text(encoding="utf-8").split()
    assert "scripts/live_window.py" in files and "scripts/live_window.html" in files and "quant_lab/live_tape.py" in files


# ---------- 没有的数据不显示占位（用户：网站有些项目没有就删除） ----------
def test_market_bar_omits_missing_items_and_hides_when_empty():
    assert "$('mkt').hidden=!rows.length&&!hasG" in HTML
    assert "filter(r=>r&&r.price!=null)" in HTML
    assert "if(r.change_pct!=null)b.append" in HTML
    for item in ("if(g.call_wall!=null)", "if(g.put_wall!=null)", "if(g.gamma_flip!=null)", "if(o.expected_move_pct!=null)"):
        assert item in HTML, item
    assert "#mkt[hidden],#mktgex[hidden],#mktpills[hidden]{display:none!important}" in HTML
    market_js = HTML[HTML.index("顶部大盘条"):HTML.index("function beep(){")]
    assert "'—'" not in market_js and "暂无" not in market_js


def test_existing_sections_hide_missing_data():
    assert "暂无" not in HTML
    assert "if(w.call_wall!=null)" in HTML and "if(w.gamma_flip!=null)" in HTML
    assert "const has=(b.top_contracts||[]).length>0" in HTML
    dark_rows = HTML.split("function darkRows(b)")[1].split("function toggleDark")[0]
    assert "const list=(b.top_levels||[]).slice(0,5)" in dark_rows
    assert "if(list.length)d.append(el('span','tcl','暗池关键价位'))" in dark_rows
    assert "'/OI '+(l.prev_oi!=null?l.prev_oi.toLocaleString():'—')" not in HTML
    assert "' / 昨OI '+(l.prev_oi!=null?l.prev_oi.toLocaleString():'—')" not in HTML


def test_symbols_are_spy_qqq_iwm_vix():
    assert [s for s, _ in lw.MARKET_BAR] == ["SPY", "QQQ", "IWM", "VIX"]
    assert dict(lw.MARKET_BAR)["VIX"] == "^VIX"
