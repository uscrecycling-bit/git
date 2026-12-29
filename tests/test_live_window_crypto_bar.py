"""SQRC看盘：Crypto 是独立标签页，主页面不显示加密货币，也不默认显示价格图。"""
from __future__ import annotations

import json
import sys
import threading
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

HTML = (ROOT / "scripts" / "live_window.html").read_text(encoding="utf-8")


def test_crypto_is_its_own_tab_and_main_page_has_no_crypto_or_chart():
    assert 'data-t="c"' in HTML and ">Crypto<" in HTML
    assert 'id="scrypto"' in HTML
    assert 'id="cryptobar"' not in HTML
    assert 'main[data-tab=c] #so' in HTML and 'main[data-tab=d] #scrypto' in HTML
    assert 'data-tab="o"' in HTML
    assert ">Options<" in HTML and ">Dark Pool<" in HTML and ">Crypto<" in HTML
    assert HTML.count('data-t="o"') >= 2 and HTML.count('data-t="d"') >= 2 and HTML.count('data-t="c"') >= 2
    assert 'data-t="t"' not in HTML
    assert "crypto offline" in HTML
    assert "BTC/USDT" in HTML and "ETH/USDT" in HTML
    assert "geo_blocked" in HTML and "stale" in HTML
    assert "BUY" in HTML and "SELL" in HTML
    assert "America/New_York" in HTML
    assert "100000" in HTML
    assert "get('chart')==='1'" in HTML
    assert 'href="/chart/live_window_chart.css"' not in HTML
    assert HTML.index('id="sd"') < HTML.index('id="scrypto"')
    assert HTML.count("<script") == 1


def test_data_and_crypto_endpoint_keep_crypto_key():
    import live_window as lw

    src = lw.Demo()
    srv = lw.server(src, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_port}"
    try:
        with urllib.request.urlopen(base + "/data", timeout=20) as r:
            live = json.loads(r.read())
        with urllib.request.urlopen(base + "/api/crypto", timeout=20) as r:
            crypto = json.loads(r.read())
        assert "crypto" in live and "options" in live and "dark" in live
        assert "status" in crypto and "books" in crypto and "large_trades" in crypto
    finally:
        srv.shutdown()
        srv.server_close()
        lw.stop_data_publisher()
