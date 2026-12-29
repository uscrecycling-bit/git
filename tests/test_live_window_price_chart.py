"""SQRC看盘价格图：Lightweight Charts 本地资源、/api/bars、回退与部署清单。"""
from __future__ import annotations

import hashlib
import json
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import live_window as lw  # noqa: E402
from quant_lab import live_chart as lchart  # noqa: E402

HTML = (ROOT / "scripts" / "live_window.html").read_text(encoding="utf-8")
CHART_JS = (ROOT / "scripts" / "live_window_chart.js").read_text(encoding="utf-8")
VENDOR = ROOT / "scripts" / "vendor" / "lightweight-charts.standalone.production.js"


def test_vendored_lightweight_charts_pinned():
    raw = VENDOR.read_bytes()
    assert raw.startswith(b"/*!")
    text = raw.decode("utf-8", "replace")
    assert "Lightweight Charts" in text and "v5.4.0" in text
    assert "Apache License 2.0" in text
    assert 150_000 < len(raw) < 400_000
    digest = hashlib.sha256(raw).hexdigest()
    meta = (ROOT / "scripts" / "vendor" / "lightweight-charts.VERSION").read_text(encoding="utf-8")
    assert "5.4.0" in meta and digest in meta
    license_txt = (ROOT / "scripts" / "vendor" / "lightweight-charts.LICENSE").read_text(encoding="utf-8")
    assert "Apache License" in license_txt and "Version 2.0" in license_txt


def test_page_loads_chart_without_cdn_or_extra_script_tag():
    assert HTML.count("<script") == 1
    assert "cdn.jsdelivr" not in HTML and "unpkg.com" not in HTML and "tradingview.com" not in HTML
    assert "/chart/lightweight-charts.standalone.production.js" in HTML
    assert "/chart/live_window_chart.js" in HTML
    assert "/chart/live_window_chart.css" in HTML
    assert "SqrcChart.mount" in HTML and "SqrcChart.onState" in HTML
    assert "get('chart')==='1'" in HTML
    assert 'id="chartlink"' not in HTML and "价格图" not in HTML.split("<footer>")[1].split("</footer>")[0]
    assert 'href="/chart/live_window_chart.css"' not in HTML
    assert 'pxchart' in CHART_JS and "createChart" in CHART_JS
    assert "[20, 50, 200]" in CHART_JS and "SMA_COLOR" in CHART_JS
    for bad in ("RSI", "MACD", "ATR"):
        assert bad not in HTML and bad not in CHART_JS
    assert "BULL" in CHART_JS and "BEAR" in CHART_JS and "NEUT" in CHART_JS
    assert "Call Wall" in CHART_JS and "Put Wall" in CHART_JS
    assert "dir_source" in CHART_JS and "Delayed" in CHART_JS
    assert 'list.push("BTC")' in CHART_JS and 'list.push("ETH")' in CHART_JS
    assert "mountFallback" in CHART_JS and "pxfallback" in CHART_JS
    assert "pinch: true" in CHART_JS
    for iv in ("1m", "5m", "15m", "1h", "1D"):
        assert iv in CHART_JS


def test_demo_bars_have_ohlc_volume_and_sma():
    src = lw.Demo()
    got = lw.chart_bars_payload(src, "SPY", "5m")
    assert got["source"] == "demo" and got["bars"]
    bar = got["bars"][-1]
    assert {"time", "open", "high", "low", "close", "volume"} <= set(bar)
    assert bar["high"] >= max(bar["open"], bar["close"]) and bar["low"] <= min(bar["open"], bar["close"])
    assert got["sma"]["sma20"] and got["sma"]["sma50"]
    day = lw.chart_bars_payload(src, "QQQ", "1D")
    assert day["bars"] and isinstance(day["bars"][-1]["time"], str)
    last = lw.chart_bars_payload(src, "SPY", "5m", last_only=True)
    assert 1 <= len(last["bars"]) <= 3
    assert last["sma"]["sma20"]
    btc = lw.chart_bars_payload(src, "BTC", "1h")
    eth = lw.chart_bars_payload(src, "ETH", "1D")
    assert btc["source"] == "demo" and btc["bars"] and btc["bars"][-1]["close"] > 1000
    assert eth["source"] == "demo" and eth["bars"]


def test_bars_reject_bad_symbol_and_interval():
    src = lw.Demo()
    assert lw.chart_bars_payload(src, "", "5m")["error"] == "bad symbol"
    assert lw.chart_bars_payload(src, "SPY", "2m")["error"] == "bad interval"


def test_local_daily_kline_fallback(tmp_path):
    d = tmp_path / "data" / "kline"
    d.mkdir(parents=True)
    lines = ["日期,Open,High,Low,Close,Volume"]
    for i in range(1, 31):
        lines.append(f"2026-01-{i:02d},10,11,9,10.5,1000")
    (d / "AAA.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    bars = lchart.read_local_daily(tmp_path, "AAA")
    assert len(bars) == 30 and bars[0]["open"] == 10 and bars[-1]["close"] == 10.5
    assert lchart.read_local_daily(tmp_path, "MISSING") == []


def test_chart_http_assets_and_bars_endpoint():
    src = lw.Demo()
    srv = lw.server(src, 0)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{srv.server_port}"
    try:
        with urllib.request.urlopen(base + "/chart/lightweight-charts.standalone.production.js", timeout=20) as r:
            body = r.read()
            assert r.status == 200 and b"Lightweight Charts" in body
        with urllib.request.urlopen(base + "/chart/live_window_chart.js", timeout=20) as r:
            assert b"SqrcChart" in r.read()
        with urllib.request.urlopen(base + "/api/bars?symbol=NVDA&interval=15m", timeout=20) as r:
            doc = json.loads(r.read())
        assert doc["symbol"] == "NVDA" and doc["interval"] == "15m" and doc["bars"]
        with urllib.request.urlopen(base + "/data", timeout=20) as r:
            live = json.loads(r.read())
        assert "options" in live and "dark" in live and "gex_walls" in live
        try:
            urllib.request.urlopen(base + "/api/bars?symbol=&interval=5m", timeout=20)
            raise AssertionError("empty symbol should be 400")
        except urllib.error.HTTPError as e:
            assert e.code == 400
    finally:
        srv.shutdown()
        srv.server_close()
        lw.stop_data_publisher()


def test_window_update_deploys_chart_assets():
    files = (ROOT / "windows" / "window-files.txt").read_text(encoding="utf-8").split()
    for name in (
        "scripts/live_window_chart.js",
        "scripts/live_window_chart.css",
        "scripts/vendor/lightweight-charts.standalone.production.js",
        "scripts/vendor/lightweight-charts.LICENSE",
        "quant_lab/live_chart.py",
    ):
        assert name in files, name
    update = (ROOT / "windows" / "window-update.ps1").read_text(encoding="utf-8")
    assert "windows/window-files.txt" in update
