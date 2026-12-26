"""GB44 追加：本地日线 SMA20 / SMA50 / SMA200（data/kline，零额外接口）。"""
from __future__ import annotations

import sys
import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from quant_lab import live_flow_view as fv  # noqa: E402


def _kline(root: Path, ticker: str, closes: list[float], folder: str = "kline") -> None:
    d = root / "data" / folder
    d.mkdir(parents=True, exist_ok=True)
    lines = ["日期,Open,High,Low,Close,Volume"] + [(datetime.date(2025, 1, 1) + datetime.timedelta(days=i)).isoformat() + f",{c},{c},{c},{c},1" for i, c in enumerate(closes)]
    (d / f"{ticker}.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_sma_only_when_enough_closes(tmp_path):
    fv._sma_cache.clear()
    _kline(tmp_path, "AAA", [float(i) for i in range(1, 31)])
    assert fv.daily_smas(tmp_path, "AAA") == {"sma20": round(sum(range(11, 31)) / 20, 2)}
    _kline(tmp_path, "BBB", [float(i) for i in range(1, 61)])
    got = fv.daily_smas(tmp_path, "bbb")
    assert set(got) == {"sma20", "sma50"} and got["sma50"] == round(sum(range(11, 61)) / 50, 2)
    _kline(tmp_path, "CCC", [10.0] * 200)
    assert fv.daily_smas(tmp_path, "CCC") == {"sma20": 10.0, "sma50": 10.0, "sma200": 10.0}


def test_sma_missing_or_bad_file_and_fallback(tmp_path):
    fv._sma_cache.clear()
    assert fv.daily_smas(tmp_path, "SPY") == {}
    assert fv.daily_smas(tmp_path, "../etc") == {}
    _kline(tmp_path, "QQQ", [5.0] * 25, folder="kline_long")
    assert fv.daily_smas(tmp_path, "QQQ") == {"sma20": 5.0}
    d = tmp_path / "data" / "kline"
    d.mkdir(parents=True, exist_ok=True)
    (d / "BAD.csv").write_bytes(b"\xff\xfe\x00")
    assert fv.daily_smas(tmp_path, "BAD") == {}


def test_window_attaches_sma_and_demo_isolated(tmp_path, monkeypatch):
    import live_window as lw
    fv._sma_cache.clear()
    _kline(tmp_path, "SPY", [float(i) for i in range(1, 221)])
    monkeypatch.setattr(lw, "ROOT", tmp_path)
    rows = [{"symbol": "SPY", "price": 200.0}, {"symbol": "QQQ", "price": 1.0}, {"symbol": "VIX", "price": 15.0}]
    lw.attach_smas(rows)
    assert rows[0]["sma200"] == round(sum(range(21, 221)) / 200, 2) and rows[0]["sma20"] == round(sum(range(201, 221)) / 20, 2)
    assert not any(k.startswith("sma") for k in list(rows[1]) + list(rows[2]))
    walls = {"SPY": {"ticker": "SPY", "spot": 200.0}}
    lw.attach_smas(walls, "ticker")
    assert walls["SPY"]["sma50"] == round(sum(range(171, 221)) / 50, 2)
    demo = lw.demo_market_bar()
    lw.attach_smas(demo)
    assert not any(k.startswith("sma") for r in demo for k in r)


def test_real_repo_sma_and_page_markup():
    fv._sma_cache.clear()
    spy = fv.daily_smas(ROOT, "SPY")
    assert set(spy) == {"sma20", "sma50", "sma200"}
    html = (ROOT / "scripts" / "live_window.html").read_text(encoding="utf-8")
    # GB52：大盘均线行已从页面移除；后端 SMA 仍保留给透视卡 / 期权墙
    assert 'id="mktsma"' not in html and "drawMarketSma" not in html
    assert "smaNodes(w,w.spot)" in html and "ovItem('SMA'+n" in html
    for bad in ("RSI", "MACD", "ATR"):
        assert bad not in html
