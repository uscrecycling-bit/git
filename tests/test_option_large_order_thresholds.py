"""分层期权大单门槛：个股 $250k，指数 / ETF $1M；暗池 $1M、加密 $100k 不变。"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from quant_lab import alpaca_data as ad  # noqa: E402
from quant_lab import live_monitor as lm  # noqa: E402
from quant_lab import live_tape as lt  # noqa: E402
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT  # noqa: E402

DAY = "2026-12-23"
BOUNDS = (pd.Timestamp(f"{DAY} 09:30", tz=ad.NY), pd.Timestamp(f"{DAY} 16:00", tz=ad.NY))
HTML = (ROOT / "scripts" / "live_window.html").read_text(encoding="utf-8")


def _leg(sym, price, size, ticker, multi=False, side="bull"):
    ns = lt.sides.trade_ns("2026-12-23T15:00:00.123456789Z")
    k = lt.of.parse(sym)
    money = price * size * 100
    row = {
        "ns": ns, "time": "10:00:00", "ticker": ticker, "right": k["right"], "strike": k["strike"],
        "exp": k["expiration"], "price": price, "size": size, "money": money, "multi": multi,
        "symbol": sym, "side": side, "q": [None, None], "deep": False, "how": "", "ultra": False,
    }
    return (sym, ns, price, size), row


@pytest.fixture
def tape():
    t = lt.Tape(["SPY", "NVDA"])
    t.reset_stock(DAY, BOUNDS)
    t.reset_option(DAY, BOUNDS)
    t.paths = {"NVDA": pd.Series([200.0], index=[BOUNDS[0]]), "SPY": pd.Series([700.0], index=[BOUNDS[0]])}
    t.ratio = {"SPX": 10.0}
    return t


def _orders(tape):
    tape.made = (-1, 0.0)
    tape.combine()
    return tape.orders


def test_helper_tiers_index_etf_stock_dark_and_crypto():
    assert PRODUCTION_WEIGHT == 0.0
    for sym in ("SPY", "QQQ", "IWM", "SMH", "SPCX", "SPX", "SPXW", "NDX", "NDXP", "DIA",
                "TLT", "GLD", "XLF", "ARKK", "SPY270115C00700000"):
        assert lm.option_large_order_threshold(sym) == 1_000_000
    for sym in ("NVDA", "TSLA", "MU", "AVGO", "VST", "GOOGL", "AAPL", "NVDA270115C00200000"):
        assert lm.option_large_order_threshold(sym) == 250_000
    assert lm.dark_pool_large_order_threshold() == 1_000_000
    assert lm.dark_pool_large_order_threshold("NVDA") == 1_000_000
    assert lt.DARK_BIG == 1_000_000
    assert lm.crypto_large_order_threshold("BTC/USD") == 100_000
    assert lm.crypto_large_order_threshold("ETH/USD") == 100_000


def test_stock_option_250k_shows_index_etf_still_need_1m(tape):
    tape.options.add([
        _leg("NVDA270115C00200000", 2.5, 1000, "NVDA"),  # $250k
        _leg("SPY270115C00700000", 9.0, 1000, "SPY"),  # $900k
        _leg("SPXW261223C07000000", 9.0, 1000, "SPX"),  # $900k
    ])
    got = {(o["ticker"], o["money"]) for o in _orders(tape)}
    assert ("NVDA", 250_000) in got
    assert ("SPY", 900_000) not in got
    assert ("SPX", 900_000) not in got

    tape.options.add([
        _leg("NVDA270115C00210000", 2.4, 1000, "NVDA"),  # $240k
        _leg("SPY270115C00710000", 10.0, 1000, "SPY"),  # $1M
        _leg("SPXW261223C07010000", 10.0, 1000, "SPX"),  # $1M
    ])
    got = {(o["ticker"], round(o["money"])) for o in _orders(tape)}
    assert ("NVDA", 240_000) not in got
    assert ("SPY", 1_000_000) in got
    assert ("SPX", 1_000_000) in got


def test_dark_pool_still_requires_1m(tape, monkeypatch):
    rows = [
        {"t": "2026-12-23T15:00:00Z", "x": "D", "p": 200.0, "s": 4000},  # $800k
        {"t": "2026-12-23T15:01:00Z", "x": "D", "p": 200.0, "s": 5000},  # $1M
    ]
    monkeypatch.setattr(lt.ad, "_paged", lambda *a: iter([{"NVDA": rows}]))
    tape.dark_trades(["NVDA"], *BOUNDS)
    kept = [r["money"] for r in tape.dark.all()]
    assert kept == [1_000_000]
    assert lt.DARK_BIG == 1_000_000


def test_html_states_tiered_option_floors():
    assert "个股 ≥$250k" in HTML and "指数/ETF ≥$1M" in HTML
    assert "暗池大单 ≥$1M" in HTML


def test_recorder_captures_unwatched_stock_250k_but_keeps_etf_1m():
    from scripts import option_side_recorder as rec

    nvda = {"T": "t", "S": "JPM270115C00300000", "p": 2.5, "s": 1000}  # $250k 个股，且不在默认名单根里时仍应录
    spy = {"T": "t", "S": "DIA270115C00400000", "p": 9.0, "s": 1000}  # $900k ETF
    spy_big = {"T": "t", "S": "DIA270115C00400000", "p": 10.0, "s": 1000}  # $1M ETF
    # JPM / DIA 可能不在 ROOTS；若在名单内则走 $200k 录制档，断言改为 capture_floor。
    jpm_floor = rec.capture_floor("JPM", watched="JPM" in rec.ROOTS)
    dia_floor = rec.capture_floor("DIA", watched="DIA" in rec.ROOTS)
    assert rec.wanted(nvda) is (2.5 * 1000 * 100 >= jpm_floor)
    assert rec.wanted(spy) is (9.0 * 1000 * 100 >= dia_floor)
    assert rec.wanted(spy_big) is True
    if "JPM" not in rec.ROOTS:
        assert jpm_floor == 250_000 and rec.wanted(nvda) is True
        assert rec.wanted({"T": "t", "S": "JPM270115C00300000", "p": 2.4, "s": 1000}) is False
    if "DIA" not in rec.ROOTS:
        assert dia_floor == 1_000_000 and rec.wanted(spy) is False


def test_watchlist_added_stock_uses_250k_floor(tape):
    tape.set_watchlist(["AAPL"])
    tape.options.add([_leg("AAPL270115C00200000", 3.0, 1000, "AAPL")])  # $300k
    got = _orders(tape)
    assert len(got) == 1 and got[0]["ticker"] == "AAPL" and got[0]["money"] == 300_000
