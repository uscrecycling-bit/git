import numpy as np
import pandas as pd

from scripts import market_dashboard as mdb


def _frame(n=260, start=100.0, step=0.5):
    idx = pd.bdate_range("2025-11-03", periods=n)
    c = start + step * np.arange(n)
    return pd.DataFrame({"Open": c, "High": c + 1, "Low": c - 1, "Close": c}, index=idx)


def test_card_uptrend_bull_stack():
    r = mdb.card("SPY", "SPY", "kline", _frame())
    assert r["状态"] == "正常" and r["趋势"] == "Bullish Trend" and r["排列"] == "BullStack"
    assert r["涨跌单位"] == "%" and r["来源"] == "Alpaca"


def test_card_treasury_change_in_bp():
    d = _frame(step=0.0, start=4.0)
    d.iloc[-1] = [4.05, 4.05, 4.05, 4.05]
    r = mdb.card("10Y TREASURY", "10Y", "ust10", d)
    assert r["涨跌单位"] == "bp" and abs(r["涨跌"] - 5.0) < 1e-6


def test_card_missing_data_marked_not_filled():
    r = mdb.card("KOSPI", "^KS11", "yahoo", pd.DataFrame())
    assert r["状态"] == "缺数据" and "收盘" not in r
