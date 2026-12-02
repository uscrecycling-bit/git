"""策略：输入价格数据，输出每天收盘后的目标仓位（0~1）。"""
from __future__ import annotations

import pandas as pd

from . import indicators as ind


def rsi_mean_reversion(prices: pd.DataFrame, buy_below=30, sell_above=70, period=14) -> pd.Series:
    """RSI 低买高卖：RSI 低于 buy_below 买入，高于 sell_above 卖出，中间保持原状态。

    这就是 Megapro BLSH_Tester 的思路，用来复现和对比。
    """
    r = ind.rsi(prices["Close"], period)
    state, out = 0.0, []
    for v in r:
        if pd.notna(v):
            if state == 0 and v <= buy_below:
                state = 1.0
            elif state == 1 and v >= sell_above:
                state = 0.0
        out.append(state)
    return pd.Series(out, index=prices.index, name="rsi_mr")


def trend_filter(prices: pd.DataFrame, window=200) -> pd.Series:
    """趋势过滤：收盘价在 200 日均线之上持有，否则空仓。"""
    ma = ind.sma(prices["Close"], window)
    return (prices["Close"] > ma).astype(float).where(ma.notna(), 0.0).rename("trend")


def buy_and_hold(prices: pd.DataFrame) -> pd.Series:
    return pd.Series(1.0, index=prices.index, name="bh")
