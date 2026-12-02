"""常用技术指标。所有函数只使用当前及以前的数据，不会偷看未来。"""
from __future__ import annotations

import pandas as pd


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder 平滑的 RSI，取值 0~100。"""
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss
    out = 100 - 100 / (1 + rs)
    out[avg_loss == 0] = 100.0  # 只涨不跌时 RSI 为 100
    return out


def momentum(close: pd.Series, lookback: int = 252, skip: int = 21) -> pd.Series:
    """经典动量：过去 lookback 天的收益，跳过最近 skip 天（避开短期反转）。"""
    return close.shift(skip) / close.shift(lookback) - 1


def sma(close: pd.Series, window: int) -> pd.Series:
    return close.rolling(window).mean()


def volume_ratio(volume: pd.Series, short: int = 5, long: int = 60) -> pd.Series:
    """资金流的简化代理：短期均量 / 长期均量。"""
    return volume.rolling(short).mean() / volume.rolling(long).mean()
