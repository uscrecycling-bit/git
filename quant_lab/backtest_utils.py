"""回测公用工具（统一回测标准，2026-12-03 按 ChatGPT 代码审查新增）。"""
from __future__ import annotations

import numpy as np
import pandas as pd


def exit_prices(o: pd.DataFrame, c: pd.DataFrame, a: int, b: int, cols) -> pd.Series:
    """持有期内退市 / 停牌的股票也要算进去，不能因为"期末没有价格"就把它从样本里删掉（那是用未来信息挑股票）。
    期末有开盘价 → 用期末开盘价；没有 → 用持有期内最后一个有效收盘价（视为在最后交易日清算；退市补偿收益未计，偏保守）。"""
    cols = list(cols)
    px = o.iloc[b][cols].copy()
    miss = ~np.isfinite(px.values.astype(float))
    if miss.any():
        window = c.iloc[a:b + 1][[t for t, m in zip(cols, miss) if m]]
        last = window.ffill().iloc[-1]
        px[last.index] = last
    return px


def newey_west_t(x: pd.Series, lags: int) -> float:
    """重叠样本（例如每季度一批、每批持有 12 个月）用 Newey-West 调整后的 t 值。"""
    x = pd.Series(x).dropna().values
    n = len(x)
    if n < 3:
        return np.nan
    e = x - x.mean()
    s = (e @ e) / n
    for k in range(1, min(lags, n - 1) + 1):
        s += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    return x.mean() / np.sqrt(s / n) if s > 0 else np.nan


def split_cohorts(dates: pd.DatetimeIndex, holding_months: int, split: pd.Timestamp):
    """发现期 = 卖出日在分界前的批次；验证期 = 买入日在分界之后的批次；跨越分界的批次两边都不用（避免跨期污染）。"""
    exit_ = dates + pd.DateOffset(months=holding_months)
    return (exit_ <= split), (dates >= split)
