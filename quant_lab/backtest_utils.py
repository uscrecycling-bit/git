"""回测公用工具（统一回测标准，2026-12-03 按 ChatGPT 代码审查新增）。"""
from __future__ import annotations

import numpy as np
import pandas as pd


def exit_prices(o: pd.DataFrame, c: pd.DataFrame, a: int, b: int, cols) -> pd.Series:
    """持有期内退市 / 停牌的股票也要算进去，不能因为"期末没有价格"就把它从样本里删掉（那是用未来信息挑股票）。
    期末有开盘价 → 用期末开盘价；没有 → 用计划退出日之前（不含当天）最后一个有效收盘价
    （视为在最后交易日清算；退市补偿收益未计，偏保守）。不能用退出当天的收盘价——那是计划退出时刻之后的价格（Codex 审查 P1）。"""
    cols = list(cols)
    px = o.iloc[b][cols].copy()
    miss = ~np.isfinite(px.values.astype(float))
    if miss.any():
        window = c.iloc[a:b][[t for t, m in zip(cols, miss) if m]]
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


def split_cohorts(dates: pd.DatetimeIndex, holding_months: int | None, split: pd.Timestamp,
                  sessions: pd.DatetimeIndex | None = None, *, holding_sessions: int | None = None):
    """发现期 = 实际退出日在分界前的批次；验证期 = 实际入场日在分界及之后的批次；跨越分界的两边都不用。
    给了交易日历 sessions 就按回测里的真实成交日（下一开盘，searchsorted side="right"）判断；
    没给则保守处理：日历退出日再加 10 天缓冲，覆盖周末和长假（Codex 审查 P1）。"""
    dates = pd.DatetimeIndex(dates)
    if holding_sessions is not None:
        if sessions is None:
            raise ValueError("sessions is required when holding_sessions is supplied")
        if holding_sessions < 1:
            raise ValueError("holding_sessions must be positive")
        sessions = pd.DatetimeIndex(sessions)
        entry_idx = sessions.searchsorted(dates, side="right")
        exit_idx = entry_idx + int(holding_sessions)
        sentinel = pd.Timestamp.max
        entry = pd.DatetimeIndex([sessions[i] if i < len(sessions) else sentinel for i in entry_idx])
        exit_ = pd.DatetimeIndex([sessions[i] if i < len(sessions) else sentinel for i in exit_idx])
        return np.asarray(exit_ < split), np.asarray(entry >= split)
    if holding_months is None:
        raise ValueError("holding_months or holding_sessions is required")
    target = dates + pd.DateOffset(months=holding_months)
    if sessions is not None:
        sessions = pd.DatetimeIndex(sessions)
        ie = sessions.searchsorted(target, side="right")
        ii = sessions.searchsorted(dates, side="right")
        exit_ = pd.DatetimeIndex([sessions[i] if i < len(sessions) else pd.Timestamp.max for i in ie])
        entry = pd.DatetimeIndex([sessions[i] if i < len(sessions) else pd.Timestamp.max for i in ii])
        return np.asarray(exit_ < split), np.asarray(entry >= split)
    return np.asarray(target + pd.Timedelta(days=10) < split), np.asarray(dates >= split)
