"""资金转向。参数写死，不调，不回测。

每天用 大单净买 / 成交额。减去过去最多 40 个交易日的中位数，再除以这些天的标准差。
只用当天以前的数据。过去有效天数不足 25，或者波动为 0，就不出信号，也不更新累积和。
CUSUM 双向：k = 0.5，h = 4。哪一边先超过 4，就出转买或转卖，然后那一边归零。
每月第三个周五不参与计算。过去窗口的日均成交额低于 5,000 万美元的那天不算。
收盘必须有数，但不进公式。观察，权重 0。
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

K = 0.5
H = 4.0
WINDOW = 40
MIN_DAYS = 25
MIN_TURNOVER = 50_000_000.0


def is_third_friday(day: date) -> bool:
    return day.weekday() == 4 and 15 <= day.day <= 21


def turns(frame: pd.DataFrame) -> pd.DataFrame:
    """One stock. Returns the days a CUSUM side crossed h. Empty if it never does."""
    empty = pd.DataFrame(columns=["日期", "方向", "强度", "收盘"])
    need = {"日期", "大单净买", "成交额", "收盘"}
    if frame is None or not need.issubset(frame.columns):
        return empty
    data = frame.loc[:, ["日期", "大单净买", "成交额", "收盘"]].copy()
    data["日期"] = pd.to_datetime(data["日期"], errors="coerce")
    for column in ("大单净买", "成交额", "收盘"):
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.dropna(subset=["日期"]).sort_values("日期").drop_duplicates("日期", keep="last")
    if data.empty:
        return empty
    days = [ts.date() for ts in data["日期"]]
    ratio = data["大单净买"].to_numpy(dtype=float) / data["成交额"].to_numpy(dtype=float)
    turnover = data["成交额"].to_numpy(dtype=float)
    close = data["收盘"].to_numpy(dtype=float)
    usable = np.isfinite(ratio) & np.isfinite(turnover) & np.isfinite(close) & (turnover > 0)
    expiry = np.array([is_third_friday(day) for day in days], dtype=bool)
    participate = usable & ~expiry

    positive = 0.0
    negative = 0.0
    rows = []
    kept = np.flatnonzero(participate)
    for position, index in enumerate(kept):
        start = max(0, position - WINDOW)
        if position - start < MIN_DAYS:
            continue
        past = kept[start:position]
        past_turnover = turnover[past]
        if float(past_turnover.mean()) < MIN_TURNOVER:
            continue
        past_ratio = ratio[past]
        scale = float(past_ratio.std(ddof=1))
        if not scale > 0:
            continue
        score = (float(ratio[index]) - float(np.median(past_ratio))) / scale
        if not np.isfinite(score):
            continue
        positive = max(0.0, positive + score - K)
        negative = max(0.0, negative - score - K)
        if positive > H or negative > H:
            buy = positive >= negative
            rows.append({
                "日期": days[index].isoformat(),
                "方向": "转买" if buy else "转卖",
                "强度": round(float(positive if buy else negative), 4),
                "收盘": float(close[index]),
            })
            if positive > H:
                positive = 0.0
            if negative > H:
                negative = 0.0
    return pd.DataFrame(rows, columns=["日期", "方向", "强度", "收盘"])
