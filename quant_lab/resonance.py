"""多信号共振：把几个"互相独立、事先登记"的大盘信号按天对齐，数一数同时亮了几个。

规则事先定死、不做参数优化（避免数据挖掘）：
  看多信号
    B1 趋势        SPY 收盘 > 200 日均线
    B2 恐慌退潮    VIX/VIX3M 倒挂结束后 20 个交易日内（regime.label）
    B3 波动偏高    VIX 处于过去 252 天的 80% 分位以上（历史上高 IV 后收益偏好）
    B4 期货回补    CFTC 杠杆基金（E-mini 标普）净占比处于过去 3 年 80% 分位以上；按公布日之后才可用
    B5 流动性上升  净流动性 13 周变化 > 0；美联储周四公布周三数据，按公布后才可用
    B6 信用收敛    高收益债利差 < 其 60 日均值；FRED 次日公布，滞后 1 天
  风险信号
    R1 跌破 200 日线   R2 VIX 期限倒挂   R3 信用走阔（利差 > 60 日均值）   R4 流动性下降
每个信号只用当天收盘时已经公开的数据；交易在下一个开盘。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from quant_lab import regime


def _pct_rank(s: pd.Series, window: int, min_periods: int) -> pd.Series:
    return s.rolling(window, min_periods=min_periods).apply(lambda x: (x[:-1] < x[-1]).mean(), raw=True)


def _align(s: pd.Series, avail_index, idx) -> pd.Series:
    """把按"可用时刻"标注的序列放到交易日上：可用日当天收盘后才知道 → 从下一个交易日起生效（保守）。"""
    x = pd.Series(s.values, index=pd.DatetimeIndex(avail_index)).sort_index()
    x = x[~x.index.duplicated(keep="last")]
    pos = idx.searchsorted(x.index, side="right")  # 严格晚于可用日的第一个交易日
    out = pd.Series(np.nan, index=idx)
    for p, v in zip(pos, x.values):
        if p < len(idx):
            out.iloc[p] = v
    return out.ffill()


def signals(spy_close: pd.Series, vix: pd.Series, vix3m: pd.Series | None = None,
            cot: pd.DataFrame | None = None, net_liq: pd.Series | None = None,
            hy: pd.Series | None = None) -> pd.DataFrame:
    idx = spy_close.index
    lab = regime.label(spy_close, vix, vix3m)
    v = vix.reindex(idx).ffill()
    out = pd.DataFrame(index=idx)
    out["B1趋势"] = (lab["趋势"] == "上升").astype(float)
    out["R1跌破200日"] = 1.0 - out["B1趋势"]
    out.loc[spy_close.rolling(200, min_periods=150).mean().isna(), ["B1趋势", "R1跌破200日"]] = np.nan
    if vix3m is not None:
        out["B2恐慌退潮"] = (lab["期限"] == "恐慌退潮").astype(float)
        out["R2期限倒挂"] = (lab["期限"] == "倒挂").astype(float)
    out["B3波动偏高"] = (_pct_rank(v, 252, 200) >= 0.8).astype(float).where(_pct_rank(v, 252, 200).notna())
    if cot is not None and "杠杆基金净占比" in cot:
        pr = _pct_rank(cot["杠杆基金净占比"], 156, 52)
        b4 = (pr >= 0.8).astype(float).where(pr.notna())
        avail = cot["可用日_推算"] if "可用日_推算" in cot else cot["可用日"]
        ok = avail.notna()
        out["B4期货回补"] = _align(b4[ok], avail[ok], idx)
    if net_liq is not None:
        ch = net_liq - net_liq.shift(13)
        up = (ch > 0).astype(float).where(ch.notna())
        avail = net_liq.index + pd.Timedelta(days=1)  # 周三数据，周四下午公布
        out["B5流动性上升"] = _align(up, avail, idx)
        out["R4流动性下降"] = 1.0 - out["B5流动性上升"]
    if hy is not None:
        m = hy.rolling(60, min_periods=40).mean()
        tight = (hy < m).astype(float).where(m.notna())
        out["B6信用收敛"] = _align(tight, hy.index, idx)  # 当天数据次日才可用
        out["R3信用走阔"] = 1.0 - out["B6信用收敛"]
    b = [c for c in out if c.startswith("B")]
    r = [c for c in out if c.startswith("R")]
    out["看多共振"] = out[b].sum(axis=1, min_count=len(b))
    out["风险共振"] = out[r].sum(axis=1, min_count=len(r))
    return out
