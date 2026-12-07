"""因子衰减监测（AQMRE 自动升级闭环第 7 步）。只发警告，不改任何权重。

输入：某因子逐期（月）IC 序列 IC_1..IC_T（只含已成熟的月份），预期方向 s ∈ {+1, −1}（取验证期均值的符号）。
  近期均值  m_k = (1/k) Σ_{j=T−k+1}^{T} IC_j，方向调整后 s·m_k。
  长窗 NW-t t_L = s · NW_t(IC_{T−L+1..T})（Newey–West，自动滞后）。
状态（预注册，改动需用户批准）：
  严重  s·NW-t(近 L 期) < 0           —— 三年平均已经反向
  警告  s·m_k ≤ 0                      —— 最近一年平均不再同向
  正常  其余
  样本不足  近 k 期有效值 < k/2
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from quant_lab.mre.timeseries import newey_west

SHORT = 12
LONG = 36


def decay_status(ic: pd.Series, sign: float, short: int = SHORT, long: int = LONG) -> dict:
    x = pd.Series(ic, dtype=float).dropna().sort_index()
    s = 1.0 if sign >= 0 else -1.0
    recent = x.tail(short)
    out = {"n": int(len(x)), "近期n": int(len(recent)), "近期均值": float(recent.mean()) if len(recent) else float("nan"),
           "长窗t": float("nan"), "状态": "样本不足"}
    if len(recent) < short / 2:
        return out
    nw = newey_west(x.tail(long))
    out["长窗t"] = s * nw["t"] if np.isfinite(nw["t"]) else float("nan")
    if np.isfinite(out["长窗t"]) and out["长窗t"] < 0:
        out["状态"] = "严重"
    elif s * out["近期均值"] <= 0:
        out["状态"] = "警告"
    else:
        out["状态"] = "正常"
    return out
