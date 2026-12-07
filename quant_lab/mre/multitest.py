"""多重检验校正（同时测很多个信号时，防止“碰巧显著”）。

记 m 个检验的原始 p 值 p_1..p_m，按从小到大排序为 p_(1) ≤ … ≤ p_(m)。
- Bonferroni：p̃_i = min(1, m·p_i)。控制族错误率 FWER。
- Holm（逐步下降）：p̃_(k) = max_{j≤k} min(1, (m−j+1)·p_(j))。同样控制 FWER，比 Bonferroni 更有检验力。
- Benjamini–Hochberg：p̃_(k) = min_{j≥k} min(1, m·p_(j)/j)。控制错误发现率 FDR。
NaN 不参与计数，原样返回 NaN。
"""
from __future__ import annotations

import numpy as np


def _prep(p):
    p = np.asarray(p, dtype=float)
    ok = np.isfinite(p)
    return p, ok, int(ok.sum())


def bonferroni(p):
    p, ok, m = _prep(p)
    out = np.full_like(p, np.nan)
    out[ok] = np.minimum(1.0, p[ok] * m)
    return out


def holm(p):
    p, ok, m = _prep(p)
    out = np.full_like(p, np.nan)
    if m == 0:
        return out
    idx = np.flatnonzero(ok)
    order = idx[np.argsort(p[idx], kind="mergesort")]
    adj = np.minimum(1.0, (m - np.arange(m)) * p[order])
    out[order] = np.maximum.accumulate(adj)
    return out


def bh_fdr(p):
    p, ok, m = _prep(p)
    out = np.full_like(p, np.nan)
    if m == 0:
        return out
    idx = np.flatnonzero(ok)
    order = idx[np.argsort(p[idx], kind="mergesort")]
    ranks = np.arange(1, m + 1)
    adj = np.minimum(1.0, p[order] * m / ranks)
    out[order] = np.minimum.accumulate(adj[::-1])[::-1]
    return out
