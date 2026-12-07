"""时间序列统计（MRE，任务 42）。

Newey–West（HAC）均值检验
  x_1..x_n，均值 x̄，e_t = x_t − x̄，γ_k = (1/n) Σ_{t=k+1}^{n} e_t e_{t−k}。
  Bartlett 核长期方差 S = γ_0 + 2 Σ_{k=1}^{L} (1 − k/(L+1)) γ_k；se(x̄) = sqrt(S/n)；t = x̄ / se。
  自动滞后（Newey & West 1994 常用经验式）：L = floor(4 · (n/100)^{2/9})。
  与 statsmodels `OLS(x, 1).fit(cov_type="HAC", cov_kwds={"maxlags": L, "use_correction": False})` 完全一致。

块自助法（Künsch 1989 移动块 / Politis & Romano 1992 循环块）
  把序列按长度 b 的连续块重抽，拼回长度 n，计算统计量；重复 B 次取分位数做置信区间。
  保留块内自相关，适合重叠持有期收益。默认 b = ceil(n^{1/3})。

滚动分位（只用过去）
  q_t = (1/w_t) · #{s ∈ 窗口, x_s ≤ x_t}，窗口为 t 及之前 w 个观测（exclude_current=True 时不含 t，
  即 #{s ∈ [t−w, t−1], x_s ≤ x_t} / w）。t 时刻只用到 t 及以前的数据，没有未来信息。
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd


def nw_auto_lags(n: int) -> int:
    """L = floor(4 · (n/100)^{2/9})，至少 0。"""
    return max(0, int(math.floor(4 * (n / 100.0) ** (2.0 / 9.0)))) if n > 0 else 0


def _clean(x) -> np.ndarray:
    x = np.asarray(pd.Series(x, dtype=float) if not isinstance(x, np.ndarray) else x, dtype=float).ravel()
    return x[np.isfinite(x)]


def long_run_variance(x, lags: int | None = None) -> float:
    """Bartlett 核长期方差 S（见模块说明）；lags=None 用自动滞后。"""
    x = _clean(x)
    n = len(x)
    if n < 2:
        return float("nan")
    L = nw_auto_lags(n) if lags is None else int(lags)
    e = x - x.mean()
    s = float(e @ e) / n
    for k in range(1, min(L, n - 1) + 1):
        s += 2.0 * (1.0 - k / (L + 1.0)) * float(e[k:] @ e[:-k]) / n
    return s


def newey_west(x, lags: int | None = None) -> dict:
    """均值的 Newey–West 检验：返回 n、mean、se、t、p（正态双侧）、lags。n<3 或方差 ≤0 时 t、p 为 NaN。"""
    x = _clean(x)
    n = len(x)
    L = nw_auto_lags(n) if lags is None else int(lags)
    out = {"n": n, "mean": float(x.mean()) if n else float("nan"), "se": float("nan"),
           "t": float("nan"), "p": float("nan"), "lags": L}
    if n < 3:
        return out
    s = long_run_variance(x, L)
    if not s > 0:
        return out
    se = math.sqrt(s / n)
    t = out["mean"] / se
    out.update(se=se, t=t, p=math.erfc(abs(t) / math.sqrt(2)))
    return out


def newey_west_t(x, lags: int | None = None) -> float:
    return newey_west(x, lags)["t"]


def block_bootstrap_ci(x, stat=np.mean, *, block: int | None = None, n_boot: int = 2000, alpha: float = 0.05,
                       circular: bool = True, seed: int | None = 0) -> dict:
    """块自助法百分位置信区间。返回 estimate、lo、hi、block、n_boot。固定 seed 可复现。"""
    x = _clean(x)
    n = len(x)
    if n < 2:
        return {"estimate": float("nan"), "lo": float("nan"), "hi": float("nan"), "block": 0, "n_boot": 0}
    b = int(block) if block else max(1, math.ceil(n ** (1 / 3)))
    b = min(b, n)
    rng = np.random.default_rng(seed)
    k = math.ceil(n / b)
    n_start = n if circular else n - b + 1
    ext = np.concatenate([x, x[: b - 1]]) if circular else x
    offs = np.arange(b)
    stats = np.empty(n_boot)
    for i in range(n_boot):
        starts = rng.integers(0, n_start, size=k)
        sample = ext[(starts[:, None] + offs).ravel()][:n]
        stats[i] = stat(sample)
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return {"estimate": float(stat(x)), "lo": float(lo), "hi": float(hi), "block": b, "n_boot": n_boot}


def rolling_percentile(s: pd.Series, window: int, *, min_periods: int | None = None,
                       exclude_current: bool = False) -> pd.Series:
    """只用过去的滚动分位（0–1，含等于）。NaN 不计入窗口观测数。"""
    s = pd.Series(s, dtype=float)
    mp = window if min_periods is None else min_periods
    vals = s.to_numpy()
    out = np.full(len(vals), np.nan)
    for i in range(len(vals)):
        v = vals[i]
        if not np.isfinite(v):
            continue
        lo = max(0, i - window) if exclude_current else max(0, i - window + 1)
        hi = i if exclude_current else i + 1
        w = vals[lo:hi]
        w = w[np.isfinite(w)]
        if len(w) < mp or len(w) == 0:
            continue
        out[i] = float((w <= v).sum()) / len(w)
    return pd.Series(out, index=s.index, name=s.name)
