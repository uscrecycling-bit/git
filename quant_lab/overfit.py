"""防过度拟合工具（López de Prado《Advances in Financial Machine Learning》、Bailey & López de Prado 2014）。

- deflated_sharpe：试了很多个策略后，最好那个的夏普要“打折”。返回它真的大于 0 的概率（≥0.95 才算可信）。
- expected_max_sharpe：在 N 次独立试验、全部真实夏普为 0 时，纯靠运气能得到的最大夏普期望值。
- purged_splits：时间序列交叉验证，测试段前后各清除（purge / embargo）一段，避免持有期重叠造成的信息泄漏。
所有夏普都按“每期”（非年化）计算，T 是期数。
"""
from __future__ import annotations

from itertools import combinations
import math

import numpy as np
from scipy.stats import kurtosis, norm, rankdata, skew

EULER = 0.5772156649015329


def expected_max_sharpe(n_trials: int, sr_var: float) -> float:
    """N 次试验（夏普的试验间方差 sr_var）里，纯运气的最大夏普期望值。"""
    if n_trials <= 1:
        return 0.0
    n = float(n_trials)
    return math.sqrt(sr_var) * ((1 - EULER) * norm.ppf(1 - 1 / n) + EULER * norm.ppf(1 - 1 / (n * math.e)))


def probabilistic_sharpe(sr: float, sr_bench: float, T: int, sk: float = 0.0, ku: float = 3.0) -> float:
    """PSR：真实夏普大于 sr_bench 的概率（考虑样本长度、偏度、峰度；ku 为普通峰度，正态 = 3）。"""
    den = math.sqrt(max(1e-12, 1 - sk * sr + (ku - 1) / 4 * sr * sr))
    return float(norm.cdf((sr - sr_bench) * math.sqrt(max(T - 1, 1)) / den))


def deflated_sharpe(returns, n_trials: int, sr_var: float | None = None, trial_sharpes=None) -> float:
    """DSR：用这组收益（每期）的夏普，扣掉“试了 n_trials 次”的运气后，真实夏普 >0 的概率。
    sr_var 不给时用 trial_sharpes 的方差；都没有就用单次估计误差 1/T 近似。"""
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    T = len(r)
    if T < 3 or r.std(ddof=1) == 0:
        return float("nan")
    sr = r.mean() / r.std(ddof=1)
    if sr_var is None:
        sr_var = float(np.var(trial_sharpes, ddof=1)) if trial_sharpes is not None and len(trial_sharpes) > 1 else 1.0 / T
    sr0 = expected_max_sharpe(n_trials, sr_var)
    return probabilistic_sharpe(sr, sr0, T, float(skew(r)), float(kurtosis(r, fisher=False)))


def purged_splits(n: int, k: int = 5, embargo: int = 0, horizon: int = 0):
    """把 0..n-1 按时间切成 k 段；每段做测试，训练集去掉测试段前 horizon 期（标签重叠）和后 embargo 期。"""
    idx = np.arange(n)
    for part in np.array_split(idx, k):
        lo, hi = part[0], part[-1]
        train = idx[(idx < lo - horizon) | (idx > hi + embargo)]
        yield train, part



def pbo_cscv(returns, blocks=8):
    """CSCV on synchronized strategy returns, using per-period Sharpe.

    The columns are all tested variants. Keep explicit cash returns and a
    shared calendar. PBO is the fraction of train winners at or below the
    median on the complementary rows. Tied train winners receive equal weight.
    """
    matrix = np.asarray(returns, dtype=float)
    if matrix.ndim != 2 or matrix.shape[1] < 2 or not np.isfinite(matrix).all():
        raise ValueError("PBO requires synchronized, finite returns for at least two variants")
    if blocks < 4 or blocks > 14 or blocks % 2 or matrix.shape[0] < 2 * blocks:
        raise ValueError("Use an even 4–14 blocks with at least two observations per block")
    chunks = np.array_split(np.arange(len(matrix)), blocks)
    half = blocks // 2
    ranks, skipped = [], 0

    def sharpe(part):
        sub = matrix[np.concatenate([chunks[i] for i in part])]
        sd = sub.std(axis=0, ddof=1)
        return np.divide(sub.mean(axis=0), sd, out=np.full(len(sd), np.nan), where=sd > 0)

    for left in combinations(range(blocks), half):
        right = [i for i in range(blocks) if i not in left]
        inside, outside = sharpe(left), sharpe(right)
        if not (np.isfinite(inside).all() and np.isfinite(outside).all()):
            skipped += 1
            continue
        winners = inside == np.max(inside)
        quantiles = rankdata(outside) / (matrix.shape[1] + 1)
        ranks.append(float((quantiles[winners] <= .5).mean()))
    return {"pbo": float(np.mean(ranks)) if ranks else np.nan, "splits": len(ranks),
            "skipped": skipped, "trials": matrix.shape[1]}
