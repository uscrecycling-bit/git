"""概率预测评估与校准（MRE，任务 42）。y ∈ {0,1}，p ∈ [0,1]。

Brier = (1/n) Σ (p_i − y_i)²；Brier 技能分 BSS = 1 − Brier / Brier_ref，Brier_ref 用常数基准率 ȳ。
对数损失 = −(1/n) Σ [y_i ln p_i + (1−y_i) ln(1−p_i)]，p 截到 [ε, 1−ε]，ε = 1e-15（同 sklearn 旧默认）。
可靠性曲线：把 p 等宽分成 k 箱（[0,1/k), …, [(k−1)/k, 1]），每箱给平均预测、实际频率、样本数；
  ECE = Σ_b (n_b/n) · |平均预测_b − 实际频率_b|。
等渗回归校准（PAV 算法，Ayer 等 1955）：在 p 排序下求单调不减的 ŷ 使 Σ w (y − ŷ)² 最小；
  相邻违反单调的块合并取加权平均。预测时在拟合点之间线性插值，两端外推取端点值（同 sklearn out_of_bounds="clip"）。
"""
from __future__ import annotations

import numpy as np

EPS = 1e-15


def _yp(y, p):
    y = np.asarray(y, dtype=float).ravel()
    p = np.asarray(p, dtype=float).ravel()
    if y.shape != p.shape:
        raise ValueError("y and p must have the same length")
    ok = np.isfinite(y) & np.isfinite(p)
    return y[ok], p[ok]


def brier(y, p) -> float:
    y, p = _yp(y, p)
    return float(np.mean((p - y) ** 2)) if len(y) else float("nan")


def brier_skill(y, p) -> float:
    y, p = _yp(y, p)
    if not len(y):
        return float("nan")
    ref = float(np.mean((y.mean() - y) ** 2))
    return 1 - brier(y, p) / ref if ref > 0 else float("nan")


def log_loss(y, p, eps: float = EPS) -> float:
    y, p = _yp(y, p)
    if not len(y):
        return float("nan")
    p = np.clip(p, eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def reliability_curve(y, p, bins: int = 10) -> dict:
    """返回 {"mean_pred", "freq", "count"}（长度 = bins，空箱为 NaN / 0）和 "ece"。"""
    y, p = _yp(y, p)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    count = np.bincount(idx, minlength=bins).astype(float)
    sp = np.bincount(idx, weights=p, minlength=bins)
    sy = np.bincount(idx, weights=y, minlength=bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        mp, fr = sp / count, sy / count
    n = count.sum()
    ece = float(np.nansum(count / n * np.abs(mp - fr))) if n else float("nan")
    return {"mean_pred": mp, "freq": fr, "count": count.astype(int), "ece": ece}


def pav(y, w=None) -> np.ndarray:
    """单调不减的最小二乘拟合（y 已按自变量排好序）。"""
    y = np.asarray(y, dtype=float)
    w = np.ones_like(y) if w is None else np.asarray(w, dtype=float)
    vals, wts, sizes = [], [], []
    for yi, wi in zip(y, w):
        vals.append(yi); wts.append(wi); sizes.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            tw = wts[-2] + wts[-1]
            v = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / tw
            s = sizes[-2] + sizes[-1]
            vals[-2:], wts[-2:], sizes[-2:] = [v], [tw], [s]
    return np.repeat(vals, sizes)


class IsotonicCalibrator:
    """fit(p, y) → predict(p_new)。同一 p 的样本先合并（加权平均），再 PAV。"""

    def fit(self, p, y, w=None):
        y, p = _yp(y, p)
        w = np.ones_like(y) if w is None else np.asarray(w, dtype=float)
        order = np.argsort(p, kind="mergesort")
        p, y, w = p[order], y[order], w[order]
        ux, inv = np.unique(p, return_inverse=True)
        sw = np.bincount(inv, weights=w)
        sy = np.bincount(inv, weights=w * y)
        self.x_ = ux
        self.y_ = pav(sy / sw, sw)
        return self

    def predict(self, p):
        return np.interp(np.asarray(p, dtype=float), self.x_, self.y_)
