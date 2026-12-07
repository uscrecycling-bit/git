"""协方差收缩（MRE，任务 42）。

Ledoit–Wolf（2004，“A well-conditioned estimator for large-dimensional covariance matrices”）：
  X 为 T×N 收益（先去均值），样本协方差 S = XᵀX / T，目标 F = μI，μ = tr(S)/N。
  δ² = ‖S − μI‖²_F / N，β̄² = (1/T²) Σ_t ‖x_t x_tᵀ − S‖²_F / N，β² = min(β̄², δ²)。
  收缩强度 ρ = β² / δ²，Σ̂ = ρ μ I + (1 − ρ) S。
  与 sklearn.covariance.LedoitWolf(assume_centered=False) 一致（不分块时）。
用途：组合优化 / 风险预算时代替样本协方差（股票多、样本短时样本协方差不可逆或很不稳）。
"""
from __future__ import annotations

import numpy as np


def ledoit_wolf(X) -> tuple[np.ndarray, float]:
    """返回 (收缩后协方差, 收缩强度 ρ)。X 不能含 NaN。"""
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or not np.isfinite(X).all():
        raise ValueError("X must be a finite 2-D array (T×N)")
    T, N = X.shape
    X = X - X.mean(axis=0)
    S = X.T @ X / T
    mu = np.trace(S) / N
    delta2 = ((S - mu * np.eye(N)) ** 2).sum() / N
    x2 = X ** 2
    beta_bar2 = ((x2.T @ x2).sum() / T - (S ** 2).sum()) / (T * N)
    beta2 = min(beta_bar2, delta2)
    rho = 0.0 if delta2 == 0 else beta2 / delta2
    return rho * mu * np.eye(N) + (1 - rho) * S, float(rho)
