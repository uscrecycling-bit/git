"""
SQRC V3.1 — G-MATH05: Optimal Transport, Market Structure Shifts & Original Cross-Domain Alpha
==============================================================================================

Research-only mathematical module implementing:
1. Exact 1D Wasserstein-1 (W1) and Wasserstein-2 (W2) distances via quantile-function integration
   plus exact Location-Scale-Shape orthogonal decomposition of W2^2.
2. Log-domain stabilized Sinkhorn-Knopp entropic Optimal Transport (multi-dimensional) and
   debiased Sinkhorn Divergence S_eps(mu, nu) = OT_eps(mu, nu) - 0.5*OT_eps(mu, mu) - 0.5*OT_eps(nu, nu).
3. Strictly causal rolling-window Market Structure Shift Detector (1D W1/W2 decomposition +
   joint multi-dimensional Sinkhorn Divergence on causally standardized clouds).
4. Original Cross-Domain Research Alpha Candidate: OT-Flow-Surface Asymmetry (OFSA),
   fusing directional Wasserstein mass transport, tail-skew asymmetry, dispersion penalty,
   and Shannon-entropy / transport-coherence gating.

Governance (SQRC V3.0 Unified Framework):
- PRODUCTION_WEIGHT = 0.0 (observation-only, 0 votes in SQM)
- CALIBRATION_STATUS = "UNCALIBRATED"
- RESEARCH_STATUS = "RESEARCH_CANDIDATE_ONLY"
- No unauthorized historical backtests; forward scoring only with pre-registered hypothesis.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

# ---------------------------------------------------------------------------
# SQRC V3.0 Governance Constants (IMMUTABLE RESEARCH DISCIPLINE)
# ---------------------------------------------------------------------------
MODULE_ID: str = "G-MATH05"
MODULE_VERSION: str = "0.1.0"
PRODUCTION_WEIGHT: float = 0.0
CALIBRATION_STATUS: str = "UNCALIBRATED"
RESEARCH_STATUS: str = "RESEARCH_CANDIDATE_ONLY"

PRE_REGISTERED_HYPOTHESIS: Dict[str, object] = {
    "candidate_id": "G-MATH05-OFSA-V0.1",
    "name": "OT-Flow-Surface Asymmetry (OFSA)",
    "directionality": "two_sided",
    "primary_metric": "forward_rank_ic_and_risk_adjusted_excess_over_matched_spy",
    "horizons": ["15m", "30m", "60m", "1d", "5d"],
    "parameter_ranges": {
        "tail_alpha": [0.10, 0.25],
        "tail_weight_lambda": [0.25, 1.0],
        "entropy_gamma": [0.25, 0.75],
        "sinkhorn_eps": [0.05, 0.50],
    },
    "gate_rules_sqrc_v3_sec2": {
        "min_independent_forward_windows": 12,
        "p_value_threshold": 0.01,
        "overlapping_sample_adjustment": "Newey-West or block bootstrap",
        "multiplicity_adjustment": "Holm-Bonferroni",
        "benchmark": "matched_exposure_SPY_after_costs",
        "requires_independent_review": True,
        "requires_user_approval": True,
    },
    "failure_conditions": [
        "High-dimensional sample complexity O(n^(-1/d)) when d > 4 with small rolling windows",
        "Feature-scale distortion if multi-dimensional cost matrix is not causally standardized",
        "Entropic regularization bias if epsilon is too large relative to median squared distance",
        "Rolling-window regime-change detection lag proportional to recent window length w",
        "Sparse or stale option quotes / low-liquidity strikes causing noisy empirical densities",
    ],
    "production_weight": PRODUCTION_WEIGHT,
    "calibration_status": CALIBRATION_STATUS,
}

ArrayLike = Union[Sequence[float], np.ndarray]


# ---------------------------------------------------------------------------
# Internal Validation & Distribution Normalization Helpers
# ---------------------------------------------------------------------------
def _prepare_1d_distribution(
    values: ArrayLike,
    weights: Optional[ArrayLike] = None,
    name: str = "values",
) -> Tuple[np.ndarray, np.ndarray]:
    """Validate and sort a 1D discrete distribution into (sorted_x, normalized_w)."""
    x = np.asarray(values, dtype=np.float64).ravel()
    if x.size == 0:
        raise ValueError(f"{name} must be non-empty.")
    if not np.all(np.isfinite(x)):
        raise ValueError(f"{name} contains NaN or Inf.")

    if weights is None:
        w = np.full(x.size, 1.0 / x.size, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64).ravel()
        if w.size != x.size:
            raise ValueError(f"weights length ({w.size}) must match {name} length ({x.size}).")
        if not np.all(np.isfinite(w)):
            raise ValueError(f"weights for {name} contains NaN or Inf.")
        if np.any(w < 0.0):
            raise ValueError(f"weights for {name} must be non-negative.")
        total = float(np.sum(w))
        if total <= 0.0:
            raise ValueError(f"weights for {name} must have strictly positive sum.")
        w = w / total

    # Drop zero-weight atoms to keep quantile grid clean
    pos = w > 0.0
    x = x[pos]
    w = w[pos]
    w = w / float(np.sum(w))

    order = np.argsort(x, kind="mergesort")
    x_sorted = x[order]
    w_sorted = w[order]

    # Merge identical support points for numerical cleanliness
    if x_sorted.size > 1:
        uniq_x, inv = np.unique(x_sorted, return_inverse=True)
        if uniq_x.size < x_sorted.size:
            merged_w = np.zeros(uniq_x.size, dtype=np.float64)
            np.add.at(merged_w, inv, w_sorted)
            merged_w /= float(np.sum(merged_w))
            return uniq_x, merged_w

    return x_sorted, w_sorted


def _quantile_grid_alignment(
    x: np.ndarray,
    wx: np.ndarray,
    y: np.ndarray,
    wy: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact step-function alignment of two 1D quantile functions F_x^{-1}(u) and F_y^{-1}(u)
    on the merged CDF breakpoint grid u in [0, 1].
    Returns (du, qx, qy) where sum(du) == 1.0.
    """
    cdf_x = np.cumsum(wx)
    cdf_y = np.cumsum(wy)
    cdf_x[-1] = 1.0
    cdf_y[-1] = 1.0

    # Merge breakpoints strictly inside (0, 1) plus endpoints 0 and 1
    grid = np.unique(np.concatenate(([0.0], cdf_x, cdf_y, [1.0])))
    du = np.diff(grid)
    valid = du > 0.0
    du = du[valid]
    u_mid = 0.5 * (grid[:-1][valid] + grid[1:][valid])

    idx_x = np.clip(np.searchsorted(cdf_x, u_mid, side="left"), 0, x.size - 1)
    idx_y = np.clip(np.searchsorted(cdf_y, u_mid, side="left"), 0, y.size - 1)

    return du, x[idx_x], y[idx_y]


def _weighted_mean_std(x: np.ndarray, w: np.ndarray) -> Tuple[float, float]:
    """Exact population mean and standard deviation of a discrete distribution."""
    mean = float(np.sum(w * x))
    var = float(np.sum(w * (x - mean) ** 2))
    var = max(0.0, var)
    return mean, math.sqrt(var)


def _logsumexp(a: np.ndarray, axis: int) -> np.ndarray:
    """Numerically stable log-sum-exp along a specified axis."""
    a_max = np.max(a, axis=axis, keepdims=True)
    # Handle -inf rows safely
    safe_max = np.where(np.isfinite(a_max), a_max, 0.0)
    sum_exp = np.sum(np.exp(a - safe_max), axis=axis, keepdims=True)
    out = safe_max + np.log(np.maximum(sum_exp, 1e-300))
    return np.squeeze(out, axis=axis)


# ---------------------------------------------------------------------------
# 1. Exact 1D Wasserstein-p & Location-Scale-Shape Decomposition
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Wasserstein1DResult:
    """Exact 1D Wasserstein-1, Wasserstein-2, and orthogonal W2^2 decomposition."""

    w1: float
    w2: float
    w2_squared: float
    signed_w1: float  # int_0^1 (F_nu^{-1}(u) - F_mu^{-1}(u)) du = mean_nu - mean_mu
    mean_mu: float
    mean_nu: float
    std_mu: float
    std_nu: float
    location_sq: float  # (mean_mu - mean_nu)^2
    scale_sq: float  # (std_mu - std_nu)^2
    shape_sq: float  # 2 * std_mu * std_nu * (1 - rho_Q)
    quantile_corr: float  # rho_Q in [0, 1]
    location_share: float
    scale_share: float
    shape_share: float
    left_tail_shift: float  # average displacement on u in [0, tail_alpha]
    right_tail_shift: float  # average displacement on u in [1 - tail_alpha, 1]
    tail_skew_asymmetry: float  # (right_tail_shift + left_tail_shift) - 2 * signed_w1
    dominant_axis: str  # "location" | "scale" | "shape" | "none"


def wasserstein_1d_exact(
    mu_values: ArrayLike,
    nu_values: ArrayLike,
    mu_weights: Optional[ArrayLike] = None,
    nu_weights: Optional[ArrayLike] = None,
    tail_alpha: float = 0.15,
) -> Wasserstein1DResult:
    """
    Compute exact 1D Wasserstein-1, Wasserstein-2, and the exact orthogonal
    Location-Scale-Shape decomposition of W2^2(mu, nu):

        W2^2(mu, nu) = (m_mu - m_nu)^2 + (s_mu - s_nu)^2 + 2 * s_mu * s_nu * (1 - rho_Q)

    where rho_Q is the comonotonic quantile correlation in [0, 1].
    """
    if not (0.0 < tail_alpha <= 0.5):
        raise ValueError("tail_alpha must lie in (0, 0.5].")

    x, wx = _prepare_1d_distribution(mu_values, mu_weights, name="mu_values")
    y, wy = _prepare_1d_distribution(nu_values, nu_weights, name="nu_values")
    du, qx, qy = _quantile_grid_alignment(x, wx, y, wy)

    diff = qy - qx  # transport from mu -> nu
    w1 = float(np.sum(du * np.abs(diff)))
    w2_sq = float(np.sum(du * (diff ** 2)))
    w2_sq = max(0.0, w2_sq)
    w2 = math.sqrt(w2_sq)
    signed_w1 = float(np.sum(du * diff))

    m1, s1 = _weighted_mean_std(x, wx)
    m2, s2 = _weighted_mean_std(y, wy)

    loc_sq = (m1 - m2) ** 2
    scale_sq = (s1 - s2) ** 2

    if s1 > 1e-15 and s2 > 1e-15:
        cov_q = float(np.sum(du * (qx - m1) * (qy - m2)))
        rho_q = float(np.clip(cov_q / (s1 * s2), 0.0, 1.0))
        shape_sq = max(0.0, 2.0 * s1 * s2 * (1.0 - rho_q))
    else:
        rho_q = 1.0
        shape_sq = 0.0

    # Exact tail-quantile average displacements on [0, tail_alpha] and [1-tail_alpha, 1]
    u_edges = np.concatenate(([0.0], np.cumsum(du)))
    u_edges[-1] = 1.0
    u_lo = u_edges[:-1]
    u_hi = u_edges[1:]

    left_overlap = np.maximum(0.0, np.minimum(u_hi, tail_alpha) - u_lo)
    right_overlap = np.maximum(0.0, u_hi - np.maximum(u_lo, 1.0 - tail_alpha))

    left_tail_shift = float(np.sum(left_overlap * diff) / tail_alpha)
    right_tail_shift = float(np.sum(right_overlap * diff) / tail_alpha)
    tail_skew_asym = (right_tail_shift + left_tail_shift) - 2.0 * signed_w1

    if w2_sq > 1e-24:
        loc_share = loc_sq / w2_sq
        scale_share = scale_sq / w2_sq
        shape_share = shape_sq / w2_sq
        shares = {"location": loc_share, "scale": scale_share, "shape": shape_share}
        dominant_axis = max(shares, key=shares.get)
    else:
        loc_share = scale_share = shape_share = 0.0
        dominant_axis = "none"

    return Wasserstein1DResult(
        w1=w1,
        w2=w2,
        w2_squared=w2_sq,
        signed_w1=signed_w1,
        mean_mu=m1,
        mean_nu=m2,
        std_mu=s1,
        std_nu=s2,
        location_sq=loc_sq,
        scale_sq=scale_sq,
        shape_sq=shape_sq,
        quantile_corr=rho_q,
        location_share=loc_share,
        scale_share=scale_share,
        shape_share=shape_share,
        left_tail_shift=left_tail_shift,
        right_tail_shift=right_tail_shift,
        tail_skew_asymmetry=tail_skew_asym,
        dominant_axis=dominant_axis,
    )


# ---------------------------------------------------------------------------
# 2. Multi-Dimensional Log-Domain Sinkhorn-Knopp & Debiased Sinkhorn Divergence
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SinkhornOTResult:
    """Result of log-domain stabilized entropic Optimal Transport."""

    ot_entropic: float  # <P*, C> + eps * KL(P* || a x b)
    transport_cost: float  # <P*, C>
    kl_divergence: float  # KL(P* || a x b)
    plan: np.ndarray  # optimal coupling P* of shape (n, m)
    marginal_err_a: float  # max |P* 1 - a|
    marginal_err_b: float  # max |P*^T 1 - b|
    iterations: int
    converged: bool
    eps: float


@dataclass(frozen=True)
class SinkhornDivergenceResult:
    """Debiased Sinkhorn Divergence S_eps(mu, nu) >= 0 with S_eps(mu, mu) = 0."""

    divergence: float
    ot_mu_nu: float
    ot_mu_mu: float
    ot_nu_nu: float
    transport_cost_mu_nu: float
    marginal_err_max: float
    converged: bool
    eps: float


def _prepare_nd_cloud(
    points: ArrayLike,
    weights: Optional[ArrayLike] = None,
    name: str = "points",
) -> Tuple[np.ndarray, np.ndarray]:
    """Validate an (n, d) point cloud and its probability weights."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts[:, None]
    if pts.ndim != 2 or pts.shape[0] == 0 or pts.shape[1] == 0:
        raise ValueError(f"{name} must be a non-empty 1D or 2D array.")
    if not np.all(np.isfinite(pts)):
        raise ValueError(f"{name} contains NaN or Inf.")

    n = pts.shape[0]
    if weights is None:
        w = np.full(n, 1.0 / n, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64).ravel()
        if w.size != n:
            raise ValueError(f"weights length ({w.size}) must match {name} rows ({n}).")
        if not np.all(np.isfinite(w)) or np.any(w < 0.0):
            raise ValueError(f"weights for {name} must be finite and non-negative.")
        total = float(np.sum(w))
        if total <= 0.0:
            raise ValueError(f"weights for {name} must sum to a positive value.")
        w = w / total

    pos = w > 0.0
    pts = pts[pos]
    w = w[pos]
    w = w / float(np.sum(w))
    return pts, w


def pairwise_cost_matrix(
    x: np.ndarray,
    y: np.ndarray,
    p: float = 2.0,
) -> np.ndarray:
    """Compute pairwise ground cost C_{ij} = ||x_i - y_j||_2^p (default squared Euclidean p=2)."""
    if p <= 0.0:
        raise ValueError("Cost exponent p must be strictly positive.")
    if x.shape[1] != y.shape[1]:
        raise ValueError(f"Dimension mismatch: x has d={x.shape[1]}, y has d={y.shape[1]}.")
    diff = x[:, None, :] - y[None, :, :]
    sq_dist = np.sum(diff * diff, axis=2)
    sq_dist = np.maximum(sq_dist, 0.0)
    if p == 2.0:
        return sq_dist
    if p == 1.0:
        return np.sqrt(sq_dist)
    return np.power(sq_dist, 0.5 * p)


def sinkhorn_log_domain(
    x: ArrayLike,
    y: ArrayLike,
    eps: float = 0.1,
    a: Optional[ArrayLike] = None,
    b: Optional[ArrayLike] = None,
    cost_p: float = 2.0,
    max_iter: int = 1000,
    tol: float = 1e-9,
    symmetric_self: bool = False,
) -> SinkhornOTResult:
    """
    Log-domain stabilized Sinkhorn-Knopp solver for entropic Optimal Transport:

        OT_eps(mu, nu) = min_{P in Pi(a, b)} <P, C> + eps * KL(P || a x b)

    Uses log-sum-exp dual potential updates (u, v) where
        P*_{ij} = a_i * b_j * exp((u_i + v_j - C_{ij}) / eps)
    preventing floating-point underflow even for small eps.
    """
    if not np.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"Entropic regularization eps must be finite and > 0, got {eps}.")
    if max_iter <= 0:
        raise ValueError("max_iter must be positive.")
    if tol <= 0.0:
        raise ValueError("tol must be positive.")

    x_pts, wa = _prepare_nd_cloud(x, a, name="x")
    y_pts, wb = _prepare_nd_cloud(y, b, name="y")
    C = pairwise_cost_matrix(x_pts, y_pts, p=cost_p)

    log_a = np.log(wa)
    log_b = np.log(wb)
    inv_eps = 1.0 / eps

    u = np.zeros(x_pts.shape[0], dtype=np.float64)
    v = np.zeros(y_pts.shape[0], dtype=np.float64)

    converged = False
    iters = 0

    # Scale-aware potential tolerance so u/eps and marginals satisfy tol even for tiny eps
    pot_tol = tol * min(1.0, eps)
    c_scale = float(np.max(C)) if C.size > 0 else 1.0

    if symmetric_self and x_pts.shape == y_pts.shape:
        # Damped symmetric fixed-point update for OT_eps(mu, mu) (Feydy et al., 2019)
        for it in range(1, max_iter + 1):
            iters = it
            u_next = -eps * _logsumexp(log_a[None, :] + (u[None, :] - C) * inv_eps, axis=1)
            u_new = 0.5 * (u + u_next)
            if float(np.max(np.abs(u_new - u))) < pot_tol:
                u = u_new
                converged = True
                break
            u = u_new
        v = u.copy()
    else:
        # Warm-start epsilon-scaling schedule (Schmitzer 2019) when eps is tiny relative to cost scale
        if c_scale > 0.0 and eps < 0.02 * c_scale:
            warm_eps = max(eps * 20.0, 0.05 * c_scale)
            schedule = []
            cur_e = warm_eps
            while cur_e > eps * 1.5:
                schedule.append(cur_e)
                cur_e *= 0.35
            warm_budget = max(10, min(60, max_iter // (len(schedule) + 2)))
            for e_step in schedule:
                inv_e = 1.0 / e_step
                for _ in range(warm_budget):
                    u = -e_step * _logsumexp(log_b[None, :] + (v[None, :] - C) * inv_e, axis=1)
                    v = -e_step * _logsumexp(log_a[:, None] + (u[:, None] - C) * inv_e, axis=0)

        for it in range(1, max_iter + 1):
            iters = it
            u_prev = u
            v_prev = v
            u = -eps * _logsumexp(log_b[None, :] + (v[None, :] - C) * inv_eps, axis=1)
            v = -eps * _logsumexp(log_a[:, None] + (u[:, None] - C) * inv_eps, axis=0)
            if it % 10 == 0 or it == max_iter:
                # Check actual primal marginal conservation directly
                log_p = log_a[:, None] + log_b[None, :] + (u[:, None] + v[None, :] - C) * inv_eps
                p_cur = np.exp(np.minimum(log_p, 0.0))
                m_err = max(
                    float(np.max(np.abs(np.sum(p_cur, axis=1) - wa))),
                    float(np.max(np.abs(np.sum(p_cur, axis=0) - wb))),
                )
                if m_err < tol:
                    converged = True
                    break


    log_plan = log_a[:, None] + log_b[None, :] + (u[:, None] + v[None, :] - C) * inv_eps
    # Guard against tiny numerical overshoot above 0 in log probability
    plan = np.exp(np.minimum(log_plan, 0.0))

    marg_a = np.sum(plan, axis=1)
    marg_b = np.sum(plan, axis=0)
    err_a = float(np.max(np.abs(marg_a - wa)))
    err_b = float(np.max(np.abs(marg_b - wb)))

    transport_cost = float(np.sum(plan * C))
    # Dual objective = <u, a> + <v, b> equals <P*, C> + eps * KL(P* || a x b) at optimality
    log_ratio = (u[:, None] + v[None, :] - C) * inv_eps
    kl_val = float(np.sum(plan * log_ratio))
    kl_val = max(0.0, kl_val)
    ot_entropic = float(np.dot(u, wa) + np.dot(v, wb))

    return SinkhornOTResult(
        ot_entropic=ot_entropic,
        transport_cost=transport_cost,
        kl_divergence=kl_val,
        plan=plan,
        marginal_err_a=err_a,
        marginal_err_b=err_b,
        iterations=iters,
        converged=converged,
        eps=eps,
    )


def sinkhorn_divergence(
    x: ArrayLike,
    y: ArrayLike,
    eps: float = 0.1,
    a: Optional[ArrayLike] = None,
    b: Optional[ArrayLike] = None,
    cost_p: float = 2.0,
    max_iter: int = 1000,
    tol: float = 1e-9,
) -> SinkhornDivergenceResult:
    """
    Debiased Sinkhorn Divergence (Feydy et al., AISTATS 2019):

        S_eps(mu, nu) = OT_eps(mu, nu) - 0.5 * OT_eps(mu, mu) - 0.5 * OT_eps(nu, nu)

    Removes entropic bias so that S_eps(mu, mu) = 0 and S_eps(mu, nu) >= 0.
    """
    ot_xy = sinkhorn_log_domain(
        x, y, eps=eps, a=a, b=b, cost_p=cost_p, max_iter=max_iter, tol=tol, symmetric_self=False
    )
    ot_xx = sinkhorn_log_domain(
        x, x, eps=eps, a=a, b=a, cost_p=cost_p, max_iter=max_iter, tol=tol, symmetric_self=True
    )
    ot_yy = sinkhorn_log_domain(
        y, y, eps=eps, a=b, b=b, cost_p=cost_p, max_iter=max_iter, tol=tol, symmetric_self=True
    )

    div = ot_xy.ot_entropic - 0.5 * ot_xx.ot_entropic - 0.5 * ot_yy.ot_entropic
    # Clip microscopic floating-point negative noise around 0
    if div < 0.0 and div > -1e-10:
        div = 0.0

    max_err = max(
        ot_xy.marginal_err_a,
        ot_xy.marginal_err_b,
        ot_xx.marginal_err_a,
        ot_yy.marginal_err_a,
    )

    return SinkhornDivergenceResult(
        divergence=float(div),
        ot_mu_nu=ot_xy.ot_entropic,
        ot_mu_mu=ot_xx.ot_entropic,
        ot_nu_nu=ot_yy.ot_entropic,
        transport_cost_mu_nu=ot_xy.transport_cost,
        marginal_err_max=max_err,
        converged=(ot_xy.converged and ot_xx.converged and ot_yy.converged),
        eps=eps,
    )


# ---------------------------------------------------------------------------
# 3. Strictly Causal Market Structure Shift Detector
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class StructureShiftPoint:
    """Single timestamp output of the causal Market Structure Shift Detector."""

    index: int
    w1: float
    w2: float
    location_sq: float
    scale_sq: float
    shape_sq: float
    location_share: float
    scale_share: float
    shape_share: float
    dominant_axis: str
    sinkhorn_div: Optional[float]
    shift_zscore: Optional[float]
    is_structural_shift: bool


@dataclass(frozen=True)
class StructureShiftSeriesResult:
    """Full causal series from the Market Structure Shift Detector."""

    points: List[StructureShiftPoint]
    baseline_window: int
    recent_window: int
    z_threshold: float
    production_weight: float = PRODUCTION_WEIGHT
    calibration_status: str = CALIBRATION_STATUS
    research_status: str = RESEARCH_STATUS


def detect_market_structure_shifts(
    primary_series: ArrayLike,
    joint_features: Optional[ArrayLike] = None,
    baseline_window: int = 40,
    recent_window: int = 15,
    z_history: int = 20,
    z_threshold: float = 2.0,
    sinkhorn_eps: float = 0.25,
) -> StructureShiftSeriesResult:
    """
    Strictly causal rolling-window Market Structure Shift Detector.

    At each index t >= baseline_window + recent_window - 1:
      - Baseline distribution mu_t uses ONLY indices [t - L + 1, t - w] (length baseline_window)
      - Recent distribution nu_t uses ONLY indices [t - w + 1, t]     (length recent_window)
      - Feature standardization for joint_features uses ONLY mu_t (zero lookahead!)
      - Adaptive shift z-score uses ONLY past W2 (or Sinkhorn) scores strictly before t.

    No observation with index > t is ever accessed.
    """
    if baseline_window < 2 or recent_window < 2:
        raise ValueError("baseline_window and recent_window must be >= 2.")
    if z_history < 3:
        raise ValueError("z_history must be >= 3.")
    if sinkhorn_eps <= 0.0:
        raise ValueError("sinkhorn_eps must be > 0.")

    series = np.asarray(primary_series, dtype=np.float64).ravel()
    if series.size == 0 or not np.all(np.isfinite(series)):
        raise ValueError("primary_series must be non-empty and finite.")

    feats: Optional[np.ndarray] = None
    if joint_features is not None:
        feats = np.asarray(joint_features, dtype=np.float64)
        if feats.ndim == 1:
            feats = feats[:, None]
        if feats.ndim != 2 or feats.shape[0] != series.size:
            raise ValueError("joint_features must have the same number of rows as primary_series.")
        if not np.all(np.isfinite(feats)):
            raise ValueError("joint_features contains NaN or Inf.")

    total_win = baseline_window + recent_window
    if series.size < total_win:
        raise ValueError(
            f"primary_series length ({series.size}) must be >= baseline_window + recent_window ({total_win})."
        )

    points: List[StructureShiftPoint] = []
    score_history: List[float] = []

    for t in range(total_win - 1, series.size):
        rec_start = t - recent_window + 1
        base_start = rec_start - baseline_window

        mu_1d = series[base_start:rec_start]
        nu_1d = series[rec_start : t + 1]
        w_res = wasserstein_1d_exact(mu_1d, nu_1d)

        s_div: Optional[float] = None
        if feats is not None:
            mu_nd = feats[base_start:rec_start]
            nu_nd = feats[rec_start : t + 1]
            # Strictly causal standardization using baseline window ONLY
            mu_mean = np.mean(mu_nd, axis=0, keepdims=True)
            mu_std = np.std(mu_nd, axis=0, keepdims=True)
            mu_std = np.where(mu_std > 1e-12, mu_std, 1.0)
            mu_z = (mu_nd - mu_mean) / mu_std
            nu_z = (nu_nd - mu_mean) / mu_std
            s_res = sinkhorn_divergence(mu_z, nu_z, eps=sinkhorn_eps, max_iter=500, tol=1e-7)
            s_div = s_res.divergence

        # Primary shift metric for adaptive z-score
        curr_score = s_div if s_div is not None else w_res.w2

        z_val: Optional[float] = None
        is_shift = False
        if len(score_history) >= z_history:
            past = np.asarray(score_history[-z_history:], dtype=np.float64)
            past_mean = float(np.mean(past))
            past_std = float(np.std(past))
            if past_std > 1e-12:
                z_val = (curr_score - past_mean) / past_std
                is_shift = z_val >= z_threshold
            else:
                z_val = 0.0 if abs(curr_score - past_mean) <= 1e-12 else math.copysign(10.0, curr_score - past_mean)
                is_shift = z_val >= z_threshold

        score_history.append(curr_score)

        points.append(
            StructureShiftPoint(
                index=t,
                w1=w_res.w1,
                w2=w_res.w2,
                location_sq=w_res.location_sq,
                scale_sq=w_res.scale_sq,
                shape_sq=w_res.shape_sq,
                location_share=w_res.location_share,
                scale_share=w_res.scale_share,
                shape_share=w_res.shape_share,
                dominant_axis=w_res.dominant_axis,
                sinkhorn_div=s_div,
                shift_zscore=z_val,
                is_structural_shift=is_shift,
            )
        )

    return StructureShiftSeriesResult(
        points=points,
        baseline_window=baseline_window,
        recent_window=recent_window,
        z_threshold=z_threshold,
    )


# ---------------------------------------------------------------------------
# 4. Original Cross-Domain Research Alpha Candidate: OFSA
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class OFSASnapshotResult:
    """
    OT-Flow-Surface Asymmetry (OFSA) — Original Research Alpha Candidate.
    STRICTLY OBSERVATION-ONLY (PRODUCTION_WEIGHT = 0.0, UNCALIBRATED).
    """

    ofsa_signal: float  # bounded in (-1, 1)
    directional_displacement: float  # signed W1 (mu -> nu)
    dispersion_broadening: float  # |std_nu - std_mu|
    tail_skew_asymmetry: float  # asymmetric right-vs-left tail mass transport
    transport_coherence: float  # |signed_W1| / (W1 + delta) in [0, 1]
    normalized_entropy: float  # Shannon entropy / log(N) in [0, 1]
    entropy_coherence_gate: float  # (1 - gamma * H_norm) * coherence
    w1: float
    w2: float
    dominant_axis: str
    production_weight: float = PRODUCTION_WEIGHT
    calibration_status: str = CALIBRATION_STATUS
    research_status: str = RESEARCH_STATUS
    pre_registered_hypothesis: Dict[str, object] = field(
        default_factory=lambda: dict(PRE_REGISTERED_HYPOTHESIS)
    )


def _normalized_shannon_entropy(weights: np.ndarray) -> float:
    """Normalized Shannon entropy H(w) / log(N) in [0, 1]. Returns 0.0 for N <= 1."""
    w = weights[weights > 0.0]
    n = w.size
    if n <= 1:
        return 0.0
    h = -float(np.sum(w * np.log(w)))
    return float(np.clip(h / math.log(n), 0.0, 1.0))


def compute_ofsa_snapshot(
    baseline_x: ArrayLike,
    current_x: ArrayLike,
    baseline_w: Optional[ArrayLike] = None,
    current_w: Optional[ArrayLike] = None,
    tail_alpha: float = 0.15,
    tail_weight_lambda: float = 0.5,
    entropy_gamma: float = 0.5,
    delta: float = 1e-8,
) -> OFSASnapshotResult:
    """
    Compute the Original Research Alpha Candidate: OT-Flow-Surface Asymmetry (OFSA).

    Cross-domain fusion:
      1. Optimal Transport: signed Wasserstein-1 mass displacement D_t (left-tail puts -> right-tail calls)
         + tail-skew transport asymmetry A_t
         - penalized by symmetric dispersion broadening B_t = |std_nu - std_mu|
      2. Transport Coherence: kappa_t = |D_t| / (W1 + delta) in [0, 1]
         (suppresses pure symmetric widening where D_t ~ 0 but W1 > 0)
      3. Information Theory: normalized Shannon entropy H_norm(nu_t) in [0, 1]
         gates down diffuse/noisy exposure clouds via G_t = (1 - gamma * H_norm) * kappa_t.

      OFSA_t = G_t * tanh((D_t + lambda * A_t) / (std_mu + B_t + delta))

    Strictly observation-only: PRODUCTION_WEIGHT = 0.0, CALIBRATION_STATUS = "UNCALIBRATED".
    """
    if not (0.0 <= entropy_gamma <= 1.0):
        raise ValueError("entropy_gamma must lie in [0, 1].")
    if tail_weight_lambda < 0.0:
        raise ValueError("tail_weight_lambda must be >= 0.")
    if delta <= 0.0:
        raise ValueError("delta must be > 0.")

    _, cur_w_norm = _prepare_1d_distribution(current_x, current_w, name="current_x")
    w_res = wasserstein_1d_exact(
        baseline_x,
        current_x,
        mu_weights=baseline_w,
        nu_weights=current_w,
        tail_alpha=tail_alpha,
    )

    d_t = w_res.signed_w1
    b_t = abs(w_res.std_nu - w_res.std_mu)
    a_t = w_res.tail_skew_asymmetry

    coherence = abs(d_t) / (w_res.w1 + delta) if w_res.w1 > 0.0 else 0.0
    coherence = float(np.clip(coherence, 0.0, 1.0))

    h_norm = _normalized_shannon_entropy(cur_w_norm)
    gate = (1.0 - entropy_gamma * h_norm) * coherence

    denom = w_res.std_mu + b_t + delta
    raw_ratio = (d_t + tail_weight_lambda * a_t) / denom
    signal = float(gate * math.tanh(raw_ratio))

    return OFSASnapshotResult(
        ofsa_signal=signal,
        directional_displacement=d_t,
        dispersion_broadening=b_t,
        tail_skew_asymmetry=a_t,
        transport_coherence=coherence,
        normalized_entropy=h_norm,
        entropy_coherence_gate=gate,
        w1=w_res.w1,
        w2=w_res.w2,
        dominant_axis=w_res.dominant_axis,
    )


def compute_ofsa_causal_series(
    series: ArrayLike,
    baseline_window: int = 40,
    recent_window: int = 15,
    tail_alpha: float = 0.15,
    tail_weight_lambda: float = 0.5,
    entropy_gamma: float = 0.5,
) -> List[Tuple[int, OFSASnapshotResult]]:
    """
    Strictly causal rolling OFSA series on a 1D return/flow sequence.
    At index t, uses ONLY baseline [t-L+1, t-w] and recent [t-w+1, t].
    """
    if baseline_window < 2 or recent_window < 2:
        raise ValueError("baseline_window and recent_window must be >= 2.")
    arr = np.asarray(series, dtype=np.float64).ravel()
    total_win = baseline_window + recent_window
    if arr.size < total_win:
        raise ValueError("series length must be >= baseline_window + recent_window.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("series contains NaN or Inf.")

    out: List[Tuple[int, OFSASnapshotResult]] = []
    for t in range(total_win - 1, arr.size):
        rec_start = t - recent_window + 1
        base_start = rec_start - baseline_window
        snap = compute_ofsa_snapshot(
            baseline_x=arr[base_start:rec_start],
            current_x=arr[rec_start : t + 1],
            tail_alpha=tail_alpha,
            tail_weight_lambda=tail_weight_lambda,
            entropy_gamma=entropy_gamma,
        )
        out.append((t, snap))
    return out
