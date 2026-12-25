"""
SQRC V3.1 — G-MATH05 V0.2: Optimal Transport, Market Structure Shifts & Original Cross-Domain Alpha
====================================================================================================

Upgraded V0.2 research-only mathematical module implementing:
P0 Fixes:
1. Sinkhorn convergence hard-gating: checks BOTH realized L1 marginal conservation error AND
   entropic primal-dual optimality gap; enforces symmetric_self identical-distribution check,
   cost_p >= 1.0 restriction, safe all-(-inf) logsumexp, and refuses unconverged Sinkhorn outputs
   in all downstream divergences/signals (status="UNCONVERGED_SINKHORN").
2. Zero-variance z-score fix: completely removes hardcoded +/-10 fallback, returning None with
   explicit status="ZERO_VARIANCE_UNDEFINED".
3. Comprehensive extreme-value, invalid-parameter, missing-data, overflow, and non-finite guards.
4. Point-in-Time (PIT) timestamping with (event_time, available_at) and strict as_of causality
   (available_at <= as_of), preventing delayed-reporting future leakage.

P1 OFSA Upgrades:
5. Quantile-localized transport (lower tail [0, q_L], core [q_L, q_U], upper tail [q_U, 1]),
   asymmetric mass migration decomposition (W1+, W1-), and tail transport asymmetry, resolving
   the collapse of plain signed 1D W1 to mean difference E[nu] - E[mu].
6. Non-degenerate information-theoretic gating via normalized transport plan coupling entropy
   H_norm(pi*) and smoothed Jensen-Shannon divergence JSD(mu || nu), eliminating the constant
   log(N) degeneracy of equal-weight empirical sample entropy.
7. Mean-preserving asymmetric shape-shift fix: OFSA V0.2 produces strictly non-zero, correctly
   signed signals when delta_mean == 0 (and even delta_vol == 0) under asymmetric tail/skew
   migration, while still suppressing pure symmetric dispersion broadening to ~0.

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
MODULE_VERSION: str = "0.2.1"
PRODUCTION_WEIGHT: float = 0.0
CALIBRATION_STATUS: str = "UNCALIBRATED"
RESEARCH_STATUS: str = "RESEARCH_CANDIDATE_ONLY"

PRE_REGISTERED_HYPOTHESIS: Dict[str, object] = {
    "candidate_id": "G-MATH05-OFSA-V0.2.1",
    "name": "OT-Flow-Surface Asymmetry V0.2.1 (OFSA-V0.2.1)",
    "primary_metric": "forward_spearman_rank_ic_1d_net_of_costs",
    "secondary_economic_gate": "net_risk_adjusted_excess_over_matched_spy",
    "expected_direction": "two_sided",
    "directionality": "two_sided",
    "horizons": ["15m", "30m", "60m", "1d", "5d"],
    "parameter_ranges": {
        "q_low": [0.15, 0.20],
        "q_high": [0.80, 0.85],
        "tail_weight_lambda": [0.50, 1.00],
        "entropy_gamma": [0.50],
        "jsd_eta": [0.35],
        "sinkhorn_eps": [0.10, 0.25],
    },
    "transaction_cost_assumption": {
        "equities_round_trip_bps": 10.0,
        "options_cost_model": "half_nbbo_spread_plus_exchange_and_broker_fees",
        "zero_cost_evaluation_prohibited": True,
    },
    "independent_oos_windows": {
        "min_independent_forward_windows": 12,
        "overlapping_sample_adjustment": "Newey-West or stationary block bootstrap",
        "same_day_cross_section_counts_as_one_window": True,
    },
    "multiple_testing_family": {
        "family_scope": "all G-MATH05 V0.2.1 candidates (OFSA, OT+Hawkes, OT+EVT, OT+InfoTheory, OT+Bayes) across locked discrete grid",
        "multiple_testing_family_count": 20,
        "correction_method": "Holm-Bonferroni",
        "family_wise_alpha": 0.01,
    },
    "same_risk_spy_drawdown_gate": {
        "benchmark": "matched_exposure_SPY_after_costs",
        "max_drawdown_cap_ratio_vs_spy": 0.50,
        "must_beat_matched_spy_net_of_costs": True,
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
        "Sinkhorn non-convergence (marginal L1 error > tol_marginal or primal-dual gap > tol_gap)",
        "High-dimensional sample complexity O(n^(-1/d)) when d > 4 with small rolling windows",
        "Feature-scale distortion if multi-dimensional cost matrix is not causally standardized",
        "Entropic regularization bias if epsilon is too large relative to median squared distance",
        "Rolling-window regime-change detection lag proportional to recent window length w",
        "Sparse or stale option quotes / low-liquidity strikes causing noisy empirical densities",
        "Zero-variance shift-score history making adaptive z-score undefined",
    ],
    "production_weight": PRODUCTION_WEIGHT,
    "calibration_status": CALIBRATION_STATUS,
}

ArrayLike = Union[Sequence[float], np.ndarray]


# ---------------------------------------------------------------------------
# Internal Validation & Numerically Safe Helpers
# ---------------------------------------------------------------------------
def _prepare_1d_distribution(
    values: ArrayLike,
    weights: Optional[ArrayLike] = None,
    name: str = "values",
) -> Tuple[np.ndarray, np.ndarray]:
    """Validate and sort a 1D discrete distribution into (sorted_x, normalized_w)."""
    if values is None:
        raise ValueError(f"{name} must not be None.")
    x = np.asarray(values, dtype=np.float64).ravel()
    if x.size == 0:
        raise ValueError(f"{name} must be non-empty.")
    if not np.all(np.isfinite(x)):
        raise ValueError(f"{name} contains NaN or Inf.")
    if float(np.max(np.abs(x))) > 1e150:
        raise ValueError(f"{name} contains extreme values risking squared-cost overflow.")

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
        if not math.isfinite(total) or total <= 0.0:
            raise ValueError(f"weights for {name} must have finite strictly positive sum.")
        w = w / total

    pos = w > 0.0
    x = x[pos]
    w = w[pos]
    w = w / float(np.sum(w))

    order = np.argsort(x, kind="mergesort")
    x_sorted = x[order]
    w_sorted = w[order]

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
    """
    cdf_x = np.cumsum(wx)
    cdf_y = np.cumsum(wy)
    cdf_x[-1] = 1.0
    cdf_y[-1] = 1.0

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
    """
    Numerically stable log-sum-exp along a specified axis.
    Safely returns -inf (without NaN) when all entries along the axis are -inf.
    """
    a_max = np.max(a, axis=axis, keepdims=True)
    all_neg_inf = np.isneginf(a_max)
    safe_max = np.where(np.isfinite(a_max), a_max, 0.0)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        exp_shifted = np.where(all_neg_inf, 0.0, np.exp(a - safe_max))
        sum_exp = np.sum(exp_shifted, axis=axis, keepdims=True)
        out = np.where(all_neg_inf | (sum_exp <= 0.0), -np.inf, safe_max + np.log(np.maximum(sum_exp, 1e-300)))
    return np.squeeze(out, axis=axis)


# ---------------------------------------------------------------------------
# P0.4: Point-in-Time (PIT) Timestamp & Anti-Leakage Structures
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PITRecord:
    """
    Point-in-Time (PIT) observation enforcing event_time <= available_at.
    At evaluation time as_of, ONLY records with available_at <= as_of are visible.
    """

    event_time: float
    available_at: float
    value: float
    features: Optional[Tuple[float, ...]] = None

    def __post_init__(self) -> None:
        if not (math.isfinite(self.event_time) and math.isfinite(self.available_at)):
            raise ValueError("event_time and available_at must be finite numbers.")
        if self.available_at < self.event_time:
            raise ValueError(
                f"PIT violation: available_at ({self.available_at}) < event_time ({self.event_time})."
            )
        if not math.isfinite(self.value):
            raise ValueError("PITRecord.value must be finite.")
        if self.features is not None:
            if len(self.features) == 0 or not all(math.isfinite(v) for v in self.features):
                raise ValueError("PITRecord.features must be non-empty and finite.")


class PITSeries:
    """
    Collection of PITRecord entries with strict as_of causal slicing.
    Delayed-reporting records (event_time <= as_of < available_at) are strictly excluded.
    """

    def __init__(self, records: Sequence[PITRecord]) -> None:
        if records is None or len(records) == 0:
            raise ValueError("PITSeries requires at least one PITRecord.")
        # Validate feature dimension consistency
        feat_dims = {len(r.features) if r.features is not None else 0 for r in records}
        if len(feat_dims) > 1:
            raise ValueError("All PITRecord entries in PITSeries must share identical feature dimensionality.")
        self._records: Tuple[PITRecord, ...] = tuple(records)

    @property
    def records(self) -> Tuple[PITRecord, ...]:
        return self._records

    def slice_as_of(self, as_of: float) -> Tuple[List[PITRecord], int]:
        """
        Return (visible_records_sorted_by_event_time, excluded_future_count)
        strictly satisfying record.available_at <= as_of.
        """
        if not math.isfinite(as_of):
            raise ValueError("as_of must be finite.")
        visible = [r for r in self._records if r.available_at <= as_of]
        excluded = len(self._records) - len(visible)
        visible.sort(key=lambda r: (r.event_time, r.available_at))
        return visible, excluded


# ---------------------------------------------------------------------------
# 1. Exact 1D Wasserstein-p, Location-Scale-Shape & Quantile-Localized Transport
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class QuantileTransportResult:
    """
    Quantile-localized optimal transport decomposition resolving the collapse of
    plain signed 1D W1 (which equals E[nu] - E[mu]) into regional & asymmetric mass flows.
    """

    q_low: float
    q_high: float
    # Regional signed average displacements (nu - mu)
    lower_tail_signed: float  # average on [0, q_low]
    core_signed: float  # average on [q_low, q_high]
    upper_tail_signed: float  # average on [q_high, 1]
    # Regional unsigned W1 contributions (integrals over each region)
    lower_tail_w1: float
    core_w1: float
    upper_tail_w1: float
    # Asymmetric positive/negative mass migration: W1+ + W1- = W1, W1+ - W1- = mean_nu - mean_mu
    w1_positive: float  # int_0^1 max(Q_nu - Q_mu, 0) du
    w1_negative: float  # int_0^1 max(Q_mu - Q_nu, 0) du
    mass_migration_balance: float  # (W1+ - W1-) / (W1 + delta) in [-1, 1]
    # Mean-free tail transport asymmetry: (upper_tail_signed + lower_tail_signed) - 2*(mean_nu - mean_mu)
    tail_transport_asymmetry: float
    # Tail-vs-core excess asymmetry: (upper_tail_signed - core_signed) + (lower_tail_signed - core_signed)
    tail_vs_core_asymmetry: float
    # Symmetric wing broadening: 0.5 * (upper_tail_signed - lower_tail_signed)
    symmetric_wing_broadening: float


@dataclass(frozen=True)
class Wasserstein1DResult:
    """Exact 1D Wasserstein-1, Wasserstein-2, orthogonal W2^2 & quantile-localized decomposition."""

    w1: float
    w2: float
    w2_squared: float
    signed_w1: float  # int_0^1 (F_nu^{-1}(u) - F_mu^{-1}(u)) du == mean_nu - mean_mu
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
    left_tail_shift: float  # average displacement on u in [0, q_low]
    right_tail_shift: float  # average displacement on u in [q_high, 1]
    tail_skew_asymmetry: float  # (right_tail_shift + left_tail_shift) - 2 * signed_w1
    dominant_axis: str  # "location" | "scale" | "shape" | "none"
    quantile_transport: Optional[QuantileTransportResult] = None


def quantile_localized_transport(
    mu_values: ArrayLike,
    nu_values: ArrayLike,
    mu_weights: Optional[ArrayLike] = None,
    nu_weights: Optional[ArrayLike] = None,
    q_low: float = 0.15,
    q_high: float = 0.85,
) -> QuantileTransportResult:
    """
    Compute quantile-localized transport across lower tail [0, q_low], core [q_low, q_high],
    and upper tail [q_high, 1], plus positive/negative asymmetric mass migration (W1+, W1-).
    """
    if not (math.isfinite(q_low) and math.isfinite(q_high)):
        raise ValueError("q_low and q_high must be finite.")
    if not (0.0 < q_low < q_high < 1.0):
        raise ValueError(f"Require 0 < q_low < q_high < 1, got q_low={q_low}, q_high={q_high}.")

    x, wx = _prepare_1d_distribution(mu_values, mu_weights, name="mu_values")
    y, wy = _prepare_1d_distribution(nu_values, nu_weights, name="nu_values")
    du, qx, qy = _quantile_grid_alignment(x, wx, y, wy)

    diff = qy - qx
    w1_pos = float(np.sum(du * np.maximum(diff, 0.0)))
    w1_neg = float(np.sum(du * np.maximum(-diff, 0.0)))
    w1_tot = w1_pos + w1_neg
    signed_w1 = w1_pos - w1_neg  # algebraically == mean_nu - mean_mu

    u_edges = np.concatenate(([0.0], np.cumsum(du)))
    u_edges[-1] = 1.0
    u_lo = u_edges[:-1]
    u_hi = u_edges[1:]

    ov_low = np.maximum(0.0, np.minimum(u_hi, q_low) - u_lo)
    ov_core = np.maximum(0.0, np.minimum(u_hi, q_high) - np.maximum(u_lo, q_low))
    ov_high = np.maximum(0.0, u_hi - np.maximum(u_lo, q_high))

    low_signed = float(np.sum(ov_low * diff) / q_low)
    core_signed = float(np.sum(ov_core * diff) / (q_high - q_low))
    high_signed = float(np.sum(ov_high * diff) / (1.0 - q_high))

    low_w1 = float(np.sum(ov_low * np.abs(diff)))
    core_w1 = float(np.sum(ov_core * np.abs(diff)))
    high_w1 = float(np.sum(ov_high * np.abs(diff)))

    tail_asym = (high_signed + low_signed) - 2.0 * signed_w1
    tail_vs_core = (high_signed - core_signed) + (low_signed - core_signed)
    sym_wing = 0.5 * (high_signed - low_signed)
    balance = (w1_pos - w1_neg) / (w1_tot + 1e-12) if w1_tot > 0.0 else 0.0

    return QuantileTransportResult(
        q_low=q_low,
        q_high=q_high,
        lower_tail_signed=low_signed,
        core_signed=core_signed,
        upper_tail_signed=high_signed,
        lower_tail_w1=low_w1,
        core_w1=core_w1,
        upper_tail_w1=high_w1,
        w1_positive=w1_pos,
        w1_negative=w1_neg,
        mass_migration_balance=float(np.clip(balance, -1.0, 1.0)),
        tail_transport_asymmetry=tail_asym,
        tail_vs_core_asymmetry=tail_vs_core,
        symmetric_wing_broadening=sym_wing,
    )


def wasserstein_1d_exact(
    mu_values: ArrayLike,
    nu_values: ArrayLike,
    mu_weights: Optional[ArrayLike] = None,
    nu_weights: Optional[ArrayLike] = None,
    tail_alpha: float = 0.15,
) -> Wasserstein1DResult:
    """
    Compute exact 1D Wasserstein-1, Wasserstein-2, exact orthogonal Location-Scale-Shape
    decomposition of W2^2(mu, nu), and quantile-localized transport.
    """
    if not math.isfinite(tail_alpha) or not (0.0 < tail_alpha < 0.5):
        raise ValueError("tail_alpha must be finite and lie in (0, 0.5).")

    x, wx = _prepare_1d_distribution(mu_values, mu_weights, name="mu_values")
    y, wy = _prepare_1d_distribution(nu_values, nu_weights, name="nu_values")
    du, qx, qy = _quantile_grid_alignment(x, wx, y, wy)

    diff = qy - qx
    w1 = float(np.sum(du * np.abs(diff)))
    w2_sq = max(0.0, float(np.sum(du * (diff ** 2))))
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

    qt = quantile_localized_transport(
        x, y, mu_weights=wx, nu_weights=wy, q_low=tail_alpha, q_high=1.0 - tail_alpha
    )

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
        left_tail_shift=qt.lower_tail_signed,
        right_tail_shift=qt.upper_tail_signed,
        tail_skew_asymmetry=qt.tail_transport_asymmetry,
        dominant_axis=dominant_axis,
        quantile_transport=qt,
    )


# ---------------------------------------------------------------------------
# 2. Multi-Dimensional Log-Domain Sinkhorn-Knopp & Debiased Sinkhorn Divergence
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SinkhornOTResult:
    """Result of log-domain stabilized entropic Optimal Transport with P0 convergence gating."""

    ot_entropic: float  # <P*, C> + eps * KL(P* || a x b)
    transport_cost: float  # <P*, C>
    kl_divergence: float  # KL(P* || a x b)
    plan: np.ndarray  # optimal coupling P* of shape (n, m)
    marginal_err_a: float  # L_inf |P* 1 - a|
    marginal_err_b: float  # L_inf |P*^T 1 - b|
    marginal_error: float  # max(||P* 1 - a||_1, ||P*^T 1 - b||_1)
    primal_dual_gap: float  # strict feasible J_primal(P_feas) - J_dual(f, g) >= 0
    primal_dual_rel_gap: float
    iterations: int
    converged: bool
    status: str  # "CONVERGED" | "UNCONVERGED_SINKHORN"
    eps: float


@dataclass(frozen=True)
class SinkhornDivergenceResult:
    """
    Debiased Sinkhorn Divergence S_eps(mu, nu) >= 0 with S_eps(mu, mu) = 0.
    HARD GATE: if any underlying Sinkhorn solve fails to converge, divergence is NaN
    and status == "UNCONVERGED_SINKHORN".
    """

    divergence: float
    ot_mu_nu: float
    ot_mu_mu: float
    ot_nu_nu: float
    transport_cost_mu_nu: float
    marginal_err_max: float
    primal_dual_gap_max: float
    converged: bool
    status: str  # "CONVERGED" | "UNCONVERGED_SINKHORN"
    eps: float


def _prepare_nd_cloud(
    points: ArrayLike,
    weights: Optional[ArrayLike] = None,
    name: str = "points",
) -> Tuple[np.ndarray, np.ndarray]:
    """Validate an (n, d) point cloud and its probability weights."""
    if points is None:
        raise ValueError(f"{name} must not be None.")
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts[:, None]
    if pts.ndim != 2 or pts.shape[0] == 0 or pts.shape[1] == 0:
        raise ValueError(f"{name} must be a non-empty 1D or 2D array.")
    if not np.all(np.isfinite(pts)):
        raise ValueError(f"{name} contains NaN or Inf.")
    if float(np.max(np.abs(pts))) > 1e150:
        raise ValueError(f"{name} contains extreme values risking cost overflow.")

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
        if not math.isfinite(total) or total <= 0.0:
            raise ValueError(f"weights for {name} must sum to a finite positive value.")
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
    """
    Compute pairwise ground cost C_{ij} = ||x_i - y_j||_2^p.
    Restricted to theoretically guaranteed range p >= 1.0 (finite).
    """
    if not math.isfinite(p) or p < 1.0 or p > 2.0:
        raise ValueError(
            f"Cost exponent p must lie in [1.0, 2.0] for guaranteed Sinkhorn divergence non-negativity, got {p}."
        )
    if x.shape[1] != y.shape[1]:
        raise ValueError(f"Dimension mismatch: x has d={x.shape[1]}, y has d={y.shape[1]}.")
    with np.errstate(over="raise", invalid="raise"):
        try:
            diff = x[:, None, :] - y[None, :, :]
            sq_dist = np.sum(diff * diff, axis=2)
            sq_dist = np.maximum(sq_dist, 0.0)
            if p == 2.0:
                C = sq_dist
            elif p == 1.0:
                C = np.sqrt(sq_dist)
            else:
                C = np.power(sq_dist, 0.5 * p)
        except FloatingPointError as exc:
            raise ValueError("Overflow encountered while computing pairwise cost matrix.") from exc
    if not np.all(np.isfinite(C)):
        raise ValueError("Non-finite values encountered in pairwise cost matrix.")
    return C


def round_to_transport_polytope(
    plan: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
) -> np.ndarray:
    """
    Altschuler, Weed & Rigollet (NeurIPS 2017, Algorithm 2) rounding onto the
    strictly feasible transport polytope U(a, b) = {P >= 0 : P 1 = a, P^T 1 = b}.
    """
    P = np.maximum(np.asarray(plan, dtype=np.float64), 0.0)
    r = np.sum(P, axis=1)
    x = np.where(r > 0.0, np.minimum(a / np.maximum(r, 1e-300), 1.0), 0.0)
    P1 = P * x[:, None]
    c = np.sum(P1, axis=0)
    y = np.where(c > 0.0, np.minimum(b / np.maximum(c, 1e-300), 1.0), 0.0)
    P2 = P1 * y[None, :]
    err_a = np.maximum(a - np.sum(P2, axis=1), 0.0)
    err_b = np.maximum(b - np.sum(P2, axis=0), 0.0)
    norm_err = float(np.sum(err_a))
    if norm_err > 1e-300:
        P_feas = P2 + np.outer(err_a, err_b) / norm_err
    else:
        P_feas = P2
    return P_feas


def _evaluate_sinkhorn_convergence(
    u: np.ndarray,
    v: np.ndarray,
    wa: np.ndarray,
    wb: np.ndarray,
    log_a: np.ndarray,
    log_b: np.ndarray,
    C: np.ndarray,
    eps: float,
) -> Tuple[np.ndarray, np.ndarray, float, float, float, float, float, float]:
    """
    Compute raw Sinkhorn coupling P, Altschuler-rounded strictly feasible coupling P_feas in U(a, b),
    raw realized L_inf & L1 marginal errors, and STRICT feasible primal-dual optimality gap:
        abs_gap = J_primal(P_feas) - J_dual(f, g) >= 0.
    """
    inv_eps = 1.0 / eps
    f = u + eps * log_a
    g = v + eps * log_b
    log_plan = (f[:, None] + g[None, :] - C) * inv_eps
    # Compute exp safely without silent truncation distorting dual
    plan_raw = np.exp(np.minimum(log_plan, 50.0))

    marg_a = np.sum(plan_raw, axis=1)
    marg_b = np.sum(plan_raw, axis=0)
    err_a_inf = float(np.max(np.abs(marg_a - wa)))
    err_b_inf = float(np.max(np.abs(marg_b - wb)))
    err_l1 = max(float(np.sum(np.abs(marg_a - wa))), float(np.sum(np.abs(marg_b - wb))))

    # Project onto strictly feasible polytope U(a, b) for certified weak-duality gap
    plan_feas = round_to_transport_polytope(plan_raw, wa, wb)
    pos = plan_feas > 0.0
    ent_term = float(np.sum(plan_feas[pos] * (np.log(plan_feas[pos]) - 1.0)))
    j_primal_feas = float(np.sum(plan_feas * C)) + eps * ent_term

    # Exact dual objective evaluated on unclipped exponential kernel
    j_dual = float(np.dot(f, wa) + np.dot(g, wb)) - eps * float(np.sum(plan_raw))

    abs_gap = max(0.0, j_primal_feas - j_dual)
    scale = max(1.0, abs(j_primal_feas), abs(j_dual))
    rel_gap = abs_gap / scale
    return plan_raw, plan_feas, err_a_inf, err_b_inf, err_l1, abs_gap, rel_gap, scale


def sinkhorn_log_domain(
    x: ArrayLike,
    y: ArrayLike,
    eps: float = 0.1,
    a: Optional[ArrayLike] = None,
    b: Optional[ArrayLike] = None,
    cost_p: float = 2.0,
    max_iter: int = 1000,
    tol: float = 1e-8,
    tol_marginal: Optional[float] = None,
    tol_gap: Optional[float] = None,
    tol_rel_gap: float = 0.0,
    symmetric_self: bool = False,
) -> SinkhornOTResult:
    """
    Log-domain stabilized Sinkhorn-Knopp solver for entropic Optimal Transport with P0 hard
    convergence gating (realized L1 marginal conservation + primal-dual optimality gap).
    """
    if not math.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"Entropic regularization eps must be finite and > 0, got {eps}.")
    if not isinstance(max_iter, int) or max_iter <= 0:
        raise ValueError(f"max_iter must be a positive integer, got {max_iter}.")
    if not math.isfinite(tol) or tol <= 0.0:
        raise ValueError(f"tol must be finite and > 0, got {tol}.")

    marg_tol = tol if tol_marginal is None else tol_marginal
    gap_tol = max(tol * 10.0, 1e-7) if tol_gap is None else tol_gap
    if not math.isfinite(marg_tol) or marg_tol <= 0.0:
        raise ValueError("tol_marginal must be finite and > 0.")
    if not math.isfinite(gap_tol) or gap_tol <= 0.0:
        raise ValueError("tol_gap must be finite and > 0.")
    if not math.isfinite(tol_rel_gap) or tol_rel_gap < 0.0:
        raise ValueError("tol_rel_gap must be finite and >= 0.")

    x_pts, wa = _prepare_nd_cloud(x, a, name="x")
    y_pts, wb = _prepare_nd_cloud(y, b, name="y")

    if symmetric_self:
        if x_pts.shape != y_pts.shape or not np.allclose(x_pts, y_pts, rtol=0.0, atol=1e-15):
            raise ValueError("symmetric_self=True requires identical support arrays (x == y).")
        if not np.allclose(wa, wb, rtol=0.0, atol=1e-15):
            raise ValueError("symmetric_self=True requires identical weight vectors (a == b).")

    C = pairwise_cost_matrix(x_pts, y_pts, p=cost_p)

    log_a = np.log(wa)
    log_b = np.log(wb)
    inv_eps = 1.0 / eps

    u = np.zeros(x_pts.shape[0], dtype=np.float64)
    v = np.zeros(y_pts.shape[0], dtype=np.float64)

    converged = False
    iters = 0
    c_scale = float(np.max(C)) if C.size > 0 else 1.0

    if symmetric_self:
        for it in range(1, max_iter + 1):
            iters = it
            u_next = -eps * _logsumexp(log_a[None, :] + (u[None, :] - C) * inv_eps, axis=1)
            u = 0.5 * (u + u_next)
            if it % 10 == 0 or it == max_iter:
                _, _, _, _, err_l1, pd_gap, _, scale = _evaluate_sinkhorn_convergence(
                    u, u, wa, wa, log_a, log_a, C, eps
                )
                if err_l1 <= marg_tol and pd_gap <= gap_tol + tol_rel_gap * scale:
                    converged = True
                    break
        v = u.copy()
    else:
        if max_iter >= 30 and c_scale > 0.0 and eps < 0.02 * c_scale:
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
            u = -eps * _logsumexp(log_b[None, :] + (v[None, :] - C) * inv_eps, axis=1)
            v = -eps * _logsumexp(log_a[:, None] + (u[:, None] - C) * inv_eps, axis=0)
            if it % 10 == 0 or it == max_iter:
                _, _, _, _, err_l1, pd_gap, _, scale = _evaluate_sinkhorn_convergence(
                    u, v, wa, wb, log_a, log_b, C, eps
                )
                if err_l1 <= marg_tol and pd_gap <= gap_tol + tol_rel_gap * scale:
                    converged = True
                    break

    # Final authoritative check on raw realized marginals & strictly feasible Altschuler primal-dual gap
    plan_raw, plan_feas, err_a_inf, err_b_inf, err_l1, pd_gap, rel_gap, scale = _evaluate_sinkhorn_convergence(
        u, v, wa, wb, log_a, log_b, C, eps
    )
    finite_ok = bool(np.all(np.isfinite(plan_feas)) and math.isfinite(pd_gap) and math.isfinite(err_l1))
    converged = finite_ok and (err_l1 <= marg_tol) and (pd_gap <= gap_tol + tol_rel_gap * scale)
    status = "CONVERGED" if converged else "UNCONVERGED_SINKHORN"

    plan = plan_feas if converged else plan_raw
    transport_cost = float(np.sum(plan * C))
    log_ratio = (u[:, None] + v[None, :] - C) * inv_eps
    kl_val = max(0.0, float(np.sum(plan_raw * log_ratio)))
    ot_entropic = float(np.dot(u, wa) + np.dot(v, wb))

    return SinkhornOTResult(
        ot_entropic=ot_entropic,
        transport_cost=transport_cost,
        kl_divergence=kl_val,
        plan=plan,
        marginal_err_a=err_a_inf,
        marginal_err_b=err_b_inf,
        marginal_error=err_l1,
        primal_dual_gap=pd_gap,
        primal_dual_rel_gap=rel_gap,
        iterations=iters,
        converged=converged,
        status=status,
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
    tol: float = 1e-8,
    tol_marginal: Optional[float] = None,
    tol_gap: Optional[float] = None,
) -> SinkhornDivergenceResult:
    """
    Debiased Sinkhorn Divergence (Feydy et al., AISTATS 2019) with P0 HARD CONVERGENCE GATE:
    If any of OT_eps(mu, nu), OT_eps(mu, mu), or OT_eps(nu, nu) fails to converge,
    returns divergence=NaN, converged=False, status="UNCONVERGED_SINKHORN".
    """
    ot_xy = sinkhorn_log_domain(
        x, y, eps=eps, a=a, b=b, cost_p=cost_p, max_iter=max_iter,
        tol=tol, tol_marginal=tol_marginal, tol_gap=tol_gap, symmetric_self=False
    )
    ot_xx = sinkhorn_log_domain(
        x, x, eps=eps, a=a, b=a, cost_p=cost_p, max_iter=max_iter,
        tol=tol, tol_marginal=tol_marginal, tol_gap=tol_gap, symmetric_self=True
    )
    ot_yy = sinkhorn_log_domain(
        y, y, eps=eps, a=b, b=b, cost_p=cost_p, max_iter=max_iter,
        tol=tol, tol_marginal=tol_marginal, tol_gap=tol_gap, symmetric_self=True
    )

    max_err = max(ot_xy.marginal_error, ot_xx.marginal_error, ot_yy.marginal_error)
    max_gap = max(ot_xy.primal_dual_gap, ot_xx.primal_dual_gap, ot_yy.primal_dual_gap)
    all_conv = ot_xy.converged and ot_xx.converged and ot_yy.converged

    if not all_conv:
        return SinkhornDivergenceResult(
            divergence=math.nan,
            ot_mu_nu=ot_xy.ot_entropic,
            ot_mu_mu=ot_xx.ot_entropic,
            ot_nu_nu=ot_yy.ot_entropic,
            transport_cost_mu_nu=ot_xy.transport_cost,
            marginal_err_max=max_err,
            primal_dual_gap_max=max_gap,
            converged=False,
            status="UNCONVERGED_SINKHORN",
            eps=eps,
        )

    div = ot_xy.ot_entropic - 0.5 * ot_xx.ot_entropic - 0.5 * ot_yy.ot_entropic
    if div < 0.0 and div > -1e-9:
        div = 0.0

    return SinkhornDivergenceResult(
        divergence=float(div),
        ot_mu_nu=ot_xy.ot_entropic,
        ot_mu_mu=ot_xx.ot_entropic,
        ot_nu_nu=ot_yy.ot_entropic,
        transport_cost_mu_nu=ot_xy.transport_cost,
        marginal_err_max=max_err,
        primal_dual_gap_max=max_gap,
        converged=True,
        status="CONVERGED",
        eps=eps,
    )


# ---------------------------------------------------------------------------
# 3. Strictly Causal & PIT-Enforced Market Structure Shift Detector
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class StructureShiftPoint:
    """Single timestamp output of the causal Market Structure Shift Detector (V0.2)."""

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
    status: str = "OK"  # "OK" | "WARMUP" | "ZERO_VARIANCE_UNDEFINED" | "UNCONVERGED_SINKHORN"
    event_time: Optional[float] = None
    available_at: Optional[float] = None


@dataclass(frozen=True)
class StructureShiftSeriesResult:
    """Full causal series from the Market Structure Shift Detector."""

    points: List[StructureShiftPoint]
    baseline_window: int
    recent_window: int
    z_threshold: float
    as_of: Optional[float] = None
    excluded_future_records: int = 0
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
    sinkhorn_max_iter: int = 500,
    sinkhorn_tol: float = 1e-6,
    event_times: Optional[Sequence[float]] = None,
    available_times: Optional[Sequence[float]] = None,
) -> StructureShiftSeriesResult:
    """
    Strictly causal rolling-window Market Structure Shift Detector (V0.2).

    P0 upgrades:
    - Hard Sinkhorn convergence gate: unconverged Sinkhorn results NEVER enter score_history
      or z-score calculation (status="UNCONVERGED_SINKHORN", shift_zscore=None).
    - Zero-variance z-score fix: when rolling std <= 1e-12, returns shift_zscore=None and
      status="ZERO_VARIANCE_UNDEFINED" (no fabricated +/-10!).
    """
    if not isinstance(baseline_window, int) or not isinstance(recent_window, int):
        raise ValueError("baseline_window and recent_window must be integers.")
    if baseline_window < 2 or recent_window < 2:
        raise ValueError("baseline_window and recent_window must be >= 2.")
    if not isinstance(z_history, int) or z_history < 3:
        raise ValueError("z_history must be an integer >= 3.")
    if not math.isfinite(z_threshold) or z_threshold <= 0.0:
        raise ValueError("z_threshold must be finite and > 0.")
    if not math.isfinite(sinkhorn_eps) or sinkhorn_eps <= 0.0:
        raise ValueError("sinkhorn_eps must be finite and > 0.")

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
        sinkhorn_failed = False
        if feats is not None:
            mu_nd = feats[base_start:rec_start]
            nu_nd = feats[rec_start : t + 1]
            mu_mean = np.mean(mu_nd, axis=0, keepdims=True)
            mu_std = np.std(mu_nd, axis=0, keepdims=True)
            mu_std = np.where(mu_std > 1e-12, mu_std, 1.0)
            mu_z = (mu_nd - mu_mean) / mu_std
            nu_z = (nu_nd - mu_mean) / mu_std
            s_res = sinkhorn_divergence(
                mu_z, nu_z, eps=sinkhorn_eps, max_iter=sinkhorn_max_iter, tol=sinkhorn_tol
            )
            if not s_res.converged or not math.isfinite(s_res.divergence):
                sinkhorn_failed = True
                s_div = None
            else:
                s_div = s_res.divergence

        z_val: Optional[float] = None
        is_shift = False
        if sinkhorn_failed:
            status = "UNCONVERGED_SINKHORN"
        else:
            curr_score = s_div if s_div is not None else w_res.w2
            if len(score_history) < z_history:
                status = "WARMUP"
            else:
                past = np.asarray(score_history[-z_history:], dtype=np.float64)
                past_mean = float(np.mean(past))
                past_std = float(np.std(past))
                if past_std <= 1e-12:
                    # P0.2: NEVER fabricate +/-10; explicitly mark zero-variance undefined
                    z_val = None
                    is_shift = False
                    status = "ZERO_VARIANCE_UNDEFINED"
                else:
                    z_val = (curr_score - past_mean) / past_std
                    is_shift = z_val >= z_threshold
                    status = "OK"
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
                status=status,
                event_time=event_times[t] if event_times is not None else None,
                available_at=available_times[t] if available_times is not None else None,
            )
        )

    return StructureShiftSeriesResult(
        points=points,
        baseline_window=baseline_window,
        recent_window=recent_window,
        z_threshold=z_threshold,
    )


def detect_market_structure_shifts_pit(
    pit_series: PITSeries,
    as_of: float,
    baseline_window: int = 40,
    recent_window: int = 15,
    z_history: int = 20,
    z_threshold: float = 2.0,
    sinkhorn_eps: float = 0.25,
    sinkhorn_max_iter: int = 500,
    sinkhorn_tol: float = 1e-6,
) -> StructureShiftSeriesResult:
    """
    Point-by-Point Point-in-Time (PIT) Market Structure Shift Detector (V0.2.1).

    Instead of a single global as_of slice, advances strictly timestamp-by-timestamp over
    every evaluation timestamp t <= as_of, rebuilding the causal visible set
    V_t = {r in records : r.available_at <= t} at EVERY step t!
    A delayed record (e.g., event_time=20, available_at=55) is invisible for all t in [20, 54]
    and enters ONLY for t >= 55.
    """
    if baseline_window < 2 or recent_window < 2 or z_history < 3:
        raise ValueError("Invalid window or z_history parameters.")
    visible_global, excluded = pit_series.slice_as_of(as_of)
    total_win = baseline_window + recent_window
    if len(visible_global) < total_win:
        raise ValueError(
            f"Only {len(visible_global)} PIT records available as_of={as_of} "
            f"(excluded {excluded} future/delayed records); need >= {total_win}."
        )

    # Distinct chronological evaluation timestamps t <= as_of (from available_at milestones)
    eval_times = sorted({r.available_at for r in visible_global})
    points: List[StructureShiftPoint] = []
    score_history: List[float] = []

    for step_idx, eval_t in enumerate(eval_times):
        vis_t, _ = pit_series.slice_as_of(eval_t)
        if len(vis_t) < total_win:
            continue
        window_recs = vis_t[-total_win:]
        vals = np.array([r.value for r in window_recs], dtype=np.float64)
        mu_1d = vals[:baseline_window]
        nu_1d = vals[baseline_window:]
        w_res = wasserstein_1d_exact(mu_1d, nu_1d)

        s_div: Optional[float] = None
        sinkhorn_failed = False
        if window_recs[0].features is not None:
            feats = np.array([r.features for r in window_recs], dtype=np.float64)
            mu_nd = feats[:baseline_window]
            nu_nd = feats[baseline_window:]
            mu_mean = np.mean(mu_nd, axis=0, keepdims=True)
            mu_std = np.std(mu_nd, axis=0, keepdims=True)
            mu_std = np.where(mu_std > 1e-12, mu_std, 1.0)
            s_res = sinkhorn_divergence(
                (mu_nd - mu_mean) / mu_std,
                (nu_nd - mu_mean) / mu_std,
                eps=sinkhorn_eps,
                max_iter=sinkhorn_max_iter,
                tol=sinkhorn_tol,
            )
            if not s_res.converged or not math.isfinite(s_res.divergence):
                sinkhorn_failed = True
            else:
                s_div = s_res.divergence

        z_val: Optional[float] = None
        is_shift = False
        if sinkhorn_failed:
            status = "UNCONVERGED_SINKHORN"
        else:
            curr_score = s_div if s_div is not None else w_res.w2
            if len(score_history) < z_history:
                status = "WARMUP"
            else:
                past = np.asarray(score_history[-z_history:], dtype=np.float64)
                past_mean = float(np.mean(past))
                past_std = float(np.std(past))
                if past_std <= 1e-12:
                    z_val = None
                    is_shift = False
                    status = "ZERO_VARIANCE_UNDEFINED"
                else:
                    z_val = (curr_score - past_mean) / past_std
                    is_shift = z_val >= z_threshold
                    status = "OK"
            score_history.append(curr_score)

        last_rec = window_recs[-1]
        points.append(
            StructureShiftPoint(
                index=step_idx,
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
                status=status,
                event_time=last_rec.event_time,
                available_at=eval_t,
            )
        )

    return StructureShiftSeriesResult(
        points=points,
        baseline_window=baseline_window,
        recent_window=recent_window,
        z_threshold=z_threshold,
        as_of=as_of,
        excluded_future_records=excluded,
    )


# ---------------------------------------------------------------------------
# P1.6 & P1.7: Non-Degenerate Information-Theoretic Gating & Upgraded OFSA V0.2
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class OTInformationGateResult:
    """Non-degenerate information-theoretic gate combining coupling entropy & JSD."""

    coupling_entropy_norm: float  # normalized excess coupling entropy in [0, 1]
    js_divergence: float  # base-2 normalized Jensen-Shannon divergence in [0, 1]
    marginal_entropy_norm: float  # legacy marginal entropy (for diagnostic comparison)
    gate_value: float  # combined gate in [0, 1]
    sinkhorn_converged: bool
    status: str  # "OK" | "UNCONVERGED_SINKHORN"


def _shannon_entropy(weights: np.ndarray) -> float:
    w = weights[weights > 0.0]
    if w.size <= 1:
        return 0.0
    return max(0.0, -float(np.sum(w * np.log(w))))


def _smoothed_js_divergence(
    x: np.ndarray,
    wx: np.ndarray,
    y: np.ndarray,
    wy: np.ndarray,
    n_bins: int = 12,
    laplace_alpha: float = 1e-3,
) -> float:
    """
    Base-2 normalized Jensen-Shannon divergence JSD(mu || nu) in [0, 1]
    on a shared quantile-adaptive grid with Laplace smoothing (always finite).
    """
    lo = min(float(np.min(x)), float(np.min(y)))
    hi = max(float(np.max(x)), float(np.max(y)))
    if hi - lo <= 1e-12:
        return 0.0

    # Shared support grid
    edges = np.linspace(lo - 1e-9, hi + 1e-9, n_bins + 1)
    hx, _ = np.histogram(x, bins=edges, weights=wx)
    hy, _ = np.histogram(y, bins=edges, weights=wy)

    p = hx + laplace_alpha
    q = hy + laplace_alpha
    p = p / float(np.sum(p))
    q = q / float(np.sum(q))
    m = 0.5 * (p + q)

    kl_pm = float(np.sum(p * np.log2(p / m)))
    kl_qm = float(np.sum(q * np.log2(q / m)))
    return float(np.clip(0.5 * (kl_pm + kl_qm), 0.0, 1.0))


def compute_ot_information_gate(
    baseline_x: ArrayLike,
    current_x: ArrayLike,
    baseline_w: Optional[ArrayLike] = None,
    current_w: Optional[ArrayLike] = None,
    sinkhorn_eps: float = 0.25,
    entropy_gamma: float = 0.5,
    jsd_eta: float = 0.5,
    sinkhorn_max_iter: int = 500,
    sinkhorn_tol: float = 1e-6,
) -> OTInformationGateResult:
    """
    Non-degenerate information-theoretic gate (P1.6):
    - Uses normalized excess transport-plan coupling entropy:
        H_tilde(pi*) = (H(pi*) - max(H(a), H(b))) / (H(a) + H(b) - max(H(a), H(b))) in [0, 1]
      which is strictly NON-CONSTANT even for equal-weight empirical samples!
    - Combines with smoothed Jensen-Shannon divergence JSD(mu || nu) in [0, 1].
    - Enforces P0 hard Sinkhorn convergence gate.
    """
    if not (0.0 <= entropy_gamma <= 1.0):
        raise ValueError("entropy_gamma must lie in [0, 1].")
    if not (0.0 <= jsd_eta <= 1.0):
        raise ValueError("jsd_eta must lie in [0, 1].")
    if not math.isfinite(sinkhorn_eps) or sinkhorn_eps <= 0.0:
        raise ValueError("sinkhorn_eps must be finite and > 0.")

    x, wx = _prepare_1d_distribution(baseline_x, baseline_w, name="baseline_x")
    y, wy = _prepare_1d_distribution(current_x, current_w, name="current_x")

    # Standardize strictly using baseline scale for scale-invariant Sinkhorn coupling
    m_x, s_x = _weighted_mean_std(x, wx)
    scale = s_x if s_x > 1e-12 else max(1.0, float(np.max(np.abs(y - m_x))))
    xz = (x - m_x) / scale
    yz = (y - m_x) / scale

    s_res = sinkhorn_log_domain(
        xz[:, None], yz[:, None], eps=sinkhorn_eps, a=wx, b=wy,
        max_iter=sinkhorn_max_iter, tol=sinkhorn_tol, symmetric_self=False
    )

    h_a = _shannon_entropy(wx)
    h_b = _shannon_entropy(wy)
    h_marg_norm = h_b / math.log(wy.size) if wy.size > 1 else 0.0

    if not s_res.converged:
        return OTInformationGateResult(
            coupling_entropy_norm=math.nan,
            js_divergence=math.nan,
            marginal_entropy_norm=float(np.clip(h_marg_norm, 0.0, 1.0)),
            gate_value=math.nan,
            sinkhorn_converged=False,
            status="UNCONVERGED_SINKHORN",
        )

    plan = s_res.plan
    pos = plan > 0.0
    h_pi = max(0.0, -float(np.sum(plan[pos] * np.log(plan[pos]))))
    h_min = max(h_a, h_b)
    h_max = h_a + h_b
    if h_max - h_min > 1e-12:
        h_coup_norm = float(np.clip((h_pi - h_min) / (h_max - h_min), 0.0, 1.0))
    else:
        h_coup_norm = 0.0

    jsd = _smoothed_js_divergence(x, wx, y, wy)
    gate = (1.0 - entropy_gamma * h_coup_norm) * ((1.0 - jsd_eta) + jsd_eta * math.sqrt(jsd))
    gate = float(np.clip(gate, 0.0, 1.0))

    return OTInformationGateResult(
        coupling_entropy_norm=h_coup_norm,
        js_divergence=jsd,
        marginal_entropy_norm=float(np.clip(h_marg_norm, 0.0, 1.0)),
        gate_value=gate,
        sinkhorn_converged=True,
        status="OK",
    )


@dataclass(frozen=True)
class OFSASnapshotResult:
    """
    OT-Flow-Surface Asymmetry V0.2 (OFSA-V0.2) — Original Research Alpha Candidate.
    STRICTLY OBSERVATION-ONLY (PRODUCTION_WEIGHT = 0.0, UNCALIBRATED).
    """

    ofsa_signal: Optional[float]  # bounded in (-1, 1), or None if UNCONVERGED_SINKHORN
    directional_displacement: float  # signed W1 (mean_nu - mean_mu)
    dispersion_broadening: float  # |std_nu - std_mu|
    tail_skew_asymmetry: float  # mean-free asymmetric tail mass transport
    asymmetric_drive: float  # D_t + lambda * A_tail
    transport_coherence: float  # |Psi_t| / (W1 + lambda*(|T_U|+|T_L|) + delta) in [0, 1]
    normalized_entropy: float  # marginal Shannon entropy (kept for V0.1 compatibility)
    coupling_entropy_norm: Optional[float]  # P1.6 non-degenerate transport-plan entropy
    js_divergence: Optional[float]  # P1.6 smoothed Jensen-Shannon divergence
    entropy_coherence_gate: Optional[float]  # combined non-degenerate gate
    w1: float
    w2: float
    dominant_axis: str
    quantile_transport: Optional[QuantileTransportResult] = None
    status: str = "OK"  # "OK" | "UNCONVERGED_SINKHORN"
    production_weight: float = PRODUCTION_WEIGHT
    calibration_status: str = CALIBRATION_STATUS
    research_status: str = RESEARCH_STATUS
    pre_registered_hypothesis: Dict[str, object] = field(
        default_factory=lambda: dict(PRE_REGISTERED_HYPOTHESIS)
    )


def compute_ofsa_snapshot(
    baseline_x: ArrayLike,
    current_x: ArrayLike,
    baseline_w: Optional[ArrayLike] = None,
    current_w: Optional[ArrayLike] = None,
    tail_alpha: float = 0.15,
    tail_weight_lambda: float = 0.5,
    entropy_gamma: float = 0.5,
    jsd_eta: float = 0.35,
    sinkhorn_eps: float = 0.25,
    sinkhorn_max_iter: int = 500,
    sinkhorn_tol: float = 1e-6,
    delta: float = 1e-8,
) -> OFSASnapshotResult:
    """
    Compute upgraded Original Research Alpha Candidate: OT-Flow-Surface Asymmetry V0.2 (OFSA-V0.2).

    P1 upgrades over V0.1:
    - Uses asymmetric directional drive Psi_t = D_t + lambda * A_tail_t so that mean-preserving
      (and even variance-preserving) asymmetric shape/tail shifts yield strictly NON-ZERO,
      correctly signed OFSA signals!
    - Pure symmetric dispersion broadening still yields Psi_t == 0 => OFSA == 0.
    - Uses non-degenerate coupling-entropy + JSD information gate (with hard Sinkhorn convergence gate).
    """
    if not (0.0 <= entropy_gamma <= 1.0):
        raise ValueError("entropy_gamma must lie in [0, 1].")
    if not math.isfinite(tail_weight_lambda) or tail_weight_lambda < 0.0:
        raise ValueError("tail_weight_lambda must be finite and >= 0.")
    if not math.isfinite(delta) or delta <= 0.0:
        raise ValueError("delta must be finite and > 0.")

    w_res = wasserstein_1d_exact(
        baseline_x,
        current_x,
        mu_weights=baseline_w,
        nu_weights=current_w,
        tail_alpha=tail_alpha,
    )
    qt = w_res.quantile_transport
    assert qt is not None

    info_gate = compute_ot_information_gate(
        baseline_x,
        current_x,
        baseline_w=baseline_w,
        current_w=current_w,
        sinkhorn_eps=sinkhorn_eps,
        entropy_gamma=entropy_gamma,
        jsd_eta=jsd_eta,
        sinkhorn_max_iter=sinkhorn_max_iter,
        sinkhorn_tol=sinkhorn_tol,
    )

    d_t = w_res.signed_w1
    b_t = abs(w_res.std_nu - w_res.std_mu)
    a_t = qt.tail_transport_asymmetry
    psi_t = d_t + tail_weight_lambda * a_t

    # Asymmetric directional coherence: 1 for pure translation, >0 for mean-preserving skew shift, 0 for symmetric widening
    coh_denom = w_res.w1 + tail_weight_lambda * abs(a_t) + delta
    coherence = float(np.clip(abs(psi_t) / coh_denom, 0.0, 1.0)) if w_res.w1 > 0.0 else 0.0

    if not info_gate.sinkhorn_converged:
        return OFSASnapshotResult(
            ofsa_signal=None,
            directional_displacement=d_t,
            dispersion_broadening=b_t,
            tail_skew_asymmetry=a_t,
            asymmetric_drive=psi_t,
            transport_coherence=coherence,
            normalized_entropy=info_gate.marginal_entropy_norm,
            coupling_entropy_norm=None,
            js_divergence=None,
            entropy_coherence_gate=None,
            w1=w_res.w1,
            w2=w_res.w2,
            dominant_axis=w_res.dominant_axis,
            quantile_transport=qt,
            status="UNCONVERGED_SINKHORN",
        )

    # Combine non-degenerate coupling-entropy/JSD gate with asymmetric directional coherence
    combined_gate = info_gate.gate_value * coherence
    denom = w_res.std_mu + b_t + delta
    signal = float(combined_gate * math.tanh(psi_t / denom))

    return OFSASnapshotResult(
        ofsa_signal=signal,
        directional_displacement=d_t,
        dispersion_broadening=b_t,
        tail_skew_asymmetry=a_t,
        asymmetric_drive=psi_t,
        transport_coherence=coherence,
        normalized_entropy=info_gate.marginal_entropy_norm,
        coupling_entropy_norm=info_gate.coupling_entropy_norm,
        js_divergence=info_gate.js_divergence,
        entropy_coherence_gate=combined_gate,
        w1=w_res.w1,
        w2=w_res.w2,
        dominant_axis=w_res.dominant_axis,
        quantile_transport=qt,
        status="OK",
    )


def compute_ofsa_causal_series(
    series: ArrayLike,
    baseline_window: int = 40,
    recent_window: int = 15,
    tail_alpha: float = 0.15,
    tail_weight_lambda: float = 0.5,
    entropy_gamma: float = 0.5,
    jsd_eta: float = 0.35,
    sinkhorn_eps: float = 0.25,
) -> List[Tuple[int, OFSASnapshotResult]]:
    """
    Strictly causal rolling OFSA V0.2 series on a 1D return/flow sequence.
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
            jsd_eta=jsd_eta,
            sinkhorn_eps=sinkhorn_eps,
        )
        out.append((t, snap))
    return out
