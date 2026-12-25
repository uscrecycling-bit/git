"""
SQRC V3.1 — G-MATH05 V0.2 Cross-Domain Mathematical Fusion & Incremental Information Validation
===============================================================================================

Companion research module implementing:
- P1.8: Incremental information validation of OFSA vs traditional moments (delta_mean, delta_vol,
        delta_skew) via SVD residualization, partial Spearman rank IC, and rank-based Conditional
        Mutual Information I(OFSA; Y | moments) with permutation p-value.
- P2.9:  OT + Hawkes Process (ot_hawkes_flow_migration) — institutional capital-flow clustering
         and structure migration via Wasserstein shift of Hawkes-intensity-weighted marks.
- P2.10: OT + Extreme Value Theory (ot_evt_tail_structure_shift) — POT exceedances + GPD(xi, sigma)
         analytical quantile Wasserstein tail transport.
- P2.11: OT + Information Theory (ot_infotheory_nonredundant_alpha) — strictly causal rolling
         moment-orthogonalized OFSA gated by verified CMI incremental information.
- P2.12: OT + Bayesian Inference (ot_bayesian_regime_filter) — strictly causal sequential Bayesian
         regime filter P(S_t | F_t) over {CALM, DIRECTIONAL_SHIFT, TAIL_STRESS} (zero lookahead).

Governance:
- PRODUCTION_WEIGHT = 0.0, CALIBRATION_STATUS = "UNCALIBRATED", RESEARCH_STATUS = "RESEARCH_CANDIDATE_ONLY"
- SYNTHETIC_VALIDATION_ONLY / NO_HISTORICAL_BACKTEST
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from research.g_math05_optimal_transport import (
    ArrayLike,
    CALIBRATION_STATUS,
    PRODUCTION_WEIGHT,
    RESEARCH_STATUS,
    QuantileTransportResult,
    Wasserstein1DResult,
    compute_ofsa_snapshot,
    quantile_localized_transport,
    wasserstein_1d_exact,
)

VALIDATION_SCOPE: str = "SYNTHETIC_VALIDATION_ONLY"
HISTORICAL_BACKTEST_PERFORMED: bool = False


# ---------------------------------------------------------------------------
# Rank, SVD Residualization & Conditional Mutual Information Helpers
# ---------------------------------------------------------------------------
def _average_ranks(x: np.ndarray) -> np.ndarray:
    """Compute 1-based average ranks (pure NumPy, tie-safe)."""
    n = x.size
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    sx = x[order]
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sx[j + 1] == sx[i]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_r
        i = j + 1
    return ranks


def _pearson_corr(a: np.ndarray, b: np.ndarray) -> float:
    a0 = a - np.mean(a)
    b0 = b - np.mean(b)
    da = float(np.sqrt(np.sum(a0 * a0)))
    db = float(np.sqrt(np.sum(b0 * b0)))
    if da <= 1e-12 or db <= 1e-12:
        return 0.0
    return float(np.clip(np.sum(a0 * b0) / (da * db), -1.0, 1.0))


def _spearman_corr(a: np.ndarray, b: np.ndarray) -> float:
    return _pearson_corr(_average_ranks(a), _average_ranks(b))


def _svd_residualize(y: np.ndarray, Z: np.ndarray, rcond: float = 1e-10) -> np.ndarray:
    """Project y orthogonally onto the complement of [1, Z] via truncated SVD."""
    n = y.size
    X = np.column_stack([np.ones(n, dtype=np.float64), Z])
    u, s, vt = np.linalg.svd(X, full_matrices=False)
    cutoff = rcond * (float(s[0]) if s.size > 0 else 1.0)
    inv_s = np.where(s > cutoff, 1.0 / np.maximum(s, 1e-300), 0.0)
    beta = (vt.T * inv_s) @ (u.T @ y)
    return y - X @ beta


def _quantile_bin(x: np.ndarray, n_bins: int) -> np.ndarray:
    """Discretize a 1D array into n_bins rank-quantile bins in {0, ..., n_bins-1}."""
    r = _average_ranks(x)
    u = (r - 0.5) / x.size
    return np.clip((u * n_bins).astype(np.int64), 0, n_bins - 1)


def _discrete_cmi_nats(x_bin: np.ndarray, y_bin: np.ndarray, z_bin: np.ndarray) -> float:
    """
    Compute plug-in discrete Conditional Mutual Information I(X; Y | Z) in nats:
        I(X; Y | Z) = sum_z p(z) sum_{x,y} p(x,y|z) log(p(x,y|z) / (p(x|z) p(y|z)))
    """
    n = float(x_bin.size)
    if n <= 0:
        return 0.0
    cmi = 0.0
    for z_val in np.unique(z_bin):
        mask = z_bin == z_val
        nz = float(np.sum(mask))
        if nz <= 1.0:
            continue
        pz = nz / n
        xb = x_bin[mask]
        yb = y_bin[mask]
        ux = np.unique(xb)
        uy = np.unique(yb)
        for xv in ux:
            mx = xb == xv
            px = float(np.sum(mx)) / nz
            for yv in uy:
                pxy = float(np.sum(mx & (yb == yv))) / nz
                if pxy > 0.0:
                    py = float(np.sum(yb == yv)) / nz
                    cmi += pz * pxy * math.log(pxy / (px * py))
    return max(0.0, float(cmi))


def _sample_skewness(x: np.ndarray) -> float:
    m = float(np.mean(x))
    s = float(np.std(x))
    if s <= 1e-12:
        return 0.0
    return float(np.mean(((x - m) / s) ** 3))


# ---------------------------------------------------------------------------
# P1.8: Incremental Information Validation vs Traditional Moments
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class IncrementalInfoResult:
    """Incremental information evaluation of OFSA given [delta_mean, delta_vol, delta_skew]."""

    raw_rank_ic: float
    partial_rank_ic: float  # Spearman IC after SVD-residualizing both OFSA & Y on moments
    cmi_nats: float  # I(OFSA; Y | moments) in nats
    cmi_perm_pvalue: float  # permutation test p-value (within-stratum shuffling of OFSA)
    n_samples: int
    n_permutations: int
    has_incremental_info: bool
    validation_scope: str = VALIDATION_SCOPE
    historical_backtest: bool = HISTORICAL_BACKTEST_PERFORMED
    production_weight: float = PRODUCTION_WEIGHT
    calibration_status: str = CALIBRATION_STATUS


def evaluate_ofsa_incremental_info(
    ofsa_scores: ArrayLike,
    target_y: ArrayLike,
    traditional_moments: ArrayLike,
    n_bins: int = 4,
    z_bins: int = 3,
    n_permutations: int = 200,
    seed: int = 2026,
    alpha: float = 0.05,
) -> IncrementalInfoResult:
    """
    Evaluate whether OFSA carries statistically non-trivial incremental information
    about target_y beyond traditional moments [delta_mean, delta_vol, delta_skew].

    Computes:
    1. SVD-residualized partial Spearman rank IC.
    2. Rank-binned Conditional Mutual Information I(OFSA; Y | Z) with within-stratum
       permutation p-value (preserving P(OFSA|Z) and P(Y|Z) marginals!).
    """
    ofsa = np.asarray(ofsa_scores, dtype=np.float64).ravel()
    y = np.asarray(target_y, dtype=np.float64).ravel()
    M = np.asarray(traditional_moments, dtype=np.float64)
    if M.ndim == 1:
        M = M[:, None]
    if ofsa.size != y.size or M.shape[0] != ofsa.size:
        raise ValueError("ofsa_scores, target_y, and traditional_moments must share sample count.")
    if ofsa.size < 20:
        raise ValueError("Need at least 20 samples for incremental information evaluation.")
    if not (np.all(np.isfinite(ofsa)) and np.all(np.isfinite(y)) and np.all(np.isfinite(M))):
        raise ValueError("Inputs contain NaN or Inf.")
    if n_bins < 2 or z_bins < 2 or n_permutations < 20:
        raise ValueError("Invalid binning or permutation parameters.")

    raw_ic = _spearman_corr(ofsa, y)

    # Partial Spearman rank IC via SVD residualization on ranked moments
    r_ofsa = _average_ranks(ofsa)
    r_y = _average_ranks(y)
    r_M = np.column_stack([_average_ranks(M[:, j]) for j in range(M.shape[1])])
    res_ofsa = _svd_residualize(r_ofsa, r_M)
    res_y = _svd_residualize(r_y, r_M)
    partial_ic = _pearson_corr(res_ofsa, res_y)

    # Conditioning stratum Z from standardized moments' 1st principal direction
    m_std = np.std(M, axis=0, keepdims=True)
    m_std = np.where(m_std > 1e-12, m_std, 1.0)
    M_z = (M - np.mean(M, axis=0, keepdims=True)) / m_std
    u_m, _, _ = np.linalg.svd(M_z, full_matrices=False)
    z_proj = u_m[:, 0]

    x_b = _quantile_bin(ofsa, n_bins)
    y_b = _quantile_bin(y, n_bins)
    z_b = _quantile_bin(z_proj, z_bins)

    obs_cmi = _discrete_cmi_nats(x_b, y_b, z_b)

    # Within-stratum permutation test for conditional independence X _|_ Y | Z
    rng = np.random.default_rng(seed)
    ge_count = 0
    unique_z = np.unique(z_b)
    z_indices = [np.where(z_b == zv)[0] for zv in unique_z]

    for _ in range(n_permutations):
        x_perm = x_b.copy()
        for idx in z_indices:
            x_perm[idx] = rng.permutation(x_perm[idx])
        if _discrete_cmi_nats(x_perm, y_b, z_b) >= obs_cmi - 1e-12:
            ge_count += 1

    pval = (ge_count + 1.0) / (n_permutations + 1.0)
    has_inc = (pval < alpha) and (abs(partial_ic) > 0.10)

    return IncrementalInfoResult(
        raw_rank_ic=raw_ic,
        partial_rank_ic=partial_ic,
        cmi_nats=obs_cmi,
        cmi_perm_pvalue=pval,
        n_samples=int(ofsa.size),
        n_permutations=n_permutations,
        has_incremental_info=has_inc,
    )


# ---------------------------------------------------------------------------
# P2.9: OT + Hawkes Process (Institutional Capital-Flow Structure Migration)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class OTHawkesMigrationResult:
    """Wasserstein migration of Hawkes-intensity-weighted capital-flow distributions."""

    branching_ratio: float  # alpha / beta (< 1 for stationarity)
    baseline_mean_intensity: float
    recent_mean_intensity: float
    intensity_ratio: float
    mark_w1: float
    mark_w2: float
    mark_location_share: float
    mark_scale_share: float
    mark_shape_share: float
    mark_tail_asymmetry: float
    interarrival_w1: float
    interarrival_w2: float
    migration_score: float  # composite structural migration intensity
    dominant_axis: str
    production_weight: float = PRODUCTION_WEIGHT
    calibration_status: str = CALIBRATION_STATUS
    research_status: str = RESEARCH_STATUS


def ot_hawkes_flow_migration(
    event_times: ArrayLike,
    signed_marks: ArrayLike,
    split_index: int,
    mu0: float = 0.5,
    alpha: float = 0.6,
    beta: float = 1.5,
) -> OTHawkesMigrationResult:
    """
    OT + Hawkes Process (P2.9):
    1. Computes strictly causal O(n) exponential-kernel Hawkes intensity recursion:
         lambda(t_i) = mu0 + alpha * R_i,   R_i = exp(-beta * (t_i - t_{i-1})) * (1 + R_{i-1})
    2. Forms Hawkes-intensity-weighted empirical distributions of signed order marks
       and inter-arrival times in baseline [:split_index] vs recent [split_index:].
    3. Quantifies institutional capital-flow structure migration via exact W1/W2 + L-S-S decomposition.
    """
    t = np.asarray(event_times, dtype=np.float64).ravel()
    m = np.asarray(signed_marks, dtype=np.float64).ravel()
    if t.size != m.size or t.size < 6:
        raise ValueError("event_times and signed_marks must have equal length >= 6.")
    if not (np.all(np.isfinite(t)) and np.all(np.isfinite(m))):
        raise ValueError("event_times and signed_marks must be finite.")
    dt = np.diff(t)
    if np.any(dt < 0.0):
        raise ValueError("event_times must be non-decreasing (strictly causal ordering).")
    if not (math.isfinite(mu0) and math.isfinite(alpha) and math.isfinite(beta)):
        raise ValueError("Hawkes parameters must be finite.")
    if mu0 <= 0.0 or alpha < 0.0 or beta <= 0.0:
        raise ValueError("Require mu0 > 0, alpha >= 0, beta > 0.")
    branching = alpha / beta
    if branching >= 1.0:
        raise ValueError(f"Non-stationary Hawkes process: branching ratio alpha/beta={branching:.3f} >= 1.")
    if not (3 <= split_index <= t.size - 3):
        raise ValueError("split_index must leave at least 3 events in both baseline and recent windows.")

    # Strictly causal O(n) Hawkes intensity recursion
    n = t.size
    lam = np.empty(n, dtype=np.float64)
    r_val = 0.0
    lam[0] = mu0
    for i in range(1, n):
        r_val = math.exp(-beta * float(dt[i - 1])) * (1.0 + r_val)
        lam[i] = mu0 + alpha * r_val

    base_m, rec_m = m[:split_index], m[split_index:]
    base_w, rec_w = lam[:split_index], lam[split_index:]

    w_mark = wasserstein_1d_exact(base_m, rec_m, mu_weights=base_w, nu_weights=rec_w)

    # Inter-arrival distribution shift (clustering change)
    dt_base = dt[: split_index - 1]
    dt_rec = dt[split_index - 1 :]
    w_dt = wasserstein_1d_exact(dt_base, dt_rec)

    mean_lam_base = float(np.mean(base_w))
    mean_lam_rec = float(np.mean(rec_w))
    int_ratio = mean_lam_rec / max(mean_lam_base, 1e-12)

    mark_scale = max(w_mark.std_mu, 1e-8)
    dt_scale = max(w_dt.std_mu, 1e-8)
    mig_score = (w_mark.w2 / mark_scale) + 0.5 * (w_dt.w1 / dt_scale)

    return OTHawkesMigrationResult(
        branching_ratio=branching,
        baseline_mean_intensity=mean_lam_base,
        recent_mean_intensity=mean_lam_rec,
        intensity_ratio=int_ratio,
        mark_w1=w_mark.w1,
        mark_w2=w_mark.w2,
        mark_location_share=w_mark.location_share,
        mark_scale_share=w_mark.scale_share,
        mark_shape_share=w_mark.shape_share,
        mark_tail_asymmetry=w_mark.tail_skew_asymmetry,
        interarrival_w1=w_dt.w1,
        interarrival_w2=w_dt.w2,
        migration_score=float(mig_score),
        dominant_axis=w_mark.dominant_axis,
    )


# ---------------------------------------------------------------------------
# P2.10: OT + Extreme Value Theory (POT / GPD Tail Wasserstein Shift)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class OTEVTTailShiftResult:
    """Tail-risk structure shift combining POT/GPD estimation with tail-truncated Wasserstein."""

    threshold_u: float
    n_exceed_mu: int
    n_exceed_nu: int
    xi_mu: float  # baseline GPD shape parameter (tail heaviness)
    sigma_mu: float  # baseline GPD scale parameter
    xi_nu: float  # recent GPD shape parameter
    sigma_nu: float  # recent GPD scale parameter
    delta_xi: float  # xi_nu - xi_mu (positive => heavier tail)
    empirical_tail_w1: float
    empirical_tail_w2: float
    gpd_tail_w1: float
    gpd_tail_w2: float
    tail_dominant_axis: str
    production_weight: float = PRODUCTION_WEIGHT
    calibration_status: str = CALIBRATION_STATUS
    research_status: str = RESEARCH_STATUS


def _fit_gpd_pwm(exceedances: np.ndarray) -> Tuple[float, float]:
    """
    Probability-Weighted Moments (PWM, Hosking & Wallis 1987) estimator for GPD(xi, sigma)
    on strictly positive exceedances Z > 0. Clamps xi to (-0.5, 0.49) for finite variance.
    """
    z = np.sort(exceedances)
    n = z.size
    a0 = float(np.mean(z))
    if a0 <= 1e-12:
        return 0.0, 1e-12
    # Plotting positions p_i = (i + 0.35) / n (Hosking & Wallis)
    p = (np.arange(n, dtype=np.float64) + 0.35) / n
    a1 = float(np.mean(z * (1.0 - p)))
    denom = a0 - 2.0 * a1
    if abs(denom) <= 1e-12:
        return 0.0, a0
    xi = 2.0 - a0 / denom
    xi = float(np.clip(xi, -0.45, 0.49))
    sigma = max(1e-12, 2.0 * a0 * a1 / max(denom, 1e-12))
    return xi, sigma


def _gpd_quantiles(u: np.ndarray, xi: float, sigma: float) -> np.ndarray:
    if abs(xi) < 1e-7:
        return -sigma * np.log(1.0 - u)
    return (sigma / xi) * (np.power(1.0 - u, -xi) - 1.0)


def ot_evt_tail_structure_shift(
    baseline_losses: ArrayLike,
    recent_losses: ArrayLike,
    threshold_quantile: float = 0.85,
    n_gpd_grid: int = 200,
) -> OTEVTTailShiftResult:
    """
    OT + Extreme Value Theory (P2.10):
    1. Sets POT threshold u strictly from baseline_losses at threshold_quantile (causal!).
    2. Extracts positive exceedances Z = X - u | X > u for baseline and recent samples.
    3. Computes empirical tail-truncated W1/W2 AND PWM-fitted GPD(xi, sigma) analytical
       quantile-function W1/W2 + tail-index shift delta_xi.
    """
    if not (0.5 <= threshold_quantile < 0.99):
        raise ValueError("threshold_quantile must lie in [0.5, 0.99).")
    x = np.asarray(baseline_losses, dtype=np.float64).ravel()
    y = np.asarray(recent_losses, dtype=np.float64).ravel()
    if x.size < 20 or y.size < 20:
        raise ValueError("Need at least 20 observations in each window for POT/EVT.")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise ValueError("Inputs contain NaN or Inf.")

    u = float(np.quantile(x, threshold_quantile))
    exc_x = x[x > u] - u
    exc_y = y[y > u] - u
    if exc_x.size < 3 or exc_y.size < 3:
        raise ValueError(
            f"Insufficient POT exceedances above u={u:.4f} (n_mu={exc_x.size}, n_nu={exc_y.size}; need >=3)."
        )

    w_emp = wasserstein_1d_exact(exc_x, exc_y)
    xi_x, sig_x = _fit_gpd_pwm(exc_x)
    xi_y, sig_y = _fit_gpd_pwm(exc_y)

    grid = (np.arange(n_gpd_grid, dtype=np.float64) + 0.5) / n_gpd_grid
    q_x = _gpd_quantiles(grid, xi_x, sig_x)
    q_y = _gpd_quantiles(grid, xi_y, sig_y)
    w_gpd = wasserstein_1d_exact(q_x, q_y)

    return OTEVTTailShiftResult(
        threshold_u=u,
        n_exceed_mu=int(exc_x.size),
        n_exceed_nu=int(exc_y.size),
        xi_mu=xi_x,
        sigma_mu=sig_x,
        xi_nu=xi_y,
        sigma_nu=sig_y,
        delta_xi=xi_y - xi_x,
        empirical_tail_w1=w_emp.w1,
        empirical_tail_w2=w_emp.w2,
        gpd_tail_w1=w_gpd.w1,
        gpd_tail_w2=w_gpd.w2,
        tail_dominant_axis=w_emp.dominant_axis,
    )


# ---------------------------------------------------------------------------
# P2.11: OT + Information Theory (Non-Redundant Orthogonalized Alpha Candidate)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class OTNonRedundantAlphaResult:
    """Non-redundant Alpha candidate orthogonalized against traditional moments + CMI gated."""

    orthogonal_alpha: np.ndarray  # causally orthogonalized OFSA series
    raw_ofsa: np.ndarray
    incremental_info: IncrementalInfoResult
    gate_passed: bool
    status: str  # "PASS_INCREMENTAL_GATE" | "REDUNDANT_SUPPRESSED"
    production_weight: float = PRODUCTION_WEIGHT
    calibration_status: str = CALIBRATION_STATUS
    research_status: str = RESEARCH_STATUS


def ot_infotheory_nonredundant_alpha(
    ofsa_scores: ArrayLike,
    target_y: ArrayLike,
    traditional_moments: ArrayLike,
    min_cmi_nats: float = 0.01,
    alpha: float = 0.05,
    n_permutations: int = 200,
    seed: int = 2026,
) -> OTNonRedundantAlphaResult:
    """
    OT + Information Theory (P2.11):
    1. Evaluates incremental information of OFSA given traditional moments [delta_mean, delta_vol, delta_skew].
    2. Constructs strictly causal expanding-window SVD-orthogonalized OFSA residual
       (at index t >= min_fit, regression weights use ONLY indices 0..t-1!).
    3. Gates the candidate: if incremental CMI fails significance, suppresses output to 0.0.
    """
    ofsa = np.asarray(ofsa_scores, dtype=np.float64).ravel()
    y = np.asarray(target_y, dtype=np.float64).ravel()
    M = np.asarray(traditional_moments, dtype=np.float64)
    if M.ndim == 1:
        M = M[:, None]

    inc = evaluate_ofsa_incremental_info(
        ofsa, y, M, n_permutations=n_permutations, seed=seed, alpha=alpha
    )
    gate_passed = inc.has_incremental_info and (inc.cmi_nats >= min_cmi_nats)

    # Strictly causal expanding-window orthogonalization of OFSA against [1, M]
    n = ofsa.size
    orth = np.zeros(n, dtype=np.float64)
    min_fit = max(10, M.shape[1] + 4)
    for t in range(min_fit, n):
        X_past = np.column_stack([np.ones(t, dtype=np.float64), M[:t]])
        u, s, vt = np.linalg.svd(X_past, full_matrices=False)
        cutoff = 1e-10 * (float(s[0]) if s.size > 0 else 1.0)
        inv_s = np.where(s > cutoff, 1.0 / np.maximum(s, 1e-300), 0.0)
        beta = (vt.T * inv_s) @ (u.T @ ofsa[:t])
        x_cur = np.concatenate(([1.0], M[t]))
        orth[t] = float(ofsa[t] - np.dot(x_cur, beta))

    if not gate_passed:
        orth = np.zeros(n, dtype=np.float64)
        status = "REDUNDANT_SUPPRESSED"
    else:
        status = "PASS_INCREMENTAL_GATE"

    return OTNonRedundantAlphaResult(
        orthogonal_alpha=orth,
        raw_ofsa=ofsa.copy(),
        incremental_info=inc,
        gate_passed=gate_passed,
        status=status,
    )


# ---------------------------------------------------------------------------
# P2.12: OT + Bayesian Inference (Strictly Causal Market Regime Filter)
# ---------------------------------------------------------------------------
REGIME_STATES: Tuple[str, str, str] = ("CALM", "DIRECTIONAL_SHIFT", "TAIL_STRESS")


@dataclass(frozen=True)
class BayesianRegimeStep:
    """Single strictly causal filtered posterior P(S_t | F_t)."""

    index: int
    posterior: Dict[str, float]  # probabilities summing to 1.0
    map_state: str
    normalized_entropy: float  # posterior uncertainty in [0, 1]
    w2_norm: float
    location_share: float
    shape_share: float


@dataclass(frozen=True)
class OTBayesianRegimeResult:
    """Strictly causal sequential Bayesian regime filter output (zero lookahead smoothing)."""

    steps: List[BayesianRegimeStep]
    states: Tuple[str, ...] = REGIME_STATES
    production_weight: float = PRODUCTION_WEIGHT
    calibration_status: str = CALIBRATION_STATUS
    research_status: str = RESEARCH_STATUS


def ot_bayesian_regime_filter(
    series: ArrayLike,
    baseline_window: int = 40,
    recent_window: int = 15,
    transition_matrix: Optional[ArrayLike] = None,
    prior: Optional[ArrayLike] = None,
) -> OTBayesianRegimeResult:
    """
    OT + Bayesian Inference (P2.12):
    Strictly causal forward Bayesian filter over discrete market structure states
    {CALM, DIRECTIONAL_SHIFT, TAIL_STRESS}:
      p(S_t | F_{t-1}) = sum_j T_{j, S_t} p(S_{t-1}=j | F_{t-1})
      p(S_t | F_t)     propto p(o_t | S_t) * p(S_t | F_{t-1})
    where o_t = (w2 / std_mu, location_share, shape_share) is computed strictly causally.
    """
    if baseline_window < 2 or recent_window < 2:
        raise ValueError("baseline_window and recent_window must be >= 2.")
    arr = np.asarray(series, dtype=np.float64).ravel()
    total_win = baseline_window + recent_window
    if arr.size < total_win or not np.all(np.isfinite(arr)):
        raise ValueError("series must be finite and have length >= baseline_window + recent_window.")

    if transition_matrix is None:
        T = np.array([
            [0.88, 0.08, 0.04],
            [0.10, 0.82, 0.08],
            [0.08, 0.10, 0.82],
        ], dtype=np.float64)
    else:
        T = np.asarray(transition_matrix, dtype=np.float64)
        if T.shape != (3, 3) or not np.all(np.isfinite(T)) or np.any(T < 0.0):
            raise ValueError("transition_matrix must be a finite non-negative (3, 3) matrix.")
        row_sums = np.sum(T, axis=1)
        if not np.allclose(row_sums, 1.0, atol=1e-6):
            raise ValueError("transition_matrix rows must sum to 1.0.")

    if prior is None:
        post = np.array([0.70, 0.15, 0.15], dtype=np.float64)
    else:
        post = np.asarray(prior, dtype=np.float64).ravel()
        if post.size != 3 or np.any(post < 0.0) or not math.isclose(float(np.sum(post)), 1.0, abs_tol=1e-6):
            raise ValueError("prior must be a valid 3-element probability vector summing to 1.0.")

    # State-conditional Gaussian prototypes over (w2_norm, location_share, shape_share)
    # State 0: CALM (low W2)
    # State 1: DIRECTIONAL_SHIFT (high W2, high location_share)
    # State 2: TAIL_STRESS (high W2, high scale/shape distortion, low location_share)
    means = np.array([
        [0.25, 0.30, 0.20],
        [1.50, 0.75, 0.10],
        [1.50, 0.10, 0.55],
    ], dtype=np.float64)
    stds = np.array([
        [0.35, 0.35, 0.30],
        [0.80, 0.25, 0.25],
        [0.80, 0.25, 0.30],
    ], dtype=np.float64)

    steps: List[BayesianRegimeStep] = []
    log_k = math.log(3.0)

    for t in range(total_win - 1, arr.size):
        rec_start = t - recent_window + 1
        base_start = rec_start - baseline_window
        w_res = wasserstein_1d_exact(arr[base_start:rec_start], arr[rec_start : t + 1])

        w2_norm = w_res.w2 / max(w_res.std_mu, 1e-8)
        obs = np.array([min(w2_norm, 6.0), w_res.location_share, w_res.shape_share], dtype=np.float64)

        # Causal prediction step
        pred = post @ T
        pred = np.maximum(pred, 1e-15)

        # Log-likelihood per state
        log_lik = -0.5 * np.sum(((obs[None, :] - means) / stds) ** 2 + 2.0 * np.log(stds), axis=1)
        log_unnorm = np.log(pred) + log_lik
        log_unnorm -= float(np.max(log_unnorm))
        post = np.exp(log_unnorm)
        post /= float(np.sum(post))

        ent = -float(np.sum(post * np.log(np.maximum(post, 1e-300)))) / log_k
        map_idx = int(np.argmax(post))

        steps.append(
            BayesianRegimeStep(
                index=t,
                posterior={REGIME_STATES[k]: float(post[k]) for k in range(3)},
                map_state=REGIME_STATES[map_idx],
                normalized_entropy=float(np.clip(ent, 0.0, 1.0)),
                w2_norm=float(w2_norm),
                location_share=w_res.location_share,
                shape_share=w_res.shape_share,
            )
        )

    return OTBayesianRegimeResult(steps=steps)
