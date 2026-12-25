"""
SQRC V3.1 — G-MATH05 V0.2.1 Cross-Domain Mathematical Fusion & Strict Causal Incremental Validation
====================================================================================================

Upgraded V0.2.1 companion module addressing every ChatGPT Issue #283 static review item:
1. Zero-lookahead point-by-point causal CMI gating in ot_infotheory_nonredundant_alpha:
   at each timestamp t, ONLY revealed historical pairs with label_available_at <= t enter
   orthogonalization & CMI gating; warmup outputs NaN + WARMUP_INSUFFICIENT_HISTORY.
2. Full multi-dimensional conditioning (all 3 moments [delta_mean, delta_vol, delta_skew]) via
   Frenzel-Pompe (2007) KSG CMI on rank-copula transformed variables + circular block-permutation
   p-value (respecting time-series autocorrelation) + pure nonlinear signal acceptance (removed
   hard linear partial_rank_ic > 0.1 filter).
3. EVT rigor: hard refusal < 15 exceedances (warning < 30), NO silent xi clipping, explicit
   infinite_variance_risk (xi >= 0.5), infinite_mean_risk (xi >= 1.0), INVALID_FIT handling,
   and honest GPD_TRUNCATED_GRID_APPROX labeling.
4. Hawkes deterministic batch handling for simultaneous timestamps + explicit separation of
   event-averaged vs time-averaged intensity.
5. Bayesian filter explicit FIXED_UNCALIBRATED_GAUSSIAN_PROTOTYPE & overlapping-window caveats.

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
    wasserstein_1d_exact,
)

VALIDATION_SCOPE: str = "SYNTHETIC_VALIDATION_ONLY"
HISTORICAL_BACKTEST_PERFORMED: bool = False
_EULER_MASCHERONI: float = 0.5772156649015328606


# ---------------------------------------------------------------------------
# Rank-Copula, Exact Integer Digamma, Frenzel-Pompe KSG CMI & Circular Block Perm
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


def _rank_copula(x: np.ndarray) -> np.ndarray:
    """Transform 1D array to uniform rank-copula in (0, 1) with deterministic tie jitter."""
    n = x.size
    u = (_average_ranks(x) - 0.5) / n
    # Deterministic sub-1e-10 jitter prevents zero Chebyshev distance on ties
    idx = np.arange(n, dtype=np.float64)
    jitter = 1e-10 * np.sin(idx * 12.9898 + 0.5)
    return u + jitter


def _digamma_int_table(max_m: int) -> np.ndarray:
    """Exact digamma psi(m) for integers m = 1..max_m via harmonic recursion."""
    tbl = np.empty(max_m + 1, dtype=np.float64)
    tbl[0] = -np.inf
    if max_m >= 1:
        tbl[1] = -_EULER_MASCHERONI
    for m in range(2, max_m + 1):
        tbl[m] = tbl[m - 1] + 1.0 / (m - 1.0)
    return tbl


def _ksg_cmi_frenzel_pompe(
    ux: np.ndarray,
    uy: np.ndarray,
    uZ: np.ndarray,
    k: int = 5,
    psi_tbl: Optional[np.ndarray] = None,
) -> float:
    """
    Frenzel & Pompe (2007, Phys. Rev. Lett. 99, 204101) KSG Conditional Mutual Information
    estimator I(X; Y | Z) in nats on full multi-dimensional rank-copula (ux, uy, uZ):
        I(X; Y | Z) = psi(k) - (1/n) * sum_i [psi(n_xz(i)+1) + psi(n_yz(i)+1) - psi(n_z(i)+1)]
    using Chebyshev (L_inf) norm in joint space (X, Y, Z).
    """
    n = ux.size
    if n <= k + 2:
        return 0.0
    if psi_tbl is None:
        psi_tbl = _digamma_int_table(n + 2)

    dx = np.abs(ux[:, None] - ux[None, :])
    dy = np.abs(uy[:, None] - uy[None, :])
    # Multi-dimensional Chebyshev distance in Z
    dz = np.max(np.abs(uZ[:, None, :] - uZ[None, :, :]), axis=2)

    dxz = np.maximum(dx, dz)
    dyz = np.maximum(dy, dz)
    dxyz = np.maximum(dxz, dy)

    # Exclude self (diagonal) by setting to +inf
    np.fill_diagonal(dxyz, np.inf)
    # k-th nearest neighbor distance (0-indexed k-1 after partition)
    eps = np.partition(dxyz, k - 1, axis=1)[:, k - 1]
    eps_col = eps[:, None] - 1e-15

    # Count strictly closer neighbors (excluding self, whose distance is 0 < eps)
    np.fill_diagonal(dxz, np.inf)
    np.fill_diagonal(dyz, np.inf)
    np.fill_diagonal(dz, np.inf)

    n_xz = np.sum(dxz < eps_col, axis=1)
    n_yz = np.sum(dyz < eps_col, axis=1)
    n_z = np.sum(dz < eps_col, axis=1)

    cmi = psi_tbl[k] - float(np.mean(psi_tbl[n_xz + 1] + psi_tbl[n_yz + 1] - psi_tbl[n_z + 1]))
    return max(0.0, cmi)


def _circular_block_permute(arr: np.ndarray, block_size: int, rng: np.random.Generator) -> np.ndarray:
    """
    Circular block-permutation preserving short-range autocorrelation of length ~block_size
    while breaking point-by-point alignment with Y and Z.
    """
    n = arr.size
    b = max(1, min(block_size, n // 2))
    shift = int(rng.integers(0, n))
    rolled = np.roll(arr, shift)
    n_full = n // b
    rem = n % b
    blocks = [rolled[i * b : (i + 1) * b] for i in range(n_full)]
    if rem > 0:
        blocks.append(rolled[n_full * b :])
    order = rng.permutation(len(blocks))
    return np.concatenate([blocks[i] for i in order])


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
    n = y.size
    X = np.column_stack([np.ones(n, dtype=np.float64), Z])
    u, s, vt = np.linalg.svd(X, full_matrices=False)
    cutoff = rcond * (float(s[0]) if s.size > 0 else 1.0)
    inv_s = np.where(s > cutoff, 1.0 / np.maximum(s, 1e-300), 0.0)
    beta = (vt.T * inv_s) @ (u.T @ y)
    return y - X @ beta


# ---------------------------------------------------------------------------
# P1.8 (Upgraded V0.2.1): Full-3D KSG CMI & Circular Block-Permutation Gate
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class IncrementalInfoResult:
    """Incremental information evaluation of OFSA given full multi-dim moments Z."""

    raw_rank_ic: float
    partial_rank_ic: float  # linear diagnostic ONLY (NOT required for nonlinear CMI gate!)
    cmi_nats: float  # Frenzel-Pompe KSG I(OFSA; Y | Z_full) in nats
    cmi_perm_pvalue: float  # circular block-permutation p-value
    conditioning_dim: int
    block_size: int
    k_neighbors: int
    n_samples: int
    n_permutations: int
    has_incremental_info: bool
    estimator: str = "FRENZEL_POMPE_KSG_RANK_COPULA"
    permutation_method: str = "CIRCULAR_BLOCK_PERMUTATION"
    validation_scope: str = VALIDATION_SCOPE
    historical_backtest: bool = HISTORICAL_BACKTEST_PERFORMED
    production_weight: float = PRODUCTION_WEIGHT
    calibration_status: str = CALIBRATION_STATUS


def evaluate_ofsa_incremental_info(
    ofsa_scores: ArrayLike,
    target_y: ArrayLike,
    traditional_moments: ArrayLike,
    k_neighbors: int = 5,
    block_size: Optional[int] = None,
    n_permutations: int = 100,
    min_cmi_nats: float = 0.01,
    seed: int = 2026,
    alpha: float = 0.05,
) -> IncrementalInfoResult:
    """
    Evaluate incremental information of OFSA given FULL multi-dimensional traditional moments
    [delta_mean, delta_vol, delta_skew] via Frenzel-Pompe KSG CMI on rank-copula variables
    and circular block-permutation p-value.

    V0.2.1: Removed linear partial_rank_ic > 0.10 hard gate so pure NONLINEAR incremental
    signals (partial_rank_ic ~ 0, significant KSG CMI) are preserved!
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
    if k_neighbors < 2 or k_neighbors >= ofsa.size // 2:
        raise ValueError("Invalid k_neighbors.")
    if n_permutations < 20:
        raise ValueError("n_permutations must be >= 20.")

    n = ofsa.size
    blk = max(2, int(round(n ** (1.0 / 3.0)))) if block_size is None else int(block_size)
    if blk < 1 or blk >= n:
        raise ValueError("Invalid block_size.")

    raw_ic = _spearman_corr(ofsa, y)
    r_ofsa = _average_ranks(ofsa)
    r_y = _average_ranks(y)
    r_M = np.column_stack([_average_ranks(M[:, j]) for j in range(M.shape[1])])
    partial_ic = _pearson_corr(_svd_residualize(r_ofsa, r_M), _svd_residualize(r_y, r_M))

    ux = _rank_copula(ofsa)
    uy = _rank_copula(y)
    uZ = np.column_stack([_rank_copula(M[:, j]) for j in range(M.shape[1])])
    psi_tbl = _digamma_int_table(n + 2)

    obs_cmi = _ksg_cmi_frenzel_pompe(ux, uy, uZ, k=k_neighbors, psi_tbl=psi_tbl)

    rng = np.random.default_rng(seed)
    ge_count = 0
    for _ in range(n_permutations):
        ux_perm = _circular_block_permute(ux, blk, rng)
        if _ksg_cmi_frenzel_pompe(ux_perm, uy, uZ, k=k_neighbors, psi_tbl=psi_tbl) >= obs_cmi - 1e-12:
            ge_count += 1

    pval = (ge_count + 1.0) / (n_permutations + 1.0)
    # Pure CMI significance gate — accepts nonlinear incremental signals even when partial_rank_ic ~ 0!
    has_inc = (pval < alpha) and (obs_cmi >= min_cmi_nats)

    return IncrementalInfoResult(
        raw_rank_ic=raw_ic,
        partial_rank_ic=partial_ic,
        cmi_nats=obs_cmi,
        cmi_perm_pvalue=pval,
        conditioning_dim=int(M.shape[1]),
        block_size=blk,
        k_neighbors=k_neighbors,
        n_samples=int(n),
        n_permutations=n_permutations,
        has_incremental_info=has_inc,
    )


# ---------------------------------------------------------------------------
# P2.9 (Upgraded V0.2.1): OT + Hawkes (Batch Simultaneous Events + Event vs Time Avg)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class OTHawkesMigrationResult:
    """Wasserstein migration of Hawkes-intensity-weighted capital-flow distributions."""

    branching_ratio: float
    baseline_mean_intensity: float  # event-averaged lambda(t_i^-) (kept for V0.2 compat)
    recent_mean_intensity: float  # event-averaged lambda(t_i^-)
    event_avg_intensity_base: float
    event_avg_intensity_rec: float
    time_avg_intensity_base: float  # (1 / T_base) * int lambda(t) dt
    time_avg_intensity_rec: float  # (1 / T_rec) * int lambda(t) dt
    intensity_ratio: float
    simultaneous_batches_merged: int
    mark_w1: float
    mark_w2: float
    mark_location_share: float
    mark_scale_share: float
    mark_shape_share: float
    mark_tail_asymmetry: float
    interarrival_w1: float
    interarrival_w2: float
    migration_score: float
    dominant_axis: str
    simultaneous_timestamp_policy: str = "DETERMINISTIC_BATCH"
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
    OT + Hawkes Process (V0.2.1):
    - Deterministic "batch" handling for simultaneous timestamps (t_i == t_{i+1}):
      events sharing identical timestamp share pre-batch causal intensity lambda(t^-)
      and update excitation R_i jointly after the batch, avoiding arbitrary tie-order bias.
    - Explicitly separates event-averaged intensity vs analytical time-averaged intensity.
    """
    t = np.asarray(event_times, dtype=np.float64).ravel()
    m = np.asarray(signed_marks, dtype=np.float64).ravel()
    if t.size != m.size or t.size < 6:
        raise ValueError("event_times and signed_marks must have equal length >= 6.")
    if not (np.all(np.isfinite(t)) and np.all(np.isfinite(m))):
        raise ValueError("event_times and signed_marks must be finite.")
    dt_raw = np.diff(t)
    if np.any(dt_raw < 0.0):
        raise ValueError("event_times must be non-decreasing.")
    if not (math.isfinite(mu0) and math.isfinite(alpha) and math.isfinite(beta)):
        raise ValueError("Hawkes parameters must be finite.")
    if mu0 <= 0.0 or alpha < 0.0 or beta <= 0.0:
        raise ValueError("Require mu0 > 0, alpha >= 0, beta > 0.")
    branching = alpha / beta
    if branching >= 1.0:
        raise ValueError(f"Non-stationary Hawkes process: branching ratio alpha/beta={branching:.3f} >= 1.")
    if not (3 <= split_index <= t.size - 3):
        raise ValueError("split_index must leave at least 3 events in both baseline and recent windows.")

    # Deterministic batch recursion for simultaneous timestamps
    n = t.size
    lam = np.empty(n, dtype=np.float64)
    r_val = 0.0
    i = 0
    batches_merged = 0
    while i < n:
        j = i
        while j + 1 < n and t[j + 1] == t[i]:
            j += 1
        batch_size = j - i + 1
        if batch_size > 1:
            batches_merged += 1
        if i > 0:
            r_val *= math.exp(-beta * float(t[i] - t[i - 1]))
        pre_batch_lam = mu0 + alpha * r_val
        lam[i : j + 1] = pre_batch_lam
        # Joint post-batch excitation jump
        r_val += float(batch_size)
        i = j + 1

    # Analytical time-averaged intensity (1/T) * int_{t_start}^{t_end} lambda(u) du
    def _time_avg_intensity(t_win: np.ndarray, t_all: np.ndarray) -> float:
        t0, t1 = float(t_win[0]), float(t_win[-1])
        span = t1 - t0
        if span <= 1e-12:
            return float(mu0)
        # Integral of mu0 + alpha * sum_{t_k < u} exp(-beta*(u - t_k)) over [t0, t1]
        integ = mu0 * span
        past = t_all[t_all < t1]
        for tk in past:
            lo = max(t0, float(tk))
            if t1 > lo:
                integ += (alpha / beta) * (math.exp(-beta * (lo - float(tk))) - math.exp(-beta * (t1 - float(tk))))
        return float(integ / span)

    t_avg_base = _time_avg_intensity(t[:split_index], t)
    t_avg_rec = _time_avg_intensity(t[split_index:], t)

    base_m, rec_m = m[:split_index], m[split_index:]
    base_w, rec_w = lam[:split_index], lam[split_index:]
    w_mark = wasserstein_1d_exact(base_m, rec_m, mu_weights=base_w, nu_weights=rec_w)

    dt_base = dt_raw[: split_index - 1]
    dt_rec = dt_raw[split_index - 1 :]
    w_dt = wasserstein_1d_exact(dt_base, dt_rec)

    ev_avg_base = float(np.mean(base_w))
    ev_avg_rec = float(np.mean(rec_w))
    int_ratio = ev_avg_rec / max(ev_avg_base, 1e-12)

    mig_score = (w_mark.w2 / max(w_mark.std_mu, 1e-8)) + 0.5 * (w_dt.w1 / max(w_dt.std_mu, 1e-8))

    return OTHawkesMigrationResult(
        branching_ratio=branching,
        baseline_mean_intensity=ev_avg_base,
        recent_mean_intensity=ev_avg_rec,
        event_avg_intensity_base=ev_avg_base,
        event_avg_intensity_rec=ev_avg_rec,
        time_avg_intensity_base=t_avg_base,
        time_avg_intensity_rec=t_avg_rec,
        intensity_ratio=int_ratio,
        simultaneous_batches_merged=batches_merged,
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
# P2.10 (Upgraded V0.2.1): OT + EVT (Strict Exceedance Guard, No Silent Clipping)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class OTEVTTailShiftResult:
    """Tail-risk structure shift with strict EVT sample-size & infinite-moment guards."""

    threshold_u: float
    n_exceed_mu: int
    n_exceed_nu: int
    xi_mu: float
    sigma_mu: float
    xi_nu: float
    sigma_nu: float
    delta_xi: float
    empirical_tail_w1: float
    empirical_tail_w2: float
    gpd_tail_w1: float
    gpd_tail_w2: float
    tail_dominant_axis: str
    infinite_variance_risk: bool  # True if xi_mu >= 0.5 or xi_nu >= 0.5
    infinite_mean_risk: bool  # True if xi_mu >= 1.0 or xi_nu >= 1.0
    status: str  # "OK" | "INSUFFICIENT_EXCEEDANCES" | "INVALID_FIT" | "INFINITE_MOMENT_RISK"
    warning: Optional[str] = None
    gpd_wasserstein_method: str = "GPD_TRUNCATED_GRID_APPROX"
    production_weight: float = PRODUCTION_WEIGHT
    calibration_status: str = CALIBRATION_STATUS
    research_status: str = RESEARCH_STATUS


def _fit_gpd_pwm_unclipped(exceedances: np.ndarray) -> Tuple[float, float, bool]:
    """
    Unclipped Hosking & Wallis (1987) PWM estimator for GPD(xi, sigma).
    Returns (xi, sigma, is_valid_fit) WITHOUT silently clipping xi!
    """
    z = np.sort(exceedances)
    n = z.size
    a0 = float(np.mean(z))
    if not math.isfinite(a0) or a0 <= 1e-12:
        return math.nan, math.nan, False
    p = (np.arange(n, dtype=np.float64) + 0.35) / n
    a1 = float(np.mean(z * (1.0 - p)))
    denom = a0 - 2.0 * a1
    if not math.isfinite(denom) or abs(denom) <= 1e-12:
        return math.nan, math.nan, False
    xi = 2.0 - a0 / denom
    sigma = 2.0 * a0 * a1 / denom
    if not (math.isfinite(xi) and math.isfinite(sigma)) or sigma <= 0.0:
        return float(xi), float(sigma), False
    # For xi < 0, GPD has finite upper bound -sigma/xi; check support feasibility
    if xi < 0.0 and (1.0 + xi * float(z[-1]) / sigma) <= 0.0:
        return float(xi), float(sigma), False
    return float(xi), float(sigma), True


def _gpd_quantiles(u: np.ndarray, xi: float, sigma: float) -> np.ndarray:
    if abs(xi) < 1e-7:
        return -sigma * np.log(1.0 - u)
    return (sigma / xi) * (np.power(1.0 - u, -xi) - 1.0)


def ot_evt_tail_structure_shift(
    baseline_losses: ArrayLike,
    recent_losses: ArrayLike,
    threshold_quantile: float = 0.85,
    min_exceedances: int = 15,
    n_gpd_grid: int = 200,
) -> OTEVTTailShiftResult:
    """
    OT + Extreme Value Theory (V0.2.1):
    - Hard refuses GPD fitting when exceedances < min_exceedances (default 15), warning if < 30.
    - Never silently clips xi; explicitly reports infinite_variance_risk (xi >= 0.5) and
      infinite_mean_risk (xi >= 1.0), setting undefined moments' GPD Wasserstein to NaN.
    - Explicitly labels finite-grid integration as GPD_TRUNCATED_GRID_APPROX.
    """
    if not (0.5 <= threshold_quantile < 0.99):
        raise ValueError("threshold_quantile must lie in [0.5, 0.99).")
    if min_exceedances < 15:
        raise ValueError("min_exceedances must be >= 15 for statistically defensible GPD fitting.")
    x = np.asarray(baseline_losses, dtype=np.float64).ravel()
    y = np.asarray(recent_losses, dtype=np.float64).ravel()
    if x.size < 20 or y.size < 20:
        raise ValueError("Need at least 20 observations in each window for POT/EVT.")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise ValueError("Inputs contain NaN or Inf.")

    u = float(np.quantile(x, threshold_quantile))
    exc_x = x[x > u] - u
    exc_y = y[y > u] - u

    if exc_x.size < min_exceedances or exc_y.size < min_exceedances:
        emp_w1 = emp_w2 = math.nan
        dom = "none"
        if exc_x.size >= 1 and exc_y.size >= 1:
            w_e = wasserstein_1d_exact(exc_x, exc_y)
            emp_w1, emp_w2, dom = w_e.w1, w_e.w2, w_e.dominant_axis
        return OTEVTTailShiftResult(
            threshold_u=u,
            n_exceed_mu=int(exc_x.size),
            n_exceed_nu=int(exc_y.size),
            xi_mu=math.nan,
            sigma_mu=math.nan,
            xi_nu=math.nan,
            sigma_nu=math.nan,
            delta_xi=math.nan,
            empirical_tail_w1=emp_w1,
            empirical_tail_w2=emp_w2,
            gpd_tail_w1=math.nan,
            gpd_tail_w2=math.nan,
            tail_dominant_axis=dom,
            infinite_variance_risk=False,
            infinite_mean_risk=False,
            status="INSUFFICIENT_EXCEEDANCES",
            warning=f"Need >= {min_exceedances} exceedances per window; got ({exc_x.size}, {exc_y.size}).",
        )

    w_emp = wasserstein_1d_exact(exc_x, exc_y)
    xi_x, sig_x, ok_x = _fit_gpd_pwm_unclipped(exc_x)
    xi_y, sig_y, ok_y = _fit_gpd_pwm_unclipped(exc_y)

    warn = "LOW_EXCEEDANCE_SAMPLE_SIZE_LT_30" if min(exc_x.size, exc_y.size) < 30 else None

    if not (ok_x and ok_y):
        return OTEVTTailShiftResult(
            threshold_u=u,
            n_exceed_mu=int(exc_x.size),
            n_exceed_nu=int(exc_y.size),
            xi_mu=xi_x,
            sigma_mu=sig_x,
            xi_nu=xi_y,
            sigma_nu=sig_y,
            delta_xi=(xi_y - xi_x) if (math.isfinite(xi_x) and math.isfinite(xi_y)) else math.nan,
            empirical_tail_w1=w_emp.w1,
            empirical_tail_w2=w_emp.w2,
            gpd_tail_w1=math.nan,
            gpd_tail_w2=math.nan,
            tail_dominant_axis=w_emp.dominant_axis,
            infinite_variance_risk=(xi_x >= 0.5 if math.isfinite(xi_x) else False) or (xi_y >= 0.5 if math.isfinite(xi_y) else False),
            infinite_mean_risk=(xi_x >= 1.0 if math.isfinite(xi_x) else False) or (xi_y >= 1.0 if math.isfinite(xi_y) else False),
            status="INVALID_FIT",
            warning=warn or "GPD PWM fit violated positivity or support constraints.",
        )

    inf_var = (xi_x >= 0.5) or (xi_y >= 0.5)
    inf_mean = (xi_x >= 1.0) or (xi_y >= 1.0)

    if inf_mean:
        gpd_w1, gpd_w2 = math.nan, math.nan
        status = "INFINITE_MOMENT_RISK"
    else:
        grid = (np.arange(n_gpd_grid, dtype=np.float64) + 0.5) / n_gpd_grid
        q_x = _gpd_quantiles(grid, xi_x, sig_x)
        q_y = _gpd_quantiles(grid, xi_y, sig_y)
        w_gpd = wasserstein_1d_exact(q_x, q_y)
        gpd_w1 = w_gpd.w1
        gpd_w2 = math.nan if inf_var else w_gpd.w2
        status = "INFINITE_MOMENT_RISK" if inf_var else "OK"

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
        gpd_tail_w1=gpd_w1,
        gpd_tail_w2=gpd_w2,
        tail_dominant_axis=w_emp.dominant_axis,
        infinite_variance_risk=inf_var,
        infinite_mean_risk=inf_mean,
        status=status,
        warning=warn,
    )


# ---------------------------------------------------------------------------
# P2.11 (P0 CRITICAL FIX V0.2.1): Strictly Causal Point-by-Point Non-Redundant Alpha
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class OTNonRedundantAlphaResult:
    """
    Strictly causal point-by-point non-redundant Alpha candidate (ZERO LOOKAHEAD!).
    - final_alpha: np.nan during warmup, 0.0 when suppressed, float when CMI gate passes at t.
    - orthogonal_alpha: legacy view with 0.0 during warmup for backward compatibility.
    - gate_passed_series / status_series / cmi_series / pvalue_series: per-timestamp causal audit.
    """

    orthogonal_alpha: np.ndarray
    final_alpha: np.ndarray  # NaN during WARMUP_INSUFFICIENT_HISTORY
    orth_raw_series: np.ndarray
    raw_ofsa: np.ndarray
    gate_passed_series: List[bool]
    status_series: List[str]
    cmi_series: List[Optional[float]]
    pvalue_series: List[Optional[float]]
    incremental_info: Optional[IncrementalInfoResult]  # final causal step's IncrementalInfoResult
    gate_passed: bool  # final causal step's gate decision
    status: str  # final causal step's status
    label_horizon: int = 1
    warmup_min: int = 35
    production_weight: float = PRODUCTION_WEIGHT
    calibration_status: str = CALIBRATION_STATUS
    research_status: str = RESEARCH_STATUS


def ot_infotheory_nonredundant_alpha(
    ofsa_scores: ArrayLike,
    target_y: ArrayLike,
    traditional_moments: ArrayLike,
    min_cmi_nats: float = 0.01,
    alpha: float = 0.05,
    n_permutations: int = 60,
    label_horizon: int = 1,
    warmup_min: int = 35,
    eval_stride: int = 1,
    label_available_times: Optional[Sequence[float]] = None,
    eval_times: Optional[Sequence[float]] = None,
    seed: int = 2026,
) -> OTNonRedundantAlphaResult:
    """
    OT + Information Theory (V0.2.1 — ZERO LOOKAHEAD LEAKAGE!):

    At EVERY timestamp t:
      1. Identifies strictly revealed historical label set S_t = {s : label_available_at[s] <= t}
         (default s <= t - label_horizon).
      2. If |S_t| < warmup_min: outputs final_alpha[t] = NaN, status = "WARMUP_INSUFFICIENT_HISTORY".
      3. Otherwise:
         - Fits SVD orthogonalization beta_t using ONLY indices 0..t-1.
         - Evaluates full-3D Frenzel-Pompe KSG CMI + circular block-permutation gate using
           ONLY revealed pairs (ofsa[S_t], target_y[S_t], M[S_t])!
         - Zero access to any target_y[s] with label_available_at[s] > t!
    """
    ofsa = np.asarray(ofsa_scores, dtype=np.float64).ravel()
    y = np.asarray(target_y, dtype=np.float64).ravel()
    M = np.asarray(traditional_moments, dtype=np.float64)
    if M.ndim == 1:
        M = M[:, None]
    n = ofsa.size
    if y.size != n or M.shape[0] != n:
        raise ValueError("ofsa_scores, target_y, and traditional_moments must share length.")
    if not (np.all(np.isfinite(ofsa)) and np.all(np.isfinite(y)) and np.all(np.isfinite(M))):
        raise ValueError("Inputs contain NaN or Inf.")
    if label_horizon < 1:
        raise ValueError("label_horizon must be >= 1 to prevent contemporaneous label leakage.")
    if warmup_min < 20:
        raise ValueError("warmup_min must be >= 20.")
    if eval_stride < 1:
        raise ValueError("eval_stride must be >= 1.")

    if eval_times is None:
        ev_t = np.arange(n, dtype=np.float64)
    else:
        ev_t = np.asarray(eval_times, dtype=np.float64).ravel()
        if ev_t.size != n:
            raise ValueError("eval_times length must match n.")

    if label_available_times is None:
        lab_av = ev_t + float(label_horizon)
    else:
        lab_av = np.asarray(label_available_times, dtype=np.float64).ravel()
        if lab_av.size != n:
            raise ValueError("label_available_times length must match n.")

    final_alpha = np.full(n, np.nan, dtype=np.float64)
    orth_raw = np.full(n, np.nan, dtype=np.float64)
    gate_series: List[bool] = []
    status_series: List[str] = []
    cmi_series: List[Optional[float]] = []
    pval_series: List[Optional[float]] = []

    last_inc: Optional[IncrementalInfoResult] = None
    last_gate = False
    last_cmi: Optional[float] = None
    last_pval: Optional[float] = None
    last_eval_count = -1

    for t in range(n):
        # Strictly revealed historical indices: label_available_at[s] <= ev_t[t] AND s < t
        revealed_mask = (lab_av <= ev_t[t]) & (np.arange(n) < t)
        revealed_idx = np.where(revealed_mask)[0]

        if revealed_idx.size < warmup_min or t < max(10, M.shape[1] + 4):
            gate_series.append(False)
            status_series.append("WARMUP_INSUFFICIENT_HISTORY")
            cmi_series.append(None)
            pval_series.append(None)
            continue

        # Causal SVD orthogonalization using ONLY past features 0..t-1
        X_past = np.column_stack([np.ones(t, dtype=np.float64), M[:t]])
        u, s, vt = np.linalg.svd(X_past, full_matrices=False)
        cutoff = 1e-10 * (float(s[0]) if s.size > 0 else 1.0)
        inv_s = np.where(s > cutoff, 1.0 / np.maximum(s, 1e-300), 0.0)
        beta = (vt.T * inv_s) @ (u.T @ ofsa[:t])
        orth_val = float(ofsa[t] - np.dot(np.concatenate(([1.0], M[t])), beta))
        orth_raw[t] = orth_val

        # Re-evaluate causal CMI gate on revealed_idx (strictly deterministic seed per step t)
        if last_eval_count < 0 or (revealed_idx.size - last_eval_count) >= eval_stride or t == n - 1:
            inc_t = evaluate_ofsa_incremental_info(
                ofsa[revealed_idx],
                y[revealed_idx],
                M[revealed_idx],
                n_permutations=n_permutations,
                min_cmi_nats=min_cmi_nats,
                seed=seed + t,
                alpha=alpha,
            )
            last_inc = inc_t
            last_gate = inc_t.has_incremental_info
            last_cmi = inc_t.cmi_nats
            last_pval = inc_t.cmi_perm_pvalue
            last_eval_count = int(revealed_idx.size)

        gate_series.append(last_gate)
        cmi_series.append(last_cmi)
        pval_series.append(last_pval)
        if last_gate:
            final_alpha[t] = orth_val
            status_series.append("PASS_INCREMENTAL_GATE")
        else:
            final_alpha[t] = 0.0
            status_series.append("REDUNDANT_SUPPRESSED")

    orth_compat = np.where(np.isnan(final_alpha), 0.0, final_alpha)
    final_status = status_series[-1] if status_series else "WARMUP_INSUFFICIENT_HISTORY"
    final_gate = gate_series[-1] if gate_series else False

    return OTNonRedundantAlphaResult(
        orthogonal_alpha=orth_compat,
        final_alpha=final_alpha,
        orth_raw_series=orth_raw,
        raw_ofsa=ofsa.copy(),
        gate_passed_series=gate_series,
        status_series=status_series,
        cmi_series=cmi_series,
        pvalue_series=pval_series,
        incremental_info=last_inc,
        gate_passed=final_gate,
        status=final_status,
        label_horizon=label_horizon,
        warmup_min=warmup_min,
    )


# ---------------------------------------------------------------------------
# P2.12 (Upgraded V0.2.1): OT + Bayesian Regime Filter (Explicit Caveat Metadata)
# ---------------------------------------------------------------------------
REGIME_STATES: Tuple[str, str, str] = ("CALM", "DIRECTIONAL_SHIFT", "TAIL_STRESS")


@dataclass(frozen=True)
class BayesianRegimeStep:
    index: int
    posterior: Dict[str, float]
    map_state: str
    normalized_entropy: float
    w2_norm: float
    location_share: float
    shape_share: float


@dataclass(frozen=True)
class OTBayesianRegimeResult:
    steps: List[BayesianRegimeStep]
    states: Tuple[str, ...] = REGIME_STATES
    likelihood_params: str = "FIXED_UNCALIBRATED_GAUSSIAN_PROTOTYPE"
    overlapping_window_autocorrelation_caveat: bool = True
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
    """Strictly causal forward Bayesian regime filter with explicit uncalibrated-prototype caveats."""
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
        if T.shape != (3, 3) or not np.all(np.isfinite(T)) or np.any(T < 0.0) or not np.allclose(np.sum(T, axis=1), 1.0, atol=1e-6):
            raise ValueError("transition_matrix must be a valid (3, 3) row-stochastic matrix.")

    if prior is None:
        post = np.array([0.70, 0.15, 0.15], dtype=np.float64)
    else:
        post = np.asarray(prior, dtype=np.float64).ravel()
        if post.size != 3 or np.any(post < 0.0) or not math.isclose(float(np.sum(post)), 1.0, abs_tol=1e-6):
            raise ValueError("prior must be a valid 3-element probability vector.")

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

        pred = np.maximum(post @ T, 1e-15)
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
