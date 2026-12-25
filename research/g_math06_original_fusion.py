"""
SQRC V3.1 Stage 2 Task 6 — G-MATH06 V0.1: Original Cross-Domain Quantitative Mathematical Fusion.

Four genuinely coupled original cross-domain mathematical fusion algorithms (NOT naive weighted sums):
1. Hawkes + Bayesian + Option Flow (hawkes_bayesian_option_flow_fusion)
2. Stochastic Calculus (Breeden-Litzenberger) + Vol Surface + Optimal Transport (vol_surface_ot_coupling)
3. Conditional Mutual Information + Optimal Transport + Causal Nonlinear Orthogonalization (cmi_ot_nonlinear_orthogonalizer)
4. EVT + Lower-Tail Copula + Causal OT Structural Break + Exact BSM Option Crash Stress (evt_copula_regime_break)

Governance:
- PRODUCTION_WEIGHT = 0.0
- CALIBRATION_STATUS = "UNCALIBRATED"
- RESEARCH_ONLY = True
- SYNTHETIC_VALIDATION_ONLY = True
- MODULE_VERSION = "0.1.0"
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Hard Governance Constants
# ---------------------------------------------------------------------------
PRODUCTION_WEIGHT: float = 0.0
CALIBRATION_STATUS: str = "UNCALIBRATED"
RESEARCH_ONLY: bool = True
SYNTHETIC_VALIDATION_ONLY: bool = True
MODULE_VERSION: str = "0.1.0"
MODULE_ID: str = "G-MATH06"
MODULE_NAME: str = "SQRC-G-MATH06-OriginalMathFusion"

_INT64_NAT = np.iinfo(np.int64).min
_VALID_PIT_POLICIES = frozenset({"STRICT_PIT", "SYNTHETIC_NO_PIT_RESEARCH"})


# ---------------------------------------------------------------------------
# Shared Review-Proof Utilities (PIT, Finite Checks, Bijection, Digamma, MT)
# ---------------------------------------------------------------------------
def _validate_finite_array(
    arr: Any,
    name: str,
    min_len: int = 1,
    allow_2d: bool = False,
) -> np.ndarray:
    """Validate that input is a non-empty finite float64 numpy array."""
    if arr is None:
        raise ValueError(f"{name} must not be None")
    out = np.asarray(arr, dtype=np.float64)
    if allow_2d:
        if out.ndim == 1:
            out = out.reshape(-1, 1)
        elif out.ndim != 2:
            raise ValueError(f"{name} must be 1D or 2D, got {out.ndim}D")
    else:
        if out.ndim != 1:
            raise ValueError(f"{name} must be 1D, got {out.ndim}D")
    if out.shape[0] < min_len:
        raise ValueError(f"{name} length {out.shape[0]} < required minimum {min_len}")
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} contains NaN or Inf")
    return out


def _to_ns_int64(values: Any, name: str, allow_scalar: bool = False) -> np.ndarray:
    """
    Convert timestamps strictly to int64 nanoseconds without ever casting through float64.
    Explicitly rejects NaT, None, NaN, Inf, booleans, and non-integral floats.
    """
    if values is None:
        raise ValueError(f"{name} must not be None")

    if allow_scalar and np.ndim(values) == 0:
        arr_in = np.asarray([values])
    else:
        arr_in = np.asarray(values)
        if arr_in.ndim != 1:
            raise ValueError(f"{name} must be 1D, got {arr_in.ndim}D")
        if arr_in.size == 0:
            raise ValueError(f"{name} must not be empty")

    if arr_in.dtype == np.bool_:
        raise ValueError(f"{name} cannot be boolean")

    if np.issubdtype(arr_in.dtype, np.datetime64):
        if np.any(np.isnat(arr_in)):
            raise ValueError(f"{name} contains NaT")
        ns = arr_in.astype("datetime64[ns]").view(np.int64)
        if np.any(ns == _INT64_NAT):
            raise ValueError(f"{name} contains NaT sentinel")
        return ns

    if np.issubdtype(arr_in.dtype, np.floating):
        raise ValueError(
            f"{name} must be integer int64 nanoseconds or datetime64, not floating-point ({arr_in.dtype})"
        )

    if np.issubdtype(arr_in.dtype, np.integer):
        ns = arr_in.astype(np.int64, copy=True)
        if np.any(ns == _INT64_NAT):
            raise ValueError(f"{name} contains int64 NaT sentinel ({_INT64_NAT})")
        return ns

    out = np.empty(arr_in.shape[0], dtype=np.int64)
    for i, elem in enumerate(arr_in):
        if elem is None or isinstance(elem, bool):
            raise ValueError(f"{name}[{i}] is invalid ({elem!r})")
        if isinstance(elem, (float, np.floating)):
            raise ValueError(f"{name}[{i}] cannot be float ({elem!r})")
        if isinstance(elem, np.datetime64):
            if np.isnat(elem):
                raise ValueError(f"{name}[{i}] is NaT")
            val = int(elem.astype("datetime64[ns]").view(np.int64))
        elif isinstance(elem, (int, np.integer)):
            val = int(elem)
        elif isinstance(elem, str):
            dt = np.datetime64(elem, "ns")
            if np.isnat(dt):
                raise ValueError(f"{name}[{i}] parsed to NaT")
            val = int(dt.view(np.int64))
        else:
            raise ValueError(f"{name}[{i}] unsupported timestamp type {type(elem).__name__}")
        if val == _INT64_NAT:
            raise ValueError(f"{name}[{i}] equals int64 NaT sentinel")
        out[i] = val
    return out


@dataclass(frozen=True)
class PITValidationResult:
    pit_policy: str
    pit_verified: bool
    formal_admission_eligible: bool
    n_observations: int
    n_violations: int
    violation_reasons: Tuple[str, ...]
    as_of_ns: Optional[int] = None
    train_cutoff_ns: Optional[int] = None


def validate_pit_streams(
    n_obs: int,
    pit_policy: str,
    event_time: Any = None,
    available_streams: Optional[Dict[str, Any]] = None,
    as_of: Any = None,
    label_available_at: Any = None,
    train_cutoff: Any = None,
    require_monotonic_event_time: bool = False,
) -> PITValidationResult:
    """
    Fail-closed Point-in-Time (PIT) validator using exact int64 nanoseconds.

    Guards:
    - Invalid pit_policy raises ValueError (fail-closed).
    - Partial PIT arguments raise ValueError (fail-closed; never silently skipped).
    - Under STRICT_PIT: all required timestamps must be provided and satisfy
      event_time <= available_at <= as_of (and label_available_at <= train_cutoff <= as_of when applicable).
    - Under SYNTHETIC_NO_PIT_RESEARCH: all PIT timestamps must be None; sets
      pit_verified=False and formal_admission_eligible=False.
    """
    if pit_policy not in _VALID_PIT_POLICIES:
        raise ValueError(
            f"Invalid pit_policy={pit_policy!r}; must be one of {sorted(_VALID_PIT_POLICIES)}"
        )

    streams = available_streams or {}
    provided_flags = [
        event_time is not None,
        as_of is not None,
        label_available_at is not None,
        train_cutoff is not None,
    ] + [v is not None for v in streams.values()]

    if pit_policy == "SYNTHETIC_NO_PIT_RESEARCH":
        if any(provided_flags):
            raise ValueError(
                "Partial or unexpected PIT arguments supplied under SYNTHETIC_NO_PIT_RESEARCH; "
                "use pit_policy='STRICT_PIT' with complete timestamps (fail-closed)."
            )
        return PITValidationResult(
            pit_policy=pit_policy,
            pit_verified=False,
            formal_admission_eligible=False,
            n_observations=n_obs,
            n_violations=0,
            violation_reasons=(),
        )

    missing: List[str] = []
    if event_time is None:
        missing.append("event_time")
    if as_of is None:
        missing.append("as_of")
    for s_name, s_val in streams.items():
        if s_val is None:
            missing.append(s_name)
    if (label_available_at is None) != (train_cutoff is None):
        if label_available_at is None:
            missing.append("label_available_at")
        if train_cutoff is None:
            missing.append("train_cutoff")
    if missing:
        raise ValueError(
            f"STRICT_PIT missing required timestamp arguments (fail-closed): {missing}"
        )

    ev_ns = _to_ns_int64(event_time, "event_time")
    if ev_ns.shape[0] != n_obs:
        raise ValueError(f"event_time length {ev_ns.shape[0]} != n_obs {n_obs}")
    as_of_ns = int(_to_ns_int64(as_of, "as_of", allow_scalar=True)[0])

    reasons: List[str] = []
    n_viol = 0

    if require_monotonic_event_time and n_obs > 1:
        diffs = np.diff(ev_ns)
        if np.any(diffs < 0):
            bad = int(np.sum(diffs < 0))
            n_viol += bad
            reasons.append(f"non_monotonic_event_time({bad})")

    future_ev = int(np.sum(ev_ns > as_of_ns))
    if future_ev > 0:
        n_viol += future_ev
        reasons.append(f"event_time_after_as_of({future_ev})")

    for s_name, s_val in streams.items():
        av_ns = _to_ns_int64(s_val, s_name)
        if av_ns.shape[0] != n_obs:
            raise ValueError(f"{s_name} length {av_ns.shape[0]} != n_obs {n_obs}")
        before_ev = int(np.sum(av_ns < ev_ns))
        if before_ev > 0:
            n_viol += before_ev
            reasons.append(f"{s_name}_before_event_time({before_ev})")
        after_as_of = int(np.sum(av_ns > as_of_ns))
        if after_as_of > 0:
            n_viol += after_as_of
            reasons.append(f"{s_name}_after_as_of({after_as_of})")

    tc_ns: Optional[int] = None
    if label_available_at is not None and train_cutoff is not None:
        lbl_ns = _to_ns_int64(label_available_at, "label_available_at")
        if lbl_ns.shape[0] != n_obs:
            raise ValueError(f"label_available_at length {lbl_ns.shape[0]} != n_obs {n_obs}")
        tc_ns = int(_to_ns_int64(train_cutoff, "train_cutoff", allow_scalar=True)[0])
        if tc_ns > as_of_ns:
            n_viol += 1
            reasons.append("train_cutoff_after_as_of")
        lbl_before_ev = int(np.sum(lbl_ns < ev_ns))
        if lbl_before_ev > 0:
            n_viol += lbl_before_ev
            reasons.append(f"label_available_before_event_time({lbl_before_ev})")

    verified = n_viol == 0
    return PITValidationResult(
        pit_policy=pit_policy,
        pit_verified=verified,
        formal_admission_eligible=verified,
        n_observations=n_obs,
        n_violations=n_viol,
        violation_reasons=tuple(reasons),
        as_of_ns=as_of_ns,
        train_cutoff_ns=tc_ns,
    )


def circular_block_permutation_indices(
    n: int,
    block_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Generate a STRICTLY BIJECTIVE block-permuted index array of length n.

    Partitions {0..n-1} into q = n // b equal-length full blocks of length b plus,
    when r = n % b > 0, one independent tail block of length r. Full blocks are
    randomly permuted and the tail block is placed at a random boundary position
    without ever swapping lengths with a full block. Asserts exact bijection.
    """
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    if block_size < 1:
        raise ValueError(f"block_size must be >= 1, got {block_size}")
    b = min(block_size, n)
    q, r = divmod(n, b)

    full_blocks = [np.arange(i * b, (i + 1) * b, dtype=np.int64) for i in range(q)]
    perm = rng.permutation(q)
    ordered_blocks: List[np.ndarray] = [full_blocks[int(p)] for p in perm]

    if r > 0:
        tail_block = np.arange(q * b, n, dtype=np.int64)
        insert_pos = int(rng.integers(0, q + 1))
        ordered_blocks.insert(insert_pos, tail_block)
        idx = np.concatenate(ordered_blocks)
    else:
        idx = np.concatenate(ordered_blocks)
        shift = int(rng.integers(0, n))
        idx = np.roll(idx, shift)

    if idx.shape[0] != n or not np.array_equal(np.sort(idx), np.arange(n, dtype=np.int64)):
        raise RuntimeError(f"Bijection assertion failed for n={n}, block_size={block_size}")
    return idx


def _digamma(x: float) -> float:
    """Accurate digamma psi(x) for x > 0 (error < 1e-12)."""
    if x <= 0.0:
        raise ValueError(f"digamma requires x > 0, got {x}")
    result = 0.0
    while x < 8.0:
        result -= 1.0 / x
        x += 1.0
    inv = 1.0 / x
    inv2 = inv * inv
    result += (
        math.log(x)
        - 0.5 * inv
        - inv2 * (1.0 / 12.0 - inv2 * (1.0 / 120.0 - inv2 * (1.0 / 252.0 - inv2 / 240.0)))
    )
    return result


def _digamma_vec(arr: np.ndarray) -> np.ndarray:
    """Vectorized digamma for positive float64 arrays."""
    x = np.asarray(arr, dtype=np.float64).copy()
    if np.any(x <= 0.0):
        raise ValueError("digamma_vec requires strictly positive inputs")
    res = np.zeros_like(x)
    while True:
        mask = x < 8.0
        if not np.any(mask):
            break
        res[mask] -= 1.0 / x[mask]
        x[mask] += 1.0
    inv = 1.0 / x
    inv2 = inv * inv
    res += (
        np.log(x)
        - 0.5 * inv
        - inv2 * (1.0 / 12.0 - inv2 * (1.0 / 120.0 - inv2 * (1.0 / 252.0 - inv2 / 240.0)))
    )
    return res


def _rank_copula_transform(x: np.ndarray) -> np.ndarray:
    """Transform 1D or 2D array column-wise to mid-rank uniform pseudo-observations in (0, 1)."""
    arr = np.asarray(x, dtype=np.float64)
    is_1d = arr.ndim == 1
    if is_1d:
        arr = arr.reshape(-1, 1)
    n, d = arr.shape
    out = np.empty((n, d), dtype=np.float64)
    for col in range(d):
        v = arr[:, col]
        order = np.argsort(v, kind="mergesort")
        sorted_v = v[order]
        ranks = np.empty(n, dtype=np.float64)
        i = 0
        while i < n:
            j = i + 1
            while j < n and sorted_v[j] == sorted_v[i]:
                j += 1
            mid_rank = 0.5 * (i + j - 1) + 1.0
            ranks[order[i:j]] = mid_rank
            i = j
        out[:, col] = ranks / (n + 1.0)
    return out[:, 0] if is_1d else out


def holm_bonferroni_adjust(p_values: Sequence[float]) -> np.ndarray:
    """Exact Holm-Bonferroni step-down adjusted p-values (FWER control)."""
    p = _validate_finite_array(p_values, "p_values", min_len=1)
    if np.any((p < 0.0) | (p > 1.0)):
        raise ValueError("p_values must lie in [0, 1]")
    m = p.shape[0]
    order = np.argsort(p, kind="mergesort")
    adj_sorted = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank_idx in range(m):
        val = (m - rank_idx) * p[order[rank_idx]]
        running_max = max(running_max, val)
        adj_sorted[rank_idx] = min(1.0, running_max)
    adj = np.empty(m, dtype=np.float64)
    adj[order] = adj_sorted
    return adj


def benjamini_yekutieli_adjust(p_values: Sequence[float]) -> np.ndarray:
    """Exact Benjamini-Yekutieli step-up adjusted p-values (FDR control under arbitrary dependence)."""
    p = _validate_finite_array(p_values, "p_values", min_len=1)
    if np.any((p < 0.0) | (p > 1.0)):
        raise ValueError("p_values must lie in [0, 1]")
    m = p.shape[0]
    harmonic = float(np.sum(1.0 / np.arange(1, m + 1, dtype=np.float64)))
    order = np.argsort(p, kind="mergesort")
    adj_sorted = np.empty(m, dtype=np.float64)
    running_min = 1.0
    for rank_idx in range(m - 1, -1, -1):
        val = (m * harmonic / (rank_idx + 1)) * p[order[rank_idx]]
        running_min = min(running_min, val)
        adj_sorted[rank_idx] = min(1.0, running_min)
    adj = np.empty(m, dtype=np.float64)
    adj[order] = adj_sorted
    return adj


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def bsm_price_and_greeks(
    spot: float,
    strike: float,
    time_to_expiry: float,
    rate: float,
    vol: float,
    option_type: str = "call",
) -> Dict[str, float]:
    """Exact European Black-Scholes-Merton price, delta, gamma, vega."""
    if not all(math.isfinite(v) for v in (spot, strike, time_to_expiry, rate, vol)):
        raise ValueError("BSM inputs must be finite")
    if spot <= 0.0 or strike <= 0.0 or time_to_expiry <= 0.0 or vol <= 0.0:
        raise ValueError("BSM requires spot > 0, strike > 0, T > 0, vol > 0")
    otype = option_type.lower()
    if otype not in ("call", "put"):
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")

    sqrt_t = math.sqrt(time_to_expiry)
    d1 = (math.log(spot / strike) + (rate + 0.5 * vol * vol) * time_to_expiry) / (vol * sqrt_t)
    d2 = d1 - vol * sqrt_t
    disc = math.exp(-rate * time_to_expiry)
    pdf_d1 = _norm_pdf(d1)
    if otype == "call":
        price = spot * _norm_cdf(d1) - strike * disc * _norm_cdf(d2)
        delta = _norm_cdf(d1)
    else:
        price = strike * disc * _norm_cdf(-d2) - spot * _norm_cdf(-d1)
        delta = _norm_cdf(d1) - 1.0
    gamma = pdf_d1 / (spot * vol * sqrt_t)
    vega = spot * pdf_d1 * sqrt_t
    return {"price": price, "delta": delta, "gamma": gamma, "vega": vega}


# ===========================================================================
# DIRECTION 1: Hawkes + Bayesian + Option Flow Fusion
# ===========================================================================
REGIME_NAMES: Tuple[str, ...] = (
    "STEALTH_ACCUMULATION",
    "DISTRIBUTION",
    "HEDGING",
    "NOISE_NEUTRAL",
)


@dataclass(frozen=True)
class HawkesBayesianOptionFlowResult:
    status: str
    pit_result: PITValidationResult
    likelihood_type: str
    calibration_status: str
    production_weight: float
    map_regime: str
    regime_posteriors: Dict[str, float]
    posterior_entropy: float
    normalized_entropy: float
    event_averaged_intensity_plus: float
    event_averaged_intensity_minus: float
    time_averaged_intensity_plus: float
    time_averaged_intensity_minus: float
    final_intensity_plus: float
    final_intensity_minus: float
    branching_spectral_radius: float
    known_net_flow_usd: float
    unknown_notional_usd: float
    lower_net_flow_usd: float
    upper_net_flow_usd: float
    lower_hawkes_imbalance: float
    upper_hawkes_imbalance: float
    naive_signed_volume_ratio: float
    order_splitting_burst_score: float
    n_events: int
    n_unique_batches: int
    n_unknown_direction: int


def _multivariate_normal_logpdf(x: np.ndarray, mean: np.ndarray, cov_diag: np.ndarray) -> float:
    """Exact normalized diagonal multivariate Gaussian log-density."""
    d = x.shape[0]
    diff = x - mean
    log_det = float(np.sum(np.log(cov_diag)))
    quad = float(np.sum((diff * diff) / cov_diag))
    return -0.5 * (d * math.log(2.0 * math.pi) + log_det + quad)


def _compute_bivariate_hawkes_batches(
    batch_times_sec: np.ndarray,
    batch_marks_plus: np.ndarray,
    batch_marks_minus: np.ndarray,
    mu_plus: float,
    mu_minus: float,
    alpha: np.ndarray,
    beta: float,
) -> Dict[str, Any]:
    """
    Deterministic batch marked bivariate Hawkes recursion.
    Simultaneous events at t_k observe pre-batch intensity lambda(t_k^-) and update
    state collectively via batch-summed marks (permutation-invariant).
    Also computes exact analytical time-averaged intensity over [t_0, t_end].
    """
    n_b = batch_times_sec.shape[0]
    lam_plus = np.empty(n_b, dtype=np.float64)
    lam_minus = np.empty(n_b, dtype=np.float64)

    r_plus = 0.0
    r_minus = 0.0
    for k in range(n_b):
        if k > 0:
            dt = float(batch_times_sec[k] - batch_times_sec[k - 1])
            decay = math.exp(-beta * dt)
            r_plus *= decay
            r_minus *= decay
        lam_plus[k] = mu_plus + alpha[0, 0] * r_plus + alpha[0, 1] * r_minus
        lam_minus[k] = mu_minus + alpha[1, 0] * r_plus + alpha[1, 1] * r_minus
        r_plus += float(batch_marks_plus[k])
        r_minus += float(batch_marks_minus[k])

    horizon = max(float(batch_times_sec[-1] - batch_times_sec[0]), 1.0)
    t_end = float(batch_times_sec[-1])
    int_r_plus = 0.0
    int_r_minus = 0.0
    for k in range(n_b):
        rem = t_end - float(batch_times_sec[k])
        factor = (1.0 - math.exp(-beta * rem)) / beta
        int_r_plus += float(batch_marks_plus[k]) * factor
        int_r_minus += float(batch_marks_minus[k]) * factor

    time_avg_plus = mu_plus + (alpha[0, 0] * int_r_plus + alpha[0, 1] * int_r_minus) / horizon
    time_avg_minus = mu_minus + (alpha[1, 0] * int_r_plus + alpha[1, 1] * int_r_minus) / horizon

    return {
        "lam_plus": lam_plus,
        "lam_minus": lam_minus,
        "event_avg_plus": float(np.mean(lam_plus)),
        "event_avg_minus": float(np.mean(lam_minus)),
        "time_avg_plus": float(time_avg_plus),
        "time_avg_minus": float(time_avg_minus),
        "final_plus": float(mu_plus + alpha[0, 0] * r_plus + alpha[0, 1] * r_minus),
        "final_minus": float(mu_minus + alpha[1, 0] * r_plus + alpha[1, 1] * r_minus),
    }


def hawkes_bayesian_option_flow_fusion(
    event_time_ns: Any,
    notional_usd: Sequence[float],
    direction: Sequence[int],
    oi_delta: Sequence[float],
    spot_return: Sequence[float],
    iv_change: Sequence[float],
    *,
    available_at_ns: Any = None,
    as_of_ns: Any = None,
    pit_policy: str = "STRICT_PIT",
    mu_plus: float = 0.08,
    mu_minus: float = 0.08,
    alpha_self: float = 0.45,
    alpha_cross: float = 0.12,
    beta: float = 0.85,
    mark_scale_usd: float = 50_000.0,
) -> HawkesBayesianOptionFlowResult:
    """
    Direction 1: Marked Bivariate Hawkes + Exact Normalized Bayesian Regime Filter + Option Flow.

    - Deterministic batch handling for simultaneous timestamps (permutation-invariant < 1e-12).
    - Explicit separation of event-averaged vs time-averaged intensities.
    - Explicit handling of UNKNOWN trade direction (direction == 0) via exact credible bounds.
    - Strict int64 nanosecond PIT validation (available_at <= as_of, rejecting NaT/NaN/Inf).
    """
    notional = _validate_finite_array(notional_usd, "notional_usd", min_len=3)
    if np.any(notional <= 0.0):
        raise ValueError("notional_usd must be strictly positive")
    n = notional.shape[0]
    dir_arr = np.asarray(direction)
    if dir_arr.ndim != 1 or dir_arr.shape[0] != n:
        raise ValueError("direction must be 1D with same length as notional_usd")
    if not np.all(np.isin(dir_arr, (-1, 0, 1))):
        raise ValueError("direction elements must be in {-1, 0, +1} (0 = UNKNOWN)")
    dir_int = dir_arr.astype(np.int64)

    oi_d = _validate_finite_array(oi_delta, "oi_delta", min_len=n)
    sp_r = _validate_finite_array(spot_return, "spot_return", min_len=n)
    iv_c = _validate_finite_array(iv_change, "iv_change", min_len=n)
    if oi_d.shape[0] != n or sp_r.shape[0] != n or iv_c.shape[0] != n:
        raise ValueError("All flow feature arrays must have identical length")

    if mu_plus <= 0 or mu_minus <= 0 or beta <= 0 or alpha_self < 0 or alpha_cross < 0 or mark_scale_usd <= 0:
        raise ValueError("Hawkes parameters must be positive (alpha >= 0)")

    ev_ns_raw = _to_ns_int64(event_time_ns, "event_time_ns")
    if ev_ns_raw.shape[0] != n:
        raise ValueError(f"event_time_ns length {ev_ns_raw.shape[0]} != {n}")

    pit_res = validate_pit_streams(
        n_obs=n,
        pit_policy=pit_policy,
        event_time=ev_ns_raw if pit_policy == "STRICT_PIT" else None,
        available_streams={"available_at_ns": available_at_ns} if pit_policy == "STRICT_PIT" else None,
        as_of=as_of_ns if pit_policy == "STRICT_PIT" else None,
    )
    if pit_policy == "STRICT_PIT" and not pit_res.pit_verified:
        return HawkesBayesianOptionFlowResult(
            status="PIT_LEAKAGE_REJECTED",
            pit_result=pit_res,
            likelihood_type="EXACT_NORMALIZED_GAUSSIAN_OBSERVATION_LIKELIHOOD",
            calibration_status=CALIBRATION_STATUS,
            production_weight=PRODUCTION_WEIGHT,
            map_regime="REFUSED_PIT_VIOLATION",
            regime_posteriors={r: float("nan") for r in REGIME_NAMES},
            posterior_entropy=float("nan"),
            normalized_entropy=float("nan"),
            event_averaged_intensity_plus=float("nan"),
            event_averaged_intensity_minus=float("nan"),
            time_averaged_intensity_plus=float("nan"),
            time_averaged_intensity_minus=float("nan"),
            final_intensity_plus=float("nan"),
            final_intensity_minus=float("nan"),
            branching_spectral_radius=float("nan"),
            known_net_flow_usd=float("nan"),
            unknown_notional_usd=float("nan"),
            lower_net_flow_usd=float("nan"),
            upper_net_flow_usd=float("nan"),
            lower_hawkes_imbalance=float("nan"),
            upper_hawkes_imbalance=float("nan"),
            naive_signed_volume_ratio=float("nan"),
            order_splitting_burst_score=float("nan"),
            n_events=n,
            n_unique_batches=0,
            n_unknown_direction=int(np.sum(dir_int == 0)),
        )

    unique_t, inv_idx = np.unique(ev_ns_raw, return_inverse=True)
    n_batches = unique_t.shape[0]
    batch_times_sec = (unique_t - unique_t[0]).astype(np.float64) / 1e9

    marks = np.log1p(notional / mark_scale_usd)

    m_plus_obs = np.zeros(n_batches, dtype=np.float64)
    m_minus_obs = np.zeros(n_batches, dtype=np.float64)
    m_unk = np.zeros(n_batches, dtype=np.float64)
    b_oi = np.zeros(n_batches, dtype=np.float64)
    b_spot = np.zeros(n_batches, dtype=np.float64)
    b_iv = np.zeros(n_batches, dtype=np.float64)

    for b_idx in range(n_batches):
        mask = inv_idx == b_idx
        p_vals = sorted(float(x) for x in marks[mask & (dir_int == 1)])
        m_vals = sorted(float(x) for x in marks[mask & (dir_int == -1)])
        u_vals = sorted(float(x) for x in marks[mask & (dir_int == 0)])
        m_plus_obs[b_idx] = math.fsum(p_vals)
        m_minus_obs[b_idx] = math.fsum(m_vals)
        m_unk[b_idx] = math.fsum(u_vals)
        b_oi[b_idx] = math.fsum(sorted(float(x) for x in oi_d[mask]))
        b_spot[b_idx] = math.fsum(sorted(float(x) for x in sp_r[mask])) / float(np.sum(mask))
        b_iv[b_idx] = math.fsum(sorted(float(x) for x in iv_c[mask])) / float(np.sum(mask))

    alpha = np.array([[alpha_self, alpha_cross], [alpha_cross, alpha_self]], dtype=np.float64)
    mean_mark = float(np.mean(marks))
    branching_mat = (alpha / beta) * mean_mark
    spectral_radius = float(np.max(np.abs(np.linalg.eigvals(branching_mat))))

    hk_obs = _compute_bivariate_hawkes_batches(
        batch_times_sec, m_plus_obs, m_minus_obs, mu_plus, mu_minus, alpha, beta
    )
    hk_upper = _compute_bivariate_hawkes_batches(
        batch_times_sec, m_plus_obs + m_unk, m_minus_obs, mu_plus, mu_minus, alpha, beta
    )
    hk_lower = _compute_bivariate_hawkes_batches(
        batch_times_sec, m_plus_obs, m_minus_obs + m_unk, mu_plus, mu_minus, alpha, beta
    )

    known_net = math.fsum(sorted(float(x) for x in (notional * dir_int)))
    unk_notional = math.fsum(sorted(float(x) for x in notional[dir_int == 0]))
    lower_net = known_net - unk_notional
    upper_net = known_net + unk_notional

    upper_imb = (hk_upper["time_avg_plus"] - hk_upper["time_avg_minus"]) / max(
        hk_upper["time_avg_plus"] + hk_upper["time_avg_minus"], 1e-12
    )
    lower_imb = (hk_lower["time_avg_plus"] - hk_lower["time_avg_minus"]) / max(
        hk_lower["time_avg_plus"] + hk_lower["time_avg_minus"], 1e-12
    )

    regime_means = np.array(
        [
            [+0.42, +1.15, +0.55, -0.05],  # STEALTH_ACCUMULATION
            [-0.42, +1.15, -0.45, +0.10],  # DISTRIBUTION
            [-0.02, +1.05, +0.45, +1.10],  # HEDGING
            [0.00, +0.15, 0.00, 0.00],     # NOISE_NEUTRAL
        ],
        dtype=np.float64,
    )
    regime_vars = np.array(
        [
            [0.08, 0.35, 0.20, 0.25],
            [0.08, 0.35, 0.25, 0.25],
            [0.06, 0.35, 0.25, 0.30],
            [0.06, 0.20, 0.15, 0.20],
        ],
        dtype=np.float64,
    )
    trans = np.array(
        [
            [0.85, 0.03, 0.06, 0.06],
            [0.03, 0.85, 0.06, 0.06],
            [0.05, 0.05, 0.84, 0.06],
            [0.07, 0.07, 0.06, 0.80],
        ],
        dtype=np.float64,
    )

    posterior = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64)
    lam_p = hk_obs["lam_plus"]
    lam_m = hk_obs["lam_minus"]
    mu_tot = mu_plus + mu_minus

    burst_scores = np.empty(n_batches, dtype=np.float64)
    for k in range(n_batches):
        tot_lam = max(lam_p[k] + lam_m[k], 1e-12)
        f0 = (lam_p[k] - lam_m[k]) / tot_lam
        f1 = math.log(tot_lam / mu_tot)
        f2 = math.tanh(b_oi[k] / 200.0)
        f3 = 20.0 * b_iv[k] - 20.0 * b_spot[k]
        burst_scores[k] = f1
        obs_vec = np.array([f0, f1, f2, f3], dtype=np.float64)

        pred = posterior @ trans
        log_lik = np.array(
            [_multivariate_normal_logpdf(obs_vec, regime_means[r], regime_vars[r]) for r in range(4)],
            dtype=np.float64,
        )
        log_post = np.log(np.maximum(pred, 1e-300)) + log_lik
        log_post -= float(np.max(log_post))
        unnorm = np.exp(log_post)
        posterior = unnorm / float(np.sum(unnorm))

    post_dict = {REGIME_NAMES[r]: float(posterior[r]) for r in range(4)}
    map_idx = int(np.argmax(posterior))
    entropy = float(-np.sum(posterior * np.log(np.maximum(posterior, 1e-300))))
    norm_entropy = entropy / math.log(4.0)

    total_notional = float(np.sum(notional))
    naive_ratio = known_net / total_notional if total_notional > 0 else 0.0

    return HawkesBayesianOptionFlowResult(
        status="OK",
        pit_result=pit_res,
        likelihood_type="EXACT_NORMALIZED_GAUSSIAN_OBSERVATION_LIKELIHOOD",
        calibration_status=CALIBRATION_STATUS,
        production_weight=PRODUCTION_WEIGHT,
        map_regime=REGIME_NAMES[map_idx],
        regime_posteriors=post_dict,
        posterior_entropy=entropy,
        normalized_entropy=norm_entropy,
        event_averaged_intensity_plus=hk_obs["event_avg_plus"],
        event_averaged_intensity_minus=hk_obs["event_avg_minus"],
        time_averaged_intensity_plus=hk_obs["time_avg_plus"],
        time_averaged_intensity_minus=hk_obs["time_avg_minus"],
        final_intensity_plus=hk_obs["final_plus"],
        final_intensity_minus=hk_obs["final_minus"],
        branching_spectral_radius=spectral_radius,
        known_net_flow_usd=float(known_net),
        unknown_notional_usd=float(unk_notional),
        lower_net_flow_usd=float(lower_net),
        upper_net_flow_usd=float(upper_net),
        lower_hawkes_imbalance=float(lower_imb),
        upper_hawkes_imbalance=float(upper_imb),
        naive_signed_volume_ratio=float(naive_ratio),
        order_splitting_burst_score=float(np.mean(burst_scores)),
        n_events=n,
        n_unique_batches=n_batches,
        n_unknown_direction=int(np.sum(dir_int == 0)),
    )


# ===========================================================================
# DIRECTION 2: Breeden-Litzenberger + Vol Surface + Optimal Transport Coupling
# ===========================================================================
@dataclass(frozen=True)
class BreedenLitzenbergerDensity:
    valid: bool
    status: str
    interior_strikes: np.ndarray
    raw_density: np.ndarray
    probabilities: np.ndarray
    interior_mass: float
    truncated_tail_mass: float
    min_density: float
    violation_strike: Optional[float] = None
    violation_reason: Optional[str] = None


@dataclass(frozen=True)
class VolSurfaceOTResult:
    status: str
    valid: bool
    calibration_status: str
    production_weight: float
    p: float
    w1_distance: float
    w2_distance: float
    wp_distance: float
    w2_sq_total: float
    location_component: float
    scale_component: float
    shape_component: float
    lss_identity_error: float
    location_share: float
    scale_share: float
    shape_share: float
    tail_alpha: float
    left_tail_signed_shift: float
    right_tail_signed_shift: float
    left_tail_w1_mass: float
    right_tail_w1_mass: float
    tail_asymmetry_shift: float
    mean_prev: float
    mean_curr: float
    std_prev: float
    std_curr: float
    atm_call_prev: float
    atm_call_curr: float
    density_prev: BreedenLitzenbergerDensity
    density_curr: BreedenLitzenbergerDensity


def extract_breeden_litzenberger_density(
    strikes: Sequence[float],
    call_prices: Sequence[float],
    rate: float,
    time_to_expiry: float,
    arbitrage_tol: float = 1e-9,
) -> BreedenLitzenbergerDensity:
    """
    Extract risk-neutral implied density via Breeden-Litzenberger (e^{rT} d^2C/dK^2).
    Strictly validates monotonicity and convexity (no butterfly arbitrage); REFUSES
    negative-density curves with status='ARBITRAGE_VIOLATION' (never silently clips).
    """
    k = _validate_finite_array(strikes, "strikes", min_len=5)
    c = _validate_finite_array(call_prices, "call_prices", min_len=5)
    if k.shape[0] != c.shape[0]:
        raise ValueError("strikes and call_prices must have identical length")
    if not (math.isfinite(rate) and math.isfinite(time_to_expiry) and time_to_expiry > 0.0):
        raise ValueError("rate must be finite and time_to_expiry must be > 0")
    if np.any(k <= 0.0):
        raise ValueError("strikes must be strictly positive")
    if np.any(np.diff(k) <= 0.0):
        raise ValueError("strikes must be strictly increasing")
    if np.any(c < -arbitrage_tol):
        idx = int(np.argmin(c))
        return BreedenLitzenbergerDensity(
            valid=False,
            status="ARBITRAGE_VIOLATION",
            interior_strikes=k[1:-1],
            raw_density=np.full(k.shape[0] - 2, np.nan),
            probabilities=np.full(k.shape[0] - 2, np.nan),
            interior_mass=float("nan"),
            truncated_tail_mass=float("nan"),
            min_density=float("nan"),
            violation_strike=float(k[idx]),
            violation_reason=f"negative_call_price({c[idx]:.6g})",
        )

    dc = np.diff(c)
    if np.any(dc > arbitrage_tol):
        idx = int(np.argmax(dc))
        return BreedenLitzenbergerDensity(
            valid=False,
            status="ARBITRAGE_VIOLATION",
            interior_strikes=k[1:-1],
            raw_density=np.full(k.shape[0] - 2, np.nan),
            probabilities=np.full(k.shape[0] - 2, np.nan),
            interior_mass=float("nan"),
            truncated_tail_mass=float("nan"),
            min_density=float("nan"),
            violation_strike=float(k[idx + 1]),
            violation_reason=f"call_monotonicity_violation(dC={dc[idx]:.6g})",
        )

    dk_left = k[1:-1] - k[:-2]
    dk_right = k[2:] - k[1:-1]
    slope_left = (c[1:-1] - c[:-2]) / dk_left
    slope_right = (c[2:] - c[1:-1]) / dk_right
    d2c = 2.0 * (slope_right - slope_left) / (dk_left + dk_right)
    q_raw = math.exp(rate * time_to_expiry) * d2c

    min_q = float(np.min(q_raw))
    if min_q < -arbitrage_tol:
        idx = int(np.argmin(q_raw))
        return BreedenLitzenbergerDensity(
            valid=False,
            status="ARBITRAGE_VIOLATION",
            interior_strikes=k[1:-1],
            raw_density=q_raw,
            probabilities=np.full_like(q_raw, np.nan),
            interior_mass=float("nan"),
            truncated_tail_mass=float("nan"),
            min_density=min_q,
            violation_strike=float(k[idx + 1]),
            violation_reason=f"butterfly_arbitrage_negative_density(q={min_q:.6g})",
        )

    q_clean = np.maximum(q_raw, 0.0)
    dk_mid = 0.5 * (dk_left + dk_right)
    mass_vec = q_clean * dk_mid
    interior_mass = float(np.sum(mass_vec))
    if interior_mass <= 1e-12:
        return BreedenLitzenbergerDensity(
            valid=False,
            status="DEGENERATE_ZERO_MASS",
            interior_strikes=k[1:-1],
            raw_density=q_raw,
            probabilities=np.full_like(q_raw, np.nan),
            interior_mass=interior_mass,
            truncated_tail_mass=1.0 - interior_mass,
            min_density=min_q,
            violation_strike=None,
            violation_reason="zero_interior_probability_mass",
        )

    probs = mass_vec / interior_mass
    return BreedenLitzenbergerDensity(
        valid=True,
        status="OK",
        interior_strikes=k[1:-1],
        raw_density=q_raw,
        probabilities=probs,
        interior_mass=interior_mass,
        truncated_tail_mass=max(0.0, 1.0 - interior_mass),
        min_density=min_q,
    )


def _weighted_quantile_function(
    support: np.ndarray,
    probs: np.ndarray,
    u_grid: np.ndarray,
) -> np.ndarray:
    """Exact left-continuous quantile function Q(u) for discrete distribution on sorted support."""
    cdf = np.cumsum(probs)
    cdf[-1] = 1.0
    idx = np.searchsorted(cdf, u_grid, side="left")
    idx = np.clip(idx, 0, support.shape[0] - 1)
    return support[idx]


def vol_surface_ot_coupling(
    strikes: Sequence[float],
    call_prices_prev: Sequence[float],
    call_prices_curr: Sequence[float],
    rate: float,
    time_to_expiry: float,
    spot: float,
    *,
    p: float = 2.0,
    tail_alpha: float = 0.15,
    n_quantiles: int = 2000,
    arbitrage_tol: float = 1e-9,
) -> VolSurfaceOTResult:
    """
    Direction 2: Breeden-Litzenberger Risk-Neutral Density x Exact 1D Optimal Transport.

    Computes exact 1D W_1, W_2, W_p (enforcing 1.0 <= p <= 2.0), exact LSS decomposition
    (W_2^2 = Location + Scale + Shape), and localized left-tail vs right-tail quantile transport.
    """
    if not (1.0 <= p <= 2.0):
        raise ValueError(f"Wasserstein order p must satisfy 1.0 <= p <= 2.0, got {p}")
    if not (0.01 <= tail_alpha <= 0.45):
        raise ValueError(f"tail_alpha must be in [0.01, 0.45], got {tail_alpha}")
    if n_quantiles < 100:
        raise ValueError(f"n_quantiles must be >= 100, got {n_quantiles}")
    if not (math.isfinite(spot) and spot > 0.0):
        raise ValueError("spot must be finite and > 0")

    d_prev = extract_breeden_litzenberger_density(strikes, call_prices_prev, rate, time_to_expiry, arbitrage_tol)
    d_curr = extract_breeden_litzenberger_density(strikes, call_prices_curr, rate, time_to_expiry, arbitrage_tol)

    k_arr = np.asarray(strikes, dtype=np.float64)
    c_prev_arr = np.asarray(call_prices_prev, dtype=np.float64)
    c_curr_arr = np.asarray(call_prices_curr, dtype=np.float64)
    atm_idx = int(np.argmin(np.abs(k_arr - spot)))
    atm_c_prev = float(c_prev_arr[atm_idx])
    atm_c_curr = float(c_curr_arr[atm_idx])

    if not d_prev.valid or not d_curr.valid:
        fail_status = d_prev.status if not d_prev.valid else d_curr.status
        return VolSurfaceOTResult(
            status=fail_status,
            valid=False,
            calibration_status=CALIBRATION_STATUS,
            production_weight=PRODUCTION_WEIGHT,
            p=p,
            w1_distance=float("nan"),
            w2_distance=float("nan"),
            wp_distance=float("nan"),
            w2_sq_total=float("nan"),
            location_component=float("nan"),
            scale_component=float("nan"),
            shape_component=float("nan"),
            lss_identity_error=float("nan"),
            location_share=float("nan"),
            scale_share=float("nan"),
            shape_share=float("nan"),
            tail_alpha=tail_alpha,
            left_tail_signed_shift=float("nan"),
            right_tail_signed_shift=float("nan"),
            left_tail_w1_mass=float("nan"),
            right_tail_w1_mass=float("nan"),
            tail_asymmetry_shift=float("nan"),
            mean_prev=float("nan"),
            mean_curr=float("nan"),
            std_prev=float("nan"),
            std_curr=float("nan"),
            atm_call_prev=atm_c_prev,
            atm_call_curr=atm_c_curr,
            density_prev=d_prev,
            density_curr=d_curr,
        )

    u_grid = (np.arange(n_quantiles, dtype=np.float64) + 0.5) / n_quantiles
    q_prev = _weighted_quantile_function(d_prev.interior_strikes, d_prev.probabilities, u_grid)
    q_curr = _weighted_quantile_function(d_curr.interior_strikes, d_curr.probabilities, u_grid)

    diff = q_curr - q_prev
    abs_diff = np.abs(diff)
    w1 = float(np.mean(abs_diff))
    w2_sq = float(np.mean(diff * diff))
    w2 = math.sqrt(max(w2_sq, 0.0))
    wp = float(np.mean(abs_diff ** p) ** (1.0 / p))

    mu_prev = float(np.mean(q_prev))
    mu_curr = float(np.mean(q_curr))
    std_prev = float(np.std(q_prev))
    std_curr = float(np.std(q_curr))

    loc_comp = (mu_curr - mu_prev) ** 2
    scale_comp = (std_curr - std_prev) ** 2
    if std_prev > 1e-12 and std_curr > 1e-12:
        rho_q = float(np.mean((q_prev - mu_prev) * (q_curr - mu_curr)) / (std_prev * std_curr))
        rho_q = max(-1.0, min(1.0, rho_q))
        shape_comp = 2.0 * std_prev * std_curr * (1.0 - rho_q)
    else:
        shape_comp = 0.0

    lss_err = abs(w2_sq - (loc_comp + scale_comp + shape_comp))
    if w2_sq > 1e-15:
        loc_share = loc_comp / w2_sq
        scale_share = scale_comp / w2_sq
        shape_share = shape_comp / w2_sq
    else:
        loc_share = scale_share = shape_share = 0.0

    left_mask = u_grid <= tail_alpha
    right_mask = u_grid >= (1.0 - tail_alpha)
    left_signed = float(np.mean(diff[left_mask]))
    right_signed = float(np.mean(diff[right_mask]))
    left_w1 = float(np.sum(abs_diff[left_mask]) / n_quantiles)
    right_w1 = float(np.sum(abs_diff[right_mask]) / n_quantiles)

    return VolSurfaceOTResult(
        status="OK",
        valid=True,
        calibration_status=CALIBRATION_STATUS,
        production_weight=PRODUCTION_WEIGHT,
        p=p,
        w1_distance=w1,
        w2_distance=w2,
        wp_distance=wp,
        w2_sq_total=w2_sq,
        location_component=loc_comp,
        scale_component=scale_comp,
        shape_component=shape_comp,
        lss_identity_error=lss_err,
        location_share=loc_share,
        scale_share=scale_share,
        shape_share=shape_share,
        tail_alpha=tail_alpha,
        left_tail_signed_shift=left_signed,
        right_tail_signed_shift=right_signed,
        left_tail_w1_mass=left_w1,
        right_tail_w1_mass=right_w1,
        tail_asymmetry_shift=left_signed - right_signed,
        mean_prev=mu_prev,
        mean_curr=mu_curr,
        std_prev=std_prev,
        std_curr=std_curr,
        atm_call_prev=atm_c_prev,
        atm_call_curr=atm_c_curr,
        density_prev=d_prev,
        density_curr=d_curr,
    )


# ===========================================================================
# DIRECTION 3: CMI + Optimal Transport + Zero-Lookahead Nonlinear Orthogonalizer
# ===========================================================================
def _ksg_mi_rank_copula(x: np.ndarray, y: np.ndarray, k: int = 5) -> float:
    """Rank-copula Kraskov-Stoegbauer-Grassberger (KSG-1) mutual information I(X; Y) in nats."""
    x_arr = _rank_copula_transform(x)
    y_arr = _rank_copula_transform(y)
    if x_arr.ndim == 1:
        x_arr = x_arr.reshape(-1, 1)
    if y_arr.ndim == 1:
        y_arr = y_arr.reshape(-1, 1)
    n = x_arr.shape[0]
    if n <= k + 1:
        raise ValueError(f"KSG MI requires n > k + 1, got n={n}, k={k}")

    xy = np.hstack([x_arr, y_arr])
    dist_xy = np.max(np.abs(xy[:, None, :] - xy[None, :, :]), axis=2)
    np.fill_diagonal(dist_xy, np.inf)
    eps = np.partition(dist_xy, k - 1, axis=1)[:, k - 1]
    eps_strict = np.nextafter(eps, 0.0)

    dist_x = np.max(np.abs(x_arr[:, None, :] - x_arr[None, :, :]), axis=2)
    dist_y = np.max(np.abs(y_arr[:, None, :] - y_arr[None, :, :]), axis=2)
    np.fill_diagonal(dist_x, np.inf)
    np.fill_diagonal(dist_y, np.inf)

    nx = np.sum(dist_x <= eps_strict[:, None], axis=1)
    ny = np.sum(dist_y <= eps_strict[:, None], axis=1)

    mi = _digamma(float(k)) + _digamma(float(n)) - float(np.mean(_digamma_vec(nx + 1.0) + _digamma_vec(ny + 1.0)))
    return float(mi)


def _ksg_cmi_frenzel_pompe(x: np.ndarray, y: np.ndarray, z: np.ndarray, k: int = 5) -> float:
    """
    Rank-copula Frenzel-Pompe (2007) KSG Conditional Mutual Information I(X; Y | Z) in nats.
    Returns raw finite-sample estimate (may be slightly negative under independence).
    """
    x_arr = _rank_copula_transform(x)
    y_arr = _rank_copula_transform(y)
    z_arr = _rank_copula_transform(z)
    if x_arr.ndim == 1:
        x_arr = x_arr.reshape(-1, 1)
    if y_arr.ndim == 1:
        y_arr = y_arr.reshape(-1, 1)
    if z_arr.ndim == 1:
        z_arr = z_arr.reshape(-1, 1)
    n = x_arr.shape[0]
    if n <= k + 1:
        raise ValueError(f"KSG CMI requires n > k + 1, got n={n}, k={k}")

    xyz = np.hstack([x_arr, y_arr, z_arr])
    xz = np.hstack([x_arr, z_arr])
    yz = np.hstack([y_arr, z_arr])

    dist_xyz = np.max(np.abs(xyz[:, None, :] - xyz[None, :, :]), axis=2)
    np.fill_diagonal(dist_xyz, np.inf)
    eps = np.partition(dist_xyz, k - 1, axis=1)[:, k - 1]
    eps_strict = np.nextafter(eps, 0.0)

    dist_xz = np.max(np.abs(xz[:, None, :] - xz[None, :, :]), axis=2)
    dist_yz = np.max(np.abs(yz[:, None, :] - yz[None, :, :]), axis=2)
    dist_z = np.max(np.abs(z_arr[:, None, :] - z_arr[None, :, :]), axis=2)
    np.fill_diagonal(dist_xz, np.inf)
    np.fill_diagonal(dist_yz, np.inf)
    np.fill_diagonal(dist_z, np.inf)

    nxz = np.sum(dist_xz <= eps_strict[:, None], axis=1)
    nyz = np.sum(dist_yz <= eps_strict[:, None], axis=1)
    nz = np.sum(dist_z <= eps_strict[:, None], axis=1)

    cmi = _digamma(float(k)) + float(
        np.mean(_digamma_vec(nz + 1.0) - _digamma_vec(nxz + 1.0) - _digamma_vec(nyz + 1.0))
    )
    return float(cmi)


def _partial_rank_ic(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    """Linear partial Spearman rank correlation between X and Y controlling for Z."""
    rx = _rank_copula_transform(x)
    ry = _rank_copula_transform(y)
    rz = _rank_copula_transform(z)
    if rz.ndim == 1:
        rz = rz.reshape(-1, 1)
    n = rx.shape[0]
    design = np.hstack([np.ones((n, 1)), rz])
    bx, _, _, _ = np.linalg.lstsq(design, rx, rcond=None)
    by, _, _, _ = np.linalg.lstsq(design, ry, rcond=None)
    ex = rx - design @ bx
    ey = ry - design @ by
    denom = float(np.linalg.norm(ex) * np.linalg.norm(ey))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(ex, ey) / denom)


def _nonlinear_poly_design(z_mat: np.ndarray) -> np.ndarray:
    """Build standardized degree-2 polynomial basis of Z for causal nonlinear orthogonalization."""
    n, d = z_mat.shape
    cols = [np.ones((n, 1), dtype=np.float64), z_mat, z_mat * z_mat]
    for i in range(d):
        for j in range(i + 1, d):
            cols.append((z_mat[:, i] * z_mat[:, j]).reshape(-1, 1))
    return np.hstack(cols)


@dataclass(frozen=True)
class CandidateCMIOrthogonalReport:
    name: str
    conclusion: str
    n_visible: int
    cmi_raw: float
    cmi_clipped: float
    mi_xy_raw: float
    z_explains_y_mi: float
    interaction_info: float
    partial_rank_ic: float
    cmi_p_value: float
    cmi_by_fdr_p: float
    cmi_holm_p: float
    synergy_p_value: float
    synergy_by_fdr_p: float
    synergy_holm_p: float
    synergy_null_type: str
    exploratory_by_fdr_005_passed: bool
    formal_holm_001_passed: bool
    formal_promotion_allowed: bool
    formal_gate_status: str
    redundancy_note: str


@dataclass(frozen=True)
class CMIOTOrthogonalizerResult:
    status: str
    pit_result: PITValidationResult
    calibration_status: str
    production_weight: float
    orthogonalized_series: Dict[str, np.ndarray]
    pointwise_cmi_series: Dict[str, np.ndarray]
    pointwise_status: Dict[str, Tuple[str, ...]]
    candidate_reports: Dict[str, CandidateCMIOrthogonalReport]
    multiple_testing_family_size: int
    incremental_factors: Tuple[str, ...]
    synergy_screening_factors: Tuple[str, ...]
    empirical_redundant_factors: Tuple[str, ...]
    insufficient_evidence_factors: Tuple[str, ...]
    noise_factors: Tuple[str, ...]
    formal_promotion_allowed: bool
    formal_gate_status: str


def cmi_ot_nonlinear_orthogonalizer(
    candidates: Dict[str, Sequence[float]],
    z_baseline: Any,
    y_target: Sequence[float],
    *,
    event_time_ns: Any = None,
    available_at_x_ns: Optional[Dict[str, Any]] = None,
    available_at_z_ns: Any = None,
    label_available_at_ns: Any = None,
    train_cutoff_ns: Any = None,
    as_of_ns: Any = None,
    pit_policy: str = "STRICT_PIT",
    min_warmup: int = 40,
    k_neighbors: int = 5,
    n_permutations: int = 120,
    block_size: int = 8,
    ridge_lambda: float = 1e-2,
    seed: int = 42,
    conditional_exchangeability_calibrated: bool = False,
) -> CMIOTOrthogonalizerResult:
    """
    Direction 3: 100% Zero-Lookahead Point-by-Point Causal CMI + OT Nonlinear Orthogonalizer.

    Incorporates ALL 5 #283 comment 8070375502 P0 guards:
    1. NEVER precomputes z_explains_y on full Z/Y before PIT filtering — strictly inside each
       candidate's PIT-visible slice!
    2. Strictly separates SYNTHETIC_NO_PIT_RESEARCH from formal promotion: formal_holm_001_passed
       requires complete STRICT_PIT verification.
    3. Labels synergy permutation test explicitly as STRONGER_INDEPENDENCE_NULL_SCREENING_TEST
       (not exact composite H0: II <= 0) AND pools synergy p-values into the SAME multiple-testing family.
    4. Formal promotion gate BLOCKS (not merely warns on) uncalibrated conditional-block p-values.
    5. NEVER aliases noise_factors = insufficient_evidence_factors; explicitly notes empirical
       redundancy thresholds are screening heuristics, not formal equivalence proofs.
    """
    if not candidates:
        raise ValueError("candidates dictionary must not be empty")
    z_mat = _validate_finite_array(z_baseline, "z_baseline", min_len=10, allow_2d=True)
    y_arr = _validate_finite_array(y_target, "y_target", min_len=10)
    n = y_arr.shape[0]
    if z_mat.shape[0] != n:
        raise ValueError(f"z_baseline rows {z_mat.shape[0]} != y_target length {n}")
    if min_warmup < max(k_neighbors + 5, 15):
        raise ValueError(f"min_warmup must be >= max(k+5, 15), got {min_warmup}")
    if n_permutations < 20:
        raise ValueError(f"n_permutations must be >= 20, got {n_permutations}")
    if block_size < 1:
        raise ValueError(f"block_size must be >= 1, got {block_size}")

    x_arrays: Dict[str, np.ndarray] = {}
    for cname, cvals in candidates.items():
        arr = _validate_finite_array(cvals, f"candidate[{cname}]", min_len=n)
        if arr.shape[0] != n:
            raise ValueError(f"candidate[{cname}] length {arr.shape[0]} != {n}")
        x_arrays[cname] = arr

    if pit_policy not in _VALID_PIT_POLICIES:
        raise ValueError(f"Invalid pit_policy={pit_policy!r}")

    if pit_policy == "STRICT_PIT":
        if available_at_x_ns is None:
            raise ValueError("STRICT_PIT requires available_at_x_ns mapping for every candidate")
        streams: Dict[str, Any] = {"available_at_z_ns": available_at_z_ns}
        for cname in x_arrays:
            if cname not in available_at_x_ns:
                raise ValueError(f"STRICT_PIT missing available_at_x_ns[{cname!r}]")
            streams[f"available_at_x_{cname}"] = available_at_x_ns[cname]
        if label_available_at_ns is None or train_cutoff_ns is None:
            raise ValueError("STRICT_PIT requires both label_available_at_ns and train_cutoff_ns")
        pit_res = validate_pit_streams(
            n_obs=n,
            pit_policy="STRICT_PIT",
            event_time=event_time_ns,
            available_streams=streams,
            as_of=as_of_ns,
            label_available_at=label_available_at_ns,
            train_cutoff=train_cutoff_ns,
            require_monotonic_event_time=True,
        )
        ev_ns = _to_ns_int64(event_time_ns, "event_time_ns")
        av_z_ns = _to_ns_int64(available_at_z_ns, "available_at_z_ns")
        lbl_ns = _to_ns_int64(label_available_at_ns, "label_available_at_ns")
        tc_ns = int(_to_ns_int64(train_cutoff_ns, "train_cutoff_ns", allow_scalar=True)[0])
        av_x_map = {cname: _to_ns_int64(available_at_x_ns[cname], f"available_at_x_{cname}") for cname in x_arrays}
    else:
        if any(
            arg is not None
            for arg in (event_time_ns, available_at_x_ns, available_at_z_ns, label_available_at_ns, train_cutoff_ns, as_of_ns)
        ):
            raise ValueError(
                "Partial PIT arguments supplied under SYNTHETIC_NO_PIT_RESEARCH (fail-closed)"
            )
        pit_res = validate_pit_streams(n_obs=n, pit_policy="SYNTHETIC_NO_PIT_RESEARCH")
        ev_ns = np.arange(n, dtype=np.int64)
        av_z_ns = ev_ns.copy()
        lbl_ns = ev_ns.copy()
        tc_ns = int(n - 1)
        av_x_map = {cname: ev_ns.copy() for cname in x_arrays}

    if pit_policy == "STRICT_PIT" and not pit_res.pit_verified:
        empty_reports: Dict[str, CandidateCMIOrthogonalReport] = {}
        for cname in x_arrays:
            empty_reports[cname] = CandidateCMIOrthogonalReport(
                name=cname,
                conclusion="PIT_LEAKAGE_REJECTED",
                n_visible=0,
                cmi_raw=float("nan"),
                cmi_clipped=float("nan"),
                mi_xy_raw=float("nan"),
                z_explains_y_mi=float("nan"),
                interaction_info=float("nan"),
                partial_rank_ic=float("nan"),
                cmi_p_value=1.0,
                cmi_by_fdr_p=1.0,
                cmi_holm_p=1.0,
                synergy_p_value=1.0,
                synergy_by_fdr_p=1.0,
                synergy_holm_p=1.0,
                synergy_null_type="STRONGER_INDEPENDENCE_NULL_SCREENING_TEST",
                exploratory_by_fdr_005_passed=False,
                formal_holm_001_passed=False,
                formal_promotion_allowed=False,
                formal_gate_status="BLOCKED_PIT_VIOLATION",
                redundancy_note="Rejected due to PIT violation.",
            )
        return CMIOTOrthogonalizerResult(
            status="PIT_LEAKAGE_REJECTED",
            pit_result=pit_res,
            calibration_status=CALIBRATION_STATUS,
            production_weight=PRODUCTION_WEIGHT,
            orthogonalized_series={c: np.full(n, np.nan) for c in x_arrays},
            pointwise_cmi_series={c: np.full(n, np.nan) for c in x_arrays},
            pointwise_status={c: tuple(["PIT_LEAKAGE_REJECTED"] * n) for c in x_arrays},
            candidate_reports=empty_reports,
            multiple_testing_family_size=2 * len(x_arrays),
            incremental_factors=(),
            synergy_screening_factors=(),
            empirical_redundant_factors=(),
            insufficient_evidence_factors=(),
            noise_factors=(),
            formal_promotion_allowed=False,
            formal_gate_status="BLOCKED_PIT_VIOLATION",
        )

    # Point-by-point 100% causal orthogonalization & causal CMI series
    orth_series: Dict[str, np.ndarray] = {}
    pw_cmi_series: Dict[str, np.ndarray] = {}
    pw_status_map: Dict[str, Tuple[str, ...]] = {}

    for cname, x_arr in x_arrays.items():
        av_x = av_x_map[cname]
        orth_out = np.full(n, np.nan, dtype=np.float64)
        cmi_out = np.full(n, np.nan, dtype=np.float64)
        st_list: List[str] = []

        for t in range(n):
            t_now = ev_ns[t]
            if pit_policy == "STRICT_PIT":
                vis_mask = (
                    (np.arange(n) <= t)
                    & (av_x <= t_now)
                    & (av_z_ns <= t_now)
                    & (lbl_ns <= min(int(t_now), tc_ns))
                )
            else:
                vis_mask = np.arange(n) < t

            vis_idx = np.nonzero(vis_mask)[0]
            if vis_idx.shape[0] < min_warmup:
                st_list.append("WARMUP_INSUFFICIENT_HISTORY")
                continue

            z_hist = z_mat[vis_idx]
            x_hist = x_arr[vis_idx]
            z_mean = np.mean(z_hist, axis=0)
            z_std = np.std(z_hist, axis=0)
            z_std = np.where(z_std > 1e-12, z_std, 1.0)
            z_hist_std = (z_hist - z_mean) / z_std
            z_curr_std = (z_mat[t : t + 1] - z_mean) / z_std

            phi_hist = _nonlinear_poly_design(z_hist_std)
            phi_curr = _nonlinear_poly_design(z_curr_std)
            p_dim = phi_hist.shape[1]
            reg = ridge_lambda * np.eye(p_dim, dtype=np.float64)
            reg[0, 0] = 0.0
            beta_hat = np.linalg.solve(phi_hist.T @ phi_hist + reg, phi_hist.T @ x_hist)
            x_hat_t = float((phi_curr @ beta_hat)[0])
            orth_out[t] = float(x_arr[t] - x_hat_t)

            cmi_out[t] = _ksg_cmi_frenzel_pompe(x_hist, y_arr[vis_idx], z_hist, k=k_neighbors)
            st_list.append("OK")

        orth_series[cname] = orth_out
        pw_cmi_series[cname] = cmi_out
        pw_status_map[cname] = tuple(st_list)

    # Batch evaluation on each candidate's PIT-visible slice (Guard #1: NO precomputed global z_explains_y!)
    rng = np.random.default_rng(seed)
    cnames = list(x_arrays.keys())
    raw_stats: Dict[str, Dict[str, Any]] = {}
    all_p_values: List[float] = []
    p_index_map: Dict[Tuple[str, str], int] = {}

    for cname in cnames:
        av_x = av_x_map[cname]
        if pit_policy == "STRICT_PIT":
            slice_mask = (av_x <= tc_ns) & (av_z_ns <= tc_ns) & (lbl_ns <= tc_ns)
        else:
            slice_mask = np.ones(n, dtype=bool)
        idx_vis = np.nonzero(slice_mask)[0]
        n_vis = int(idx_vis.shape[0])

        if n_vis < min_warmup:
            raw_stats[cname] = {"insufficient": True, "n_vis": n_vis}
            p_index_map[(cname, "cmi")] = len(all_p_values)
            all_p_values.append(1.0)
            p_index_map[(cname, "synergy")] = len(all_p_values)
            all_p_values.append(1.0)
            continue

        x_v = x_arrays[cname][idx_vis]
        z_v = z_mat[idx_vis]
        y_v = y_arr[idx_vis]

        # Causal-slice nonlinear orthogonalization before CMI permutation testing
        z_v_mean = np.mean(z_v, axis=0)
        z_v_std = np.std(z_v, axis=0)
        z_v_std = np.where(z_v_std > 1e-12, z_v_std, 1.0)
        phi_v = _nonlinear_poly_design((z_v - z_v_mean) / z_v_std)
        reg_v = ridge_lambda * np.eye(phi_v.shape[1], dtype=np.float64)
        reg_v[0, 0] = 0.0
        beta_v = np.linalg.solve(phi_v.T @ phi_v + reg_v, phi_v.T @ x_v)
        x_orth_v = x_v - phi_v @ beta_v

        z_explains_y = _ksg_mi_rank_copula(z_v, y_v, k=k_neighbors)
        mi_xy = _ksg_mi_rank_copula(x_v, y_v, k=k_neighbors)
        cmi_obs = _ksg_cmi_frenzel_pompe(x_orth_v, y_v, z_v, k=k_neighbors)
        ii_obs = cmi_obs - mi_xy
        pic = _partial_rank_ic(x_orth_v, y_v, z_v)

        ge_cmi = 0
        ge_syn = 0
        for _ in range(n_permutations):
            perm_x = circular_block_permutation_indices(n_vis, block_size, rng)
            cmi_perm = _ksg_cmi_frenzel_pompe(x_orth_v[perm_x], y_v, z_v, k=k_neighbors)
            if cmi_perm >= cmi_obs:
                ge_cmi += 1

            perm_z = circular_block_permutation_indices(n_vis, block_size, rng)
            cmi_perm_z = _ksg_cmi_frenzel_pompe(x_orth_v, y_v, z_v[perm_z], k=k_neighbors)
            ii_perm = cmi_perm_z - mi_xy
            if ii_perm >= ii_obs:
                ge_syn += 1

        p_cmi = (ge_cmi + 1.0) / (n_permutations + 1.0)
        p_syn = (ge_syn + 1.0) / (n_permutations + 1.0)

        p_index_map[(cname, "cmi")] = len(all_p_values)
        all_p_values.append(p_cmi)
        p_index_map[(cname, "synergy")] = len(all_p_values)
        all_p_values.append(p_syn)

        raw_stats[cname] = {
            "insufficient": False,
            "n_vis": n_vis,
            "z_explains_y": z_explains_y,
            "mi_xy": mi_xy,
            "cmi_obs": cmi_obs,
            "ii_obs": ii_obs,
            "pic": pic,
            "p_cmi": p_cmi,
            "p_syn": p_syn,
        }

    by_adj = benjamini_yekutieli_adjust(all_p_values)
    holm_adj = holm_bonferroni_adjust(all_p_values)

    if pit_policy != "STRICT_PIT" or not pit_res.pit_verified:
        global_formal_gate = "BLOCKED_NO_STRICT_PIT"
        global_formal_allowed = False
    elif not conditional_exchangeability_calibrated:
        global_formal_gate = "BLOCKED_UNCALIBRATED_CONDITIONAL_PERMUTATION"
        global_formal_allowed = False
    else:
        global_formal_gate = "ELIGIBLE_FOR_FORMAL_HOLM_001"
        global_formal_allowed = True

    reports: Dict[str, CandidateCMIOrthogonalReport] = {}
    inc_list: List[str] = []
    syn_list: List[str] = []
    red_list: List[str] = []
    insuff_list: List[str] = []
    noise_list: List[str] = []

    for cname in cnames:
        st = raw_stats[cname]
        i_cmi = p_index_map[(cname, "cmi")]
        i_syn = p_index_map[(cname, "synergy")]
        p_cmi_by = float(by_adj[i_cmi])
        p_cmi_holm = float(holm_adj[i_cmi])
        p_syn_by = float(by_adj[i_syn])
        p_syn_holm = float(holm_adj[i_syn])

        if st["insufficient"]:
            insuff_list.append(cname)
            reports[cname] = CandidateCMIOrthogonalReport(
                name=cname,
                conclusion="WARMUP_INSUFFICIENT_HISTORY",
                n_visible=st["n_vis"],
                cmi_raw=float("nan"),
                cmi_clipped=float("nan"),
                mi_xy_raw=float("nan"),
                z_explains_y_mi=float("nan"),
                interaction_info=float("nan"),
                partial_rank_ic=float("nan"),
                cmi_p_value=1.0,
                cmi_by_fdr_p=p_cmi_by,
                cmi_holm_p=p_cmi_holm,
                synergy_p_value=1.0,
                synergy_by_fdr_p=p_syn_by,
                synergy_holm_p=p_syn_holm,
                synergy_null_type="STRONGER_INDEPENDENCE_NULL_SCREENING_TEST",
                exploratory_by_fdr_005_passed=False,
                formal_holm_001_passed=False,
                formal_promotion_allowed=False,
                formal_gate_status=global_formal_gate,
                redundancy_note="Insufficient PIT-visible sample size for evaluation.",
            )
            continue

        expl_pass = p_cmi_by <= 0.05 and st["cmi_obs"] > 0.0
        syn_pass = p_syn_by <= 0.05 and st["ii_obs"] > 0.0
        formal_pass = global_formal_allowed and (p_cmi_holm <= 0.01) and (st["cmi_obs"] > 0.0)

        if expl_pass:
            if abs(st["pic"]) < 0.08:
                conclusion = "NONLINEAR_INCREMENTAL"
            else:
                conclusion = "LINEAR_INCREMENTAL"
            inc_list.append(cname)
            if syn_pass:
                syn_list.append(cname)
            red_note = "Passed exploratory BY-FDR 0.05 CMI incremental screening."
        elif syn_pass:
            conclusion = "SYNERGY_SCREENING_HIT"
            syn_list.append(cname)
            red_note = (
                "Passed stronger independence-null synergy screen (Z perp (X,Y)); "
                "not an exact test of composite H0: II <= 0."
            )
        elif st["mi_xy"] > 0.05 and st["z_explains_y"] > 0.05 and st["cmi_obs"] < 0.03:
            conclusion = "EMPIRICAL_REDUNDANCY_SCREEN"
            red_list.append(cname)
            red_note = (
                "Empirical redundancy screen triggered (marginal MI > 0.05, baseline MI > 0.05, "
                "CMI < 0.03); empirical screening threshold only, NOT a formal equivalence proof."
            )
        else:
            conclusion = "INSUFFICIENT_EVIDENCE"
            insuff_list.append(cname)
            red_note = (
                "Non-significant CMI p-value indicates insufficient evidence under finite sample "
                "and permutation resolution, NOT proof of zero signal or pure noise."
            )

        reports[cname] = CandidateCMIOrthogonalReport(
            name=cname,
            conclusion=conclusion,
            n_visible=st["n_vis"],
            cmi_raw=float(st["cmi_obs"]),
            cmi_clipped=float(max(0.0, st["cmi_obs"])),
            mi_xy_raw=float(st["mi_xy"]),
            z_explains_y_mi=float(st["z_explains_y"]),
            interaction_info=float(st["ii_obs"]),
            partial_rank_ic=float(st["pic"]),
            cmi_p_value=float(st["p_cmi"]),
            cmi_by_fdr_p=p_cmi_by,
            cmi_holm_p=p_cmi_holm,
            synergy_p_value=float(st["p_syn"]),
            synergy_by_fdr_p=p_syn_by,
            synergy_holm_p=p_syn_holm,
            synergy_null_type="STRONGER_INDEPENDENCE_NULL_SCREENING_TEST",
            exploratory_by_fdr_005_passed=expl_pass,
            formal_holm_001_passed=formal_pass,
            formal_promotion_allowed=formal_pass,
            formal_gate_status=global_formal_gate,
            redundancy_note=red_note,
        )

    return CMIOTOrthogonalizerResult(
        status="OK",
        pit_result=pit_res,
        calibration_status=CALIBRATION_STATUS,
        production_weight=PRODUCTION_WEIGHT,
        orthogonalized_series=orth_series,
        pointwise_cmi_series=pw_cmi_series,
        pointwise_status=pw_status_map,
        candidate_reports=reports,
        multiple_testing_family_size=len(all_p_values),
        incremental_factors=tuple(inc_list),
        synergy_screening_factors=tuple(syn_list),
        empirical_redundant_factors=tuple(red_list),
        insufficient_evidence_factors=tuple(insuff_list),
        noise_factors=tuple(noise_list),
        formal_promotion_allowed=global_formal_allowed,
        formal_gate_status=global_formal_gate,
    )


# ===========================================================================
# DIRECTION 4: EVT + Copula + Causal OT Structural Break + Exact BSM Stress
# ===========================================================================
@dataclass(frozen=True)
class GPDFitResult:
    status: str
    moment_status: str
    n_exceedances: int
    threshold: float
    xi: float
    sigma: float
    var_99: float
    es_99: Optional[float]


@dataclass(frozen=True)
class OptionLegSpec:
    option_type: str
    strike: float
    time_to_expiry: float
    vol: float
    quantity: float
    multiplier: float = 100.0
    base_half_spread_pct: float = 0.015


@dataclass(frozen=True)
class OptionCrashStressResult:
    scenario_spot_shock: float
    scenario_iv_jump: float
    spread_widening_mult: float
    initial_portfolio_value: float
    exact_bsm_pnl: float
    delta_linear_pnl: float
    delta_gamma_taylor_pnl: float
    convexity_underestimation_usd: float
    liquidity_slippage_usd: float
    net_stressed_pnl: float


@dataclass(frozen=True)
class EVTCopulaRegimeBreakResult:
    status: str
    regime_label: str
    pit_result: PITValidationResult
    calibration_status: str
    production_weight: float
    gpd_asset: GPDFitResult
    gpd_market: GPDFitResult
    lower_tail_copula_lambda: float
    copula_block_ci_low: float
    copula_block_ci_high: float
    copula_bootstrap_valid_rate: float
    copula_n_co_exceedances: int
    causal_w1_shift: float
    causal_w2_shift: float
    causal_w2_shape_share: float
    full_sample_pearson_corr: float
    recent_vs_base_vol_ratio: float
    joint_early_warning_score: float
    option_stress: Optional[OptionCrashStressResult] = None


def fit_pot_gpd_strict(
    losses: Sequence[float],
    threshold_quantile: float = 0.90,
    min_exceedances_hard: int = 15,
    min_exceedances_warn: int = 30,
) -> GPDFitResult:
    """
    POT/GPD tail estimator with strict sample-size governance and NO silent xi clipping.
    - Hard refusal if n_exceedances < 15 (never OK).
    - Explicit EXPLORATORY_MIN_TAIL_EVENTS status if 15 <= n_exceedances < 30.
    - Explicit INFINITE_MOMENT_RISK for xi >= 0.5 (and INFINITE_MEAN_AND_VARIANCE_RISK for xi >= 1.0).
    """
    arr = _validate_finite_array(losses, "losses", min_len=20)
    if not (0.50 <= threshold_quantile < 0.995):
        raise ValueError(f"threshold_quantile must be in [0.50, 0.995), got {threshold_quantile}")

    u = float(np.quantile(arr, threshold_quantile))
    exc = arr[arr > u] - u
    n_exc = int(exc.shape[0])

    if n_exc < min_exceedances_hard:
        return GPDFitResult(
            status="REFUSED_INSUFFICIENT_EXCEEDANCES",
            moment_status="UNESTIMATED",
            n_exceedances=n_exc,
            threshold=u,
            xi=float("nan"),
            sigma=float("nan"),
            var_99=float("nan"),
            es_99=None,
        )

    max_e = float(np.max(exc))
    mean_e = float(np.mean(exc))

    def _neg_profile_ll(xi_val: float) -> Tuple[float, float]:
        if abs(xi_val) < 1e-6:
            sig = mean_e
            if sig <= 0.0:
                return (1e30, sig)
            ll = -n_exc * math.log(sig) - float(np.sum(exc)) / sig
            return (-ll, sig)
        lo_sig = max(1e-8, (-xi_val * max_e) * 1.0001) if xi_val < 0.0 else 1e-8
        hi_sig = max(mean_e * 20.0, lo_sig * 20.0)

        def _nll_sigma(log_s: float) -> float:
            s = math.exp(log_s)
            z = 1.0 + xi_val * exc / s
            if np.any(z <= 0.0):
                return 1e30
            return float(n_exc * log_s + (1.0 + 1.0 / xi_val) * np.sum(np.log(z)))

        a = math.log(lo_sig)
        b = math.log(hi_sig)
        phi = 0.5 * (math.sqrt(5.0) - 1.0)
        c1 = b - phi * (b - a)
        c2 = a + phi * (b - a)
        f1 = _nll_sigma(c1)
        f2 = _nll_sigma(c2)
        for _ in range(36):
            if f1 < f2:
                b, c2, f2 = c2, c1, f1
                c1 = b - phi * (b - a)
                f1 = _nll_sigma(c1)
            else:
                a, c1, f1 = c1, c2, f2
                c2 = a + phi * (b - a)
                f2 = _nll_sigma(c2)
        best_log_s = 0.5 * (a + b)
        return (_nll_sigma(best_log_s), math.exp(best_log_s))

    xi_grid = np.linspace(-0.40, 3.0, 69)
    best_xi = 0.0
    best_nll = 1e30
    for xv in xi_grid:
        nll, _ = _neg_profile_ll(float(xv))
        if nll < best_nll:
            best_nll, best_xi = nll, float(xv)

    lo_x = max(-0.48, best_xi - 0.08)
    hi_x = min(4.0, best_xi + 0.08)
    phi = 0.5 * (math.sqrt(5.0) - 1.0)
    x1 = hi_x - phi * (hi_x - lo_x)
    x2 = lo_x + phi * (hi_x - lo_x)
    f1, _ = _neg_profile_ll(x1)
    f2, _ = _neg_profile_ll(x2)
    for _ in range(28):
        if f1 < f2:
            hi_x, x2, f2 = x2, x1, f1
            x1 = hi_x - phi * (hi_x - lo_x)
            f1, _ = _neg_profile_ll(x1)
        else:
            lo_x, x1, f1 = x1, x2, f2
            x2 = lo_x + phi * (hi_x - lo_x)
            f2, _ = _neg_profile_ll(x2)

    xi_hat = 0.5 * (lo_x + hi_x)
    _, sig_hat = _neg_profile_ll(xi_hat)

    if xi_hat >= 1.0:
        moment_status = "INFINITE_MEAN_AND_VARIANCE_RISK"
    elif xi_hat >= 0.5:
        moment_status = "INFINITE_MOMENT_RISK"
    else:
        moment_status = "FINITE_SECOND_MOMENT"

    status = "EXPLORATORY_MIN_TAIL_EVENTS" if n_exc < min_exceedances_warn else "OK"

    p_u = n_exc / arr.shape[0]
    p_tail = 0.01
    ratio = p_u / p_tail
    if abs(xi_hat) < 1e-6:
        var_99 = u + sig_hat * math.log(max(ratio, 1e-12))
        es_99: Optional[float] = var_99 + sig_hat
    else:
        var_99 = u + (sig_hat / xi_hat) * (ratio ** xi_hat - 1.0)
        if xi_hat >= 1.0:
            es_99 = None
        else:
            es_99 = (var_99 + sig_hat - xi_hat * u) / (1.0 - xi_hat)

    return GPDFitResult(
        status=status,
        moment_status=moment_status,
        n_exceedances=n_exc,
        threshold=u,
        xi=float(xi_hat),
        sigma=float(sig_hat),
        var_99=float(var_99),
        es_99=float(es_99) if es_99 is not None else None,
    )


def _empirical_lower_tail_copula(r1: np.ndarray, r2: np.ndarray, q: float) -> Tuple[float, int]:
    u = _rank_copula_transform(r1)
    v = _rank_copula_transform(r2)
    co = int(np.sum((u <= q) & (v <= q)))
    lam = float(co / (r1.shape[0] * q))
    return (min(1.0, lam), co)


def _causal_1d_wasserstein_shift(base: np.ndarray, recent: np.ndarray, n_q: int = 500) -> Tuple[float, float, float]:
    """Exact 1D W1, W2, and shape_share between strictly preceding base and recent windows."""
    u_grid = (np.arange(n_q, dtype=np.float64) + 0.5) / n_q
    q_b = np.quantile(base, u_grid)
    q_r = np.quantile(recent, u_grid)
    diff = q_r - q_b
    w1 = float(np.mean(np.abs(diff)))
    w2_sq = float(np.mean(diff * diff))
    w2 = math.sqrt(max(w2_sq, 0.0))
    mu_b, mu_r = float(np.mean(q_b)), float(np.mean(q_r))
    s_b, s_r = float(np.std(q_b)), float(np.std(q_r))
    loc = (mu_r - mu_b) ** 2
    scl = (s_r - s_b) ** 2
    shp = max(0.0, w2_sq - loc - scl)
    shape_share = shp / w2_sq if w2_sq > 1e-15 else 0.0
    return (w1, w2, shape_share)


def price_option_portfolio_crash_stress(
    spot: float,
    rate: float,
    legs: Sequence[OptionLegSpec],
    spot_shock: float,
    iv_jump: float,
    spread_widening_mult: float = 3.0,
) -> OptionCrashStressResult:
    """
    Exact BSM full-repricing option-portfolio crash stress with IV jump & bid-ask slippage,
    explicitly contrasting against 1st-order Delta and 2nd-order Delta-Gamma Taylor proxies.
    """
    if not legs:
        raise ValueError("legs must not be empty")
    if spot <= 0.0 or spot_shock <= -0.95:
        raise ValueError("Invalid spot or spot_shock")

    stressed_spot = spot * (1.0 + spot_shock)
    ds = stressed_spot - spot

    init_val = 0.0
    stressed_val = 0.0
    delta_pnl = 0.0
    dg_pnl = 0.0
    slippage = 0.0

    for leg in legs:
        base_g = bsm_price_and_greeks(spot, leg.strike, leg.time_to_expiry, rate, leg.vol, leg.option_type)
        stressed_vol = max(1e-4, leg.vol + iv_jump)
        str_g = bsm_price_and_greeks(
            stressed_spot, leg.strike, leg.time_to_expiry, rate, stressed_vol, leg.option_type
        )
        scale = leg.quantity * leg.multiplier
        init_val += scale * base_g["price"]
        stressed_val += scale * str_g["price"]
        delta_pnl += scale * base_g["delta"] * ds
        dg_pnl += scale * (base_g["delta"] * ds + 0.5 * base_g["gamma"] * ds * ds + base_g["vega"] * iv_jump)
        slippage += abs(scale) * str_g["price"] * leg.base_half_spread_pct * spread_widening_mult

    exact_pnl = stressed_val - init_val
    underest = delta_pnl - exact_pnl
    net_pnl = exact_pnl - slippage

    return OptionCrashStressResult(
        scenario_spot_shock=float(spot_shock),
        scenario_iv_jump=float(iv_jump),
        spread_widening_mult=float(spread_widening_mult),
        initial_portfolio_value=float(init_val),
        exact_bsm_pnl=float(exact_pnl),
        delta_linear_pnl=float(delta_pnl),
        delta_gamma_taylor_pnl=float(dg_pnl),
        convexity_underestimation_usd=float(underest),
        liquidity_slippage_usd=float(slippage),
        net_stressed_pnl=float(net_pnl),
    )


def evt_copula_regime_break(
    r_asset: Sequence[float],
    r_market: Sequence[float],
    *,
    event_time_ns: Any = None,
    available_at_asset_ns: Any = None,
    available_at_market_ns: Any = None,
    as_of_ns: Any = None,
    pit_policy: str = "STRICT_PIT",
    pot_quantile: float = 0.90,
    copula_tail_q: float = 0.10,
    recent_window: int = 60,
    n_bootstrap: int = 200,
    block_size: int = 8,
    min_tail_events: int = 15,
    seed: int = 42,
    option_spot: Optional[float] = None,
    option_rate: float = 0.04,
    option_legs: Optional[Sequence[OptionLegSpec]] = None,
) -> EVTCopulaRegimeBreakResult:
    """
    Direction 4: EVT (POT/GPD) + Lower-Tail Copula (Block-Bootstrap CI) + Causal 1D OT Shift
    + Exact BSM Full-Repricing Option Crash Stress.
    """
    ra = _validate_finite_array(r_asset, "r_asset", min_len=30)
    rm = _validate_finite_array(r_market, "r_market", min_len=30)
    n = ra.shape[0]
    if rm.shape[0] != n:
        raise ValueError(f"r_asset length {n} != r_market length {rm.shape[0]}")
    if recent_window < 15 or recent_window >= n - 15:
        raise ValueError(f"recent_window={recent_window} must leave at least 15 observations in base window")

    pit_res = validate_pit_streams(
        n_obs=n,
        pit_policy=pit_policy,
        event_time=event_time_ns if pit_policy == "STRICT_PIT" else None,
        available_streams=(
            {"available_at_asset_ns": available_at_asset_ns, "available_at_market_ns": available_at_market_ns}
            if pit_policy == "STRICT_PIT"
            else None
        ),
        as_of=as_of_ns if pit_policy == "STRICT_PIT" else None,
        require_monotonic_event_time=(pit_policy == "STRICT_PIT"),
    )

    if pit_policy == "STRICT_PIT" and not pit_res.pit_verified:
        refused_gpd = GPDFitResult(
            "REFUSED_PIT_VIOLATION", "UNESTIMATED", 0, float("nan"), float("nan"), float("nan"), float("nan"), None
        )
        return EVTCopulaRegimeBreakResult(
            status="PIT_LEAKAGE_REJECTED",
            regime_label="REFUSED_PIT_VIOLATION",
            pit_result=pit_res,
            calibration_status=CALIBRATION_STATUS,
            production_weight=PRODUCTION_WEIGHT,
            gpd_asset=refused_gpd,
            gpd_market=refused_gpd,
            lower_tail_copula_lambda=float("nan"),
            copula_block_ci_low=float("nan"),
            copula_block_ci_high=float("nan"),
            copula_bootstrap_valid_rate=0.0,
            copula_n_co_exceedances=0,
            causal_w1_shift=float("nan"),
            causal_w2_shift=float("nan"),
            causal_w2_shape_share=float("nan"),
            full_sample_pearson_corr=float("nan"),
            recent_vs_base_vol_ratio=float("nan"),
            joint_early_warning_score=float("nan"),
            option_stress=None,
        )

    gpd_a = fit_pot_gpd_strict(-ra, threshold_quantile=pot_quantile, min_exceedances_hard=min_tail_events)
    gpd_m = fit_pot_gpd_strict(-rm, threshold_quantile=pot_quantile, min_exceedances_hard=min_tail_events)

    lam_obs, n_co = _empirical_lower_tail_copula(ra, rm, copula_tail_q)
    rng = np.random.default_rng(seed)
    boot_vals: List[float] = []
    n_blocks = int(math.ceil(n / block_size))
    for _ in range(n_bootstrap):
        starts = rng.integers(0, n, size=n_blocks)
        idx_list = [(np.arange(s, s + block_size) % n) for s in starts]
        b_idx = np.concatenate(idx_list)[:n]
        lam_b, co_b = _empirical_lower_tail_copula(ra[b_idx], rm[b_idx], copula_tail_q)
        if co_b >= max(3, int(0.25 * min_tail_events)):
            boot_vals.append(lam_b)

    valid_rate = len(boot_vals) / float(n_bootstrap)
    if boot_vals:
        ci_low = float(np.quantile(boot_vals, 0.025))
        ci_high = float(np.quantile(boot_vals, 0.975))
    else:
        ci_low = float("nan")
        ci_high = float("nan")

    joint_loss = -0.5 * (ra + rm)
    base_win = joint_loss[: n - recent_window]
    rec_win = joint_loss[n - recent_window :]
    w1_s, w2_s, w2_shape = _causal_1d_wasserstein_shift(base_win, rec_win)

    pearson = float(np.corrcoef(ra, rm)[0, 1])
    base_vol = float(np.std(ra[: n - recent_window]))
    rec_vol = float(np.std(ra[n - recent_window :]))
    vol_ratio = rec_vol / max(base_vol, 1e-12)

    if gpd_a.status == "REFUSED_INSUFFICIENT_EXCEEDANCES" or gpd_m.status == "REFUSED_INSUFFICIENT_EXCEEDANCES":
        return EVTCopulaRegimeBreakResult(
            status="REFUSED_INSUFFICIENT_EXCEEDANCES",
            regime_label="REFUSED_INSUFFICIENT_DATA",
            pit_result=pit_res,
            calibration_status=CALIBRATION_STATUS,
            production_weight=PRODUCTION_WEIGHT,
            gpd_asset=gpd_a,
            gpd_market=gpd_m,
            lower_tail_copula_lambda=lam_obs,
            copula_block_ci_low=ci_low,
            copula_block_ci_high=ci_high,
            copula_bootstrap_valid_rate=valid_rate,
            copula_n_co_exceedances=n_co,
            causal_w1_shift=w1_s,
            causal_w2_shift=w2_s,
            causal_w2_shape_share=w2_shape,
            full_sample_pearson_corr=pearson,
            recent_vs_base_vol_ratio=vol_ratio,
            joint_early_warning_score=float("nan"),
            option_stress=None,
        )

    xi_max = max(gpd_a.xi, gpd_m.xi)
    base_scale = max(float(np.std(base_win)), 1e-6)
    ot_norm = w2_s / base_scale
    ew_score = float((1.0 + max(0.0, xi_max)) * (0.5 + lam_obs) * (0.5 + ot_norm))

    if gpd_a.moment_status != "FINITE_SECOND_MOMENT" or gpd_m.moment_status != "FINITE_SECOND_MOMENT":
        regime_label = "INFINITE_MOMENT_CRISIS"
    elif lam_obs >= 0.45 and ot_norm >= 0.65:
        regime_label = "TAIL_CONTAGION_BREAK"
    elif lam_obs >= 0.35 or ot_norm >= 0.50 or xi_max >= 0.25:
        regime_label = "ELEVATED_TAIL_STRESS"
    else:
        regime_label = "NORMAL"

    overall_status = (
        "EXPLORATORY_MIN_TAIL_EVENTS"
        if (gpd_a.status == "EXPLORATORY_MIN_TAIL_EVENTS" or gpd_m.status == "EXPLORATORY_MIN_TAIL_EVENTS")
        else "OK"
    )

    opt_stress: Optional[OptionCrashStressResult] = None
    if option_legs is not None and option_spot is not None:
        if regime_label in ("INFINITE_MOMENT_CRISIS", "TAIL_CONTAGION_BREAK"):
            shock = -min(0.35, max(0.18, gpd_a.var_99 * 3.0))
            iv_j = min(0.40, max(0.18, 0.25 * (0.5 + lam_obs)))
            sp_mult = 3.5
        elif regime_label == "ELEVATED_TAIL_STRESS":
            shock = -min(0.20, max(0.10, gpd_a.var_99 * 2.0))
            iv_j = 0.12
            sp_mult = 2.0
        else:
            shock = -0.05
            iv_j = 0.04
            sp_mult = 1.2
        opt_stress = price_option_portfolio_crash_stress(
            spot=option_spot,
            rate=option_rate,
            legs=option_legs,
            spot_shock=shock,
            iv_jump=iv_j,
            spread_widening_mult=sp_mult,
        )

    return EVTCopulaRegimeBreakResult(
        status=overall_status,
        regime_label=regime_label,
        pit_result=pit_res,
        calibration_status=CALIBRATION_STATUS,
        production_weight=PRODUCTION_WEIGHT,
        gpd_asset=gpd_a,
        gpd_market=gpd_m,
        lower_tail_copula_lambda=lam_obs,
        copula_block_ci_low=ci_low,
        copula_block_ci_high=ci_high,
        copula_bootstrap_valid_rate=valid_rate,
        copula_n_co_exceedances=n_co,
        causal_w1_shift=w1_s,
        causal_w2_shift=w2_s,
        causal_w2_shape_share=w2_shape,
        full_sample_pearson_corr=pearson,
        recent_vs_base_vol_ratio=vol_ratio,
        joint_early_warning_score=ew_score,
        option_stress=opt_stress,
    )
