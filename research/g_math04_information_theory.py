"""SQRC V3.1 G-MATH04: 信息论与期权因子增量信息/去冗余研究模块（权重 0.0）。

所属框架：SQRC V3.1 数学升级任务 G-MATH04（信息论）
互补定位：严格互补 MATH01（PR #275, quant_lab/mre/incremental_information.py），
  MATH01 仅计算同日同样本的线性/秩偏相关（Partial Rank IC + SVD 投影），并显式声明
  "Partial rank IC is not CMI"。本模块提供纯信息论非线性工具：
  1. 离散香农熵（含 Miller-Madow 有限样本偏差修正）、Kozachenko-Leonenko k-NN 微分熵、
     KL 散度（含支撑集零概率平滑门控）与有界对称 Jensen-Shannon 散度。
  2. 基于高斯 Copula / 秩均匀变换的 KSG (2004) 互信息与 Frenzel-Pompe (2007) 条件互信息
     CMI I(X; Y | Z)，严格满足单调变换不变性并抗厚尾；附快速分位数分箱 CMI 基线及
     维数灾难显式门控（HIGH_DIM_Z_WARNING）。
  3. Runge (2018) 局部近邻条件置换检验（Local Conditional Permutation Test），用于消除
     k-NN 估计器的有限样本正偏置并输出非参数 p 值。
  4. 交互信息 / PID 协同-冗余分解 II(X; Y; Z) = I(X; Y | Z) - I(X; Y)，区分冗余因子
     (II < 0) 与协同因子 (II > 0，如 IV 偏斜 × 期权方向流交互)。
  5. CMI / JMI / mRMR 序贯去冗余因子选择器，内置 Benjamini-Yekutieli (BY) FDR 门控。

研究纪律：
  - PRODUCTION_WEIGHT = 0.0
  - CALIBRATION_STATUS = "UNCALIBRATED"
  - 不修改 SQRC V3.0 统一框架、已封存 O02/O03/O04 或 MATH01 PR #275
  - 不使用付费数据、不进行未经批准的历史回测、不接入真实交易
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

# ---------------------------------------------------------------------------
# SQRC Governance Constants (Strict Research Discipline)
# ---------------------------------------------------------------------------
MODULE_NAME: str = "SQRC-G-MATH04-InformationTheory"
MODULE_VERSION: str = "0.2.1"
RESEARCH_ONLY: bool = True
FRAMEWORK_VERSION: str = "SQRC-V3.1"
PRODUCTION_WEIGHT: float = 0.0
CALIBRATION_STATUS: str = "UNCALIBRATED"
COMPLEMENTS_MODULE: str = "quant_lab/mre/incremental_information.py (MATH01 PR #275)"

_EULER_MASCHERONI: float = 0.577215664901532860606512090082402431
_LN2: float = math.log(2.0)


# ---------------------------------------------------------------------------
# Pure-NumPy Mathematical Primitives (Zero Fragile Dependencies)
# ---------------------------------------------------------------------------
def digamma_int(n: Union[int, np.ndarray]) -> Union[float, np.ndarray]:
    """Exact digamma function psi(n) for positive integers n >= 1.

    Uses psi(n) = -gamma + sum_{j=1}^{n-1} 1/j via precomputed harmonic table
    for arrays, exact to IEEE-754 float64 precision.
    """
    if isinstance(n, (int, np.integer)):
        nv = int(n)
        if nv < 1:
            raise ValueError(f"digamma_int requires n >= 1, got {nv}")
        if nv == 1:
            return -_EULER_MASCHERONI
        # Harmonic sum
        return -_EULER_MASCHERONI + float(np.sum(1.0 / np.arange(1, nv, dtype=np.float64)))

    arr = np.asarray(n, dtype=np.int64)
    if arr.size == 0:
        return np.array([], dtype=np.float64)
    if np.any(arr < 1):
        raise ValueError("digamma_int requires all entries >= 1")
    max_n = int(np.max(arr))
    table = np.empty(max_n + 1, dtype=np.float64)
    table[0] = np.nan
    table[1] = -_EULER_MASCHERONI
    if max_n >= 2:
        inv = 1.0 / np.arange(1, max_n, dtype=np.float64)
        table[2:] = -_EULER_MASCHERONI + np.cumsum(inv)
    return table[arr]


def norm_ppf(u: np.ndarray) -> np.ndarray:
    """Vectorized inverse standard normal CDF (Acklam's rational approximation).

    Relative error < 1.15e-9 across (0, 1).
    """
    p = np.asarray(u, dtype=np.float64)
    p = np.clip(p, 1e-15, 1.0 - 1e-15)

    a = np.array([
        -3.969683028665376e+01,
        2.209460984245205e+02,
        -2.759285104469687e+02,
        1.383577518672690e+02,
        -3.066479806614716e+01,
        2.506628277459239e+00,
    ], dtype=np.float64)
    b = np.array([
        -5.447609879822406e+01,
        1.615858368580409e+02,
        -1.556989798598866e+02,
        6.680131188771972e+01,
        -1.328068155288572e+01,
    ], dtype=np.float64)
    c = np.array([
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
        4.374664141464968e+00,
        2.938163982698783e+00,
    ], dtype=np.float64)
    d = np.array([
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e+00,
        3.754408661907416e+00,
    ], dtype=np.float64)

    p_low = 0.02425
    p_high = 1.0 - p_low
    out = np.empty_like(p, dtype=np.float64)

    low_mask = p < p_low
    high_mask = p > p_high
    mid_mask = ~(low_mask | high_mask)

    if np.any(low_mask):
        q = np.sqrt(-2.0 * np.log(p[low_mask]))
        num = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
        den = ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
        out[low_mask] = num / den

    if np.any(mid_mask):
        q = p[mid_mask] - 0.5
        r = q * q
        num = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
        den = (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        out[mid_mask] = num / den

    if np.any(high_mask):
        q = np.sqrt(-2.0 * np.log(1.0 - p[high_mask]))
        num = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
        den = ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
        out[high_mask] = num / den

    return out


def _average_ranks_1d(x: np.ndarray) -> Tuple[np.ndarray, float]:
    """Compute 1-based average ranks for a 1D array and return (ranks, tie_fraction)."""
    arr = np.asarray(x, dtype=np.float64)
    n = arr.shape[0]
    if n == 0:
        return np.array([], dtype=np.float64), 0.0
    order = np.argsort(arr, kind="mergesort")
    sorted_vals = arr[order]
    ranks_sorted = np.empty(n, dtype=np.float64)

    # Identify runs of equal values
    diff = np.empty(n, dtype=bool)
    diff[0] = True
    diff[1:] = sorted_vals[1:] != sorted_vals[:-1]
    starts = np.flatnonzero(diff)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = n

    for s, e in zip(starts, ends):
        # 1-based average rank for [s, e)
        avg_r = 0.5 * (s + 1 + e)
        ranks_sorted[s:e] = avg_r

    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = ranks_sorted
    n_unique = len(starts)
    tie_fraction = 1.0 - (n_unique / float(n))
    return ranks, float(tie_fraction)


def _as_2d(a: Union[np.ndarray, Sequence[float]]) -> np.ndarray:
    arr = np.asarray(a, dtype=np.float64)
    if arr.ndim == 1:
        return arr[:, None]
    if arr.ndim == 2:
        return arr
    raise ValueError(f"Expected 1D or 2D array, got shape {arr.shape}")


def _align_complete_cases(
    *arrays: Optional[Union[np.ndarray, Sequence[float]]]
) -> Tuple[List[Optional[np.ndarray]], int, int, float]:
    """Complete-case row alignment dropping any row with NaN or Inf (no imputation)."""
    converted: List[Optional[np.ndarray]] = []
    n_total: Optional[int] = None
    for a in arrays:
        if a is None:
            converted.append(None)
            continue
        arr2 = _as_2d(a)
        if n_total is None:
            n_total = arr2.shape[0]
        elif arr2.shape[0] != n_total:
            raise ValueError(
                f"Sample length mismatch: expected {n_total}, got {arr2.shape[0]}"
            )
        converted.append(arr2)

    if n_total is None or n_total == 0:
        return converted, 0, 0, 0.0

    valid_mask = np.ones(n_total, dtype=bool)
    for arr2 in converted:
        if arr2 is not None and arr2.shape[1] > 0:
            valid_mask &= np.all(np.isfinite(arr2), axis=1)

    n_valid = int(np.sum(valid_mask))
    coverage = float(n_valid) / float(n_total)
    aligned = [
        None if arr2 is None else arr2[valid_mask].copy() for arr2 in converted
    ]
    return aligned, n_valid, n_total, coverage


def transform_marginals(
    a: np.ndarray,
    method: str = "gaussian_copula",
    jitter: float = 0.0,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, float]:
    """Apply marginal transform column-wise.

    Parameters
    ----------
    a : (N, d) array
    method : "gaussian_copula" | "rank_uniform" | "none"
    jitter : tiny deterministic noise scale to break exact ties in k-NN
    rng : optional numpy Generator

    Returns
    -------
    (transformed_array, max_tie_fraction)
    """
    arr = _as_2d(a)
    n, d = arr.shape
    if n == 0 or d == 0:
        return arr.copy(), 0.0

    out = np.empty_like(arr, dtype=np.float64)
    max_tie = 0.0

    for j in range(d):
        col = arr[:, j]
        ranks, tie_frac = _average_ranks_1d(col)
        if tie_frac > max_tie:
            max_tie = tie_frac
        if method == "gaussian_copula":
            u = ranks / float(n + 1)
            out[:, j] = norm_ppf(u)
        elif method == "rank_uniform":
            out[:, j] = ranks / float(n + 1)
        elif method == "none":
            out[:, j] = col
        else:
            raise ValueError(
                f"Unknown transform '{method}'. Expected 'gaussian_copula', 'rank_uniform', or 'none'."
            )

    if jitter > 0.0:
        gen = rng if rng is not None else np.random.default_rng(42)
        scale = np.std(out, axis=0)
        scale = np.where(scale > 0.0, scale, 1.0)
        out = out + gen.normal(0.0, jitter, size=out.shape) * scale

    return out, max_tie


def _chebyshev_dist_matrix(a: np.ndarray) -> np.ndarray:
    """Pairwise L_inf (Chebyshev) distance matrix with +inf on the diagonal."""
    n = a.shape[0]
    if a.shape[1] == 0:
        dmat = np.zeros((n, n), dtype=np.float64)
        np.fill_diagonal(dmat, np.inf)
        return dmat
    dmat = np.max(np.abs(a[:, None, :] - a[None, :, :]), axis=2)
    np.fill_diagonal(dmat, np.inf)
    return dmat


def _euclidean_dist_matrix(a: np.ndarray) -> np.ndarray:
    """Pairwise L_2 (Euclidean) distance matrix with +inf on the diagonal."""
    diff = a[:, None, :] - a[None, :, :]
    dmat = np.sqrt(np.sum(diff * diff, axis=2))
    np.fill_diagonal(dmat, np.inf)
    return dmat


def _base_scale(base: str) -> Tuple[float, str]:
    if base == "nat":
        return 1.0, "nats"
    if base == "bit":
        return 1.0 / _LN2, "bits"
    raise ValueError(f"Unsupported logarithm base '{base}'; use 'nat' or 'bit'.")


# ---------------------------------------------------------------------------
# Result Dataclasses
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class EntropyResult:
    entropy: float
    mle_entropy: float
    bias_correction: float
    n_samples: int
    n_observed_bins: int
    unit: str
    status: str = "OK"
    warnings: Tuple[str, ...] = ()


@dataclass(frozen=True)
class DifferentialEntropyResult:
    entropy: float
    n_samples: int
    n_total: int
    coverage: float
    dim: int
    k: int
    metric: str
    unit: str = "nats"
    status: str = "OK"
    warnings: Tuple[str, ...] = ()


@dataclass(frozen=True)
class DivergenceResult:
    divergence: float
    distance: Optional[float]  # sqrt(JS) for Jensen-Shannon, None for KL
    unit: str
    support_mismatch: bool
    smoothed: bool
    status: str = "OK"
    warnings: Tuple[str, ...] = ()


@dataclass(frozen=True)
class CMIResult:
    cmi: float  # clipped >= 0
    cmi_raw: float  # unclipped (can be slightly negative under null)
    n_samples: int
    n_total: int
    coverage: float
    dim_x: int
    dim_y: int
    dim_z: int
    estimator: str
    unit: str = "nats"
    tie_fraction: float = 0.0
    high_dim_z_warning: bool = False
    negative_cmi_flag: bool = False
    status: str = "OK"
    warnings: Tuple[str, ...] = ()


@dataclass(frozen=True)
class PermutationTestResult:
    cmi_observed: float  # raw observed CMI
    cmi_clipped: float  # max(0, observed)
    cmi_bias_corrected: float  # max(0, observed - null_mean)
    p_value: float
    null_mean: float
    null_std: float
    z_score: float
    n_permutations: int
    n_samples: int
    dim_z: int
    high_dim_z_warning: bool = False
    effective_method: str = "iid_or_local_conditional"
    missing_rows_dropped: int = 0
    status: str = "OK"
    warnings: Tuple[str, ...] = ()


@dataclass(frozen=True)
class InteractionInfoResult:
    mi_xy: float
    cmi_xy_given_z: float
    interaction_info: float  # II(X; Y; Z) = I(X; Y | Z) - I(X; Y)
    redundancy_ratio: Optional[float]  # 1 - CMI/MI when MI > 0
    regime: str  # "SYNERGY" | "REDUNDANCY" | "NEUTRAL" | "UNIDENTIFIABLE"
    n_samples: int
    warnings: Tuple[str, ...] = ()


@dataclass(frozen=True)
class FactorSelectionStep:
    step: int
    selected_factor: Optional[str]
    score: float
    cmi_conditional: float
    p_value: float
    q_value_by: float
    interaction_info_vs_first: Optional[float]
    accepted: bool
    reason: str
    candidates_evaluated: Dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class FactorSelectionResult:
    method: str
    selected_factors: Tuple[str, ...]
    rejected_factors: Dict[str, str]
    steps: Tuple[FactorSelectionStep, ...]
    alpha: float
    min_cmi: float
    n_samples: int
    warnings: Tuple[str, ...] = ()
    production_weight: float = PRODUCTION_WEIGHT
    calibration_status: str = CALIBRATION_STATUS


@dataclass(frozen=True)
class OptionFactorIncrementalReport:
    partial_rank_ic: Optional[float]
    raw_rank_ic: Optional[float]
    mi_unconditional: float
    cmi_conditional: float
    cmi_bias_corrected: float
    p_value: float
    interaction_info: float
    interaction_regime: str
    n_samples: int
    coverage: float
    dim_baseline: int
    high_dim_z_warning: bool
    verdict: str
    warnings: Tuple[str, ...] = ()
    production_weight: float = PRODUCTION_WEIGHT
    calibration_status: str = CALIBRATION_STATUS


# ---------------------------------------------------------------------------
# 1. Entropy & Divergence Estimators
# ---------------------------------------------------------------------------
def shannon_entropy_discrete(
    data: Sequence[Union[int, float, str]],
    *,
    is_counts: bool = False,
    base: str = "nat",
    miller_madow: bool = True,
) -> EntropyResult:
    """Discrete Shannon entropy with optional Miller-Madow finite-sample bias correction.

    H_MM = -sum_{i=1}^K p_i ln p_i + (K - 1) / (2N)
    """
    scale, unit = _base_scale(base)
    warnings_list: List[str] = []

    if is_counts:
        counts = np.asarray(data, dtype=np.float64)
        if counts.size == 0 or np.any(counts < 0) or not np.all(np.isfinite(counts)):
            raise ValueError("Counts must be finite and non-negative.")
        counts = counts[counts > 0]
        n = float(np.sum(counts))
        if n <= 0:
            return EntropyResult(
                entropy=0.0,
                mle_entropy=0.0,
                bias_correction=0.0,
                n_samples=0,
                n_observed_bins=0,
                unit=unit,
                status="EMPTY_INPUT",
                warnings=("EMPTY_INPUT",),
            )
    else:
        arr = np.asarray(data)
        if arr.size == 0:
            return EntropyResult(
                entropy=0.0,
                mle_entropy=0.0,
                bias_correction=0.0,
                n_samples=0,
                n_observed_bins=0,
                unit=unit,
                status="EMPTY_INPUT",
                warnings=("EMPTY_INPUT",),
            )
        # Filter NaN for float arrays
        if np.issubdtype(arr.dtype, np.floating):
            arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            return EntropyResult(
                entropy=0.0,
                mle_entropy=0.0,
                bias_correction=0.0,
                n_samples=0,
                n_observed_bins=0,
                unit=unit,
                status="ALL_NAN",
                warnings=("ALL_NAN",),
            )
        _, counts_int = np.unique(arr, return_counts=True)
        counts = counts_int.astype(np.float64)
        n = float(np.sum(counts))

    k_obs = int(counts.size)
    probs = counts / n
    h_mle = float(-np.sum(probs * np.log(probs)))
    bias = ((k_obs - 1.0) / (2.0 * n)) if miller_madow and n > 0 else 0.0
    if k_obs > n / 5.0 and n > 0:
        warnings_list.append("UNDERSAMPLED_BINS_WARNING")

    return EntropyResult(
        entropy=(h_mle + bias) * scale,
        mle_entropy=h_mle * scale,
        bias_correction=bias * scale,
        n_samples=int(round(n)),
        n_observed_bins=k_obs,
        unit=unit,
        status="OK",
        warnings=tuple(warnings_list),
    )


def differential_entropy_kl(
    x: Union[np.ndarray, Sequence[float]],
    *,
    k: int = 5,
    metric: str = "chebyshev",
) -> DifferentialEntropyResult:
    """Kozachenko-Leonenko (1987) k-NN differential entropy estimator (nats).

    h_KL(X) = psi(N) - psi(k) + ln(c_d) + (d / N) * sum_{i=1}^N ln(eps_i)
    where c_d = 2^d for Chebyshev (L_inf) and pi^{d/2} / Gamma(d/2 + 1) for Euclidean (L_2).
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    [x_clean], n, n_total, coverage = _align_complete_cases(x)
    assert x_clean is not None
    d = x_clean.shape[1]
    warnings_list: List[str] = []

    if n <= k:
        return DifferentialEntropyResult(
            entropy=float("nan"),
            n_samples=n,
            n_total=n_total,
            coverage=coverage,
            dim=d,
            k=k,
            metric=metric,
            status="INSUFFICIENT_SAMPLES",
            warnings=("INSUFFICIENT_SAMPLES",),
        )

    stds = np.std(x_clean, axis=0)
    if np.any(stds <= 0.0):
        return DifferentialEntropyResult(
            entropy=float("-inf"),
            n_samples=n,
            n_total=n_total,
            coverage=coverage,
            dim=d,
            k=k,
            metric=metric,
            status="CONSTANT_INPUT",
            warnings=("CONSTANT_INPUT",),
        )

    if metric == "chebyshev":
        dmat = _chebyshev_dist_matrix(x_clean)
        ln_cd = d * _LN2
    elif metric == "euclidean":
        dmat = _euclidean_dist_matrix(x_clean)
        ln_cd = 0.5 * d * math.log(math.pi) - math.lgamma(0.5 * d + 1.0)
    else:
        raise ValueError(f"Unknown metric '{metric}'; use 'chebyshev' or 'euclidean'.")

    eps = np.partition(dmat, k - 1, axis=1)[:, k - 1]
    zero_mask = eps <= 0.0
    if np.any(zero_mask):
        warnings_list.append("EXACT_TIES_DETECTED")
        pos = eps[~zero_mask]
        if pos.size == 0:
            return DifferentialEntropyResult(
                entropy=float("-inf"),
                n_samples=n,
                n_total=n_total,
                coverage=coverage,
                dim=d,
                k=k,
                metric=metric,
                status="DEGENERATE_TIES",
                warnings=tuple(warnings_list),
            )
        eps = np.where(zero_mask, float(np.min(pos)) * 0.5, eps)

    h = (
        float(digamma_int(n))
        - float(digamma_int(k))
        + ln_cd
        + (float(d) / float(n)) * float(np.sum(np.log(eps)))
    )
    return DifferentialEntropyResult(
        entropy=h,
        n_samples=n,
        n_total=n_total,
        coverage=coverage,
        dim=d,
        k=k,
        metric=metric,
        status="OK",
        warnings=tuple(warnings_list),
    )


def kl_divergence(
    p: Sequence[float],
    q: Sequence[float],
    *,
    smoothing: float = 1e-12,
    base: str = "nat",
) -> DivergenceResult:
    """Discrete KL divergence D_KL(P || Q) with explicit support / zero-probability guard."""
    scale, unit = _base_scale(base)
    p_arr = np.asarray(p, dtype=np.float64)
    q_arr = np.asarray(q, dtype=np.float64)
    if p_arr.shape != q_arr.shape or p_arr.ndim != 1 or p_arr.size == 0:
        raise ValueError("p and q must be non-empty 1D arrays of identical length.")
    if np.any(p_arr < 0) or np.any(q_arr < 0) or not (np.all(np.isfinite(p_arr)) and np.all(np.isfinite(q_arr))):
        raise ValueError("p and q must be finite and non-negative.")
    sp, sq = float(np.sum(p_arr)), float(np.sum(q_arr))
    if sp <= 0.0 or sq <= 0.0:
        raise ValueError("p and q must have strictly positive total mass.")
    if smoothing < 0.0:
        raise ValueError("smoothing must be >= 0.")

    pn = p_arr / sp
    qn = q_arr / sq

    support_mismatch = bool(np.any((pn > 0.0) & (qn == 0.0)))
    warnings_list: List[str] = []
    smoothed = False

    if support_mismatch:
        if smoothing == 0.0:
            return DivergenceResult(
                divergence=float("inf"),
                distance=None,
                unit=unit,
                support_mismatch=True,
                smoothed=False,
                status="SUPPORT_MISMATCH_INFINITE",
                warnings=("SUPPORT_MISMATCH_INFINITE",),
            )
        qn = qn + smoothing
        qn = qn / float(np.sum(qn))
        smoothed = True
        warnings_list.append("SUPPORT_MISMATCH_SMOOTHED")

    mask = pn > 0.0
    d_kl = float(np.sum(pn[mask] * np.log(pn[mask] / qn[mask])))
    d_kl = max(0.0, d_kl) * scale
    return DivergenceResult(
        divergence=d_kl,
        distance=None,
        unit=unit,
        support_mismatch=support_mismatch,
        smoothed=smoothed,
        status="OK",
        warnings=tuple(warnings_list),
    )


def js_divergence(
    p: Sequence[float],
    q: Sequence[float],
    *,
    base: str = "nat",
) -> DivergenceResult:
    """Symmetric, bounded Jensen-Shannon divergence D_JS(P || Q) in [0, ln 2] (nats) or [0, 1] (bits)."""
    scale, unit = _base_scale(base)
    p_arr = np.asarray(p, dtype=np.float64)
    q_arr = np.asarray(q, dtype=np.float64)
    if p_arr.shape != q_arr.shape or p_arr.ndim != 1 or p_arr.size == 0:
        raise ValueError("p and q must be non-empty 1D arrays of identical length.")
    if np.any(p_arr < 0) or np.any(q_arr < 0) or not (np.all(np.isfinite(p_arr)) and np.all(np.isfinite(q_arr))):
        raise ValueError("p and q must be finite and non-negative.")
    sp, sq = float(np.sum(p_arr)), float(np.sum(q_arr))
    if sp <= 0.0 or sq <= 0.0:
        raise ValueError("p and q must have strictly positive total mass.")

    pn = p_arr / sp
    qn = q_arr / sq
    m = 0.5 * (pn + qn)

    support_mismatch = bool(np.any(((pn > 0.0) & (qn == 0.0)) | ((qn > 0.0) & (pn == 0.0))))
    pm = pn > 0.0
    qm = qn > 0.0
    d_pm = float(np.sum(pn[pm] * np.log(pn[pm] / m[pm])))
    d_qm = float(np.sum(qn[qm] * np.log(qn[qm] / m[qm])))
    d_js = max(0.0, 0.5 * (d_pm + d_qm)) * scale
    upper = _LN2 * scale
    d_js = min(d_js, upper)

    return DivergenceResult(
        divergence=d_js,
        distance=math.sqrt(d_js),
        unit=unit,
        support_mismatch=support_mismatch,
        smoothed=False,
        status="OK",
        warnings=(),
    )


# ---------------------------------------------------------------------------
# 2. Mutual Information & Conditional Mutual Information (KSG & Binned)
# ---------------------------------------------------------------------------
def _check_high_dim_z(n: int, dim_z: int, estimator: str = "ksg", n_bins: int = 4) -> Tuple[bool, List[str]]:
    """Curse-of-dimensionality guardrail for conditioning set Z."""
    warnings_list: List[str] = []
    if dim_z <= 0:
        return False, warnings_list

    if estimator == "binned":
        total_cells = n_bins ** (2 + dim_z)
        if dim_z > 3 or total_cells > n / 5.0:
            warnings_list.append("HIGH_DIM_Z_WARNING")
            return True, warnings_list
        return False, warnings_list

    # For k-NN CMI (Frenzel-Pompe / KSG): sample requirement grows exponentially with dim_z
    safe_min_n = int(15 * (2 ** min(dim_z, 12)))
    if dim_z >= 5 or n < safe_min_n:
        warnings_list.append("HIGH_DIM_Z_WARNING")
        return True, warnings_list
    return False, warnings_list


def _ksg_core_from_distances(
    dx: np.ndarray,
    dy: np.ndarray,
    dz: Optional[np.ndarray],
    k: int,
) -> float:
    """Fast vectorized KSG-1 (dz=None) / Frenzel-Pompe (dz!=None) core given distance matrices."""
    n = dx.shape[0]
    if dz is None:
        d_xy = np.maximum(dx, dy)
        eps = np.partition(d_xy, k - 1, axis=1)[:, k - 1]
        nx = np.sum(dx < eps[:, None], axis=1)
        ny = np.sum(dy < eps[:, None], axis=1)
        mi = (
            float(digamma_int(k))
            + float(digamma_int(n))
            - float(np.mean(digamma_int(nx + 1) + digamma_int(ny + 1)))
        )
        return mi

    d_xz = np.maximum(dx, dz)
    d_yz = np.maximum(dy, dz)
    d_xyz = np.maximum(d_xz, dy)
    eps = np.partition(d_xyz, k - 1, axis=1)[:, k - 1]
    nxz = np.sum(d_xz < eps[:, None], axis=1)
    nyz = np.sum(d_yz < eps[:, None], axis=1)
    nz = np.sum(dz < eps[:, None], axis=1)
    cmi = float(digamma_int(k)) - float(
        np.mean(digamma_int(nxz + 1) + digamma_int(nyz + 1) - digamma_int(nz + 1))
    )
    return cmi


def cmi_ksg(
    x: Union[np.ndarray, Sequence[float]],
    y: Union[np.ndarray, Sequence[float]],
    z: Optional[Union[np.ndarray, Sequence[float]]] = None,
    *,
    k: int = 5,
    transform: str = "gaussian_copula",
    jitter: float = 1e-10,
    seed: int = 42,
) -> CMIResult:
    """KSG (2004) / Frenzel-Pompe (2007) k-NN CMI estimator I(X; Y | Z) in nats.

    Default transform='gaussian_copula' maps each marginal via rank-uniform -> Phi^{-1},
    making CMI strictly invariant to monotone transformations and robust to fat tails.
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")

    [x_c, y_c, z_c], n, n_total, coverage = _align_complete_cases(x, y, z)
    assert x_c is not None and y_c is not None
    dx_dim = x_c.shape[1]
    dy_dim = y_c.shape[1]
    dz_dim = 0 if z_c is None else z_c.shape[1]
    warnings_list: List[str] = []

    if n <= k + 1:
        return CMIResult(
            cmi=0.0,
            cmi_raw=float("nan"),
            n_samples=n,
            n_total=n_total,
            coverage=coverage,
            dim_x=dx_dim,
            dim_y=dy_dim,
            dim_z=dz_dim,
            estimator=f"ksg_{transform}",
            status="INSUFFICIENT_SAMPLES",
            warnings=("INSUFFICIENT_SAMPLES",),
        )

    # Check constant / zero-variance X or Y
    if np.all(np.std(x_c, axis=0) <= 0.0) or np.all(np.std(y_c, axis=0) <= 0.0):
        return CMIResult(
            cmi=0.0,
            cmi_raw=0.0,
            n_samples=n,
            n_total=n_total,
            coverage=coverage,
            dim_x=dx_dim,
            dim_y=dy_dim,
            dim_z=dz_dim,
            estimator=f"ksg_{transform}",
            status="CONSTANT_INPUT",
            warnings=("CONSTANT_INPUT",),
        )

    # Drop constant columns in Z (conditioning on a constant adds zero information)
    if z_c is not None and dz_dim > 0:
        non_const_z = np.std(z_c, axis=0) > 0.0
        if not np.all(non_const_z):
            warnings_list.append("CONSTANT_Z_COLUMN_DROPPED")
            if np.any(non_const_z):
                z_c = z_c[:, non_const_z]
                dz_dim = z_c.shape[1]
            else:
                z_c = None
                dz_dim = 0

    high_dim, dim_warns = _check_high_dim_z(n, dz_dim, estimator="ksg")
    warnings_list.extend(dim_warns)

    rng = np.random.default_rng(seed)
    xt, tie_x = transform_marginals(x_c, method=transform, jitter=jitter, rng=rng)
    yt, tie_y = transform_marginals(y_c, method=transform, jitter=jitter, rng=rng)
    tie_z = 0.0
    if z_c is not None:
        zt, tie_z = transform_marginals(z_c, method=transform, jitter=jitter, rng=rng)
    else:
        zt = None

    max_tie = max(tie_x, tie_y, tie_z)
    if max_tie > 0.20:
        warnings_list.append("HEAVY_TIES_WARNING")

    dx_mat = _chebyshev_dist_matrix(xt)
    dy_mat = _chebyshev_dist_matrix(yt)
    dz_mat = _chebyshev_dist_matrix(zt) if zt is not None else None

    cmi_raw = _ksg_core_from_distances(dx_mat, dy_mat, dz_mat, k=k)
    return CMIResult(
        cmi=max(0.0, cmi_raw),
        cmi_raw=cmi_raw,
        n_samples=n,
        n_total=n_total,
        coverage=coverage,
        dim_x=dx_dim,
        dim_y=dy_dim,
        dim_z=dz_dim,
        estimator=f"ksg_{transform}",
        tie_fraction=max_tie,
        high_dim_z_warning=high_dim,
        negative_cmi_flag=bool(cmi_raw < 0.0),
        status="HIGH_DIM_Z_WARNING" if high_dim else "OK",
        warnings=tuple(warnings_list),
    )


def _quantile_bin_1d(col: np.ndarray, n_bins: int) -> np.ndarray:
    """Assign each observation to quantile bin 0..(n_bins-1) via average ranks."""
    ranks, _ = _average_ranks_1d(col)
    n = col.shape[0]
    bins = np.floor((ranks - 1.0) * n_bins / float(n)).astype(np.int64)
    return np.clip(bins, 0, n_bins - 1)


def _joint_entropy_binned(codes: np.ndarray, miller_madow: bool = True) -> float:
    """Empirical Shannon entropy of integer row tuples (nats) with optional Miller-Madow correction."""
    n = codes.shape[0]
    if n == 0:
        return 0.0
    # Pack rows uniquely
    _, counts = np.unique(codes, axis=0, return_counts=True)
    probs = counts.astype(np.float64) / float(n)
    h = float(-np.sum(probs * np.log(probs)))
    if miller_madow:
        h += (counts.size - 1.0) / (2.0 * float(n))
    return h


def cmi_binned(
    x: Union[np.ndarray, Sequence[float]],
    y: Union[np.ndarray, Sequence[float]],
    z: Optional[Union[np.ndarray, Sequence[float]]] = None,
    *,
    n_bins: Optional[int] = None,
    miller_madow: bool = True,
) -> CMIResult:
    """Fast quantile-binned CMI estimator with Miller-Madow correction and dim(Z) guardrail.

    I(X; Y | Z) = H(X, Z) + H(Y, Z) - H(X, Y, Z) - H(Z)
    """
    [x_c, y_c, z_c], n, n_total, coverage = _align_complete_cases(x, y, z)
    assert x_c is not None and y_c is not None
    dx_dim = x_c.shape[1]
    dy_dim = y_c.shape[1]
    dz_dim = 0 if z_c is None else z_c.shape[1]
    warnings_list: List[str] = []

    if n < 10:
        return CMIResult(
            cmi=0.0,
            cmi_raw=float("nan"),
            n_samples=n,
            n_total=n_total,
            coverage=coverage,
            dim_x=dx_dim,
            dim_y=dy_dim,
            dim_z=dz_dim,
            estimator="quantile_binned_mm" if miller_madow else "quantile_binned_mle",
            status="INSUFFICIENT_SAMPLES",
            warnings=("INSUFFICIENT_SAMPLES",),
        )

    if np.all(np.std(x_c, axis=0) <= 0.0) or np.all(np.std(y_c, axis=0) <= 0.0):
        return CMIResult(
            cmi=0.0,
            cmi_raw=0.0,
            n_samples=n,
            n_total=n_total,
            coverage=coverage,
            dim_x=dx_dim,
            dim_y=dy_dim,
            dim_z=dz_dim,
            estimator="quantile_binned_mm" if miller_madow else "quantile_binned_mle",
            status="CONSTANT_INPUT",
            warnings=("CONSTANT_INPUT",),
        )

    if n_bins is None:
        total_dims = dx_dim + dy_dim + dz_dim
        bins_auto = int(math.floor(n ** (1.0 / float(max(2, total_dims + 1)))))
        n_bins = max(2, min(6, bins_auto))
    if n_bins < 2:
        raise ValueError(f"n_bins must be >= 2, got {n_bins}")

    high_dim, dim_warns = _check_high_dim_z(n, dz_dim, estimator="binned", n_bins=n_bins)
    warnings_list.extend(dim_warns)

    bx = np.column_stack([_quantile_bin_1d(x_c[:, j], n_bins) for j in range(dx_dim)])
    by = np.column_stack([_quantile_bin_1d(y_c[:, j], n_bins) for j in range(dy_dim)])

    if z_c is None or dz_dim == 0:
        hx = _joint_entropy_binned(bx, miller_madow=miller_madow)
        hy = _joint_entropy_binned(by, miller_madow=miller_madow)
        hxy = _joint_entropy_binned(np.hstack([bx, by]), miller_madow=miller_madow)
        cmi_raw = hx + hy - hxy
    else:
        bz = np.column_stack([_quantile_bin_1d(z_c[:, j], n_bins) for j in range(dz_dim)])
        hxz = _joint_entropy_binned(np.hstack([bx, bz]), miller_madow=miller_madow)
        hyz = _joint_entropy_binned(np.hstack([by, bz]), miller_madow=miller_madow)
        hxyz = _joint_entropy_binned(np.hstack([bx, by, bz]), miller_madow=miller_madow)
        hz = _joint_entropy_binned(bz, miller_madow=miller_madow)
        cmi_raw = hxz + hyz - hxyz - hz

    return CMIResult(
        cmi=max(0.0, cmi_raw),
        cmi_raw=cmi_raw,
        n_samples=n,
        n_total=n_total,
        coverage=coverage,
        dim_x=dx_dim,
        dim_y=dy_dim,
        dim_z=dz_dim,
        estimator="quantile_binned_mm" if miller_madow else "quantile_binned_mle",
        high_dim_z_warning=high_dim,
        status="HIGH_DIM_Z_WARNING" if high_dim else "OK",
        warnings=tuple(warnings_list),
    )


# ---------------------------------------------------------------------------
# 3. Runge (2018) Local Conditional Permutation Test
# ---------------------------------------------------------------------------
def _build_z_neighbors(dz_mat: np.ndarray, k_perm: int) -> np.ndarray:
    """For each sample i, return indices of its k_perm nearest neighbors in Z (including self)."""
    n = dz_mat.shape[0]
    k_eff = max(2, min(k_perm, n))
    # Temporarily restore 0 on diagonal so self is included in local neighborhood
    d_copy = dz_mat.copy()
    np.fill_diagonal(d_copy, 0.0)
    nbrs = np.argpartition(d_copy, k_eff - 1, axis=1)[:, :k_eff]
    return nbrs


def _local_conditional_permutation(nbrs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Runge (2018) restricted local permutation of indices within Z-neighborhoods.

    Visits nodes in random order and assigns an unused neighbor from the node's
    k_perm-nearest Z-neighborhood; if all local neighbors are already taken,
    draws uniformly from the local neighborhood (preserving P(X|Z)).
    """
    n, k_eff = nbrs.shape
    order = rng.permutation(n)
    used = np.zeros(n, dtype=bool)
    perm = np.empty(n, dtype=np.int64)

    for i in order:
        candidates = nbrs[i]
        # Randomize candidate order
        chosen = -1
        perm_c = rng.permutation(k_eff)
        for idx in perm_c:
            c = int(candidates[idx])
            if not used[c]:
                chosen = c
                used[c] = True
                break
        if chosen == -1:
            chosen = int(candidates[int(rng.integers(0, k_eff))])
        perm[i] = chosen

    return perm


def conditional_permutation_test(
    x: Union[np.ndarray, Sequence[float]],
    y: Union[np.ndarray, Sequence[float]],
    z: Optional[Union[np.ndarray, Sequence[float]]] = None,
    *,
    k: int = 5,
    k_perm: int = 5,
    n_permutations: int = 200,
    transform: str = "gaussian_copula",
    jitter: float = 1e-10,
    seed: int = 42,
) -> PermutationTestResult:
    """Nonparametric conditional independence test H0: X _|_ Y | Z via Runge (2018) local shuffling."""
    if n_permutations < 10:
        raise ValueError(f"n_permutations must be >= 10, got {n_permutations}")

    [x_c, y_c, z_c], n, _, _ = _align_complete_cases(x, y, z)
    assert x_c is not None and y_c is not None
    dz_dim = 0 if z_c is None else z_c.shape[1]
    warnings_list: List[str] = []

    if n <= k + 1:
        return PermutationTestResult(
            cmi_observed=float("nan"),
            cmi_clipped=0.0,
            cmi_bias_corrected=0.0,
            p_value=1.0,
            null_mean=float("nan"),
            null_std=float("nan"),
            z_score=0.0,
            n_permutations=n_permutations,
            n_samples=n,
            dim_z=dz_dim,
            status="INSUFFICIENT_SAMPLES",
            warnings=("INSUFFICIENT_SAMPLES",),
        )

    if np.all(np.std(x_c, axis=0) <= 0.0) or np.all(np.std(y_c, axis=0) <= 0.0):
        return PermutationTestResult(
            cmi_observed=0.0,
            cmi_clipped=0.0,
            cmi_bias_corrected=0.0,
            p_value=1.0,
            null_mean=0.0,
            null_std=0.0,
            z_score=0.0,
            n_permutations=n_permutations,
            n_samples=n,
            dim_z=dz_dim,
            status="CONSTANT_INPUT",
            warnings=("CONSTANT_INPUT",),
        )

    if z_c is not None and dz_dim > 0:
        non_const_z = np.std(z_c, axis=0) > 0.0
        if not np.all(non_const_z):
            warnings_list.append("CONSTANT_Z_COLUMN_DROPPED")
            if np.any(non_const_z):
                z_c = z_c[:, non_const_z]
                dz_dim = z_c.shape[1]
            else:
                z_c = None
                dz_dim = 0

    high_dim, dim_warns = _check_high_dim_z(n, dz_dim, estimator="ksg")
    warnings_list.extend(dim_warns)

    rng = np.random.default_rng(seed)
    xt, tie_x = transform_marginals(x_c, method=transform, jitter=jitter, rng=rng)
    yt, tie_y = transform_marginals(y_c, method=transform, jitter=jitter, rng=rng)
    tie_z = 0.0
    if z_c is not None:
        zt, tie_z = transform_marginals(z_c, method=transform, jitter=jitter, rng=rng)
    else:
        zt = None

    if max(tie_x, tie_y, tie_z) > 0.20:
        warnings_list.append("HEAVY_TIES_WARNING")

    dx_mat = _chebyshev_dist_matrix(xt)
    dy_mat = _chebyshev_dist_matrix(yt)
    dz_mat = _chebyshev_dist_matrix(zt) if zt is not None else None

    obs = _ksg_core_from_distances(dx_mat, dy_mat, dz_mat, k=k)

    nbrs = _build_z_neighbors(dz_mat, k_perm=k_perm) if dz_mat is not None else None
    null_vals = np.empty(n_permutations, dtype=np.float64)

    for b in range(n_permutations):
        if nbrs is None:
            perm = rng.permutation(n)
            # Re-index dx_mat (diagonal stays inf because perm is a bijection)
            dx_p = dx_mat[np.ix_(perm, perm)]
            null_vals[b] = _ksg_core_from_distances(dx_p, dy_mat, None, k=k)
        else:
            perm = _local_conditional_permutation(nbrs, rng)
            # Note: perm may have occasional duplicates if neighborhood exhausted;
            # recompute distance matrix directly from xt[perm] so diagonal is strictly inf.
            dx_p = _chebyshev_dist_matrix(xt[perm])
            null_vals[b] = _ksg_core_from_distances(dx_p, dy_mat, dz_mat, k=k)

    # Exact finite-sample p-value (Phipson & Smyth 2010)
    n_ge = int(np.sum(null_vals >= obs))
    p_val = float(n_ge + 1) / float(n_permutations + 1)
    null_mean = float(np.mean(null_vals))
    null_std = float(np.std(null_vals, ddof=1)) if n_permutations > 1 else 0.0
    z_score = float((obs - null_mean) / null_std) if null_std > 1e-12 else 0.0

    return PermutationTestResult(
        cmi_observed=obs,
        cmi_clipped=max(0.0, obs),
        cmi_bias_corrected=max(0.0, obs - null_mean),
        p_value=p_val,
        null_mean=null_mean,
        null_std=null_std,
        z_score=z_score,
        n_permutations=n_permutations,
        n_samples=n,
        dim_z=dz_dim,
        high_dim_z_warning=high_dim,
        status="HIGH_DIM_Z_WARNING" if high_dim else "OK",
        warnings=tuple(warnings_list),
    )


# ---------------------------------------------------------------------------
# 4. Synergy vs Redundancy Decomposition & BY-FDR & Factor Selector
# ---------------------------------------------------------------------------
def interaction_information(
    x: Union[np.ndarray, Sequence[float]],
    y: Union[np.ndarray, Sequence[float]],
    z: Union[np.ndarray, Sequence[float]],
    *,
    k: int = 5,
    transform: str = "gaussian_copula",
    neutral_tol: float = 0.02,
    seed: int = 42,
) -> InteractionInfoResult:
    """PID / McGill Interaction Information: II(X; Y; Z) = I(X; Y | Z) - I(X; Y).

    - II > +neutral_tol  => SYNERGY (Z unlocks information between X and Y)
    - II < -neutral_tol  => REDUNDANCY (Z explains away information between X and Y)
    - |II| <= neutral_tol => NEUTRAL
    """
    [x_c, y_c, z_c], n, _, _ = _align_complete_cases(x, y, z)
    assert x_c is not None and y_c is not None and z_c is not None

    mi_res = cmi_ksg(x_c, y_c, None, k=k, transform=transform, seed=seed)
    cmi_res = cmi_ksg(x_c, y_c, z_c, k=k, transform=transform, seed=seed)
    warnings_list = list(dict.fromkeys([*mi_res.warnings, *cmi_res.warnings]))

    if mi_res.status in ("INSUFFICIENT_SAMPLES", "CONSTANT_INPUT") or cmi_res.status in (
        "INSUFFICIENT_SAMPLES",
        "CONSTANT_INPUT",
    ):
        return InteractionInfoResult(
            mi_xy=mi_res.cmi,
            cmi_xy_given_z=cmi_res.cmi,
            interaction_info=float("nan"),
            redundancy_ratio=None,
            regime="UNIDENTIFIABLE",
            n_samples=n,
            warnings=tuple(warnings_list),
        )

    ii = cmi_res.cmi_raw - mi_res.cmi_raw
    if ii > neutral_tol:
        regime = "SYNERGY"
    elif ii < -neutral_tol:
        regime = "REDUNDANCY"
    else:
        regime = "NEUTRAL"

    red_ratio: Optional[float] = None
    if mi_res.cmi > 1e-6:
        red_ratio = float(1.0 - (cmi_res.cmi / mi_res.cmi))

    return InteractionInfoResult(
        mi_xy=mi_res.cmi,
        cmi_xy_given_z=cmi_res.cmi,
        interaction_info=float(ii),
        redundancy_ratio=red_ratio,
        regime=regime,
        n_samples=n,
        warnings=tuple(warnings_list),
    )


def benjamini_yekutieli_fdr(
    p_values: Sequence[float],
    alpha: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray]:
    """Benjamini-Yekutieli (2001) FDR control valid under arbitrary test dependence.

    Returns (rejected_mask, adjusted_q_values).
    """
    p = np.asarray(p_values, dtype=np.float64)
    m = p.size
    if m == 0:
        return np.array([], dtype=bool), np.array([], dtype=np.float64)
    if np.any((p < 0.0) | (p > 1.0) | ~np.isfinite(p)):
        raise ValueError("All p-values must be finite and in [0, 1].")

    c_m = float(np.sum(1.0 / np.arange(1, m + 1, dtype=np.float64)))
    order = np.argsort(p)
    p_sorted = p[order]
    ranks = np.arange(1, m + 1, dtype=np.float64)

    q_sorted = p_sorted * (m * c_m) / ranks
    # Enforce monotonicity from right to left
    q_sorted = np.minimum.accumulate(q_sorted[::-1])[::-1]
    q_sorted = np.clip(q_sorted, 0.0, 1.0)

    q_vals = np.empty(m, dtype=np.float64)
    q_vals[order] = q_sorted
    rejected = q_vals <= alpha
    return rejected, q_vals


def select_factors_cmi_mrmr(
    factors: Mapping[str, Union[np.ndarray, Sequence[float]]],
    target: Union[np.ndarray, Sequence[float]],
    *,
    method: str = "cmi",
    max_factors: int = 5,
    alpha: float = 0.05,
    min_cmi: float = 0.015,
    k: int = 5,
    k_perm: int = 5,
    n_permutations: int = 100,
    transform: str = "gaussian_copula",
    enforce_dim_guard: bool = True,
    seed: int = 42,
) -> FactorSelectionResult:
    """Sequential information-theoretic factor de-redundancy selector (CMI / JMI / mRMR).

    Stopping rules:
      1. Remaining candidate fails Benjamini-Yekutieli FDR (q_value > alpha)
      2. Conditional MI I(X_j; Y | S) drops below noise floor min_cmi
      3. High-dim Z guardrail triggered (when enforce_dim_guard=True)
      4. max_factors reached
    """
    if method not in ("cmi", "jmi", "mrmr"):
        raise ValueError(f"Unknown method '{method}'; choose 'cmi', 'jmi', or 'mrmr'.")
    if not factors:
        return FactorSelectionResult(
            method=method,
            selected_factors=(),
            rejected_factors={},
            steps=(),
            alpha=alpha,
            min_cmi=min_cmi,
            n_samples=0,
            warnings=("NO_FACTORS_PROVIDED",),
        )

    names = list(factors.keys())
    raw_arrays = [factors[name] for name in names]
    aligned_list, n, _, _ = _align_complete_cases(target, *raw_arrays)
    y_c = aligned_list[0]
    assert y_c is not None
    f_map: Dict[str, np.ndarray] = {
        name: aligned_list[idx + 1] for idx, name in enumerate(names)  # type: ignore[misc]
    }

    selected: List[str] = []
    remaining: List[str] = list(names)
    rejected: Dict[str, str] = {}
    steps: List[FactorSelectionStep] = []
    warnings_list: List[str] = []

    # Pre-filter constant factors
    for name in list(remaining):
        if np.all(np.std(f_map[name], axis=0) <= 0.0):
            remaining.remove(name)
            rejected[name] = "CONSTANT_INPUT"

    # Precompute unconditional MI I(X_j; Y)
    mi_target: Dict[str, float] = {}
    for name in remaining:
        res = cmi_ksg(f_map[name], y_c, None, k=k, transform=transform, seed=seed)
        mi_target[name] = res.cmi

    step_idx = 0
    while remaining and len(selected) < max_factors:
        step_idx += 1
        z_cond = np.hstack([f_map[s] for s in selected]) if selected else None

        # Check dim guard before conditioning on selected set
        if z_cond is not None and enforce_dim_guard:
            high_dim, _ = _check_high_dim_z(n, z_cond.shape[1], estimator="ksg")
            if high_dim:
                warnings_list.append("STOPPED_HIGH_DIM_Z_GUARDRAIL")
                for rem in remaining:
                    rejected[rem] = "STOPPED_HIGH_DIM_Z_GUARDRAIL"
                break

        scores: Dict[str, float] = {}
        cmi_vals: Dict[str, float] = {}

        for name in remaining:
            if not selected:
                scores[name] = mi_target[name]
                cmi_vals[name] = mi_target[name]
            elif method == "cmi":
                c_res = cmi_ksg(f_map[name], y_c, z_cond, k=k, transform=transform, seed=seed + step_idx)
                scores[name] = c_res.cmi
                cmi_vals[name] = c_res.cmi
            elif method == "mrmr":
                red_list = [
                    cmi_ksg(f_map[name], f_map[s], None, k=k, transform=transform, seed=seed + step_idx).cmi
                    for s in selected
                ]
                scores[name] = mi_target[name] - float(np.mean(red_list))
                c_res = cmi_ksg(f_map[name], y_c, z_cond, k=k, transform=transform, seed=seed + step_idx)
                cmi_vals[name] = c_res.cmi
            elif method == "jmi":
                # JMI(X_j) = mean_{s in S} [ I(X_s; Y) + I(X_j; Y | X_s) ]
                jmi_terms = [
                    mi_target[s]
                    + cmi_ksg(f_map[name], y_c, f_map[s], k=k, transform=transform, seed=seed + step_idx).cmi
                    for s in selected
                ]
                scores[name] = float(np.mean(jmi_terms))
                c_res = cmi_ksg(f_map[name], y_c, z_cond, k=k, transform=transform, seed=seed + step_idx)
                cmi_vals[name] = c_res.cmi

        # Rank remaining candidates by score descending
        best_name = max(remaining, key=lambda nm: scores[nm])
        best_score = scores[best_name]
        best_cmi = cmi_vals[best_name]

        # Run conditional permutation test on all remaining candidates at this step for rigorous BY-FDR
        p_map: Dict[str, float] = {}
        for idx_c, name in enumerate(remaining):
            perm_res = conditional_permutation_test(
                f_map[name],
                y_c,
                z_cond,
                k=k,
                k_perm=k_perm,
                n_permutations=n_permutations,
                transform=transform,
                seed=seed + 1000 * step_idx + idx_c,
            )
            p_map[name] = perm_res.p_value

        cand_names = list(remaining)
        m_cands = len(cand_names)
        c_m = float(np.sum(1.0 / np.arange(1, m_cands + 1, dtype=np.float64)))
        if (m_cands * c_m) / float(n_permutations + 1) > alpha:
            if "PERMUTATION_RESOLUTION_TOO_LOW_FOR_BY_FDR" not in warnings_list:
                warnings_list.append("PERMUTATION_RESOLUTION_TOO_LOW_FOR_BY_FDR")
        _, q_vals = benjamini_yekutieli_fdr([p_map[nm] for nm in cand_names], alpha=alpha)
        q_map = {nm: float(qv) for nm, qv in zip(cand_names, q_vals)}

        best_p = p_map[best_name]
        best_q = q_map[best_name]
        ii_vs_first: Optional[float] = None
        if selected:
            ii_vs_first = interaction_information(
                f_map[best_name], y_c, f_map[selected[0]], k=k, transform=transform, seed=seed
            ).interaction_info

        if best_cmi < min_cmi:
            reason = f"STOPPED_BELOW_MIN_CMI ({best_cmi:.4f} < {min_cmi:.4f})"
            steps.append(
                FactorSelectionStep(
                    step=step_idx,
                    selected_factor=best_name,
                    score=best_score,
                    cmi_conditional=best_cmi,
                    p_value=best_p,
                    q_value_by=best_q,
                    interaction_info_vs_first=ii_vs_first,
                    accepted=False,
                    reason=reason,
                    candidates_evaluated=dict(scores),
                )
            )
            for rem in remaining:
                rejected[rem] = reason
            break

        if best_q > alpha:
            reason = f"STOPPED_BY_FDR_FAILED (q={best_q:.4f} > alpha={alpha:.4f})"
            steps.append(
                FactorSelectionStep(
                    step=step_idx,
                    selected_factor=best_name,
                    score=best_score,
                    cmi_conditional=best_cmi,
                    p_value=best_p,
                    q_value_by=best_q,
                    interaction_info_vs_first=ii_vs_first,
                    accepted=False,
                    reason=reason,
                    candidates_evaluated=dict(scores),
                )
            )
            for rem in remaining:
                rejected[rem] = reason
            break

        selected.append(best_name)
        remaining.remove(best_name)
        steps.append(
            FactorSelectionStep(
                step=step_idx,
                selected_factor=best_name,
                score=best_score,
                cmi_conditional=best_cmi,
                p_value=best_p,
                q_value_by=best_q,
                interaction_info_vs_first=ii_vs_first,
                accepted=True,
                reason="ACCEPTED",
                candidates_evaluated=dict(scores),
            )
        )

    for rem in remaining:
        if rem not in rejected:
            rejected[rem] = "MAX_FACTORS_REACHED"

    return FactorSelectionResult(
        method=method,
        selected_factors=tuple(selected),
        rejected_factors=rejected,
        steps=tuple(steps),
        alpha=alpha,
        min_cmi=min_cmi,
        n_samples=n,
        warnings=tuple(warnings_list),
    )


# ---------------------------------------------------------------------------
# 5. SQRC Option Factor Incremental Info Diagnostic (Complements MATH01)
# ---------------------------------------------------------------------------
def _partial_rank_ic_svd(
    x: np.ndarray,
    y: np.ndarray,
    z: Optional[np.ndarray],
    tol: float = 1e-10,
) -> Tuple[Optional[float], Optional[float]]:
    """Exact MATH01-compatible linear/rank SVD partial IC for side-by-side comparison."""
    rx, _ = _average_ranks_1d(x[:, 0])
    ry, _ = _average_ranks_1d(y[:, 0])
    rx = rx - np.mean(rx)
    ry = ry - np.mean(ry)
    nx = float(np.linalg.norm(rx))
    ny = float(np.linalg.norm(ry))
    if nx == 0.0 or ny == 0.0:
        return None, None
    raw_ic = float(np.clip((rx @ ry) / (nx * ny), -1.0, 1.0))

    if z is None or z.shape[1] == 0:
        return raw_ic, raw_ic

    rz = np.column_stack([_average_ranks_1d(z[:, j])[0] for j in range(z.shape[1])])
    rz = rz - np.mean(rz, axis=0, keepdims=True)
    u, s, _ = np.linalg.svd(rz, full_matrices=False)
    rank = int(np.sum(s > tol * s[0])) if s.size > 0 and s[0] > 0 else 0
    q = u[:, :rank]
    xr = rx - q @ (q.T @ rx)
    yr = ry - q @ (q.T @ ry)
    nrx = float(np.linalg.norm(xr))
    nry = float(np.linalg.norm(yr))
    if nrx <= tol * nx or nry <= tol * ny:
        return raw_ic, None
    part_ic = float(np.clip((xr @ yr) / (nrx * nry), -1.0, 1.0))
    return raw_ic, part_ic


def evaluate_option_factor_incremental_info(
    option_factor: Union[np.ndarray, Sequence[float]],
    target: Union[np.ndarray, Sequence[float]],
    baseline_factors: Optional[Union[np.ndarray, Sequence[float]]] = None,
    *,
    k: int = 5,
    k_perm: int = 5,
    n_permutations: int = 200,
    alpha: float = 0.05,
    linear_ic_threshold: float = 0.10,
    seed: int = 42,
) -> OptionFactorIncrementalReport:
    """Compare linear/rank Partial IC (MATH01) vs nonlinear CMI (G-MATH04) for an option factor."""
    [x_c, y_c, z_c], n, _, coverage = _align_complete_cases(
        option_factor, target, baseline_factors
    )
    assert x_c is not None and y_c is not None
    dim_z = 0 if z_c is None else z_c.shape[1]

    raw_ic, part_ic = _partial_rank_ic_svd(x_c, y_c, z_c)
    mi_res = cmi_ksg(x_c, y_c, None, k=k, seed=seed)
    perm_res = conditional_permutation_test(
        x_c, y_c, z_c, k=k, k_perm=k_perm, n_permutations=n_permutations, seed=seed
    )

    if z_c is not None and dim_z > 0:
        ii_res = interaction_information(x_c, y_c, z_c, k=k, seed=seed)
        ii_val = ii_res.interaction_info
        ii_reg = ii_res.regime
    else:
        ii_val = 0.0
        ii_reg = "NO_BASELINE"

    warnings_list = list(dict.fromkeys([*mi_res.warnings, *perm_res.warnings]))

    if perm_res.status in ("INSUFFICIENT_SAMPLES", "CONSTANT_INPUT"):
        verdict = "UNIDENTIFIABLE_GUARDRAIL"
    elif perm_res.p_value <= alpha:
        if part_ic is None or abs(part_ic) < linear_ic_threshold:
            verdict = "NONLINEAR_INCREMENTAL_DETECTED"
        else:
            verdict = "LINEAR_AND_NONLINEAR_INCREMENTAL"
    else:
        if mi_res.cmi > 0.05 and z_c is not None:
            verdict = "REDUNDANT_EXPLAINED_BY_BASELINE"
        else:
            verdict = "NO_SIGNAL"

    return OptionFactorIncrementalReport(
        partial_rank_ic=part_ic,
        raw_rank_ic=raw_ic,
        mi_unconditional=mi_res.cmi,
        cmi_conditional=perm_res.cmi_clipped,
        cmi_bias_corrected=perm_res.cmi_bias_corrected,
        p_value=perm_res.p_value,
        interaction_info=ii_val,
        interaction_regime=ii_reg,
        n_samples=n,
        coverage=coverage,
        dim_baseline=dim_z,
        high_dim_z_warning=perm_res.high_dim_z_warning,
        verdict=verdict,
        warnings=tuple(warnings_list),
    )


# ===========================================================================
# SQRC V3.1 Stage 2 — G-MATH04 V0.2.1 Upgrades (P0 Review Closure)
#   1. Exact int64 ns timestamps + explicit NaT/NaN/Inf rejection
#   2. Fail-closed PIT enforcement (per-component availability + train_cutoff)
#   3. Strict bijective _circular_block_indices for arbitrary (n, b)
#   4. Conditional exchangeability caveat, missing-row spacing & circular_shift transparency
#   5. Dual BY-FDR (0.05) + Holm-Bonferroni (0.01) gates, rank-1/rank-m BY resolution,
#      independent synergy permutation test, and INSUFFICIENT_EVIDENCE verdict semantics
# ===========================================================================
class PITLeakageError(ValueError):
    """Raised when point-in-time causality (event_time <= available_at <= train_cutoff <= as_of) is violated."""


@dataclass(frozen=True)
class PITAlignmentResult:
    valid_mask: np.ndarray
    n_total: int
    n_valid: int
    n_leaked: int
    leaked_indices: Tuple[int, ...]
    leakage_detected: bool
    status: str = "OK"
    warnings: Tuple[str, ...] = ()


@dataclass(frozen=True)
class MultiKCMIResult:
    k_grid: Tuple[int, ...]
    cmi_by_k: Dict[int, float]
    cmi_raw_by_k: Dict[int, float]
    cmi_mean: float
    cmi_raw_mean: float
    cmi_std: float
    relative_dispersion: float
    k_sensitivity_warning: bool
    any_negative_cmi: bool
    tie_fraction: float
    n_samples: int
    dim_z: int
    high_dim_z_warning: bool
    status: str = "OK"
    warnings: Tuple[str, ...] = ()


@dataclass(frozen=True)
class PermutationResolutionReport:
    n_tests: int
    n_permutations: int
    alpha: float
    min_p_attainable: float
    min_permutations_holm: int
    min_permutations_by_fdr: int  # alias for rank-1 strictest BY threshold
    min_permutations_by_fdr_rank1: int
    min_permutations_by_fdr_rank_m: int
    holm_feasible: bool
    by_fdr_feasible: bool  # alias for rank-1 strictest BY feasibility
    by_fdr_rank1_feasible: bool
    by_fdr_rank_m_feasible: bool
    warnings: Tuple[str, ...] = ()


@dataclass(frozen=True)
class FactorValidityEntry:
    factor_name: str
    verdict: str
    cmi: float
    cmi_raw: float
    cmi_bias_corrected: float
    mi_unconditional: float
    partial_rank_ic: Optional[float]
    raw_rank_ic: Optional[float]
    interaction_info: float
    interaction_regime: str
    block_perm_p_value: float
    by_fdr_q_value: float
    holm_fwer_p_value: float
    multi_k_mean: float
    multi_k_std: float
    k_sensitivity_warning: bool
    negative_cmi_flag: bool
    tie_fraction: float
    pit_valid: bool
    n_samples: int
    high_dim_z_warning: bool
    exploratory_by_passed: bool = False
    formal_holm_001_passed: bool = False
    synergy_p_value: Optional[float] = None
    warnings: Tuple[str, ...] = ()


@dataclass(frozen=True)
class FactorFamilyEvaluationResult:
    entries: Dict[str, FactorValidityEntry]
    valid_factors: Tuple[str, ...]
    formal_holm_001_valid_factors: Tuple[str, ...]
    redundant_factors: Tuple[str, ...]
    insufficient_evidence_factors: Tuple[str, ...]
    noise_factors: Tuple[str, ...]  # kept for backward compatibility (mirrors insufficient_evidence_factors)
    rejected_pit_or_guardrail: Tuple[str, ...]
    resolution_report: PermutationResolutionReport
    formal_resolution_report: PermutationResolutionReport
    block_length_used: int
    alpha: float
    formal_holm_alpha: float = 0.01
    warnings: Tuple[str, ...] = ()
    production_weight: float = PRODUCTION_WEIGHT
    calibration_status: str = CALIBRATION_STATUS
    research_only: bool = RESEARCH_ONLY


def _to_comparable_timestamps(arr: Sequence[object]) -> Tuple[np.ndarray, np.ndarray, str]:
    """Convert timestamps to exact comparable arrays without precision loss or NaT sentinel bugs.

    Returns (values, valid_mask, kind) where:
      - datetime64 / ISO-8601 strings -> exact int64 nanoseconds (NEVER cast to float64),
        with NaT explicitly flagged False in valid_mask.
      - integer numeric -> exact int64, all valid.
      - floating numeric -> float64, with NaN/Inf explicitly flagged False in valid_mask.
    """
    a = np.asarray(arr)
    if a.ndim != 1:
        raise ValueError(f"Timestamps must be 1D, got shape {a.shape}")
    if a.size == 0:
        return np.array([], dtype=np.int64), np.array([], dtype=bool), "empty"

    if np.issubdtype(a.dtype, np.datetime64):
        dt = a.astype("datetime64[ns]")
        valid = ~np.isnat(dt)
        vals = dt.view(np.int64)
        return vals, valid, "datetime64_ns"

    if np.issubdtype(a.dtype, np.integer):
        vals = a.astype(np.int64)
        valid = np.ones(a.shape[0], dtype=bool)
        return vals, valid, "numeric"

    if np.issubdtype(a.dtype, np.floating):
        vals = a.astype(np.float64)
        valid = np.isfinite(vals)
        return vals, valid, "numeric"

    # Try ISO-8601 string / object datetime64[ns] conversion
    try:
        dt = np.asarray(a, dtype="datetime64[ns]")
        valid = ~np.isnat(dt)
        vals = dt.view(np.int64)
        return vals, valid, "datetime64_ns"
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Unsupported timestamp dtype {a.dtype}: {exc}") from exc


def validate_pit_alignment(
    event_time: Sequence[object],
    available_at: Sequence[object],
    as_of: Sequence[object],
    *,
    available_at_z: Optional[Sequence[object]] = None,
    label_available_at: Optional[Sequence[object]] = None,
    train_cutoff: Optional[Sequence[object]] = None,
    strict: bool = False,
) -> PITAlignmentResult:
    """Verify exact point-in-time causality without float64 ns truncation or NaT bypass.

    Enforces:
      - No NaT / NaN / Inf in any timestamp
      - event_time <= available_at <= cutoff <= as_of (where cutoff = train_cutoff if provided else as_of)
      - If available_at_z provided: event_time <= available_at_z <= cutoff <= as_of
      - If label_available_at provided: event_time <= label_available_at <= cutoff <= as_of
    """
    t_ev, v_ev, k_ev = _to_comparable_timestamps(event_time)
    t_av, v_av, k_av = _to_comparable_timestamps(available_at)
    t_as, v_as, k_as = _to_comparable_timestamps(as_of)

    if not (t_ev.shape == t_av.shape == t_as.shape):
        raise ValueError(
            f"PIT timestamp length mismatch: event_time={t_ev.shape}, "
            f"available_at={t_av.shape}, as_of={t_as.shape}"
        )

    kinds = {k for k in (k_ev, k_av, k_as) if k != "empty"}
    n_total = int(t_ev.shape[0])
    valid_all = v_ev & v_av & v_as

    if train_cutoff is not None:
        t_cut, v_cut, k_cut = _to_comparable_timestamps(train_cutoff)
        if t_cut.shape != t_ev.shape:
            raise ValueError(f"train_cutoff length mismatch: {t_cut.shape} vs {t_ev.shape}")
        if k_cut != "empty":
            kinds.add(k_cut)
        valid_all &= v_cut
    else:
        t_cut = t_as

    if available_at_z is not None:
        t_avz, v_avz, k_avz = _to_comparable_timestamps(available_at_z)
        if t_avz.shape != t_ev.shape:
            raise ValueError(f"available_at_z length mismatch: {t_avz.shape} vs {t_ev.shape}")
        if k_avz != "empty":
            kinds.add(k_avz)
        valid_all &= v_avz
    else:
        t_avz = None

    if label_available_at is not None:
        t_lab, v_lab, k_lab = _to_comparable_timestamps(label_available_at)
        if t_lab.shape != t_ev.shape:
            raise ValueError(f"label_available_at length mismatch: {t_lab.shape} vs {t_ev.shape}")
        if k_lab != "empty":
            kinds.add(k_lab)
        valid_all &= v_lab
    else:
        t_lab = None

    if len(kinds) > 1:
        raise ValueError(f"Incompatible PIT timestamp kinds mixed: {sorted(kinds)}")

    causal = valid_all & (t_ev <= t_av) & (t_av <= t_cut) & (t_cut <= t_as)
    if t_avz is not None:
        causal &= (t_ev <= t_avz) & (t_avz <= t_cut)
    if t_lab is not None:
        causal &= (t_ev <= t_lab) & (t_lab <= t_cut)

    leaked_idx = tuple(int(i) for i in np.flatnonzero(~causal))
    n_leaked = len(leaked_idx)
    n_valid = n_total - n_leaked
    leakage = n_leaked > 0

    if leakage and strict:
        raise PITLeakageError(
            f"PIT causality/NaT violation detected on {n_leaked}/{n_total} rows "
            f"(first indices: {leaked_idx[:5]}). Requires finite event_time <= available_at_* <= train_cutoff <= as_of."
        )

    warnings_list: List[str] = []
    if not np.all(valid_all):
        warnings_list.append("PIT_NAT_OR_NONFINITE_TIMESTAMP")
    if leakage:
        warnings_list.append("PIT_LEAKAGE_DETECTED")

    return PITAlignmentResult(
        valid_mask=causal,
        n_total=n_total,
        n_valid=n_valid,
        n_leaked=n_leaked,
        leaked_indices=leaked_idx,
        leakage_detected=leakage,
        status="PIT_LEAKAGE_DETECTED" if leakage else "OK",
        warnings=tuple(warnings_list),
    )


def cmi_ksg_pit(
    x: Union[np.ndarray, Sequence[float]],
    y: Union[np.ndarray, Sequence[float]],
    z: Optional[Union[np.ndarray, Sequence[float]]] = None,
    *,
    event_time: Sequence[object],
    available_at: Sequence[object],
    as_of: Sequence[object],
    available_at_z: Optional[Sequence[object]] = None,
    label_available_at: Optional[Sequence[object]] = None,
    train_cutoff: Optional[Sequence[object]] = None,
    pit_policy: str = "reject",
    k: int = 5,
    transform: str = "gaussian_copula",
    jitter: float = 1e-10,
    seed: int = 42,
) -> CMIResult:
    """PIT-enforced KSG CMI estimator preventing future-available factor or NaT leakage."""
    if pit_policy not in ("reject", "raise", "filter"):
        raise ValueError(f"Unknown pit_policy '{pit_policy}'; use 'reject', 'raise', or 'filter'.")

    pit_res = validate_pit_alignment(
        event_time,
        available_at,
        as_of,
        available_at_z=available_at_z,
        label_available_at=label_available_at,
        train_cutoff=train_cutoff,
        strict=(pit_policy == "raise"),
    )
    x2 = _as_2d(x)
    y2 = _as_2d(y)
    z2 = _as_2d(z) if z is not None else None
    if x2.shape[0] != pit_res.n_total or y2.shape[0] != pit_res.n_total:
        raise ValueError("Data arrays and PIT timestamp arrays must have identical length.")
    if z2 is not None and z2.shape[0] != pit_res.n_total:
        raise ValueError("Baseline Z and PIT timestamp arrays must have identical length.")

    if pit_res.leakage_detected and pit_policy == "reject":
        return CMIResult(
            cmi=0.0,
            cmi_raw=float("nan"),
            n_samples=pit_res.n_valid,
            n_total=pit_res.n_total,
            coverage=float(pit_res.n_valid) / float(max(1, pit_res.n_total)),
            dim_x=x2.shape[1],
            dim_y=y2.shape[1],
            dim_z=0 if z2 is None else z2.shape[1],
            estimator=f"ksg_{transform}_pit",
            status="PIT_LEAKAGE_DETECTED",
            warnings=pit_res.warnings,
        )

    mask = pit_res.valid_mask
    x_use = x2[mask]
    y_use = y2[mask]
    z_use = z2[mask] if z2 is not None else None
    res = cmi_ksg(x_use, y_use, z_use, k=k, transform=transform, jitter=jitter, seed=seed)
    if pit_res.leakage_detected and pit_policy == "filter":
        warns = tuple(dict.fromkeys([*res.warnings, "PIT_LEAKED_ROWS_FILTERED"]))
        return CMIResult(
            cmi=res.cmi,
            cmi_raw=res.cmi_raw,
            n_samples=res.n_samples,
            n_total=pit_res.n_total,
            coverage=float(res.n_samples) / float(max(1, pit_res.n_total)),
            dim_x=res.dim_x,
            dim_y=res.dim_y,
            dim_z=res.dim_z,
            estimator=f"{res.estimator}_pit",
            unit=res.unit,
            tie_fraction=res.tie_fraction,
            high_dim_z_warning=res.high_dim_z_warning,
            negative_cmi_flag=res.negative_cmi_flag,
            status=res.status,
            warnings=warns,
        )
    return res


def cmi_ksg_multi_k(
    x: Union[np.ndarray, Sequence[float]],
    y: Union[np.ndarray, Sequence[float]],
    z: Optional[Union[np.ndarray, Sequence[float]]] = None,
    *,
    k_grid: Sequence[int] = (3, 5, 7, 10),
    transform: str = "gaussian_copula",
    jitter: float = 1e-10,
    rel_dispersion_threshold: float = 0.25,
    abs_floor: float = 0.05,
    seed: int = 42,
) -> MultiKCMIResult:
    """Multi-k stability diagnostic for Frenzel-Pompe KSG CMI across k_grid."""
    ks = tuple(sorted({int(kv) for kv in k_grid}))
    if not ks or ks[0] < 1:
        raise ValueError("k_grid must contain positive integers.")

    [x_c, y_c, z_c], n, _, _ = _align_complete_cases(x, y, z)
    assert x_c is not None and y_c is not None
    dz_dim = 0 if z_c is None else z_c.shape[1]
    warnings_list: List[str] = []

    valid_ks = tuple(kv for kv in ks if n > kv + 1)
    if not valid_ks:
        return MultiKCMIResult(
            k_grid=ks,
            cmi_by_k={},
            cmi_raw_by_k={},
            cmi_mean=0.0,
            cmi_raw_mean=float("nan"),
            cmi_std=float("nan"),
            relative_dispersion=float("nan"),
            k_sensitivity_warning=True,
            any_negative_cmi=False,
            tie_fraction=0.0,
            n_samples=n,
            dim_z=dz_dim,
            high_dim_z_warning=True,
            status="INSUFFICIENT_SAMPLES",
            warnings=("INSUFFICIENT_SAMPLES",),
        )

    if np.all(np.std(x_c, axis=0) <= 0.0) or np.all(np.std(y_c, axis=0) <= 0.0):
        return MultiKCMIResult(
            k_grid=valid_ks,
            cmi_by_k={kv: 0.0 for kv in valid_ks},
            cmi_raw_by_k={kv: 0.0 for kv in valid_ks},
            cmi_mean=0.0,
            cmi_raw_mean=0.0,
            cmi_std=0.0,
            relative_dispersion=0.0,
            k_sensitivity_warning=False,
            any_negative_cmi=False,
            tie_fraction=1.0,
            n_samples=n,
            dim_z=dz_dim,
            high_dim_z_warning=False,
            status="CONSTANT_INPUT",
            warnings=("CONSTANT_INPUT",),
        )

    if z_c is not None and dz_dim > 0:
        non_const_z = np.std(z_c, axis=0) > 0.0
        if not np.all(non_const_z):
            warnings_list.append("CONSTANT_Z_COLUMN_DROPPED")
            if np.any(non_const_z):
                z_c = z_c[:, non_const_z]
                dz_dim = z_c.shape[1]
            else:
                z_c = None
                dz_dim = 0

    high_dim, dim_warns = _check_high_dim_z(n, dz_dim, estimator="ksg")
    warnings_list.extend(dim_warns)

    rng = np.random.default_rng(seed)
    xt, tie_x = transform_marginals(x_c, method=transform, jitter=jitter, rng=rng)
    yt, tie_y = transform_marginals(y_c, method=transform, jitter=jitter, rng=rng)
    tie_z = 0.0
    if z_c is not None:
        zt, tie_z = transform_marginals(z_c, method=transform, jitter=jitter, rng=rng)
    else:
        zt = None
    max_tie = max(tie_x, tie_y, tie_z)
    if max_tie > 0.20:
        warnings_list.append("HEAVY_TIES_WARNING")

    dx_mat = _chebyshev_dist_matrix(xt)
    dy_mat = _chebyshev_dist_matrix(yt)
    dz_mat = _chebyshev_dist_matrix(zt) if zt is not None else None

    cmi_by_k: Dict[int, float] = {}
    cmi_raw_by_k: Dict[int, float] = {}
    for kv in valid_ks:
        raw_v = _ksg_core_from_distances(dx_mat, dy_mat, dz_mat, k=kv)
        cmi_raw_by_k[kv] = float(raw_v)
        cmi_by_k[kv] = float(max(0.0, raw_v))

    vals = np.array(list(cmi_by_k.values()), dtype=np.float64)
    raw_vals = np.array(list(cmi_raw_by_k.values()), dtype=np.float64)
    cmi_mean = float(np.mean(vals))
    cmi_raw_mean = float(np.mean(raw_vals))
    cmi_std = float(np.std(vals, ddof=1)) if vals.size >= 2 else 0.0
    rel_disp = cmi_std / max(abs(cmi_mean), abs_floor)
    k_sens_warn = bool(rel_disp > rel_dispersion_threshold)
    any_neg = bool(np.any(raw_vals < 0.0))

    if k_sens_warn:
        warnings_list.append("K_SENSITIVITY_WARNING")
    if any_neg:
        warnings_list.append("NEGATIVE_RAW_CMI_DETECTED")

    return MultiKCMIResult(
        k_grid=valid_ks,
        cmi_by_k=cmi_by_k,
        cmi_raw_by_k=cmi_raw_by_k,
        cmi_mean=cmi_mean,
        cmi_raw_mean=cmi_raw_mean,
        cmi_std=cmi_std,
        relative_dispersion=float(rel_disp),
        k_sensitivity_warning=k_sens_warn,
        any_negative_cmi=any_neg,
        tie_fraction=max_tie,
        n_samples=n,
        dim_z=dz_dim,
        high_dim_z_warning=high_dim,
        status="HIGH_DIM_Z_WARNING" if high_dim else "OK",
        warnings=tuple(warnings_list),
    )


def holm_bonferroni_fwer(
    p_values: Sequence[float],
    alpha: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray]:
    """Holm-Bonferroni (1979) step-down FWER adjustment valid under arbitrary dependence."""
    p = np.asarray(p_values, dtype=np.float64)
    m = p.size
    if m == 0:
        return np.array([], dtype=bool), np.array([], dtype=np.float64)
    if np.any((p < 0.0) | (p > 1.0) | ~np.isfinite(p)):
        raise ValueError("All p-values must be finite and in [0, 1].")

    order = np.argsort(p)
    p_sorted = p[order]
    multipliers = np.arange(m, 0, -1, dtype=np.float64)
    adj_sorted = p_sorted * multipliers
    adj_sorted = np.maximum.accumulate(adj_sorted)
    adj_sorted = np.clip(adj_sorted, 0.0, 1.0)

    adj = np.empty(m, dtype=np.float64)
    adj[order] = adj_sorted
    rejected = adj <= alpha
    return rejected, adj


def check_permutation_resolution(
    n_tests: int,
    n_permutations: int,
    alpha: float = 0.05,
) -> PermutationResolutionReport:
    """Check exact permutation-resolution feasibility for Holm, BY rank-1 (strictest), and BY rank-m (minimum)."""
    if n_tests < 1 or n_permutations < 1 or not (0.0 < alpha < 1.0):
        raise ValueError("Invalid n_tests, n_permutations, or alpha.")

    min_p = 1.0 / float(n_permutations + 1)
    h_m = float(np.sum(1.0 / np.arange(1, n_tests + 1, dtype=np.float64)))

    # Holm rank-1: 1/(B+1) <= alpha / m  => B >= ceil(m / alpha) - 1
    min_b_holm = max(1, int(math.ceil(float(n_tests) / alpha)) - 1)
    # BY rank-1 (strictest, single-discovery): 1/(B+1) <= alpha / (m * H_m) => B >= ceil(m * H_m / alpha) - 1
    min_b_by_rank1 = max(1, int(math.ceil(float(n_tests) * h_m / alpha)) - 1)
    # BY rank-m (minimum necessary for any rejection when all m false): 1/(B+1) <= alpha / H_m => B >= ceil(H_m / alpha) - 1
    min_b_by_rank_m = max(1, int(math.ceil(h_m / alpha)) - 1)

    holm_ok = n_permutations >= min_b_holm
    by_rank1_ok = n_permutations >= min_b_by_rank1
    by_rank_m_ok = n_permutations >= min_b_by_rank_m

    warnings_list: List[str] = []
    if not holm_ok:
        warnings_list.append("PERMUTATION_RESOLUTION_TOO_LOW_FOR_HOLM")
    if not by_rank1_ok:
        warnings_list.append("PERMUTATION_RESOLUTION_TOO_LOW_FOR_BY_FDR")
    if not by_rank_m_ok:
        warnings_list.append("PERMUTATION_RESOLUTION_TOO_LOW_FOR_BY_FDR_RANK_M")

    return PermutationResolutionReport(
        n_tests=n_tests,
        n_permutations=n_permutations,
        alpha=alpha,
        min_p_attainable=min_p,
        min_permutations_holm=min_b_holm,
        min_permutations_by_fdr=min_b_by_rank1,
        min_permutations_by_fdr_rank1=min_b_by_rank1,
        min_permutations_by_fdr_rank_m=min_b_by_rank_m,
        holm_feasible=holm_ok,
        by_fdr_feasible=by_rank1_ok,
        by_fdr_rank1_feasible=by_rank1_ok,
        by_fdr_rank_m_feasible=by_rank_m_ok,
        warnings=tuple(warnings_list),
    )


def _local_conditional_bijection(
    nbrs: np.ndarray,
    dz_blocks: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Strict bijective local permutation over blocks: never duplicates or drops any block index."""
    n_blocks, k_eff = nbrs.shape
    order = rng.permutation(n_blocks)
    used = np.zeros(n_blocks, dtype=bool)
    perm = np.empty(n_blocks, dtype=np.int64)

    for i in order:
        candidates = nbrs[i]
        chosen = -1
        for idx in rng.permutation(k_eff):
            c = int(candidates[idx])
            if not used[c]:
                chosen = c
                used[c] = True
                break
        if chosen == -1:
            # Fallback to closest UNUSED block in Z-block distance (guarantees strict bijection!)
            unused = np.flatnonzero(~used)
            dists = dz_blocks[i, unused]
            chosen = int(unused[int(np.argmin(dists))])
            used[chosen] = True
        perm[i] = chosen

    return perm


def _circular_block_indices(
    n: int,
    block_length: int,
    rng: np.random.Generator,
    block_nbrs: Optional[np.ndarray] = None,
    dz_blocks: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Generate a STRICT BIJECTION circular block permutation on {0, ..., n-1}.

    Partitions into n_full = n // b equal-length full blocks of size b plus an independent
    trailing tail block of size (n % b). Only equal-length full blocks are permuted,
    guaranteeing zero duplicated or dropped indices for all (n, b).
    """
    b = max(1, min(int(block_length), n))
    if b == 1 and block_nbrs is None:
        idx = rng.permutation(n).astype(np.int64)
        return idx

    n_full = n // b
    rem = n % b

    if block_nbrs is None:
        offset = int(rng.integers(0, n))
        rolled = np.roll(np.arange(n, dtype=np.int64), offset)
        if n_full <= 1:
            idx = rolled
        else:
            full_blocks = rolled[: n_full * b].reshape(n_full, b)
            perm_order = rng.permutation(n_full)
            permuted_full = full_blocks[perm_order].reshape(-1)
            if rem > 0:
                idx = np.concatenate([permuted_full, rolled[n_full * b :]])
            else:
                idx = permuted_full
    else:
        assert dz_blocks is not None
        if n_full <= 1:
            idx = np.arange(n, dtype=np.int64)
        else:
            block_perm = _local_conditional_bijection(block_nbrs, dz_blocks, rng)
            parts = [
                np.arange(int(src) * b, int(src) * b + b, dtype=np.int64)
                for src in block_perm
            ]
            if rem > 0:
                # Keep trailing short tail block independent / fixed in place
                parts.append(np.arange(n_full * b, n, dtype=np.int64))
            idx = np.concatenate(parts)

    if idx.shape[0] != n or not np.array_equal(np.sort(idx), np.arange(n, dtype=np.int64)):
        raise RuntimeError(
            f"_circular_block_indices violated strict bijection invariant for n={n}, b={b}"
        )
    return idx


def circular_block_permutation_test(
    x: Union[np.ndarray, Sequence[float]],
    y: Union[np.ndarray, Sequence[float]],
    z: Optional[Union[np.ndarray, Sequence[float]]] = None,
    *,
    block_length: Optional[int] = None,
    k: int = 5,
    k_perm_blocks: int = 5,
    n_permutations: int = 200,
    mode: str = "circular_block",
    transform: str = "gaussian_copula",
    jitter: float = 1e-10,
    seed: int = 42,
) -> PermutationTestResult:
    """Autocorrelation-aware CMI/MI significance test via strict-bijection circular block/shift permutation."""
    if n_permutations < 10:
        raise ValueError(f"n_permutations must be >= 10, got {n_permutations}")
    if mode not in ("circular_block", "circular_shift"):
        raise ValueError(f"Unknown mode '{mode}'; use 'circular_block' or 'circular_shift'.")

    [x_c, y_c, z_c], n, n_total, _ = _align_complete_cases(x, y, z)
    assert x_c is not None and y_c is not None
    dz_dim = 0 if z_c is None else z_c.shape[1]
    n_dropped = n_total - n
    warnings_list: List[str] = []
    if n_dropped > 0:
        warnings_list.append("BROKEN_TIME_SPACING_FROM_DROPPED_MISSING_ROWS")

    if n <= k + 1:
        warnings_list.append("INSUFFICIENT_SAMPLES")
        return PermutationTestResult(
            cmi_observed=float("nan"),
            cmi_clipped=0.0,
            cmi_bias_corrected=0.0,
            p_value=1.0,
            null_mean=float("nan"),
            null_std=float("nan"),
            z_score=0.0,
            n_permutations=n_permutations,
            n_samples=n,
            dim_z=dz_dim,
            effective_method="insufficient_samples",
            missing_rows_dropped=n_dropped,
            status="INSUFFICIENT_SAMPLES",
            warnings=tuple(warnings_list),
        )

    if np.all(np.std(x_c, axis=0) <= 0.0) or np.all(np.std(y_c, axis=0) <= 0.0):
        warnings_list.append("CONSTANT_INPUT")
        return PermutationTestResult(
            cmi_observed=0.0,
            cmi_clipped=0.0,
            cmi_bias_corrected=0.0,
            p_value=1.0,
            null_mean=0.0,
            null_std=0.0,
            z_score=0.0,
            n_permutations=n_permutations,
            n_samples=n,
            dim_z=dz_dim,
            effective_method="constant_input",
            missing_rows_dropped=n_dropped,
            status="CONSTANT_INPUT",
            warnings=tuple(warnings_list),
        )

    if z_c is not None and dz_dim > 0:
        non_const_z = np.std(z_c, axis=0) > 0.0
        if not np.all(non_const_z):
            warnings_list.append("CONSTANT_Z_COLUMN_DROPPED")
            if np.any(non_const_z):
                z_c = z_c[:, non_const_z]
                dz_dim = z_c.shape[1]
            else:
                z_c = None
                dz_dim = 0

    high_dim, dim_warns = _check_high_dim_z(n, dz_dim, estimator="ksg")
    warnings_list.extend(dim_warns)

    b_len = int(block_length) if block_length is not None else max(2, int(round(n ** (1.0 / 3.0))))
    b_len = max(1, min(b_len, max(1, n // 4)))

    rng = np.random.default_rng(seed)
    xt, tie_x = transform_marginals(x_c, method=transform, jitter=jitter, rng=rng)
    yt, tie_y = transform_marginals(y_c, method=transform, jitter=jitter, rng=rng)
    tie_z = 0.0
    if z_c is not None:
        zt, tie_z = transform_marginals(z_c, method=transform, jitter=jitter, rng=rng)
    else:
        zt = None
    if max(tie_x, tie_y, tie_z) > 0.20:
        warnings_list.append("HEAVY_TIES_WARNING")

    dx_mat = _chebyshev_dist_matrix(xt)
    dy_mat = _chebyshev_dist_matrix(yt)
    dz_mat = _chebyshev_dist_matrix(zt) if zt is not None else None

    obs = _ksg_core_from_distances(dx_mat, dy_mat, dz_mat, k=k)

    block_nbrs: Optional[np.ndarray] = None
    dz_blocks: Optional[np.ndarray] = None
    if zt is not None:
        warnings_list.append("Z_BLOCK_MEAN_CONDITIONAL_EXCHANGEABILITY_CAVEAT")
        if mode == "circular_shift":
            effective_method = "conditional_block_fallback"
            warnings_list.append("CIRCULAR_SHIFT_WITH_Z_FALLBACK_TO_CONDITIONAL_BLOCK")
        else:
            effective_method = "conditional_block"

        n_full = n // b_len
        if n_full >= 2:
            z_block_means = np.vstack([
                np.mean(zt[m * b_len : (m + 1) * b_len], axis=0)
                for m in range(n_full)
            ])
            dz_blocks = _chebyshev_dist_matrix(z_block_means)
            block_nbrs = _build_z_neighbors(dz_blocks, k_perm=min(k_perm_blocks, n_full))
    else:
        if mode == "circular_shift" and n > 2 * b_len:
            effective_method = "circular_shift"
        else:
            effective_method = "circular_block"

    null_vals = np.empty(n_permutations, dtype=np.float64)
    for b_idx in range(n_permutations):
        if zt is None and effective_method == "circular_shift":
            shift = int(rng.integers(b_len, n - b_len + 1))
            perm = (np.arange(n, dtype=np.int64) + shift) % n
            dx_p = dx_mat[np.ix_(perm, perm)]
            null_vals[b_idx] = _ksg_core_from_distances(dx_p, dy_mat, None, k=k)
        else:
            perm = _circular_block_indices(n, b_len, rng, block_nbrs=block_nbrs, dz_blocks=dz_blocks)
            dx_p = dx_mat[np.ix_(perm, perm)]
            null_vals[b_idx] = _ksg_core_from_distances(dx_p, dy_mat, dz_mat, k=k)

    n_ge = int(np.sum(null_vals >= obs))
    p_val = float(n_ge + 1) / float(n_permutations + 1)
    null_mean = float(np.mean(null_vals))
    null_std = float(np.std(null_vals, ddof=1)) if n_permutations > 1 else 0.0
    z_score = float((obs - null_mean) / null_std) if null_std > 1e-12 else 0.0

    return PermutationTestResult(
        cmi_observed=obs,
        cmi_clipped=max(0.0, obs),
        cmi_bias_corrected=max(0.0, obs - null_mean),
        p_value=p_val,
        null_mean=null_mean,
        null_std=null_std,
        z_score=z_score,
        n_permutations=n_permutations,
        n_samples=n,
        dim_z=dz_dim,
        high_dim_z_warning=high_dim,
        effective_method=effective_method,
        missing_rows_dropped=n_dropped,
        status="HIGH_DIM_Z_WARNING" if high_dim else "OK",
        warnings=tuple(warnings_list),
    )


def interaction_information_permutation_test(
    x: Union[np.ndarray, Sequence[float]],
    y: Union[np.ndarray, Sequence[float]],
    z: Union[np.ndarray, Sequence[float]],
    *,
    block_length: Optional[int] = None,
    k: int = 5,
    n_permutations: int = 150,
    transform: str = "gaussian_copula",
    jitter: float = 1e-10,
    seed: int = 42,
) -> float:
    """Independent permutation test for positive synergy H0: II(X; Y; Z) <= 0.

    Permutes Z via strict-bijection circular block shuffling (preserving I(X; Y) identically
    while destroying Z's synergistic coupling with (X, Y)) and returns exact p-value.
    """
    [x_c, y_c, z_c], n, _, _ = _align_complete_cases(x, y, z)
    assert x_c is not None and y_c is not None and z_c is not None
    if n <= k + 1 or np.all(np.std(x_c, axis=0) <= 0.0) or np.all(np.std(y_c, axis=0) <= 0.0) or np.all(np.std(z_c, axis=0) <= 0.0):
        return 1.0

    b_len = int(block_length) if block_length is not None else max(2, int(round(n ** (1.0 / 3.0))))
    b_len = max(1, min(b_len, max(1, n // 4)))

    rng = np.random.default_rng(seed)
    xt, _ = transform_marginals(x_c, method=transform, jitter=jitter, rng=rng)
    yt, _ = transform_marginals(y_c, method=transform, jitter=jitter, rng=rng)
    zt, _ = transform_marginals(z_c, method=transform, jitter=jitter, rng=rng)

    dx_mat = _chebyshev_dist_matrix(xt)
    dy_mat = _chebyshev_dist_matrix(yt)
    dz_mat = _chebyshev_dist_matrix(zt)

    mi_obs = _ksg_core_from_distances(dx_mat, dy_mat, None, k=k)
    cmi_obs = _ksg_core_from_distances(dx_mat, dy_mat, dz_mat, k=k)
    ii_obs = cmi_obs - mi_obs

    null_ii = np.empty(n_permutations, dtype=np.float64)
    for b_idx in range(n_permutations):
        perm_z = _circular_block_indices(n, b_len, rng)
        dz_p = dz_mat[np.ix_(perm_z, perm_z)]
        cmi_p = _ksg_core_from_distances(dx_mat, dy_mat, dz_p, k=k)
        null_ii[b_idx] = cmi_p - mi_obs

    return float(int(np.sum(null_ii >= ii_obs)) + 1) / float(n_permutations + 1)


def run_nonlinear_regime_suite(
    *,
    n: int = 350,
    k: int = 5,
    k_perm: int = 5,
    n_permutations: int = 150,
    alpha: float = 0.05,
    seed: int = 42,
) -> Dict[str, OptionFactorIncrementalReport]:
    """Side-by-side benchmark vs MATH01 partial rank IC across 4 canonical nonlinear regimes."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, size=n)
    z = rng.normal(0.0, 1.0, size=n)
    eps = rng.normal(0.0, 0.25, size=n)

    regimes: Dict[str, np.ndarray] = {
        "quadratic": (x ** 2 - 1.0) + 0.35 * z + eps,
        "multiplicative": x * z + eps,
        "threshold_tail": np.where(np.abs(x) > 1.25, (np.abs(x) - 1.25) * 2.5, 0.0) + 0.30 * z + eps,
        "regime_sign_flip": np.where(z >= 0.0, 1.0, -1.0) * x + eps,
    }

    reports: Dict[str, OptionFactorIncrementalReport] = {}
    for idx, (name, y_reg) in enumerate(regimes.items()):
        reports[name] = evaluate_option_factor_incremental_info(
            x,
            y_reg,
            z,
            k=k,
            k_perm=k_perm,
            n_permutations=n_permutations,
            alpha=alpha,
            seed=seed + 100 * (idx + 1),
        )
    return reports


def evaluate_factor_family_validity(
    candidates: Mapping[str, Union[np.ndarray, Sequence[float]]],
    baseline_z: Optional[Union[np.ndarray, Sequence[float]]],
    target_y: Union[np.ndarray, Sequence[float]],
    *,
    event_time: Optional[Sequence[object]] = None,
    available_at: Optional[Union[Sequence[object], Mapping[str, Sequence[object]]]] = None,
    available_at_x: Optional[Union[Sequence[object], Mapping[str, Sequence[object]]]] = None,
    available_at_z: Optional[Sequence[object]] = None,
    label_available_at: Optional[Sequence[object]] = None,
    train_cutoff: Optional[Sequence[object]] = None,
    as_of: Optional[Sequence[object]] = None,
    pit_policy: str = "reject",
    k: int = 5,
    k_grid: Sequence[int] = (3, 5, 7, 10),
    block_length: Optional[int] = None,
    n_permutations: int = 200,
    alpha: float = 0.05,
    formal_holm_alpha: float = 0.01,
    linear_ic_threshold: float = 0.10,
    synergy_threshold: float = 0.05,
    min_mi_for_redundancy: float = 0.15,
    seed: int = 42,
) -> FactorFamilyEvaluationResult:
    """Unified fail-closed factor family validity evaluation with dual BY-FDR (0.05) + Holm (0.01) gates."""
    if not candidates:
        raise ValueError("candidates mapping must be non-empty.")
    if pit_policy not in ("reject", "raise", "filter"):
        raise ValueError(f"Unknown pit_policy '{pit_policy}'; use 'reject', 'raise', or 'filter'.")

    # Fail-closed PIT argument completeness validation (zero silent bypass!)
    avail_x_source = available_at_x if available_at_x is not None else available_at
    pit_args = (event_time, avail_x_source, available_at_z, label_available_at, train_cutoff, as_of)
    any_pit_supplied = any(a is not None for a in pit_args)
    if any_pit_supplied:
        if event_time is None or as_of is None or avail_x_source is None:
            raise ValueError(
                "Partial PIT arguments supplied: fail-closed requires event_time, as_of, "
                "and availability timestamps (available_at or available_at_x)."
            )

    names = list(candidates.keys())
    m = len(names)
    res_report = check_permutation_resolution(m, n_permutations, alpha=alpha)
    formal_res_report = check_permutation_resolution(m, n_permutations, alpha=formal_holm_alpha)
    family_warnings: List[str] = list(dict.fromkeys([*res_report.warnings, *formal_res_report.warnings]))

    y_arr = _as_2d(target_y)
    n_total = y_arr.shape[0]
    b_len = int(block_length) if block_length is not None else max(2, int(round(n_total ** (1.0 / 3.0))))

    # Precompute baseline Z -> Y explanatory power once for strict REDUNDANT_EXPLAINED_BY_BASELINE criterion
    z_explains_y = False
    if baseline_z is not None:
        [z_only, y_only], n_zy, _, _ = _align_complete_cases(baseline_z, target_y)
        if z_only is not None and y_only is not None and n_zy > k + 1 and z_only.shape[1] > 0:
            zy_perm = circular_block_permutation_test(
                z_only, y_only, None, block_length=b_len, k=k, n_permutations=min(150, n_permutations), seed=seed + 777
            )
            z_explains_y = bool(zy_perm.cmi_clipped > 0.05 and zy_perm.p_value <= alpha)

    raw_stats: Dict[str, Dict[str, object]] = {}
    p_list: List[float] = []

    for idx, name in enumerate(names):
        x_raw = candidates[name]
        pit_valid = True
        pit_warns: List[str] = []

        x_use: Union[np.ndarray, Sequence[float]] = x_raw
        y_use: Union[np.ndarray, Sequence[float]] = target_y
        z_use: Optional[Union[np.ndarray, Sequence[float]]] = baseline_z

        if any_pit_supplied:
            assert event_time is not None and as_of is not None and avail_x_source is not None
            av_i = avail_x_source[name] if isinstance(avail_x_source, Mapping) else avail_x_source
            pit_res = validate_pit_alignment(
                event_time,
                av_i,
                as_of,
                available_at_z=available_at_z,
                label_available_at=label_available_at,
                train_cutoff=train_cutoff,
                strict=(pit_policy == "raise"),
            )
            if pit_res.leakage_detected:
                if pit_policy == "reject":
                    pit_valid = False
                    pit_warns.extend(pit_res.warnings)
                elif pit_policy == "filter":
                    mask = pit_res.valid_mask
                    x_use = _as_2d(x_raw)[mask]
                    y_use = _as_2d(target_y)[mask]
                    z_use = _as_2d(baseline_z)[mask] if baseline_z is not None else None
                    pit_warns.append("PIT_LEAKED_ROWS_FILTERED")

        if not pit_valid:
            raw_stats[name] = {
                "pit_valid": False,
                "warnings": tuple(pit_warns),
                "p_value": 1.0,
            }
            p_list.append(1.0)
            continue

        [x_c, y_c, z_c], n_eff, _, _ = _align_complete_cases(x_use, y_use, z_use)
        assert x_c is not None and y_c is not None

        raw_ic, part_ic = _partial_rank_ic_svd(x_c, y_c, z_c)
        mi_res = cmi_ksg(x_c, y_c, None, k=k, seed=seed + idx)
        mk_res = cmi_ksg_multi_k(x_c, y_c, z_c, k_grid=k_grid, seed=seed + idx)
        perm_res = circular_block_permutation_test(
            x_c,
            y_c,
            z_c,
            block_length=b_len,
            k=k,
            n_permutations=n_permutations,
            seed=seed + 1000 + idx,
        )

        mi_xz_val = 0.0
        synergy_p: Optional[float] = None
        if z_c is not None and z_c.shape[1] > 0:
            ii_res = interaction_information(x_c, y_c, z_c, k=k, seed=seed + idx)
            ii_val = ii_res.interaction_info
            ii_reg = ii_res.regime
            mi_xz_val = cmi_ksg(x_c, z_c, None, k=k, seed=seed + 500 + idx).cmi
            if np.isfinite(ii_val) and ii_val > synergy_threshold:
                synergy_p = interaction_information_permutation_test(
                    x_c,
                    y_c,
                    z_c,
                    block_length=b_len,
                    k=k,
                    n_permutations=min(150, n_permutations),
                    seed=seed + 2000 + idx,
                )
        else:
            ii_val = 0.0
            ii_reg = "NO_BASELINE"

        combined_warns = tuple(
            dict.fromkeys([*pit_warns, *mi_res.warnings, *mk_res.warnings, *perm_res.warnings])
        )
        raw_stats[name] = {
            "pit_valid": True,
            "n_eff": n_eff,
            "raw_ic": raw_ic,
            "part_ic": part_ic,
            "mi_res": mi_res,
            "mi_xz_val": mi_xz_val,
            "mk_res": mk_res,
            "perm_res": perm_res,
            "ii_val": ii_val,
            "ii_reg": ii_reg,
            "synergy_p": synergy_p,
            "warnings": combined_warns,
            "p_value": perm_res.p_value,
        }
        p_list.append(perm_res.p_value)

    _, by_q_vals = benjamini_yekutieli_fdr(p_list, alpha=alpha)
    _, holm_p_vals = holm_bonferroni_fwer(p_list, alpha=formal_holm_alpha)

    entries: Dict[str, FactorValidityEntry] = {}
    valid_list: List[str] = []
    formal_valid_list: List[str] = []
    redundant_list: List[str] = []
    insuff_ev_list: List[str] = []
    rejected_list: List[str] = []

    for idx, name in enumerate(names):
        st = raw_stats[name]
        by_q = float(by_q_vals[idx])
        holm_p = float(holm_p_vals[idx])

        if not st["pit_valid"]:
            entry = FactorValidityEntry(
                factor_name=name,
                verdict="PIT_LEAKAGE_REJECTED",
                cmi=0.0,
                cmi_raw=float("nan"),
                cmi_bias_corrected=0.0,
                mi_unconditional=0.0,
                partial_rank_ic=None,
                raw_rank_ic=None,
                interaction_info=float("nan"),
                interaction_regime="UNIDENTIFIABLE",
                block_perm_p_value=1.0,
                by_fdr_q_value=1.0,
                holm_fwer_p_value=1.0,
                multi_k_mean=0.0,
                multi_k_std=float("nan"),
                k_sensitivity_warning=True,
                negative_cmi_flag=False,
                tie_fraction=0.0,
                pit_valid=False,
                n_samples=0,
                high_dim_z_warning=False,
                exploratory_by_passed=False,
                formal_holm_001_passed=False,
                synergy_p_value=None,
                warnings=st["warnings"],  # type: ignore[arg-type]
            )
            entries[name] = entry
            rejected_list.append(name)
            continue

        mi_res = st["mi_res"]  # type: ignore[assignment]
        mi_xz_val = float(st["mi_xz_val"])  # type: ignore[arg-type]
        mk_res = st["mk_res"]  # type: ignore[assignment]
        perm_res = st["perm_res"]  # type: ignore[assignment]
        part_ic = st["part_ic"]  # type: ignore[assignment]
        raw_ic = st["raw_ic"]  # type: ignore[assignment]
        ii_val = float(st["ii_val"])  # type: ignore[arg-type]
        ii_reg = str(st["ii_reg"])
        synergy_p = st["synergy_p"]  # type: ignore[assignment]
        n_eff = int(st["n_eff"])  # type: ignore[arg-type]

        cmi_val = perm_res.cmi_clipped
        cmi_raw = perm_res.cmi_observed
        neg_flag = bool(np.isfinite(cmi_raw) and cmi_raw < 0.0)
        exp_by_pass = bool(by_q <= alpha)
        formal_holm_pass = bool(holm_p <= formal_holm_alpha)

        if (
            perm_res.status in ("INSUFFICIENT_SAMPLES", "CONSTANT_INPUT")
            or (perm_res.high_dim_z_warning and n_eff < 30)
            or (perm_res.high_dim_z_warning and perm_res.dim_z >= 5)
        ):
            verdict = "INSUFFICIENT_SAMPLE_OR_HIGH_DIM"
            exp_by_pass = False
            formal_holm_pass = False
            rejected_list.append(name)
        elif exp_by_pass:
            is_linear = part_ic is not None and abs(part_ic) >= linear_ic_threshold
            synergy_share = ii_val / max(cmi_val, 1e-9) if np.isfinite(ii_val) else 0.0
            synergy_stat_ok = synergy_p is not None and synergy_p <= alpha
            is_synergistic = (
                baseline_z is not None
                and np.isfinite(ii_val)
                and ii_val > synergy_threshold
                and synergy_stat_ok
                and (
                    (not is_linear)
                    or (synergy_share > 0.55 and (part_ic is None or abs(part_ic) < 0.25))
                )
            )
            if is_synergistic:
                verdict = "VALID_SYNERGISTIC"
            elif not is_linear:
                verdict = "VALID_NONLINEAR_INCREMENTAL"
            else:
                verdict = "VALID_LINEAR_INCREMENTAL"
            valid_list.append(name)
            if formal_holm_pass:
                formal_valid_list.append(name)
        else:
            # Strict redundancy proof: baseline Z significantly explains Y,
            # candidate X is strongly explained by Z, CMI is near zero, and II < -0.02.
            if (
                baseline_z is not None
                and z_explains_y
                and mi_xz_val >= min_mi_for_redundancy
                and cmi_val < 0.05
                and np.isfinite(ii_val)
                and ii_val < -0.02
            ):
                verdict = "REDUNDANT_EXPLAINED_BY_BASELINE"
                redundant_list.append(name)
            else:
                # Non-significance never proves noise — report INSUFFICIENT_EVIDENCE
                verdict = "INSUFFICIENT_EVIDENCE"
                insuff_ev_list.append(name)

        entries[name] = FactorValidityEntry(
            factor_name=name,
            verdict=verdict,
            cmi=cmi_val,
            cmi_raw=cmi_raw,
            cmi_bias_corrected=perm_res.cmi_bias_corrected,
            mi_unconditional=mi_res.cmi,
            partial_rank_ic=part_ic,
            raw_rank_ic=raw_ic,
            interaction_info=ii_val,
            interaction_regime=ii_reg,
            block_perm_p_value=perm_res.p_value,
            by_fdr_q_value=by_q,
            holm_fwer_p_value=holm_p,
            multi_k_mean=mk_res.cmi_mean,
            multi_k_std=mk_res.cmi_std,
            k_sensitivity_warning=mk_res.k_sensitivity_warning,
            negative_cmi_flag=neg_flag,
            tie_fraction=mk_res.tie_fraction,
            pit_valid=True,
            n_samples=n_eff,
            high_dim_z_warning=perm_res.high_dim_z_warning,
            exploratory_by_passed=exp_by_pass,
            formal_holm_001_passed=formal_holm_pass,
            synergy_p_value=synergy_p,
            warnings=st["warnings"],  # type: ignore[arg-type]
        )

    return FactorFamilyEvaluationResult(
        entries=entries,
        valid_factors=tuple(valid_list),
        formal_holm_001_valid_factors=tuple(formal_valid_list),
        redundant_factors=tuple(redundant_list),
        insufficient_evidence_factors=tuple(insuff_ev_list),
        noise_factors=tuple(insuff_ev_list),
        rejected_pit_or_guardrail=tuple(rejected_list),
        resolution_report=res_report,
        formal_resolution_report=formal_res_report,
        block_length_used=b_len,
        alpha=alpha,
        formal_holm_alpha=formal_holm_alpha,
        warnings=tuple(family_warnings),
    )
