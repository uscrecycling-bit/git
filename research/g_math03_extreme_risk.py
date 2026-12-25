"""SQRC V3.1 G-MATH03 V0.2: 极端风险数学研究模块（Extreme Risk Mathematics）。

所属框架：SQRC V3.0 统一框架（shared/设计/SQRC-V3.0-统一框架.md）
  - 对应第八引擎「风险」及 SQRC-OIE O11（情景压力测试）/ O14（尾部风险）/ O18（相关性与离散度）
  - 严格遵守研究纪律：PRODUCTION_WEIGHT = 0.0, CALIBRATION_STATUS = "UNCALIBRATED", RESEARCH_ONLY = True
  - 不修改 V3.0 主框架、不触碰已封存 O02/O03/O04、不接入付费数据、不进行未经批准的历史回测或实盘交易。

V0.2 八项静态复审整改（对应 Issue #283 ChatGPT 评论 8069687808）：
  1. 受约束 MLE 显式标注（xi >= -0.49、constrained_mle、boundary_hit、optimizer_converged），
     PWM 强制校验 GPD 支持集（1 + xi * y_i / beta > 0）与有限对数似然，严禁无效拟合标为 OK。
  2. empirical_tail_dependence 在缺样/无尾部样本时返回 None + INSUFFICIENT_TAIL_SAMPLES（绝不返回 0.0），
     报告实际样本数 (n_tail_x, n_tail_joint) 及 95% Wilson 二项置信区间。
  3. IRLS 分位数回归输出 converged / iterations / pinball_loss / max_weight_step 诊断，
     并内置独立精确 1D 凸分位数回归求解器（quantile_regression_exact）用于最优性交叉校验。
  4. 提高 95% 条件分位数（MES / CoVaR）有效尾部样本门槛（硬拒绝 < 15，推荐警告 < 30），
     并输出依赖稳健块自助法（Circular Block Bootstrap）及顺序统计量置信区间。
  5. causal_rolling_evt_risk 完整保留每步 status / tail_flag / es_finite / non_finite_es_alert / warnings，
     绝不静默丢弃或强转非有限 ES（+inf）。
  6. 显式标注 Student-t 自由度 df 为用户/情景参数（SCENARIO_PARAMETER_NOT_FITTED），
     严格区分有限 q 经验尾部相依 lambda_hat(q) 与渐近尾部相依 lambda = lim_{q->0+}。
  7. 显式声明 Wheel 策略尾部风险建模边界（WHEEL_UNDERLYING_PROXY_LIMITATION）：
     卖 Put 尾部风险不可仅用标的股票收益替代，真实评估需期权重定价、IV 跳升与保证金压力。
  8. 支持 event_time / available_at PIT 时间戳对齐（available_at <= as_of）、
     波动率聚集检验、多阈值敏感性诊断及块自助法依赖稳健置信区间。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# SQRC V3.0 / V3.1 严格研究纪律常量与边界声明
# ---------------------------------------------------------------------------
MODULE_ID: str = "G-MATH03"
MODULE_VERSION: str = "0.2.0"
PRODUCTION_WEIGHT: float = 0.0
CALIBRATION_STATUS: str = "UNCALIBRATED"
RESEARCH_ONLY: bool = True

MIN_EXCEEDANCES_HARD: int = 10
MIN_EXCEEDANCES_RECOMMENDED: int = 30
MIN_TAIL_EVENTS_HARD: int = 15
MIN_TAIL_EVENTS_RECOMMENDED: int = 30
DEFAULT_MLE_XI_LOWER_BOUND: float = -0.49

STUDENT_T_DF_SCENARIO_LABEL: str = "SCENARIO_PARAMETER_NOT_FITTED"
FINITE_Q_VS_ASYMPTOTIC_NOTE: str = (
    "FINITE_Q_EMPIRICAL_NOT_DIRECTLY_COMPARABLE_TO_ASYMPTOTIC_LAMBDA"
)
WHEEL_UNDERLYING_PROXY_LIMITATION: str = (
    "WHEEL_UNDERLYING_PROXY_LIMITATION: Wheel short-Put tail risk cannot be "
    "approximated by underlying equity returns alone; true Wheel tail risk requires "
    "option repricing (Gamma/Vanna convexity), IV spike (Vega jump), and broker "
    "margin-stress dynamics."
)


# ---------------------------------------------------------------------------
# 数据结构定义
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class GPDFitResult:
    """广义帕累托分布（GPD）拟合结果（含受约束 MLE 与支持集有效性诊断）。"""

    status: str  # "OK" | "LOW_SAMPLE_WARNING" | "INSUFFICIENT_EXCEEDANCES" | "DEGENERATE_CONSTANT" | "INVALID_FIT"
    method: str  # "mle" | "pwm"
    threshold: float
    total_n: int
    n_exceedances: int
    exceedance_rate: float
    xi: Optional[float]
    beta: Optional[float]
    log_likelihood: Optional[float]
    fit_valid: bool
    support_valid: bool
    constrained_mle: bool
    xi_lower_bound: Optional[float]
    boundary_hit: bool
    optimizer_converged: bool
    raw_xi: Optional[float] = None
    raw_beta: Optional[float] = None
    warnings: Tuple[str, ...] = field(default_factory=tuple)
    production_weight: float = PRODUCTION_WEIGHT
    calibration_status: str = CALIBRATION_STATUS


@dataclass(frozen=True)
class EVTRiskResult:
    """基于 GPD 的 EVT-VaR 与 Expected Shortfall（ES）结果。"""

    status: str
    alpha: float
    threshold: float
    n_exceedances: int
    xi: Optional[float]
    beta: Optional[float]
    var: Optional[float]
    es: Optional[float]
    es_finite: Optional[bool]
    tail_flag: str  # "NORMAL_TAIL" | "INFINITE_MEAN_TAIL" | "UNAVAILABLE"
    fit_valid: bool = True
    constrained_mle: bool = True
    boundary_hit: bool = False
    warnings: Tuple[str, ...] = field(default_factory=tuple)
    wheel_proxy_limitation: str = WHEEL_UNDERLYING_PROXY_LIMITATION
    production_weight: float = PRODUCTION_WEIGHT
    calibration_status: str = CALIBRATION_STATUS


@dataclass(frozen=True)
class ThresholdSensitivityResult:
    """多阈值 GPD 敏感性诊断结果（评估 xi / VaR / ES 跨阈值稳定性）。"""

    alpha: float
    quantiles: Tuple[float, ...]
    rows: Tuple[Dict[str, Optional[float]], ...]
    valid_count: int
    xi_range: Optional[float]
    var_cv: Optional[float]
    es_cv: Optional[float]
    stability_flag: str  # "STABLE" | "SENSITIVE_WARNING" | "UNAVAILABLE"
    warnings: Tuple[str, ...] = field(default_factory=tuple)
    production_weight: float = PRODUCTION_WEIGHT
    calibration_status: str = CALIBRATION_STATUS


@dataclass(frozen=True)
class VolatilityClusteringResult:
    """波动率聚集检验结果（检验 r^2 与 |r| 自相关及 Ljung-Box Q 统计量）。"""

    n_samples: int
    max_lag: int
    acf_squared: Tuple[float, ...]
    acf_abs: Tuple[float, ...]
    ljung_box_q_squared: float
    critical_value_95: float
    clustering_detected: bool
    flag: str  # "VOLATILITY_CLUSTERING_DETECTED" | "NO_STRONG_CLUSTERING" | "INSUFFICIENT_SAMPLES"
    warnings: Tuple[str, ...] = field(default_factory=tuple)
    production_weight: float = PRODUCTION_WEIGHT
    calibration_status: str = CALIBRATION_STATUS


@dataclass(frozen=True)
class HillEstimateResult:
    """Hill 尾部指数估计结果。"""

    status: str
    k: int
    threshold_order_stat: Optional[float]
    gamma_hill: Optional[float]
    alpha_hill: Optional[float]
    std_error_gamma: Optional[float]
    warnings: Tuple[str, ...] = field(default_factory=tuple)
    production_weight: float = PRODUCTION_WEIGHT
    calibration_status: str = CALIBRATION_STATUS


@dataclass(frozen=True)
class EmpiricalTailDependenceResult:
    """有限分位 q 经验尾部联合超额概率及其 Wilson 置信区间。"""

    status: str  # "OK" | "LOW_SAMPLE_WARNING" | "INSUFFICIENT_TAIL_SAMPLES"
    q: float
    n_samples: int
    n_tail_x_lower: int
    n_tail_joint_lower: int
    lambda_l_finite_q: Optional[float]
    lambda_l_ci_low: Optional[float]
    lambda_l_ci_high: Optional[float]
    n_tail_x_upper: int
    n_tail_joint_upper: int
    lambda_u_finite_q: Optional[float]
    lambda_u_ci_low: Optional[float]
    lambda_u_ci_high: Optional[float]
    is_asymptotic: bool = False
    warnings: Tuple[str, ...] = field(default_factory=tuple)
    production_weight: float = PRODUCTION_WEIGHT
    calibration_status: str = CALIBRATION_STATUS


@dataclass(frozen=True)
class CopulaComparisonResult:
    """Gaussian / Student-t / Clayton Copula 尾部相依性对比（严格区分渐近与有限 q）。"""

    n_samples: int
    pearson_rho: float
    kendall_tau: float
    rank_implied_rho: float
    gaussian_lambda_l_asymptotic: float
    gaussian_lambda_u_asymptotic: float
    student_t_df: float
    student_t_df_source: str
    student_t_lambda_l_asymptotic: float
    student_t_lambda_u_asymptotic: float
    clayton_theta_mom: Optional[float]
    clayton_theta_mle: Optional[float]
    clayton_lambda_l_mom_asymptotic: Optional[float]
    clayton_lambda_l_mle_asymptotic: Optional[float]
    clayton_lambda_u_asymptotic: float
    empirical_q: float
    empirical_tail: EmpiricalTailDependenceResult
    empirical_lambda_l_finite_q: Optional[float]
    empirical_lambda_u_finite_q: Optional[float]
    asymptotic_gaussian_vs_clayton_gap: Optional[float]
    comparison_note: str = FINITE_Q_VS_ASYMPTOTIC_NOTE
    warnings: Tuple[str, ...] = field(default_factory=tuple)
    production_weight: float = PRODUCTION_WEIGHT
    calibration_status: str = CALIBRATION_STATUS


@dataclass(frozen=True)
class QuantileRegressionResult:
    """一元分位数回归求解结果及收敛/最优性诊断。"""

    intercept: float
    slope: float
    tau: float
    converged: bool
    iterations: int
    pinball_loss: float
    max_weight_step: float
    max_param_step: float
    method: str  # "irls" | "exact_1d_convex"


@dataclass(frozen=True)
class ContagionMetricsResult:
    """单窗口跨资产尾部传染度量（MES 与 Delta-CoVaR，含有效样本门控、IRLS 诊断与置信区间）。"""

    status: str  # "OK" | "LOW_SAMPLE_WARNING" | "INSUFFICIENT_TAIL_EVENTS" | "DEGENERATE_CONSTANT"
    n_samples: int
    tail_q: float
    n_tail_events: int
    min_tail_events_hard: int
    pearson_rho: Optional[float]
    trigger_var: Optional[float]
    trigger_median: Optional[float]
    target_mean_loss: Optional[float]
    mes: Optional[float]
    mes_ci_low: Optional[float]
    mes_ci_high: Optional[float]
    mes_amplification_ratio: Optional[float]
    qr_intercept: Optional[float]
    qr_beta: Optional[float]
    qr_converged: Optional[bool]
    qr_iterations: Optional[int]
    qr_pinball_loss: Optional[float]
    qr_max_weight_step: Optional[float]
    covar_stress: Optional[float]
    covar_median: Optional[float]
    delta_covar: Optional[float]
    delta_covar_ci_low: Optional[float]
    delta_covar_ci_high: Optional[float]
    empirical_covar_stress: Optional[float]
    empirical_covar_ci_low: Optional[float]
    empirical_covar_ci_high: Optional[float]
    warnings: Tuple[str, ...] = field(default_factory=tuple)
    wheel_proxy_limitation: str = WHEEL_UNDERLYING_PROXY_LIMITATION
    production_weight: float = PRODUCTION_WEIGHT
    calibration_status: str = CALIBRATION_STATUS


@dataclass(frozen=True)
class CausalRollingContagionSeries:
    """严格因果 + PIT 对齐滚动/扩展跨资产尾部传染时间序列。"""

    window: Optional[int]
    min_periods: int
    tail_q: float
    pit_enforced: bool
    pearson_rho: np.ndarray
    mes: np.ndarray
    delta_covar: np.ndarray
    empirical_covar_stress: np.ndarray
    n_tail_events: np.ndarray
    qr_converged: Tuple[Optional[bool], ...]
    status: Tuple[str, ...]
    warnings: Tuple[Tuple[str, ...], ...]
    wheel_proxy_limitation: str = WHEEL_UNDERLYING_PROXY_LIMITATION
    production_weight: float = PRODUCTION_WEIGHT
    calibration_status: str = CALIBRATION_STATUS


@dataclass(frozen=True)
class CausalRollingEVTSeries:
    """严格因果 + PIT 对齐滚动/扩展 EVT-VaR 与 ES 时间序列（完整保留状态与非有限 ES 警报）。"""

    window: Optional[int]
    min_periods: int
    alpha: float
    threshold_quantile: float
    method: str
    pit_enforced: bool
    var: np.ndarray
    es: np.ndarray
    xi: np.ndarray
    beta: np.ndarray
    n_exceedances: np.ndarray
    status: Tuple[str, ...]
    tail_flag: Tuple[str, ...]
    es_finite: Tuple[Optional[bool], ...]
    non_finite_es_alert: Tuple[bool, ...]
    warnings: Tuple[Tuple[str, ...], ...]
    wheel_proxy_limitation: str = WHEEL_UNDERLYING_PROXY_LIMITATION
    production_weight: float = PRODUCTION_WEIGHT
    calibration_status: str = CALIBRATION_STATUS


# ---------------------------------------------------------------------------
# 内部输入校验、PIT 过滤、置信区间与特殊数学函数
# ---------------------------------------------------------------------------
def _validate_1d_finite(values: Sequence[float], name: str = "values") -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1D array, got ndim={arr.ndim}")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or infinite values")
    return arr


def returns_to_losses(returns: Sequence[float]) -> np.ndarray:
    """将收益率序列 r_t 转换为标准下行损失序列 L_t = -r_t（正值代表亏损）。"""
    return -_validate_1d_finite(returns, "returns")


def validate_and_select_pit_indices(
    n: int,
    t: int,
    window: Optional[int],
    event_times: Optional[Sequence[float]] = None,
    available_at: Optional[Sequence[float]] = None,
    as_of: Optional[float] = None,
) -> np.ndarray:
    """严格 PIT（Point-In-Time）可见样本索引筛选：仅允许 available_at <= as_of 且 event_time <= as_of。"""
    if event_times is None and available_at is None:
        start = 0 if window is None else max(0, t - window + 1)
        return np.arange(start, t + 1, dtype=np.int64)

    ev = (
        _validate_1d_finite(event_times, "event_times")
        if event_times is not None
        else np.arange(n, dtype=np.float64)
    )
    av = (
        _validate_1d_finite(available_at, "available_at")
        if available_at is not None
        else ev.copy()
    )
    if ev.size != n or av.size != n:
        raise ValueError("event_times and available_at must match series length")
    if np.any(av < ev):
        raise ValueError("Causal violation: available_at cannot precede event_times")

    cutoff = float(ev[t]) if as_of is None else float(as_of)
    # 严格因果：不仅按时间戳过滤，也禁止读取未来物理索引 > t（防乱序泄漏）
    idx_all = np.arange(t + 1, dtype=np.int64)
    mask = (ev[: t + 1] <= cutoff) & (av[: t + 1] <= cutoff)
    visible = idx_all[mask]
    if window is not None and visible.size > window:
        visible = visible[-window:]
    return visible


def wilson_confidence_interval(
    k: int, n: int, z: float = 1.959963984540054
) -> Tuple[float, float]:
    """二项比例 k / n 的 Wilson Score 95% 置信区间（小样本与边界 0/1 稳健）。"""
    if n <= 0 or k < 0 or k > n:
        raise ValueError(f"Invalid binomial counts: k={k}, n={n}")
    p_hat = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p_hat + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p_hat * (1.0 - p_hat) + z2 / (4.0 * n)) / n)
    return (max(0.0, center - half), min(1.0, center + half))


def circular_block_bootstrap_ci(
    data: np.ndarray,
    stat_fn: Callable[[np.ndarray], Optional[float]],
    block_length: Optional[int] = None,
    n_boot: int = 200,
    alpha: float = 0.05,
    seed: int = 20261225,
) -> Tuple[Optional[float], Optional[float]]:
    """Politis & Romano (1994) 循环块自助法（Circular Block Bootstrap）依赖稳健置信区间。

    适用于存在序列相关或波动率聚集的金融时间序列；data 支持 1D (N,) 或 2D (N, K)。
    """
    n = data.shape[0]
    if n < 10 or n_boot < 20:
        return (None, None)
    b = block_length if block_length is not None else max(2, int(round(n ** (1.0 / 3.0))))
    b = min(max(1, b), n)
    n_blocks = (n + b - 1) // b
    rng = np.random.default_rng(seed)
    stats: List[float] = []
    offsets = np.arange(b, dtype=np.int64)
    for _ in range(n_boot):
        starts = rng.integers(0, n, size=n_blocks)
        idx = (starts[:, None] + offsets[None, :]).reshape(-1)[:n] % n
        val = stat_fn(data[idx])
        if val is not None and math.isfinite(val):
            stats.append(float(val))
    if len(stats) < max(10, n_boot // 4):
        return (None, None)
    arr_s = np.asarray(stats, dtype=np.float64)
    lo = float(np.quantile(arr_s, 0.5 * alpha))
    hi = float(np.quantile(arr_s, 1.0 - 0.5 * alpha))
    return (lo, hi)


def _betacf(a: float, b: float, x: float, max_iter: int = 200, eps: float = 3e-14) -> float:
    """Lentz 修正连分式计算正则化不完全 Beta 函数核心因子。"""
    fpmin = 1e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def regularized_incomplete_beta(x: float, a: float, b: float) -> float:
    """正则化不完全 Beta 函数 I_x(a, b)，0 <= x <= 1，a > 0，b > 0。"""
    if a <= 0.0 or b <= 0.0:
        raise ValueError("a and b must be positive")
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    ln_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    bt = math.exp(ln_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_cdf(t_val: float, df: float) -> float:
    """精确一元 Student-t 累积分布函数 F_df(t_val)，支持任意实数自由度 df > 0。"""
    if df <= 0.0 or not math.isfinite(df):
        raise ValueError("df must be positive and finite")
    if not math.isfinite(t_val):
        return 1.0 if t_val > 0 else 0.0
    if t_val == 0.0:
        return 0.5
    x = df / (df + t_val * t_val)
    ib = regularized_incomplete_beta(x, 0.5 * df, 0.5)
    if t_val > 0.0:
        return 1.0 - 0.5 * ib
    return 0.5 * ib


def _normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


# ---------------------------------------------------------------------------
# 一、极值理论（EVT）：受约束 GPD-MLE、支持集校验 PWM、EVT-VaR/ES、Hill 与敏感性诊断
# ---------------------------------------------------------------------------
def _gpd_support_valid(excesses: np.ndarray, xi: float, beta: float) -> bool:
    """检验 GPD 参数 (xi, beta) 是否满足 beta > 0 且对所有超额 y_i 有 1 + xi*y_i/beta > 0。"""
    if beta <= 0.0 or not (math.isfinite(xi) and math.isfinite(beta)):
        return False
    if abs(xi) < 1e-12:
        return True
    return bool(np.all(1.0 + xi * excesses / beta > 0.0))


def _gpd_loglik(excesses: np.ndarray, xi: float, beta: float) -> float:
    """给定 (xi, beta) 计算 GPD 对数似然值。"""
    if not _gpd_support_valid(excesses, xi, beta):
        return -math.inf
    n = excesses.size
    if abs(xi) < 1e-8:
        return float(-n * math.log(beta) - np.sum(excesses) / beta)
    z = 1.0 + xi * excesses / beta
    return float(-n * math.log(beta) - (1.0 + 1.0 / xi) * np.sum(np.log(z)))


def _gpd_profile_ll(excesses: np.ndarray, theta: float) -> Tuple[float, float, float]:
    """Grimshaw (1993) 1D 剖面似然：theta = xi / beta。返回 (ll, xi, beta)。"""
    n = excesses.size
    if abs(theta) < 1e-12:
        beta = float(np.mean(excesses))
        if beta <= 0.0:
            return (-math.inf, 0.0, 0.0)
        return (float(-n * math.log(beta) - n), 0.0, beta)
    arg = 1.0 + theta * excesses
    if np.any(arg <= 0.0):
        return (-math.inf, math.nan, math.nan)
    xi = float(np.mean(np.log(arg)))
    beta = xi / theta
    if beta <= 0.0 or not (math.isfinite(xi) and math.isfinite(beta)):
        return (-math.inf, math.nan, math.nan)
    ll = float(-n * math.log(beta) - n * xi - n)
    return (ll, xi, beta)


def _golden_maximize(
    func: Callable[[float], float],
    lo: float,
    hi: float,
    tol: float = 1e-10,
    max_iter: int = 100,
) -> Tuple[float, bool, int]:
    """黄金分割极大化，显式返回 (x_opt, converged, iterations)。"""
    inv_phi = (math.sqrt(5.0) - 1.0) / 2.0
    inv_phi2 = (3.0 - math.sqrt(5.0)) / 2.0
    a, b = lo, hi
    h = b - a
    if h <= tol:
        return (0.5 * (a + b), True, 0)
    c = a + inv_phi2 * h
    d = a + inv_phi * h
    fc = func(c)
    fd = func(d)
    converged = False
    iters = 0
    for it in range(1, max_iter + 1):
        iters = it
        if (b - a) <= tol * (1.0 + abs(a) + abs(b)):
            converged = True
            break
        if fc >= fd:
            b, d, fd = d, c, fc
            h = b - a
            c = a + inv_phi2 * h
            fc = func(c)
        else:
            a, c, fc = c, d, fd
            h = b - a
            d = a + inv_phi * h
            fd = func(d)
    if (b - a) <= tol * (1.0 + abs(a) + abs(b)):
        converged = True
    return (0.5 * (a + b), converged, iters)


def _fit_gpd_pwm_raw(excesses: np.ndarray) -> Tuple[float, float]:
    """Hosking & Wallis (1987) 概率加权矩估计（PWM），不做静默回退，交由外层严格校验支持集。"""
    y = np.sort(excesses)
    n = y.size
    a0 = float(np.mean(y))
    p = (np.arange(1, n + 1, dtype=np.float64) - 0.35) / n
    a1 = float(np.mean((1.0 - p) * y))
    denom = a0 - 2.0 * a1
    if abs(denom) < 1e-15:
        return (math.nan, math.nan)
    xi = 2.0 - a0 / denom
    beta = 2.0 * a0 * a1 / denom
    return (float(xi), float(beta))


def _fit_gpd_mle_constrained(
    excesses: np.ndarray, xi_lower_bound: float = DEFAULT_MLE_XI_LOWER_BOUND
) -> Tuple[float, float, float, bool, bool]:
    """Grimshaw (1993) 受约束 1D 剖面极大似然估计（约束 xi >= xi_lower_bound）。

    返回 (xi, beta, log_likelihood, boundary_hit, optimizer_converged)。
    """
    y_max = float(np.max(excesses))
    y_mean = float(np.mean(excesses))
    if y_max <= 0.0 or y_mean <= 0.0:
        return (math.nan, math.nan, -math.inf, False, False)

    lower_bound = -1.0 / y_max * (1.0 - 1e-9)
    neg_grid = lower_bound * np.geomspace(1e-6, 1.0, 60)
    pos_scale = 1.0 / y_mean
    pos_grid = pos_scale * np.geomspace(1e-6, 1e4, 80)
    grid = np.concatenate([neg_grid[::-1], np.array([0.0]), pos_grid])

    def obj(th: float) -> float:
        ll, xi_val, _ = _gpd_profile_ll(excesses, th)
        if not math.isfinite(ll) or xi_val < xi_lower_bound:
            return -math.inf
        return ll

    vals = np.array([obj(float(t)) for t in grid], dtype=np.float64)
    best_idx = int(np.argmax(vals))

    candidates: List[Tuple[float, float, float, bool]] = []

    xi_pwm, beta_pwm = _fit_gpd_pwm_raw(excesses)
    if _gpd_support_valid(excesses, xi_pwm, beta_pwm) and xi_pwm >= xi_lower_bound:
        th_pwm = xi_pwm / beta_pwm
        ll_p, xi_p, b_p = _gpd_profile_ll(excesses, th_pwm)
        if math.isfinite(ll_p) and xi_p >= xi_lower_bound:
            candidates.append((ll_p, xi_p, b_p, True))

    lo_idx = max(0, best_idx - 1)
    hi_idx = min(grid.size - 1, best_idx + 1)
    th_opt, converged, _ = _golden_maximize(obj, float(grid[lo_idx]), float(grid[hi_idx]))
    ll_opt, xi_opt, beta_opt = _gpd_profile_ll(excesses, th_opt)
    if math.isfinite(ll_opt) and xi_opt >= xi_lower_bound:
        candidates.append((ll_opt, xi_opt, beta_opt, converged))

    # 显式搜索约束边界 xi == xi_lower_bound（若负半轴存在解）
    if xi_lower_bound < 0.0:
        # xi(theta) 在 (-1/y_max, 0) 上严格递增，二分寻找 xi(theta) = xi_lower_bound
        lo_b = lower_bound
        hi_b = 0.0
        _, xi_lo_b, _ = _gpd_profile_ll(excesses, lo_b)
        if math.isfinite(xi_lo_b) and xi_lo_b <= xi_lower_bound:
            for _ in range(70):
                mid_b = 0.5 * (lo_b + hi_b)
                _, xi_m, _ = _gpd_profile_ll(excesses, mid_b)
                if xi_m < xi_lower_bound:
                    lo_b = mid_b
                else:
                    hi_b = mid_b
            ll_b, xi_b, beta_b = _gpd_profile_ll(excesses, hi_b)
            if math.isfinite(ll_b) and xi_b >= xi_lower_bound - 1e-9:
                candidates.append((ll_b, max(xi_b, xi_lower_bound), beta_b, True))

    ll0, xi0, beta0 = _gpd_profile_ll(excesses, 0.0)
    if math.isfinite(ll0):
        candidates.append((ll0, xi0, beta0, True))

    if not candidates:
        return (math.nan, math.nan, -math.inf, False, False)

    best_ll, best_xi, best_beta, best_conv = max(candidates, key=lambda item: item[0])
    boundary_hit = abs(best_xi - xi_lower_bound) <= 1e-3
    return (float(best_xi), float(best_beta), float(best_ll), boundary_hit, bool(best_conv))


def fit_gpd(
    losses: Sequence[float],
    threshold: Optional[float] = None,
    threshold_quantile: float = 0.90,
    method: str = "mle",
    min_exceedances: int = MIN_EXCEEDANCES_HARD,
    recommended_exceedances: int = MIN_EXCEEDANCES_RECOMMENDED,
    xi_lower_bound: float = DEFAULT_MLE_XI_LOWER_BOUND,
) -> GPDFitResult:
    """对损失序列 L_t 拟合超阈值广义帕累托分布（GPD）。

    V0.2 关键整改：
      - MLE 显式标明为受约束 MLE（xi >= xi_lower_bound，默认 -0.49），输出 boundary_hit 与 optimizer_converged。
      - PWM 强制校验 GPD 支持集（1 + xi * y_i / beta > 0）与有限对数似然；违反时返回 INVALID_FIT（fit_valid=False），绝不标 OK。
    """
    arr = _validate_1d_finite(losses, "losses")
    if method not in ("mle", "pwm"):
        raise ValueError(f"method must be 'mle' or 'pwm', got {method!r}")
    if threshold is None:
        if not (0.0 < threshold_quantile < 1.0):
            raise ValueError("threshold_quantile must be in (0, 1)")
        u = float(np.quantile(arr, threshold_quantile))
    else:
        u = float(threshold)
        if not math.isfinite(u):
            raise ValueError("threshold must be finite")

    total_n = int(arr.size)
    is_mle = method == "mle"
    lb_out = float(xi_lower_bound) if is_mle else None

    if float(np.ptp(arr)) == 0.0:
        return GPDFitResult(
            status="DEGENERATE_CONSTANT",
            method=method,
            threshold=u,
            total_n=total_n,
            n_exceedances=0,
            exceedance_rate=0.0,
            xi=None,
            beta=None,
            log_likelihood=None,
            fit_valid=False,
            support_valid=False,
            constrained_mle=is_mle,
            xi_lower_bound=lb_out,
            boundary_hit=False,
            optimizer_converged=False,
            warnings=("Input loss series is constant; GPD tail estimation is undefined.",),
        )

    excesses = arr[arr > u] - u
    n_u = int(excesses.size)
    rate = n_u / total_n

    if n_u < min_exceedances:
        return GPDFitResult(
            status="INSUFFICIENT_EXCEEDANCES",
            method=method,
            threshold=u,
            total_n=total_n,
            n_exceedances=n_u,
            exceedance_rate=rate,
            xi=None,
            beta=None,
            log_likelihood=None,
            fit_valid=False,
            support_valid=False,
            constrained_mle=is_mle,
            xi_lower_bound=lb_out,
            boundary_hit=False,
            optimizer_converged=False,
            warnings=(
                f"Exceedance count N_u={n_u} is below hard gate ({min_exceedances}); "
                "GPD estimates suppressed to avoid small-sample instability.",
            ),
        )

    if float(np.max(excesses)) <= 0.0:
        return GPDFitResult(
            status="DEGENERATE_CONSTANT",
            method=method,
            threshold=u,
            total_n=total_n,
            n_exceedances=n_u,
            exceedance_rate=rate,
            xi=None,
            beta=None,
            log_likelihood=None,
            fit_valid=False,
            support_valid=False,
            constrained_mle=is_mle,
            xi_lower_bound=lb_out,
            boundary_hit=False,
            optimizer_converged=False,
            warnings=("All excesses above threshold are zero.",),
        )

    warnings_list: List[str] = []
    if method == "pwm":
        raw_xi, raw_beta = _fit_gpd_pwm_raw(excesses)
        support_ok = _gpd_support_valid(excesses, raw_xi, raw_beta)
        ll = _gpd_loglik(excesses, raw_xi, raw_beta) if support_ok else -math.inf
        if not support_ok or not math.isfinite(ll):
            return GPDFitResult(
                status="INVALID_FIT",
                method="pwm",
                threshold=u,
                total_n=total_n,
                n_exceedances=n_u,
                exceedance_rate=rate,
                xi=None,
                beta=None,
                log_likelihood=None,
                fit_valid=False,
                support_valid=False,
                constrained_mle=False,
                xi_lower_bound=None,
                boundary_hit=False,
                optimizer_converged=False,
                raw_xi=raw_xi if math.isfinite(raw_xi) else None,
                raw_beta=raw_beta if math.isfinite(raw_beta) else None,
                warnings=(
                    "INVALID_FIT: PWM estimate violated GPD support condition "
                    "(beta > 0 and 1 + xi * y_i / beta > 0 for all exceedances) or produced "
                    "non-finite log-likelihood; never marked OK.",
                ),
            )
        xi, beta = raw_xi, raw_beta
        boundary_hit = False
        converged = True
    else:
        xi, beta, ll, boundary_hit, converged = _fit_gpd_mle_constrained(
            excesses, xi_lower_bound=xi_lower_bound
        )
        support_ok = _gpd_support_valid(excesses, xi, beta)
        if not support_ok or not math.isfinite(ll):
            return GPDFitResult(
                status="INVALID_FIT",
                method="mle",
                threshold=u,
                total_n=total_n,
                n_exceedances=n_u,
                exceedance_rate=rate,
                xi=None,
                beta=None,
                log_likelihood=None,
                fit_valid=False,
                support_valid=False,
                constrained_mle=True,
                xi_lower_bound=lb_out,
                boundary_hit=boundary_hit,
                optimizer_converged=converged,
                warnings=("INVALID_FIT: Constrained MLE failed support or finite-likelihood check.",),
            )
        if boundary_hit:
            warnings_list.append(
                f"CONSTRAINED_MLE_BOUNDARY_HIT: xi={xi:.4f} reached lower regular bound ({xi_lower_bound}); "
                "true distribution may have shorter bounded tail (xi < -0.5, non-regular MLE regime)."
            )
        if not converged:
            warnings_list.append("MLE 1D golden-section optimizer did not reach target tolerance.")

    status = "OK"
    if n_u < recommended_exceedances:
        status = "LOW_SAMPLE_WARNING"
        warnings_list.append(
            f"Exceedance count N_u={n_u} is below recommended threshold ({recommended_exceedances}); "
            "tail shape parameter xi has elevated estimation variance."
        )

    if xi >= 1.0:
        warnings_list.append(
            f"Estimated shape xi={xi:.4f} >= 1.0 implies an infinite-mean tail; "
            "Expected Shortfall (ES) diverges mathematically."
        )

    return GPDFitResult(
        status=status,
        method=method,
        threshold=u,
        total_n=total_n,
        n_exceedances=n_u,
        exceedance_rate=rate,
        xi=xi,
        beta=beta,
        log_likelihood=ll,
        fit_valid=True,
        support_valid=True,
        constrained_mle=is_mle,
        xi_lower_bound=lb_out,
        boundary_hit=boundary_hit,
        optimizer_converged=converged,
        raw_xi=xi,
        raw_beta=beta,
        warnings=tuple(warnings_list),
    )


def evt_var_es_from_params(
    u: float,
    xi: float,
    beta: float,
    total_n: int,
    n_exceedances: int,
    alpha: float = 0.99,
    status: str = "OK",
    base_warnings: Tuple[str, ...] = (),
    fit_valid: bool = True,
    constrained_mle: bool = True,
    boundary_hit: bool = False,
) -> EVTRiskResult:
    """给定已验证的 GPD 参数 (u, xi, beta) 计算闭式 EVT-VaR 与 ES。"""
    if not (0.0 < alpha < 1.0) or not math.isfinite(alpha):
        raise ValueError(f"Confidence level alpha must be in (0, 1), got {alpha}")
    if beta <= 0.0 or total_n <= 0 or n_exceedances <= 0:
        raise ValueError("beta, total_n, and n_exceedances must be positive")

    warnings_list = list(base_warnings)
    p_u = n_exceedances / total_n
    if 1.0 - alpha > p_u:
        warnings_list.append(
            f"Requested tail probability (1-alpha)={1.0 - alpha:.4f} exceeds empirical exceedance rate "
            f"N_u/N={p_u:.4f}; VaR_alpha lies below threshold u."
        )

    ratio = (total_n / n_exceedances) * (1.0 - alpha)
    if abs(xi) < 1e-8:
        var_val = float(u - beta * math.log(ratio))
    else:
        var_val = float(u + (beta / xi) * (ratio ** (-xi) - 1.0))

    if xi >= 1.0:
        warnings_list.append(
            f"INFINITE_MEAN_TAIL: xi={xi:.4f} >= 1.0 makes Expected Shortfall mathematically infinite."
        )
        return EVTRiskResult(
            status=status,
            alpha=alpha,
            threshold=u,
            n_exceedances=n_exceedances,
            xi=xi,
            beta=beta,
            var=var_val,
            es=math.inf,
            es_finite=False,
            tail_flag="INFINITE_MEAN_TAIL",
            fit_valid=fit_valid,
            constrained_mle=constrained_mle,
            boundary_hit=boundary_hit,
            warnings=tuple(warnings_list),
        )

    es_val = float((var_val + beta - xi * u) / (1.0 - xi))
    return EVTRiskResult(
        status=status,
        alpha=alpha,
        threshold=u,
        n_exceedances=n_exceedances,
        xi=xi,
        beta=beta,
        var=var_val,
        es=es_val,
        es_finite=True,
        tail_flag="NORMAL_TAIL",
        fit_valid=fit_valid,
        constrained_mle=constrained_mle,
        boundary_hit=boundary_hit,
        warnings=tuple(warnings_list),
    )


def evt_var_es(
    losses: Sequence[float],
    alpha: float = 0.99,
    threshold: Optional[float] = None,
    threshold_quantile: float = 0.90,
    method: str = "mle",
    min_exceedances: int = MIN_EXCEEDANCES_HARD,
    recommended_exceedances: int = MIN_EXCEEDANCES_RECOMMENDED,
    xi_lower_bound: float = DEFAULT_MLE_XI_LOWER_BOUND,
) -> EVTRiskResult:
    """计算基于 POT-GPD 的闭式 EVT-VaR 与 Expected Shortfall（ES）。"""
    if not (0.0 < alpha < 1.0) or not math.isfinite(alpha):
        raise ValueError(f"Confidence level alpha must be in (0, 1), got {alpha}")

    fit = fit_gpd(
        losses=losses,
        threshold=threshold,
        threshold_quantile=threshold_quantile,
        method=method,
        min_exceedances=min_exceedances,
        recommended_exceedances=recommended_exceedances,
        xi_lower_bound=xi_lower_bound,
    )

    if not fit.fit_valid or fit.xi is None or fit.beta is None or fit.n_exceedances == 0:
        return EVTRiskResult(
            status=fit.status,
            alpha=alpha,
            threshold=fit.threshold,
            n_exceedances=fit.n_exceedances,
            xi=fit.xi,
            beta=fit.beta,
            var=None,
            es=None,
            es_finite=None,
            tail_flag="UNAVAILABLE",
            fit_valid=False,
            constrained_mle=fit.constrained_mle,
            boundary_hit=fit.boundary_hit,
            warnings=fit.warnings,
        )

    return evt_var_es_from_params(
        u=fit.threshold,
        xi=fit.xi,
        beta=fit.beta,
        total_n=fit.total_n,
        n_exceedances=fit.n_exceedances,
        alpha=alpha,
        status=fit.status,
        base_warnings=fit.warnings,
        fit_valid=fit.fit_valid,
        constrained_mle=fit.constrained_mle,
        boundary_hit=fit.boundary_hit,
    )


def gpd_threshold_stability(
    losses: Sequence[float],
    quantiles: Sequence[float] = (0.80, 0.85, 0.90, 0.92, 0.95),
    method: str = "mle",
) -> List[Dict[str, Optional[float]]]:
    """跨多个阈值分位数评估 GPD 参数稳定性（形状 xi、修正尺度 beta* = beta - xi*u 与平均超额 e(u)）。"""
    arr = _validate_1d_finite(losses, "losses")
    rows: List[Dict[str, Optional[float]]] = []
    for q in quantiles:
        fit = fit_gpd(arr, threshold_quantile=float(q), method=method)
        excesses = arr[arr > fit.threshold] - fit.threshold
        mean_excess = float(np.mean(excesses)) if excesses.size > 0 else None
        mod_scale = (
            float(fit.beta - fit.xi * fit.threshold)
            if (fit.fit_valid and fit.beta is not None and fit.xi is not None)
            else None
        )
        rows.append(
            {
                "quantile": float(q),
                "threshold": fit.threshold,
                "n_exceedances": float(fit.n_exceedances),
                "xi": fit.xi,
                "beta": fit.beta,
                "modified_scale": mod_scale,
                "mean_excess": mean_excess,
                "status_ok": 1.0 if fit.status == "OK" else 0.0,
                "fit_valid": 1.0 if fit.fit_valid else 0.0,
            }
        )
    return rows


def gpd_threshold_sensitivity(
    losses: Sequence[float],
    alpha: float = 0.99,
    quantiles: Sequence[float] = (0.85, 0.90, 0.95),
    method: str = "mle",
) -> ThresholdSensitivityResult:
    """多阈值 GPD 敏感性诊断：评估 xi、EVT-VaR 与 EVT-ES 在不同阈值下的离散程度。"""
    arr = _validate_1d_finite(losses, "losses")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1)")

    rows: List[Dict[str, Optional[float]]] = []
    xis: List[float] = []
    vars_: List[float] = []
    ess: List[float] = []
    warnings_list: List[str] = []

    for q in quantiles:
        res = evt_var_es(arr, alpha=alpha, threshold_quantile=float(q), method=method)
        rows.append(
            {
                "quantile": float(q),
                "threshold": res.threshold,
                "n_exceedances": float(res.n_exceedances),
                "xi": res.xi,
                "beta": res.beta,
                "var": res.var,
                "es": res.es if (res.es is not None and math.isfinite(res.es)) else None,
                "es_finite": 1.0 if res.es_finite else (0.0 if res.es_finite is False else None),
                "fit_valid": 1.0 if res.fit_valid else 0.0,
            }
        )
        if res.fit_valid and res.xi is not None and res.var is not None:
            xis.append(res.xi)
            vars_.append(res.var)
            if res.es is not None and math.isfinite(res.es):
                ess.append(res.es)

    if len(xis) < 2:
        return ThresholdSensitivityResult(
            alpha=alpha,
            quantiles=tuple(float(q) for q in quantiles),
            rows=tuple(rows),
            valid_count=len(xis),
            xi_range=None,
            var_cv=None,
            es_cv=None,
            stability_flag="UNAVAILABLE",
            warnings=("Fewer than 2 valid threshold fits; threshold sensitivity cannot be assessed.",),
        )

    xi_range = float(max(xis) - min(xis))
    var_mean = float(np.mean(vars_))
    var_cv = float(np.std(vars_) / abs(var_mean)) if abs(var_mean) > 1e-12 else None
    es_cv: Optional[float] = None
    if len(ess) >= 2:
        es_mean = float(np.mean(ess))
        es_cv = float(np.std(ess) / abs(es_mean)) if abs(es_mean) > 1e-12 else None

    sensitive = (
        xi_range > 0.20
        or (var_cv is not None and var_cv > 0.15)
        or (es_cv is not None and es_cv > 0.25)
    )
    flag = "SENSITIVE_WARNING" if sensitive else "STABLE"
    if sensitive:
        warnings_list.append(
            f"Threshold sensitivity detected: xi_range={xi_range:.3f}, "
            f"var_cv={var_cv}, es_cv={es_cv}; EVT tail extrapolation is sensitive to threshold u."
        )

    return ThresholdSensitivityResult(
        alpha=alpha,
        quantiles=tuple(float(q) for q in quantiles),
        rows=tuple(rows),
        valid_count=len(xis),
        xi_range=xi_range,
        var_cv=var_cv,
        es_cv=es_cv,
        stability_flag=flag,
        warnings=tuple(warnings_list),
    )


def volatility_clustering_diagnostic(
    returns: Sequence[float], max_lag: int = 5
) -> VolatilityClusteringResult:
    """波动率聚集检验：计算 r_t^2 与 |r_t| 的自相关及 Ljung-Box Q 统计量。

    若检测到显著波动率聚集，提醒调用方无条件 POT-GPD 违背 i.i.d. 假设，应使用块自助法区间
    或后续 GARCH-EVT 过滤残差框架。
    """
    r = _validate_1d_finite(returns, "returns")
    n = int(r.size)
    if max_lag < 1:
        raise ValueError("max_lag must be >= 1")
    if n <= max_lag + 5 or float(np.ptp(r)) == 0.0:
        return VolatilityClusteringResult(
            n_samples=n,
            max_lag=max_lag,
            acf_squared=(),
            acf_abs=(),
            ljung_box_q_squared=0.0,
            critical_value_95=0.0,
            clustering_detected=False,
            flag="INSUFFICIENT_SAMPLES",
            warnings=("Insufficient or constant series for volatility-clustering diagnostic.",),
        )

    def _acf(series: np.ndarray, lags: int) -> Tuple[float, ...]:
        s = series - np.mean(series)
        denom = float(np.dot(s, s))
        if denom <= 0.0:
            return tuple(0.0 for _ in range(lags))
        return tuple(float(np.dot(s[:-k], s[k:]) / denom) for k in range(1, lags + 1))

    r2 = r * r
    ra = np.abs(r)
    acf_sq = _acf(r2, max_lag)
    acf_ab = _acf(ra, max_lag)

    q_stat = float(
        n * (n + 2) * sum((acf_sq[k - 1] ** 2) / (n - k) for k in range(1, max_lag + 1))
    )
    # 自由度 m = max_lag 的卡方 95% 临界值（Wilson-Hilferty 近似，对 m>=1 精确至 ~0.5%）
    z95 = 1.6448536269514722
    m = float(max_lag)
    crit = float(m * (1.0 - 2.0 / (9.0 * m) + z95 * math.sqrt(2.0 / (9.0 * m))) ** 3)

    detected = q_stat > crit
    warnings_list: List[str] = []
    if detected:
        warnings_list.append(
            f"VOLATILITY_CLUSTERING_DETECTED (Ljung-Box Q={q_stat:.2f} > crit={crit:.2f}): "
            "raw returns exhibit ARCH/GARCH dependence; unconditional POT-GPD intervals must "
            "use dependence-robust block bootstrap and future GARCH-EVT pre-filtering."
        )
    return VolatilityClusteringResult(
        n_samples=n,
        max_lag=max_lag,
        acf_squared=acf_sq,
        acf_abs=acf_ab,
        ljung_box_q_squared=q_stat,
        critical_value_95=crit,
        clustering_detected=detected,
        flag="VOLATILITY_CLUSTERING_DETECTED" if detected else "NO_STRONG_CLUSTERING",
        warnings=tuple(warnings_list),
    )


def hill_estimator(losses: Sequence[float], k: int) -> HillEstimateResult:
    """Hill (1975) 重尾指数估计器（适用于正尾 Pareto 型幂律衰减分布）。"""
    arr = _validate_1d_finite(losses, "losses")
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    pos = arr[arr > 0.0]
    if pos.size <= k:
        return HillEstimateResult(
            status="INSUFFICIENT_POSITIVE_TAIL",
            k=k,
            threshold_order_stat=None,
            gamma_hill=None,
            alpha_hill=None,
            std_error_gamma=None,
            warnings=(
                f"Positive loss count ({pos.size}) must exceed k={k} for Hill estimation.",
            ),
        )
    desc = np.sort(pos)[::-1]
    anchor = float(desc[k])
    top_k = desc[:k]
    logs = np.log(top_k / anchor)
    gamma_hat = float(np.mean(logs))
    if gamma_hat <= 1e-15:
        return HillEstimateResult(
            status="DEGENERATE_CONSTANT",
            k=k,
            threshold_order_stat=anchor,
            gamma_hill=0.0,
            alpha_hill=math.inf,
            std_error_gamma=0.0,
            warnings=("Top k+1 order statistics are identical; Hill alpha diverges.",),
        )
    alpha_hat = 1.0 / gamma_hat
    se_gamma = gamma_hat / math.sqrt(k)
    warnings_list: List[str] = []
    status = "OK"
    if k < MIN_EXCEEDANCES_RECOMMENDED:
        status = "LOW_SAMPLE_WARNING"
        warnings_list.append(
            f"k={k} is below recommended sample size ({MIN_EXCEEDANCES_RECOMMENDED}); "
            "Hill estimate has high variance."
        )
    return HillEstimateResult(
        status=status,
        k=k,
        threshold_order_stat=anchor,
        gamma_hill=gamma_hat,
        alpha_hill=alpha_hat,
        std_error_gamma=se_gamma,
        warnings=tuple(warnings_list),
    )


# ---------------------------------------------------------------------------
# 二、Copula 尾部相依理论（Sklar 定理：Gaussian vs Student-t vs Clayton）
# ---------------------------------------------------------------------------
def pseudo_observations(values: Sequence[float]) -> np.ndarray:
    """秩均匀伪观测变换 u_i = R_i / (N + 1)（中位秩处理结值），实现 Sklar 边缘无关分离。"""
    arr = _validate_1d_finite(values, "values")
    n = arr.size
    order = np.argsort(arr, kind="mergesort")
    sorted_vals = arr[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks / (n + 1.0)


def _count_inversions(arr: np.ndarray) -> int:
    """O(N log N) 归并排序逆序对计数。"""
    n = arr.size
    if n <= 1:
        return 0
    buf = arr.copy()
    tmp = np.empty_like(buf)

    def sort_count(lo: int, hi: int) -> int:
        if hi - lo <= 1:
            return 0
        mid = (lo + hi) // 2
        inv = sort_count(lo, mid) + sort_count(mid, hi)
        i, j, k = lo, mid, lo
        while i < mid and j < hi:
            if buf[i] <= buf[j]:
                tmp[k] = buf[i]
                i += 1
            else:
                tmp[k] = buf[j]
                inv += mid - i
                j += 1
            k += 1
        while i < mid:
            tmp[k] = buf[i]
            i += 1
            k += 1
        while j < hi:
            tmp[k] = buf[j]
            j += 1
            k += 1
        buf[lo:hi] = tmp[lo:hi]
        return inv

    return sort_count(0, n)


def kendall_tau(x: Sequence[float], y: Sequence[float]) -> float:
    """O(N log N) 精确计算 Kendall 秩相关系数 tau_b（处理结值）。"""
    ax = _validate_1d_finite(x, "x")
    ay = _validate_1d_finite(y, "y")
    if ax.size != ay.size:
        raise ValueError("x and y must have the same length")
    n = ax.size
    if n < 2:
        return 0.0

    order = np.lexsort((ay, ax))
    sx = ax[order]
    sy = ay[order]
    total_pairs = n * (n - 1) // 2

    ties_x = 0
    ties_xy = 0
    i = 0
    while i < n:
        j = i + 1
        while j < n and sx[j] == sx[i]:
            j += 1
        cnt = j - i
        if cnt > 1:
            ties_x += cnt * (cnt - 1) // 2
            p = i
            while p < j:
                q = p + 1
                while q < j and sy[q] == sy[p]:
                    q += 1
                c_xy = q - p
                if c_xy > 1:
                    ties_xy += c_xy * (c_xy - 1) // 2
                p = q
        i = j

    sy_sorted = np.sort(sy)
    ties_y = 0
    i = 0
    while i < n:
        j = i + 1
        while j < n and sy_sorted[j] == sy_sorted[i]:
            j += 1
        cnt = j - i
        if cnt > 1:
            ties_y += cnt * (cnt - 1) // 2
        i = j

    denom = math.sqrt(float((total_pairs - ties_x) * (total_pairs - ties_y)))
    if denom <= 0.0:
        return 0.0

    discordant = _count_inversions(sy)
    concordant = total_pairs - ties_x - ties_y + ties_xy - discordant
    return float((concordant - discordant) / denom)


def gaussian_tail_dependence(rho: float) -> Tuple[float, float]:
    """Gaussian Copula 解析渐近尾部相依系数 (lambda_L, lambda_U) = lim_{q->0+}。"""
    if not (-1.0 <= rho <= 1.0) or not math.isfinite(rho):
        raise ValueError(f"rho must be in [-1, 1], got {rho}")
    if rho >= 1.0:
        return (1.0, 1.0)
    return (0.0, 0.0)


def student_t_tail_dependence(rho: float, df: float) -> Tuple[float, float]:
    """Student-t Copula 解析对称渐近尾部相依系数（df 为用户/情景参数）。"""
    if not (-1.0 <= rho <= 1.0) or not math.isfinite(rho):
        raise ValueError(f"rho must be in [-1, 1], got {rho}")
    if df <= 0.0 or not math.isfinite(df):
        raise ValueError(f"df must be positive and finite, got {df}")
    if rho >= 1.0:
        return (1.0, 1.0)
    if rho <= -1.0:
        return (0.0, 0.0)
    arg = -math.sqrt((df + 1.0) * (1.0 - rho) / (1.0 + rho))
    lam = float(2.0 * student_t_cdf(arg, df + 1.0))
    return (lam, lam)


def clayton_tail_dependence(theta: float) -> Tuple[float, float]:
    """Clayton Copula 解析渐近尾部相依系数 (lambda_L = 2^(-1/theta), lambda_U = 0)。"""
    if theta <= 0.0 or not math.isfinite(theta):
        raise ValueError(f"Clayton theta must be > 0, got {theta}")
    return (float(2.0 ** (-1.0 / theta)), 0.0)


def _clayton_loglik(u: np.ndarray, v: np.ndarray, theta: float) -> float:
    if theta <= 0.0 or not math.isfinite(theta):
        return -math.inf
    lu = np.log(u)
    lv = np.log(v)
    a = -theta * lu
    b = -theta * lv
    m = np.maximum(a, b)
    inner = np.exp(a - m) + np.exp(b - m) - np.exp(-m)
    if np.any(inner <= 0.0):
        return -math.inf
    log_s = m + np.log(inner)
    ll = (
        u.size * math.log(1.0 + theta)
        - (theta + 1.0) * float(np.sum(lu + lv))
        - (2.0 + 1.0 / theta) * float(np.sum(log_s))
    )
    return float(ll) if math.isfinite(ll) else -math.inf


def fit_clayton_copula(u: Sequence[float], v: Sequence[float]) -> Dict[str, Optional[float]]:
    """对伪观测 (u, v) 校准 Clayton Copula 参数 theta（矩估计 MoM 与极大似然 MLE）。"""
    au = _validate_1d_finite(u, "u")
    av = _validate_1d_finite(v, "v")
    if au.size != av.size:
        raise ValueError("u and v must have the same length")
    if np.any((au <= 0.0) | (au >= 1.0) | (av <= 0.0) | (av >= 1.0)):
        raise ValueError("Pseudo-observations u and v must lie strictly in (0, 1)")

    tau = kendall_tau(au, av)
    theta_mom: Optional[float] = None
    lambda_l_mom: Optional[float] = None
    if 0.0 < tau < 1.0:
        theta_mom = float(2.0 * tau / (1.0 - tau))
        lambda_l_mom = clayton_tail_dependence(theta_mom)[0]

    grid = np.geomspace(1e-3, 50.0, 90)
    vals = np.array([_clayton_loglik(au, av, float(th)) for th in grid], dtype=np.float64)
    best_idx = int(np.argmax(vals))
    lo = float(grid[max(0, best_idx - 1)])
    hi = float(grid[min(grid.size - 1, best_idx + 1)])
    theta_mle, converged, _ = _golden_maximize(
        lambda th: _clayton_loglik(au, av, th), lo, hi
    )
    ll_mle = _clayton_loglik(au, av, theta_mle)
    ll_indep = 0.0

    if not math.isfinite(ll_mle) or ll_mle <= ll_indep:
        return {
            "kendall_tau": tau,
            "theta_mom": theta_mom,
            "theta_mle": None,
            "lambda_l_mom": lambda_l_mom,
            "lambda_l_mle": None,
            "log_likelihood": ll_indep,
            "optimizer_converged": 1.0 if converged else 0.0,
        }

    return {
        "kendall_tau": tau,
        "theta_mom": theta_mom,
        "theta_mle": float(theta_mle),
        "lambda_l_mom": lambda_l_mom,
        "lambda_l_mle": clayton_tail_dependence(theta_mle)[0],
        "log_likelihood": float(ll_mle),
        "optimizer_converged": 1.0 if converged else 0.0,
    }


def empirical_tail_dependence(
    x: Sequence[float],
    y: Sequence[float],
    q: float = 0.05,
    min_tail_samples: int = 1,
    recommended_tail_samples: int = 20,
) -> EmpiricalTailDependenceResult:
    """有限分位 q 经验下尾/上尾联合超额概率估计器（V0.2 整改）。

    关键整改：
      - 当尾部样本数 n_tail_x < min_tail_samples（含 0 样本）时，返回 None + INSUFFICIENT_TAIL_SAMPLES，
        绝不伪造 0.0！
      - 报告实际尾部样本数 (n_tail_x, n_tail_joint) 及 95% Wilson 二项置信区间。
      - 显式标记 is_asymptotic = False，提醒不可与渐近 lambda = lim_{q->0+} 直接等同。
    """
    if not (0.0 < q < 0.5) or not math.isfinite(q):
        raise ValueError(f"q must be in (0, 0.5), got {q}")
    if min_tail_samples < 1:
        raise ValueError("min_tail_samples must be >= 1")

    u = pseudo_observations(x)
    v = pseudo_observations(y)
    if u.size != v.size:
        raise ValueError("x and y must have the same length")
    n = int(u.size)

    low_u = u <= q
    n_low_u = int(np.sum(low_u))
    n_low_joint = int(np.sum(low_u & (v <= q)))

    high_u = u > (1.0 - q)
    n_high_u = int(np.sum(high_u))
    n_high_joint = int(np.sum(high_u & (v > (1.0 - q))))

    warnings_list: List[str] = []

    if n_low_u < min_tail_samples:
        lam_l: Optional[float] = None
        l_lo: Optional[float] = None
        l_hi: Optional[float] = None
        warnings_list.append(
            f"INSUFFICIENT_TAIL_SAMPLES (lower): n_tail_x={n_low_u} < {min_tail_samples} at q={q}; "
            "returning None rather than 0.0."
        )
    else:
        lam_l = float(n_low_joint / n_low_u)
        l_lo, l_hi = wilson_confidence_interval(n_low_joint, n_low_u)

    if n_high_u < min_tail_samples:
        lam_u: Optional[float] = None
        u_lo: Optional[float] = None
        u_hi: Optional[float] = None
        warnings_list.append(
            f"INSUFFICIENT_TAIL_SAMPLES (upper): n_tail_x={n_high_u} < {min_tail_samples} at q={q}; "
            "returning None rather than 0.0."
        )
    else:
        lam_u = float(n_high_joint / n_high_u)
        u_lo, u_hi = wilson_confidence_interval(n_high_joint, n_high_u)

    if lam_l is None or lam_u is None:
        status = "INSUFFICIENT_TAIL_SAMPLES"
    elif n_low_u < recommended_tail_samples or n_high_u < recommended_tail_samples:
        status = "LOW_SAMPLE_WARNING"
        warnings_list.append(
            f"Tail sample counts (lower={n_low_u}, upper={n_high_u}) are below recommended "
            f"({recommended_tail_samples}); Wilson CI is wide."
        )
    else:
        status = "OK"

    return EmpiricalTailDependenceResult(
        status=status,
        q=q,
        n_samples=n,
        n_tail_x_lower=n_low_u,
        n_tail_joint_lower=n_low_joint,
        lambda_l_finite_q=lam_l,
        lambda_l_ci_low=l_lo,
        lambda_l_ci_high=l_hi,
        n_tail_x_upper=n_high_u,
        n_tail_joint_upper=n_high_joint,
        lambda_u_finite_q=lam_u,
        lambda_u_ci_low=u_lo,
        lambda_u_ci_high=u_hi,
        is_asymptotic=False,
        warnings=tuple(warnings_list),
    )


def compare_copula_tail_dependence(
    x: Sequence[float],
    y: Sequence[float],
    student_t_df: float = 4.0,
    empirical_q: float = 0.05,
) -> CopulaComparisonResult:
    """对两资产收益率序列综合对比 Gaussian、Student-t（情景 df）、Clayton 与有限 q 经验尾部相依。"""
    ax = _validate_1d_finite(x, "x")
    ay = _validate_1d_finite(y, "y")
    if ax.size != ay.size:
        raise ValueError("x and y must have the same length")
    if ax.size < 5:
        raise ValueError("At least 5 observations are required for copula comparison")
    if float(np.ptp(ax)) == 0.0 or float(np.ptp(ay)) == 0.0:
        raise ValueError("Constant series detected; copula correlation is undefined")

    pearson_rho = max(-1.0, min(1.0, float(np.corrcoef(ax, ay)[0, 1])))
    u = pseudo_observations(ax)
    v = pseudo_observations(ay)
    tau = kendall_tau(ax, ay)
    rank_rho = max(-0.999999, min(0.999999, math.sin(0.5 * math.pi * tau)))

    g_l, g_u = gaussian_tail_dependence(rank_rho)
    t_l, t_u = student_t_tail_dependence(rank_rho, student_t_df)
    clayton_fit = fit_clayton_copula(u, v)
    emp = empirical_tail_dependence(ax, ay, q=empirical_q)

    warnings_list: List[str] = list(emp.warnings)
    warnings_list.append(
        f"Student-t df={student_t_df} is a user/scenario parameter ({STUDENT_T_DF_SCENARIO_LABEL}), "
        "not fitted via MLE."
    )
    if tau <= 0.0:
        warnings_list.append(
            "Non-positive Kendall tau; standard Clayton Copula (theta > 0) applies only to positive dependence."
        )

    c_lam_mle = clayton_fit["lambda_l_mle"]
    asym_gap = (c_lam_mle - g_l) if c_lam_mle is not None else None

    return CopulaComparisonResult(
        n_samples=int(ax.size),
        pearson_rho=pearson_rho,
        kendall_tau=tau,
        rank_implied_rho=rank_rho,
        gaussian_lambda_l_asymptotic=g_l,
        gaussian_lambda_u_asymptotic=g_u,
        student_t_df=student_t_df,
        student_t_df_source=STUDENT_T_DF_SCENARIO_LABEL,
        student_t_lambda_l_asymptotic=t_l,
        student_t_lambda_u_asymptotic=t_u,
        clayton_theta_mom=clayton_fit["theta_mom"],
        clayton_theta_mle=clayton_fit["theta_mle"],
        clayton_lambda_l_mom_asymptotic=clayton_fit["lambda_l_mom"],
        clayton_lambda_l_mle_asymptotic=c_lam_mle,
        clayton_lambda_u_asymptotic=0.0,
        empirical_q=empirical_q,
        empirical_tail=emp,
        empirical_lambda_l_finite_q=emp.lambda_l_finite_q,
        empirical_lambda_u_finite_q=emp.lambda_u_finite_q,
        asymptotic_gaussian_vs_clayton_gap=asym_gap,
        warnings=tuple(warnings_list),
    )


def sample_gaussian_copula(
    n: int, rho: float, rng: Optional[np.random.Generator] = None
) -> Tuple[np.ndarray, np.ndarray]:
    if not (-1.0 < rho < 1.0):
        raise ValueError("rho must be in (-1, 1)")
    gen = rng if rng is not None else np.random.default_rng()
    z1 = gen.standard_normal(n)
    z2 = rho * z1 + math.sqrt(1.0 - rho * rho) * gen.standard_normal(n)
    u = np.array([_normal_cdf(float(v)) for v in z1], dtype=np.float64)
    v = np.array([_normal_cdf(float(w)) for w in z2], dtype=np.float64)
    return (np.clip(u, 1e-12, 1.0 - 1e-12), np.clip(v, 1e-12, 1.0 - 1e-12))


def sample_student_t_copula(
    n: int, rho: float, df: float, rng: Optional[np.random.Generator] = None
) -> Tuple[np.ndarray, np.ndarray]:
    if not (-1.0 < rho < 1.0):
        raise ValueError("rho must be in (-1, 1)")
    if df <= 0.0:
        raise ValueError("df must be positive")
    gen = rng if rng is not None else np.random.default_rng()
    z1 = gen.standard_normal(n)
    z2 = rho * z1 + math.sqrt(1.0 - rho * rho) * gen.standard_normal(n)
    chi2 = gen.chisquare(df, size=n)
    scale = np.sqrt(df / chi2)
    t1 = z1 * scale
    t2 = z2 * scale
    u = np.array([student_t_cdf(float(a), df) for a in t1], dtype=np.float64)
    v = np.array([student_t_cdf(float(b), df) for b in t2], dtype=np.float64)
    return (np.clip(u, 1e-12, 1.0 - 1e-12), np.clip(v, 1e-12, 1.0 - 1e-12))


def sample_clayton_copula(
    n: int, theta: float, rng: Optional[np.random.Generator] = None
) -> Tuple[np.ndarray, np.ndarray]:
    if theta <= 0.0:
        raise ValueError("theta must be > 0")
    gen = rng if rng is not None else np.random.default_rng()
    u = gen.uniform(1e-12, 1.0 - 1e-12, size=n)
    w = gen.uniform(1e-12, 1.0 - 1e-12, size=n)
    v = np.power(
        np.power(u, -theta) * (np.power(w, -theta / (1.0 + theta)) - 1.0) + 1.0,
        -1.0 / theta,
    )
    return (u, np.clip(v, 1e-12, 1.0 - 1e-12))


# ---------------------------------------------------------------------------
# 三、分位数回归（IRLS + 独立精确 1D 凸求解器）与跨资产尾部传染（严格因果 + PIT）
# ---------------------------------------------------------------------------
def pinball_loss(y: np.ndarray, y_hat: np.ndarray, tau: float) -> float:
    """标准分位数回归平均 pinball 损失：(1/n) * sum rho_tau(y_i - y_hat_i)。"""
    r = y - y_hat
    return float(np.mean(np.where(r >= 0.0, tau * r, (tau - 1.0) * r)))


def quantile_regression_irls(
    x: Sequence[float],
    y: Sequence[float],
    tau: float,
    max_iter: int = 200,
    tol: float = 1e-8,
) -> QuantileRegressionResult:
    """纯 NumPy IRLS 求解一元分位数回归，显式返回收敛性、迭代次数、pinball_loss 与最大权重步长。"""
    ax = _validate_1d_finite(x, "x")
    ay = _validate_1d_finite(y, "y")
    if ax.size != ay.size:
        raise ValueError("x and y must have the same length")
    if not (0.0 < tau < 1.0):
        raise ValueError("tau must be in (0, 1)")

    n = ax.size
    X = np.column_stack([np.ones(n, dtype=np.float64), ax])
    beta, *_ = np.linalg.lstsq(X, ay, rcond=None)
    eps_smooth = max(float(np.std(ay)) * 1e-5, 1e-9)

    prev_w: Optional[np.ndarray] = None
    max_w_step = math.inf
    max_p_step = math.inf
    converged = False
    iters = 0

    for it in range(1, max_iter + 1):
        iters = it
        resid = ay - X @ beta
        abs_r = np.maximum(np.abs(resid), eps_smooth)
        w = np.where(resid >= 0.0, tau / abs_r, (1.0 - tau) / abs_r)
        if prev_w is not None:
            max_w_step = float(np.max(np.abs(w - prev_w) / np.maximum(prev_w, 1e-12)))
        prev_w = w

        XtW = X.T * w
        lhs = XtW @ X + 1e-12 * np.eye(2)
        rhs = XtW @ ay
        beta_new = np.linalg.solve(lhs, rhs)
        max_p_step = float(np.max(np.abs(beta_new - beta)))
        beta = beta_new
        if max_p_step < tol:
            converged = True
            break

    loss = pinball_loss(ay, X @ beta, tau)
    return QuantileRegressionResult(
        intercept=float(beta[0]),
        slope=float(beta[1]),
        tau=tau,
        converged=converged,
        iterations=iters,
        pinball_loss=loss,
        max_weight_step=0.0 if not math.isfinite(max_w_step) else max_w_step,
        max_param_step=max_p_step,
        method="irls",
    )


def quantile_regression_exact(
    x: Sequence[float],
    y: Sequence[float],
    tau: float,
    tol: float = 1e-11,
    max_iter: int = 120,
) -> QuantileRegressionResult:
    """独立精确一元分位数回归求解器（浓缩 1D 凸目标 + 黄金分割精确极小化）。

    数学依据：对任意给定斜率 b，最优截距 a*(b) 必为残差 (y - b*x) 的精确 tau 分位数
    （下分位顺序统计量），浓缩目标 g(b) = mean rho_tau(y - a*(b) - b*x) 关于 b 严格凸。
    不依赖 IRLS 平滑近似，可直接作为 IRLS 最优性独立交叉验证基准。
    """
    ax = _validate_1d_finite(x, "x")
    ay = _validate_1d_finite(y, "y")
    if ax.size != ay.size:
        raise ValueError("x and y must have the same length")
    if not (0.0 < tau < 1.0):
        raise ValueError("tau must be in (0, 1)")

    n = ax.size
    q_idx = min(n - 1, max(0, int(math.floor(tau * n))))

    def optimal_intercept(slope_b: float) -> float:
        z = np.sort(ay - slope_b * ax)
        return float(z[q_idx])

    def neg_conc_loss(slope_b: float) -> float:
        a_opt = optimal_intercept(slope_b)
        return -pinball_loss(ay, a_opt + slope_b * ax, tau)

    # 基于 OLS 斜率与样本跨度构造保证覆盖全局极小值的搜索区间
    x_std = float(np.std(ax))
    y_std = float(np.std(ay))
    if x_std == 0.0:
        a0 = float(np.sort(ay)[q_idx])
        return QuantileRegressionResult(
            intercept=a0,
            slope=0.0,
            tau=tau,
            converged=True,
            iterations=0,
            pinball_loss=pinball_loss(ay, np.full(n, a0), tau),
            max_weight_step=0.0,
            max_param_step=0.0,
            method="exact_1d_convex",
        )
    ols_slope = float(np.cov(ax, ay, ddof=0)[0, 1] / (x_std * x_std))
    span = max(10.0 * (y_std / x_std), abs(ols_slope) * 5.0, 10.0)
    lo, hi = ols_slope - span, ols_slope + span
    # 若极小值靠近边界则自动扩窗
    for _ in range(8):
        if neg_conc_loss(lo) > neg_conc_loss(lo + 0.05 * (hi - lo)):
            lo -= span
            span *= 2.0
        elif neg_conc_loss(hi) > neg_conc_loss(hi - 0.05 * (hi - lo)):
            hi += span
            span *= 2.0
        else:
            break

    b_opt, converged, iters = _golden_maximize(
        neg_conc_loss, lo, hi, tol=tol, max_iter=max_iter
    )
    a_opt = optimal_intercept(b_opt)
    loss = pinball_loss(ay, a_opt + b_opt * ax, tau)
    return QuantileRegressionResult(
        intercept=a_opt,
        slope=float(b_opt),
        tau=tau,
        converged=converged,
        iterations=iters,
        pinball_loss=loss,
        max_weight_step=0.0,
        max_param_step=0.0,
        method="exact_1d_convex",
    )


def estimate_cross_asset_contagion(
    trigger_returns: Sequence[float],
    target_returns: Sequence[float],
    tail_q: float = 0.05,
    min_tail_events: int = MIN_TAIL_EVENTS_HARD,
    recommended_tail_events: int = MIN_TAIL_EVENTS_RECOMMENDED,
    compute_ci: bool = True,
    n_boot: int = 200,
    boot_seed: int = 20261225,
) -> ContagionMetricsResult:
    """估计资产 i（如 SPY/QQQ）左尾冲击对资产 j（如 IWM/TSLA）的尾部传染。

    V0.2 整改：
      - 有效尾部样本硬门控提高至 min_tail_events=15（推荐 30），拒绝仅 5 个事件估计 95% 条件分位。
      - 输出 IRLS 收敛性与 pinball_loss 诊断。
      - 输出 MES、Delta-CoVaR 与经验 CoVaR 的循环块自助法 95% 依赖稳健置信区间。
    """
    if not (0.0 < tail_q < 0.5) or not math.isfinite(tail_q):
        raise ValueError(f"tail_q must be in (0, 0.5), got {tail_q}")

    li = returns_to_losses(trigger_returns)
    lj = returns_to_losses(target_returns)
    if li.size != lj.size:
        raise ValueError("trigger_returns and target_returns must have the same length")
    n = int(li.size)

    if float(np.ptp(li)) == 0.0 or float(np.ptp(lj)) == 0.0:
        return ContagionMetricsResult(
            status="DEGENERATE_CONSTANT",
            n_samples=n,
            tail_q=tail_q,
            n_tail_events=0,
            min_tail_events_hard=min_tail_events,
            pearson_rho=None,
            trigger_var=None,
            trigger_median=None,
            target_mean_loss=float(np.mean(lj)),
            mes=None,
            mes_ci_low=None,
            mes_ci_high=None,
            mes_amplification_ratio=None,
            qr_intercept=None,
            qr_beta=None,
            qr_converged=None,
            qr_iterations=None,
            qr_pinball_loss=None,
            qr_max_weight_step=None,
            covar_stress=None,
            covar_median=None,
            delta_covar=None,
            delta_covar_ci_low=None,
            delta_covar_ci_high=None,
            empirical_covar_stress=None,
            empirical_covar_ci_low=None,
            empirical_covar_ci_high=None,
            warnings=("Constant return series detected; contagion metrics are undefined.",),
        )

    tau = 1.0 - tail_q
    var_i = float(np.quantile(li, tau))
    med_i = float(np.median(li))
    tail_mask = li >= var_i
    n_tail = int(np.sum(tail_mask))

    if n_tail < min_tail_events:
        return ContagionMetricsResult(
            status="INSUFFICIENT_TAIL_EVENTS",
            n_samples=n,
            tail_q=tail_q,
            n_tail_events=n_tail,
            min_tail_events_hard=min_tail_events,
            pearson_rho=float(np.corrcoef(li, lj)[0, 1]),
            trigger_var=var_i,
            trigger_median=med_i,
            target_mean_loss=float(np.mean(lj)),
            mes=None,
            mes_ci_low=None,
            mes_ci_high=None,
            mes_amplification_ratio=None,
            qr_intercept=None,
            qr_beta=None,
            qr_converged=None,
            qr_iterations=None,
            qr_pinball_loss=None,
            qr_max_weight_step=None,
            covar_stress=None,
            covar_median=None,
            delta_covar=None,
            delta_covar_ci_low=None,
            delta_covar_ci_high=None,
            empirical_covar_stress=None,
            empirical_covar_ci_low=None,
            empirical_covar_ci_high=None,
            warnings=(
                f"Effective tail event count ({n_tail}) is below hard minimum ({min_tail_events}) "
                f"for reliable {tau * 100:.1f}% conditional tail estimation.",
            ),
        )

    rho = float(np.corrcoef(li, lj)[0, 1])
    mean_lj = float(np.mean(lj))
    std_lj = float(np.std(lj))
    tail_lj = lj[tail_mask]
    mes = float(np.mean(tail_lj))
    amp = float(mes / std_lj) if std_lj > 0.0 else None

    qr = quantile_regression_irls(li, lj, tau=tau)
    covar_stress = float(qr.intercept + qr.slope * var_i)
    covar_median = float(qr.intercept + qr.slope * med_i)
    delta_covar = float(covar_stress - covar_median)
    emp_covar = float(np.quantile(tail_lj, tau))

    mes_lo: Optional[float] = None
    mes_hi: Optional[float] = None
    dc_lo: Optional[float] = None
    dc_hi: Optional[float] = None
    ec_lo: Optional[float] = None
    ec_hi: Optional[float] = None

    if compute_ci:
        pair_data = np.column_stack([li, lj])

        def _stat_mes(d: np.ndarray) -> Optional[float]:
            vi = float(np.quantile(d[:, 0], tau))
            m = d[:, 0] >= vi
            return float(np.mean(d[m, 1])) if np.any(m) else None

        def _stat_ecovar(d: np.ndarray) -> Optional[float]:
            vi = float(np.quantile(d[:, 0], tau))
            m = d[:, 0] >= vi
            return float(np.quantile(d[m, 1], tau)) if np.sum(m) >= 5 else None

        def _stat_dcovar(d: np.ndarray) -> Optional[float]:
            if float(np.ptp(d[:, 0])) == 0.0:
                return None
            vi = float(np.quantile(d[:, 0], tau))
            mi = float(np.median(d[:, 0]))
            qres = quantile_regression_irls(d[:, 0], d[:, 1], tau=tau, max_iter=60, tol=1e-6)
            return float(qres.slope * (vi - mi))

        mes_lo, mes_hi = circular_block_bootstrap_ci(
            pair_data, _stat_mes, n_boot=n_boot, seed=boot_seed
        )
        ec_lo, ec_hi = circular_block_bootstrap_ci(
            pair_data, _stat_ecovar, n_boot=n_boot, seed=boot_seed + 1
        )
        dc_lo, dc_hi = circular_block_bootstrap_ci(
            pair_data, _stat_dcovar, n_boot=min(n_boot, 120), seed=boot_seed + 2
        )

    warnings_list: List[str] = []
    status = "OK"
    if n_tail < recommended_tail_events:
        status = "LOW_SAMPLE_WARNING"
        warnings_list.append(
            f"Effective tail event count ({n_tail}) is below recommended ({recommended_tail_events}); "
            "conditional quantile confidence intervals are wide."
        )
    if not qr.converged:
        warnings_list.append(
            f"IRLS quantile regression did not converge within {qr.iterations} iterations "
            f"(max_param_step={qr.max_param_step:.2e})."
        )

    return ContagionMetricsResult(
        status=status,
        n_samples=n,
        tail_q=tail_q,
        n_tail_events=n_tail,
        min_tail_events_hard=min_tail_events,
        pearson_rho=rho,
        trigger_var=var_i,
        trigger_median=med_i,
        target_mean_loss=mean_lj,
        mes=mes,
        mes_ci_low=mes_lo,
        mes_ci_high=mes_hi,
        mes_amplification_ratio=amp,
        qr_intercept=qr.intercept,
        qr_beta=qr.slope,
        qr_converged=qr.converged,
        qr_iterations=qr.iterations,
        qr_pinball_loss=qr.pinball_loss,
        qr_max_weight_step=qr.max_weight_step,
        covar_stress=covar_stress,
        covar_median=covar_median,
        delta_covar=delta_covar,
        delta_covar_ci_low=dc_lo,
        delta_covar_ci_high=dc_hi,
        empirical_covar_stress=emp_covar,
        empirical_covar_ci_low=ec_lo,
        empirical_covar_ci_high=ec_hi,
        warnings=tuple(warnings_list),
    )


def causal_rolling_contagion(
    trigger_returns: Sequence[float],
    target_returns: Sequence[float],
    window: Optional[int] = 400,
    min_periods: int = 300,
    tail_q: float = 0.05,
    min_tail_events: int = MIN_TAIL_EVENTS_HARD,
    event_times: Optional[Sequence[float]] = None,
    available_at: Optional[Sequence[float]] = None,
) -> CausalRollingContagionSeries:
    """严格因果 + PIT 对齐滚动/扩展跨资产尾部传染序列估计器。"""
    ri = _validate_1d_finite(trigger_returns, "trigger_returns")
    rj = _validate_1d_finite(target_returns, "target_returns")
    if ri.size != rj.size:
        raise ValueError("trigger_returns and target_returns must have the same length")
    if min_periods < 20:
        raise ValueError("min_periods must be >= 20")
    if window is not None and window < min_periods:
        raise ValueError("window must be >= min_periods or None (expanding)")
    if not (0.0 < tail_q < 0.5):
        raise ValueError("tail_q must be in (0, 0.5)")

    n = ri.size
    pit_enforced = (event_times is not None) or (available_at is not None)
    rho_arr = np.full(n, np.nan, dtype=np.float64)
    mes_arr = np.full(n, np.nan, dtype=np.float64)
    dcovar_arr = np.full(n, np.nan, dtype=np.float64)
    ecovar_arr = np.full(n, np.nan, dtype=np.float64)
    n_tail_arr = np.zeros(n, dtype=np.int64)
    qr_conv_list: List[Optional[bool]] = []
    statuses: List[str] = []
    warns: List[Tuple[str, ...]] = []

    for t in range(n):
        idx = validate_and_select_pit_indices(
            n=n,
            t=t,
            window=window,
            event_times=event_times,
            available_at=available_at,
        )
        if idx.size < min_periods:
            statuses.append("WARMUP")
            qr_conv_list.append(None)
            warns.append(())
            continue
        res = estimate_cross_asset_contagion(
            ri[idx],
            rj[idx],
            tail_q=tail_q,
            min_tail_events=min_tail_events,
            compute_ci=False,
        )
        statuses.append(res.status)
        qr_conv_list.append(res.qr_converged)
        warns.append(res.warnings)
        n_tail_arr[t] = res.n_tail_events
        if res.pearson_rho is not None:
            rho_arr[t] = res.pearson_rho
        if res.mes is not None:
            mes_arr[t] = res.mes
        if res.delta_covar is not None:
            dcovar_arr[t] = res.delta_covar
        if res.empirical_covar_stress is not None:
            ecovar_arr[t] = res.empirical_covar_stress

    return CausalRollingContagionSeries(
        window=window,
        min_periods=min_periods,
        tail_q=tail_q,
        pit_enforced=pit_enforced,
        pearson_rho=rho_arr,
        mes=mes_arr,
        delta_covar=dcovar_arr,
        empirical_covar_stress=ecovar_arr,
        n_tail_events=n_tail_arr,
        qr_converged=tuple(qr_conv_list),
        status=tuple(statuses),
        warnings=tuple(warns),
    )


def causal_rolling_evt_risk(
    returns: Sequence[float],
    alpha: float = 0.99,
    window: Optional[int] = 250,
    min_periods: int = 120,
    threshold_quantile: float = 0.85,
    method: str = "mle",
    event_times: Optional[Sequence[float]] = None,
    available_at: Optional[Sequence[float]] = None,
) -> CausalRollingEVTSeries:
    """严格因果 + PIT 对齐滚动/扩展 EVT-VaR 与 ES 时间序列（完整保留每步诊断与非有限 ES 警报）。

    V0.2 关键整改：
      - 完整保留 status / tail_flag / es_finite / non_finite_es_alert / warnings / n_exceedances。
      - 当 xi >= 1 导致 ES = +inf 时，保留 es[t] = +inf 且置 non_finite_es_alert[t] = True，
        绝不静默丢弃或强转成 0 或 NaN！
    """
    losses = returns_to_losses(returns)
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1)")
    if min_periods < 20:
        raise ValueError("min_periods must be >= 20")
    if window is not None and window < min_periods:
        raise ValueError("window must be >= min_periods or None")

    n = losses.size
    pit_enforced = (event_times is not None) or (available_at is not None)
    var_arr = np.full(n, np.nan, dtype=np.float64)
    es_arr = np.full(n, np.nan, dtype=np.float64)
    xi_arr = np.full(n, np.nan, dtype=np.float64)
    beta_arr = np.full(n, np.nan, dtype=np.float64)
    n_exc_arr = np.zeros(n, dtype=np.int64)
    statuses: List[str] = []
    tail_flags: List[str] = []
    es_finites: List[Optional[bool]] = []
    alerts: List[bool] = []
    warns: List[Tuple[str, ...]] = []

    for t in range(n):
        idx = validate_and_select_pit_indices(
            n=n,
            t=t,
            window=window,
            event_times=event_times,
            available_at=available_at,
        )
        if idx.size < min_periods:
            statuses.append("WARMUP")
            tail_flags.append("UNAVAILABLE")
            es_finites.append(None)
            alerts.append(False)
            warns.append(())
            continue
        res = evt_var_es(
            losses[idx],
            alpha=alpha,
            threshold_quantile=threshold_quantile,
            method=method,
        )
        statuses.append(res.status)
        tail_flags.append(res.tail_flag)
        es_finites.append(res.es_finite)
        is_non_finite_es = (res.tail_flag == "INFINITE_MEAN_TAIL") or (res.es_finite is False)
        alerts.append(is_non_finite_es)
        warns.append(res.warnings)
        n_exc_arr[t] = res.n_exceedances
        if res.var is not None:
            var_arr[t] = res.var
        if res.es is not None:
            # 显式保留 +inf，绝不静默丢弃或强转
            es_arr[t] = res.es
        if res.xi is not None:
            xi_arr[t] = res.xi
        if res.beta is not None:
            beta_arr[t] = res.beta

    return CausalRollingEVTSeries(
        window=window,
        min_periods=min_periods,
        alpha=alpha,
        threshold_quantile=threshold_quantile,
        method=method,
        pit_enforced=pit_enforced,
        var=var_arr,
        es=es_arr,
        xi=xi_arr,
        beta=beta_arr,
        n_exceedances=n_exc_arr,
        status=tuple(statuses),
        tail_flag=tuple(tail_flags),
        es_finite=tuple(es_finites),
        non_finite_es_alert=tuple(alerts),
        warnings=tuple(warns),
    )
