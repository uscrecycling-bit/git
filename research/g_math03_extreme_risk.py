"""SQRC V3.1 G-MATH03 V0.2.1: 极端风险数学研究模块（Extreme Risk Mathematics）。

所属框架：SQRC V3.0 统一框架（shared/设计/SQRC-V3.0-统一框架.md）
  - 对应第八引擎「风险」及 SQRC-OIE O11（情景压力测试）/ O14（尾部风险）/ O18（相关性与离散度）
  - 严格遵守研究纪律：PRODUCTION_WEIGHT = 0.0, CALIBRATION_STATUS = "UNCALIBRATED", RESEARCH_ONLY = True
  - 不修改 V3.0 主框架、不触碰已封存 O02/O03/O04、不接入付费数据、不进行未经批准的历史回测或实盘交易。

V0.2.1 升级内容（响应 Issue #283 ChatGPT V0.2 复审评论 8069974001 全部 7 项 P0 + 第二阶段期权组合压力测试）：
  1. estimate_cross_asset_contagion 与自助法严禁放行未收敛 IRLS（默认回退至 KKT 验证的精确求解器，
     禁用回退或仍未收敛时返回 QR_NOT_CONVERGED，绝不返回 OK）。
  2. 自助法经验 CoVaR 尾部事件门槛与主估计严格对齐（>= min_tail_events，而非 5），
     并输出 effective_bootstrap_rate 与失败原因明细（bootstrap_failure_reasons）。
  3. empirical_tail_dependence 显式标注 Wilson 区间仅适用于 i.i.d. 二项近似，
     并新增循环块自助法时间序列依赖稳健置信区间。
  4. quantile_regression_exact 废除黄金分割近似，改用精确 2D Barrodale-Roberts 顶点枢轴算法，
     并输出精确子梯度 KKT 最优性证书（0 in subdiff L，kkt_verified / kkt_residual）。
  5. PIT 校验升级：检查时间戳单调递增、重复/修订记录策略（reject / keep_latest_available）、
     双资产独立 available_at_x / available_at_y（均需 <= as_of）与显式窗口口径声明。
  6. 显式标注 15 个尾部事件为探索性下限（EXPLORATORY_MIN_TAIL_EVENTS），不宣称 95% 条件分位可靠。
  7. 配套模块 research/g_math03_option_stress.py 提供完整期权组合压力测试模型（精确 BSM 重定价 vs
     二阶泰勒近似误差、IV 曲面冲击、风格化 Reg-T 保证金压力与流动性买卖价差滑点压力）。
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
MODULE_VERSION: str = "0.2.1"
PRODUCTION_WEIGHT: float = 0.0
CALIBRATION_STATUS: str = "UNCALIBRATED"
RESEARCH_ONLY: bool = True

MIN_EXCEEDANCES_HARD: int = 10
MIN_EXCEEDANCES_RECOMMENDED: int = 30
EXPLORATORY_MIN_TAIL_EVENTS: int = 15
MIN_TAIL_EVENTS_HARD: int = EXPLORATORY_MIN_TAIL_EVENTS
MIN_TAIL_EVENTS_RECOMMENDED: int = 30
EXPLORATORY_TAIL_THRESHOLD_LABEL: str = (
    "EXPLORATORY_MIN_TAIL_EVENTS_NOT_PROOF_OF_95PCT_RELIABILITY"
)
DEFAULT_MLE_XI_LOWER_BOUND: float = -0.49

WILSON_CI_ASSUMPTION_LABEL: str = (
    "IID_BINOMIAL_ONLY_UNDERESTIMATES_TIME_SERIES_DEPENDENCE"
)
STUDENT_T_DF_SCENARIO_LABEL: str = "SCENARIO_PARAMETER_NOT_FITTED"
FINITE_Q_VS_ASYMPTOTIC_NOTE: str = (
    "FINITE_Q_EMPIRICAL_NOT_DIRECTLY_COMPARABLE_TO_ASYMPTOTIC_LAMBDA"
)
WHEEL_UNDERLYING_PROXY_LIMITATION: str = (
    "WHEEL_UNDERLYING_PROXY_LIMITATION: Wheel short-Put tail risk cannot be "
    "approximated by underlying equity returns alone; true Wheel tail risk requires "
    "option repricing (Gamma/Vanna convexity), IV spike (Vega jump), broker "
    "margin-stress dynamics, and stressed bid-ask liquidity slippage."
)


# ---------------------------------------------------------------------------
# 数据结构定义
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class GPDFitResult:
    """广义帕累托分布（GPD）拟合结果（含受约束 MLE 与支持集有效性诊断）。"""

    status: str
    method: str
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
    tail_flag: str
    fit_valid: bool = True
    constrained_mle: bool = True
    boundary_hit: bool = False
    warnings: Tuple[str, ...] = field(default_factory=tuple)
    wheel_proxy_limitation: str = WHEEL_UNDERLYING_PROXY_LIMITATION
    production_weight: float = PRODUCTION_WEIGHT
    calibration_status: str = CALIBRATION_STATUS


@dataclass(frozen=True)
class ThresholdSensitivityResult:
    """多阈值 GPD 敏感性诊断结果。"""

    alpha: float
    quantiles: Tuple[float, ...]
    rows: Tuple[Dict[str, Optional[float]], ...]
    valid_count: int
    xi_range: Optional[float]
    var_cv: Optional[float]
    es_cv: Optional[float]
    stability_flag: str
    warnings: Tuple[str, ...] = field(default_factory=tuple)
    production_weight: float = PRODUCTION_WEIGHT
    calibration_status: str = CALIBRATION_STATUS


@dataclass(frozen=True)
class VolatilityClusteringResult:
    """波动率聚集检验结果。"""

    n_samples: int
    max_lag: int
    acf_squared: Tuple[float, ...]
    acf_abs: Tuple[float, ...]
    ljung_box_q_squared: float
    critical_value_95: float
    clustering_detected: bool
    flag: str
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
class BootstrapCIResult:
    """循环块自助法置信区间及有效率/失败原因诊断。"""

    ci_low: Optional[float]
    ci_high: Optional[float]
    n_requested: int
    n_succeeded: int
    effective_bootstrap_rate: float
    failure_reasons: Dict[str, int]


@dataclass(frozen=True)
class EmpiricalTailDependenceResult:
    """有限分位 q 经验尾部联合超额概率（含 i.i.d. Wilson 区间与块自助法时间序列稳健区间）。"""

    status: str
    q: float
    n_samples: int
    n_tail_x_lower: int
    n_tail_joint_lower: int
    lambda_l_finite_q: Optional[float]
    lambda_l_ci_low: Optional[float]
    lambda_l_ci_high: Optional[float]
    lambda_l_block_ci_low: Optional[float]
    lambda_l_block_ci_high: Optional[float]
    n_tail_x_upper: int
    n_tail_joint_upper: int
    lambda_u_finite_q: Optional[float]
    lambda_u_ci_low: Optional[float]
    lambda_u_ci_high: Optional[float]
    lambda_u_block_ci_low: Optional[float]
    lambda_u_block_ci_high: Optional[float]
    wilson_ci_assumption: str = WILSON_CI_ASSUMPTION_LABEL
    is_asymptotic: bool = False
    warnings: Tuple[str, ...] = field(default_factory=tuple)
    production_weight: float = PRODUCTION_WEIGHT
    calibration_status: str = CALIBRATION_STATUS


@dataclass(frozen=True)
class CopulaComparisonResult:
    """Gaussian / Student-t / Clayton Copula 尾部相依性对比。"""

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
    """一元分位数回归求解结果、收敛诊断与 KKT 最优性证书。"""

    intercept: float
    slope: float
    tau: float
    converged: bool
    iterations: int
    pinball_loss: float
    max_weight_step: float
    max_param_step: float
    method: str  # "irls" | "exact_kkt_simplex"
    kkt_verified: bool = False
    kkt_residual: float = math.nan


@dataclass(frozen=True)
class ContagionMetricsResult:
    """单窗口跨资产尾部传染度量（MES 与 Delta-CoVaR，含探索性门槛、QR 校验与自助法诊断）。"""

    status: str  # "OK" | "LOW_SAMPLE_WARNING" | "INSUFFICIENT_TAIL_EVENTS" | "DEGENERATE_CONSTANT" | "QR_NOT_CONVERGED"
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
    qr_method: Optional[str]
    qr_kkt_verified: Optional[bool]
    covar_stress: Optional[float]
    covar_median: Optional[float]
    delta_covar: Optional[float]
    delta_covar_ci_low: Optional[float]
    delta_covar_ci_high: Optional[float]
    empirical_covar_stress: Optional[float]
    empirical_covar_ci_low: Optional[float]
    empirical_covar_ci_high: Optional[float]
    effective_bootstrap_rate: Optional[float] = None
    bootstrap_failure_reasons: Dict[str, int] = field(default_factory=dict)
    tail_threshold_label: str = EXPLORATORY_TAIL_THRESHOLD_LABEL
    warnings: Tuple[str, ...] = field(default_factory=tuple)
    wheel_proxy_limitation: str = WHEEL_UNDERLYING_PROXY_LIMITATION
    production_weight: float = PRODUCTION_WEIGHT
    calibration_status: str = CALIBRATION_STATUS


@dataclass(frozen=True)
class CausalRollingContagionSeries:
    """严格因果 + 双资产 PIT 对齐滚动/扩展跨资产尾部传染时间序列。"""

    window: Optional[int]
    min_periods: int
    tail_q: float
    pit_enforced: bool
    window_definition: str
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
    """严格因果 + PIT 对齐滚动/扩展 EVT-VaR 与 ES 时间序列。"""

    window: Optional[int]
    min_periods: int
    alpha: float
    threshold_quantile: float
    method: str
    pit_enforced: bool
    window_definition: str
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


def validate_pit_inputs(
    n: int,
    event_times: Optional[Sequence[float]] = None,
    available_at_x: Optional[Sequence[float]] = None,
    available_at_y: Optional[Sequence[float]] = None,
    duplicate_policy: str = "reject",
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    """一次性校验 PIT 时间戳单调性、重复/修订策略及双资产可用时点因果合法性。"""
    if duplicate_policy not in ("reject", "keep_latest_available"):
        raise ValueError(
            f"duplicate_policy must be 'reject' or 'keep_latest_available', got {duplicate_policy!r}"
        )
    if event_times is None and available_at_x is None and available_at_y is None:
        return (None, None, None)

    ev = (
        _validate_1d_finite(event_times, "event_times")
        if event_times is not None
        else np.arange(n, dtype=np.float64)
    )
    if ev.size != n:
        raise ValueError("event_times must match series length")
    if np.any(np.diff(ev) < 0.0):
        raise ValueError("event_times must be monotonically non-decreasing")
    if duplicate_policy == "reject" and np.any(np.diff(ev) == 0.0):
        raise ValueError(
            "Duplicate event_times detected under duplicate_policy='reject'; "
            "use duplicate_policy='keep_latest_available' for revised records."
        )

    av_x = (
        _validate_1d_finite(available_at_x, "available_at_x")
        if available_at_x is not None
        else ev.copy()
    )
    if av_x.size != n:
        raise ValueError("available_at_x must match series length")
    if np.any(av_x < ev):
        raise ValueError("Causal violation: available_at_x cannot precede event_times")

    av_y: Optional[np.ndarray] = None
    if available_at_y is not None:
        av_y = _validate_1d_finite(available_at_y, "available_at_y")
        if av_y.size != n:
            raise ValueError("available_at_y must match series length")
        if np.any(av_y < ev):
            raise ValueError("Causal violation: available_at_y cannot precede event_times")

    return (ev, av_x, av_y)


def select_pit_indices_validated(
    t: int,
    window: Optional[int],
    ev: Optional[np.ndarray],
    av_x: Optional[np.ndarray],
    av_y: Optional[np.ndarray] = None,
    duplicate_policy: str = "reject",
    as_of: Optional[float] = None,
) -> np.ndarray:
    """按已校验的 PIT 数组筛选时刻 t 的可见索引（支持双资产 available_at 与修订去重）。"""
    if ev is None:
        start = 0 if window is None else max(0, t - window + 1)
        return np.arange(start, t + 1, dtype=np.int64)

    cutoff = float(ev[t]) if as_of is None else float(as_of)
    idx_all = np.arange(t + 1, dtype=np.int64)
    mask = (ev[: t + 1] <= cutoff) & (av_x[: t + 1] <= cutoff)
    if av_y is not None:
        mask = mask & (av_y[: t + 1] <= cutoff)
    visible = idx_all[mask]

    if duplicate_policy == "keep_latest_available" and visible.size > 1:
        # 对相同 event_time，仅保留有效发布时间最新（同 available_at 取最后索引）的一条修订记录
        latest_by_ev: Dict[float, Tuple[float, int]] = {}
        for k in visible:
            ki = int(k)
            et = float(ev[ki])
            eff_av = float(av_x[ki]) if av_y is None else max(float(av_x[ki]), float(av_y[ki]))
            prev = latest_by_ev.get(et)
            if prev is None or eff_av >= prev[0]:
                latest_by_ev[et] = (eff_av, ki)
        visible = np.array([v[1] for v in latest_by_ev.values()], dtype=np.int64)
        visible.sort()

    if window is not None and visible.size > window:
        visible = visible[-window:]
    return visible


def wilson_confidence_interval(
    k: int, n: int, z: float = 1.959963984540054
) -> Tuple[float, float]:
    """二项比例 k / n 的 Wilson Score 95% 置信区间（注：仅适用于 i.i.d. 二项抽样）。"""
    if n <= 0 or k < 0 or k > n:
        raise ValueError(f"Invalid binomial counts: k={k}, n={n}")
    p_hat = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p_hat + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p_hat * (1.0 - p_hat) + z2 / (4.0 * n)) / n)
    return (max(0.0, center - half), min(1.0, center + half))


def circular_block_bootstrap_ci_detailed(
    data: np.ndarray,
    stat_fn: Callable[[np.ndarray], Tuple[Optional[float], Optional[str]]],
    block_length: Optional[int] = None,
    n_boot: int = 200,
    alpha: float = 0.05,
    seed: int = 20261225,
) -> BootstrapCIResult:
    """Politis & Romano (1994) 循环块自助法（返回有效率与失败原因明细）。"""
    n = data.shape[0]
    if n < 10 or n_boot < 20:
        return BootstrapCIResult(
            ci_low=None,
            ci_high=None,
            n_requested=n_boot,
            n_succeeded=0,
            effective_bootstrap_rate=0.0,
            failure_reasons={"INSUFFICIENT_BASE_SAMPLE": n_boot},
        )
    b = block_length if block_length is not None else max(2, int(round(n ** (1.0 / 3.0))))
    b = min(max(1, b), n)
    n_blocks = (n + b - 1) // b
    rng = np.random.default_rng(seed)
    stats: List[float] = []
    failures: Dict[str, int] = {}
    offsets = np.arange(b, dtype=np.int64)

    for _ in range(n_boot):
        starts = rng.integers(0, n, size=n_blocks)
        idx = (starts[:, None] + offsets[None, :]).reshape(-1)[:n] % n
        val, reason = stat_fn(data[idx])
        if val is not None and math.isfinite(val):
            stats.append(float(val))
        else:
            key = reason if reason is not None else "NON_FINITE_OR_NONE"
            failures[key] = failures.get(key, 0) + 1

    n_ok = len(stats)
    eff_rate = n_ok / n_boot
    if n_ok < max(10, n_boot // 4):
        return BootstrapCIResult(
            ci_low=None,
            ci_high=None,
            n_requested=n_boot,
            n_succeeded=n_ok,
            effective_bootstrap_rate=eff_rate,
            failure_reasons=failures,
        )
    arr_s = np.asarray(stats, dtype=np.float64)
    return BootstrapCIResult(
        ci_low=float(np.quantile(arr_s, 0.5 * alpha)),
        ci_high=float(np.quantile(arr_s, 1.0 - 0.5 * alpha)),
        n_requested=n_boot,
        n_succeeded=n_ok,
        effective_bootstrap_rate=eff_rate,
        failure_reasons=failures,
    )


def circular_block_bootstrap_ci(
    data: np.ndarray,
    stat_fn: Callable[[np.ndarray], Optional[float]],
    block_length: Optional[int] = None,
    n_boot: int = 200,
    alpha: float = 0.05,
    seed: int = 20261225,
) -> Tuple[Optional[float], Optional[float]]:
    """兼容接口：返回循环块自助法 (ci_low, ci_high)。"""
    res = circular_block_bootstrap_ci_detailed(
        data=data,
        stat_fn=lambda d: (stat_fn(d), None),
        block_length=block_length,
        n_boot=n_boot,
        alpha=alpha,
        seed=seed,
    )
    return (res.ci_low, res.ci_high)


def _betacf(a: float, b: float, x: float, max_iter: int = 200, eps: float = 3e-14) -> float:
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
    if beta <= 0.0 or not (math.isfinite(xi) and math.isfinite(beta)):
        return False
    if abs(xi) < 1e-12:
        return True
    return bool(np.all(1.0 + xi * excesses / beta > 0.0))


def _gpd_loglik(excesses: np.ndarray, xi: float, beta: float) -> float:
    if not _gpd_support_valid(excesses, xi, beta):
        return -math.inf
    n = excesses.size
    if abs(xi) < 1e-8:
        return float(-n * math.log(beta) - np.sum(excesses) / beta)
    z = 1.0 + xi * excesses / beta
    return float(-n * math.log(beta) - (1.0 + 1.0 / xi) * np.sum(np.log(z)))


def _gpd_profile_ll(excesses: np.ndarray, theta: float) -> Tuple[float, float, float]:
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

    if xi_lower_bound < 0.0:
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
    """对损失序列 L_t 拟合超阈值广义帕累托分布（GPD）。"""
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
            warnings=(f"Positive loss count ({pos.size}) must exceed k={k} for Hill estimation.",),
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
# 二、Copula 尾部相依理论（Sklar 定理）
# ---------------------------------------------------------------------------
def pseudo_observations(values: Sequence[float]) -> np.ndarray:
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
    if not (-1.0 <= rho <= 1.0) or not math.isfinite(rho):
        raise ValueError(f"rho must be in [-1, 1], got {rho}")
    if rho >= 1.0:
        return (1.0, 1.0)
    return (0.0, 0.0)


def student_t_tail_dependence(rho: float, df: float) -> Tuple[float, float]:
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
    if not math.isfinite(ll_mle) or ll_mle <= 0.0:
        return {
            "kendall_tau": tau,
            "theta_mom": theta_mom,
            "theta_mle": None,
            "lambda_l_mom": lambda_l_mom,
            "lambda_l_mle": None,
            "log_likelihood": 0.0,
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
    compute_block_ci: bool = True,
    n_boot: int = 120,
    boot_seed: int = 20261225,
) -> EmpiricalTailDependenceResult:
    """有限分位 q 经验尾部联合超额概率（显式标注 Wilson 区间仅限 i.i.d.，并附加块自助法稳健区间）。"""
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
        lam_l = l_lo = l_hi = None
        warnings_list.append(
            f"INSUFFICIENT_TAIL_SAMPLES (lower): n_tail_x={n_low_u} < {min_tail_samples} at q={q}; "
            "returning None rather than 0.0."
        )
    else:
        lam_l = float(n_low_joint / n_low_u)
        l_lo, l_hi = wilson_confidence_interval(n_low_joint, n_low_u)

    if n_high_u < min_tail_samples:
        lam_u = u_lo = u_hi = None
        warnings_list.append(
            f"INSUFFICIENT_TAIL_SAMPLES (upper): n_tail_x={n_high_u} < {min_tail_samples} at q={q}; "
            "returning None rather than 0.0."
        )
    else:
        lam_u = float(n_high_joint / n_high_u)
        u_lo, u_hi = wilson_confidence_interval(n_high_joint, n_high_u)

    lb_lo = lb_hi = ub_lo = ub_hi = None
    if compute_block_ci and lam_l is not None and lam_u is not None and n >= 20:
        uv_pairs = np.column_stack([u, v])

        def _boot_lower(d: np.ndarray) -> Tuple[Optional[float], Optional[str]]:
            m = d[:, 0] <= q
            cnt = int(np.sum(m))
            if cnt < min_tail_samples:
                return (None, "INSUFFICIENT_BOOT_LOWER_TAIL")
            return (float(np.sum(m & (d[:, 1] <= q)) / cnt), None)

        def _boot_upper(d: np.ndarray) -> Tuple[Optional[float], Optional[str]]:
            m = d[:, 0] > (1.0 - q)
            cnt = int(np.sum(m))
            if cnt < min_tail_samples:
                return (None, "INSUFFICIENT_BOOT_UPPER_TAIL")
            return (float(np.sum(m & (d[:, 1] > (1.0 - q))) / cnt), None)

        b_low = circular_block_bootstrap_ci_detailed(uv_pairs, _boot_lower, n_boot=n_boot, seed=boot_seed)
        b_high = circular_block_bootstrap_ci_detailed(uv_pairs, _boot_upper, n_boot=n_boot, seed=boot_seed + 1)
        lb_lo, lb_hi = b_low.ci_low, b_low.ci_high
        ub_lo, ub_hi = b_high.ci_low, b_high.ci_high

    if lam_l is None or lam_u is None:
        status = "INSUFFICIENT_TAIL_SAMPLES"
    elif n_low_u < recommended_tail_samples or n_high_u < recommended_tail_samples:
        status = "LOW_SAMPLE_WARNING"
        warnings_list.append(
            f"Tail sample counts (lower={n_low_u}, upper={n_high_u}) are below recommended "
            f"({recommended_tail_samples}); intervals are wide."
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
        lambda_l_block_ci_low=lb_lo,
        lambda_l_block_ci_high=lb_hi,
        n_tail_x_upper=n_high_u,
        n_tail_joint_upper=n_high_joint,
        lambda_u_finite_q=lam_u,
        lambda_u_ci_low=u_lo,
        lambda_u_ci_high=u_hi,
        lambda_u_block_ci_low=ub_lo,
        lambda_u_block_ci_high=ub_hi,
        wilson_ci_assumption=WILSON_CI_ASSUMPTION_LABEL,
        is_asymptotic=False,
        warnings=tuple(warnings_list),
    )


def compare_copula_tail_dependence(
    x: Sequence[float],
    y: Sequence[float],
    student_t_df: float = 4.0,
    empirical_q: float = 0.05,
) -> CopulaComparisonResult:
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
# 三、分位数回归（精确 KKT 认证顶点求解器 + IRLS）与跨资产尾部传染
# ---------------------------------------------------------------------------
def pinball_loss(y: np.ndarray, y_hat: np.ndarray, tau: float) -> float:
    r = y - y_hat
    return float(np.mean(np.where(r >= 0.0, tau * r, (tau - 1.0) * r)))


def verify_qr_kkt(
    x: np.ndarray,
    y: np.ndarray,
    intercept: float,
    slope: float,
    tau: float,
    zero_tol: float = 1e-9,
    kkt_tol: float = 1e-7,
) -> Tuple[bool, float]:
    """精确检验一元分位数回归全局最优性的子梯度 KKT 充要条件（0 in subdiff L(a, b)）。

    检验是否存在对偶变量 s_i in [tau - 1, tau]（对所有零残差集合 Z）使得：
      sum_{i in Z} s_i = c0 = -sum_{i notin Z} g_i
      sum_{i in Z} s_i x_i = c1 = -sum_{i notin Z} g_i x_i
    对固定和 sum s_i = c0，sum s_i x_i 的精确可达闭区间 [c1_min, c1_max] 可由贪心排序精确计算。
    """
    resid = y - (intercept + slope * x)
    scale = max(float(np.max(np.abs(y))), 1.0)
    ztol = zero_tol * scale
    zero_mask = np.abs(resid) <= ztol
    pos_mask = resid > ztol
    neg_mask = resid < -ztol

    g = np.zeros_like(resid)
    g[pos_mask] = tau
    g[neg_mask] = tau - 1.0

    c0 = float(-np.sum(g[~zero_mask]))
    c1 = float(-np.sum(g[~zero_mask] * x[~zero_mask]))
    xz = np.sort(x[zero_mask])
    m = xz.size

    if m == 0:
        res_err = max(abs(c0), abs(c1)) / max(float(x.size), 1.0)
        return (res_err <= kkt_tol, res_err)

    lo_sum = m * (tau - 1.0)
    hi_sum = m * tau
    if c0 < lo_sum - kkt_tol or c0 > hi_sum + kkt_tol:
        err = min(abs(c0 - lo_sum), abs(c0 - hi_sum)) / max(float(x.size), 1.0)
        return (False, err)

    # 令 t_i = s_i - (tau - 1) in [0, 1]，则 sum t_i = budget = c0 - m * (tau - 1) in [0, m]
    budget = min(float(m), max(0.0, c0 - lo_sum))
    base_c1 = float((tau - 1.0) * np.sum(xz))

    # 最小可能 sum t_i x_i：把 budget 优先分配给最小的 x_i（xz 已升序）
    full = int(math.floor(budget))
    rem = budget - full
    min_extra = float(np.sum(xz[:full])) + (rem * float(xz[full]) if full < m else 0.0)
    # 最大可能 sum t_i x_i：把 budget 优先分配给最大的 x_i
    xz_desc = xz[::-1]
    max_extra = float(np.sum(xz_desc[:full])) + (rem * float(xz_desc[full]) if full < m else 0.0)

    c1_min = base_c1 + min_extra
    c1_max = base_c1 + max_extra
    norm_scale = max(float(np.sum(np.abs(x))), 1.0)

    if c1_min - kkt_tol * norm_scale <= c1 <= c1_max + kkt_tol * norm_scale:
        if c1 < c1_min:
            res_err = (c1_min - c1) / norm_scale
        elif c1 > c1_max:
            res_err = (c1 - c1_max) / norm_scale
        else:
            res_err = 0.0
        return (True, float(res_err))

    res_err = min(abs(c1 - c1_min), abs(c1 - c1_max)) / norm_scale
    return (False, float(res_err))


def quantile_regression_exact(
    x: Sequence[float],
    y: Sequence[float],
    tau: float,
    max_pivots: int = 200,
) -> QuantileRegressionResult:
    """精确 1D 分位数回归求解器（Barrodale-Roberts 精确顶点枢轴法 + KKT 全局最优性证书）。

    完全取代黄金分割近似：利用分段线性凸目标的精确断点扫描，在有限步内到达精确全局最优顶点，
    并通过 verify_qr_kkt 严格校验 0 in subdiff L(a, b)。
    """
    ax = _validate_1d_finite(x, "x")
    ay = _validate_1d_finite(y, "y")
    if ax.size != ay.size:
        raise ValueError("x and y must have the same length")
    if not (0.0 < tau < 1.0):
        raise ValueError("tau must be in (0, 1)")

    n = ax.size
    if float(np.ptp(ax)) == 0.0:
        q_idx = min(n - 1, max(0, int(math.floor(tau * n))))
        a0 = float(np.sort(ay)[q_idx])
        kkt_ok, kkt_res = verify_qr_kkt(ax, ay, a0, 0.0, tau)
        return QuantileRegressionResult(
            intercept=a0,
            slope=0.0,
            tau=tau,
            converged=kkt_ok,
            iterations=0,
            pinball_loss=pinball_loss(ay, np.full(n, a0), tau),
            max_weight_step=0.0,
            max_param_step=0.0,
            method="exact_kkt_simplex",
            kkt_verified=kkt_ok,
            kkt_residual=kkt_res,
        )

    def _optimal_slope_through_anchor(i0: int) -> Tuple[float, float, int]:
        """固定过点 (x[i0], y[i0])，通过 O(n log n) 精确斜率断点扫描求全局最优斜率 b* 与第二活跃点 i1。"""
        dx = ax - ax[i0]
        dy = ay - ay[i0]
        valid = np.abs(dx) > 1e-14
        idx_v = np.nonzero(valid)[0]
        slopes = dy[idx_v] / dx[idx_v]
        order = np.argsort(slopes, kind="mergesort")
        s_ord = slopes[order]
        i_ord = idx_v[order]
        dx_ord = dx[i_ord]

        # 对 b -> -inf，若 dx_j > 0 则 r_j = dy_j - b*dx_j > 0 (导数贡献 -tau * dx_j)
        # 若 dx_j < 0 则 r_j < 0 (导数贡献 -(tau - 1) * dx_j)
        # 每越过断点 s_j = dy_j/dx_j，导数精确增加 +|dx_j|！
        # 寻找导数由 <= 0 跨过 >= 0 的精确断点
        init_deriv = float(
            np.sum(np.where(dx_ord > 0.0, -tau * dx_ord, -(tau - 1.0) * dx_ord))
        )
        cum_deriv = init_deriv + np.cumsum(np.abs(dx_ord))
        hit = int(np.searchsorted(cum_deriv, 0.0, side="left"))
        hit = min(hit, s_ord.size - 1)
        b_star = float(s_ord[hit])
        a_star = float(ay[i0] - b_star * ax[i0])
        return (a_star, b_star, int(i_ord[hit]))

    # 初值：从 OLS 斜率确定精确截距，锁定第一个活跃数据点 i0
    x_var = float(np.var(ax))
    b_init = float(np.cov(ax, ay, ddof=0)[0, 1] / x_var) if x_var > 0.0 else 0.0
    z_init = ay - b_init * ax
    q_idx = min(n - 1, max(0, int(math.floor(tau * n))))
    i0 = int(np.argsort(z_init, kind="mergesort")[q_idx])

    best_a = float(ay[i0] - b_init * ax[i0])
    best_b = b_init
    best_loss = pinball_loss(ay, best_a + best_b * ax, tau)
    visited_pairs = set()
    iters = 0
    kkt_ok = False
    kkt_res = math.inf

    for it in range(1, max_pivots + 1):
        iters = it
        a1, b1, i1 = _optimal_slope_through_anchor(i0)
        loss1 = pinball_loss(ay, a1 + b1 * ax, tau)
        if loss1 <= best_loss + 1e-14:
            best_a, best_b, best_loss = a1, b1, loss1

        kkt_ok, kkt_res = verify_qr_kkt(ax, ay, best_a, best_b, tau)
        if kkt_ok:
            break

        pair = (min(i0, i1), max(i0, i1))
        if pair in visited_pairs:
            # 退化破局：在另一候选活跃点尝试枢轴
            a2, b2, i2 = _optimal_slope_through_anchor(i1)
            loss2 = pinball_loss(ay, a2 + b2 * ax, tau)
            if loss2 < best_loss - 1e-14:
                best_a, best_b, best_loss = a2, b2, loss2
                i0 = i2
                continue
            kkt_ok, kkt_res = verify_qr_kkt(ax, ay, best_a, best_b, tau)
            break
        visited_pairs.add(pair)
        i0 = i1

    return QuantileRegressionResult(
        intercept=best_a,
        slope=best_b,
        tau=tau,
        converged=kkt_ok,
        iterations=iters,
        pinball_loss=best_loss,
        max_weight_step=0.0,
        max_param_step=0.0,
        method="exact_kkt_simplex",
        kkt_verified=kkt_ok,
        kkt_residual=kkt_res,
    )


def quantile_regression_irls(
    x: Sequence[float],
    y: Sequence[float],
    tau: float,
    max_iter: int = 200,
    tol: float = 1e-8,
) -> QuantileRegressionResult:
    """纯 NumPy IRLS 求解一元分位数回归，输出完整收敛诊断与 KKT 残差检验。"""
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
    kkt_ok, kkt_res = verify_qr_kkt(ax, ay, float(beta[0]), float(beta[1]), tau, zero_tol=1e-4)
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
        kkt_verified=kkt_ok,
        kkt_residual=kkt_res,
    )


def estimate_cross_asset_contagion(
    trigger_returns: Sequence[float],
    target_returns: Sequence[float],
    tail_q: float = 0.05,
    min_tail_events: int = EXPLORATORY_MIN_TAIL_EVENTS,
    recommended_tail_events: int = MIN_TAIL_EVENTS_RECOMMENDED,
    compute_ci: bool = True,
    n_boot: int = 200,
    boot_seed: int = 20261225,
    irls_max_iter: int = 200,
    fallback_to_exact_qr: bool = True,
) -> ContagionMetricsResult:
    """估计资产 i 左尾冲击对资产 j 的尾部传染（V0.2.1 严格收敛与自助法门槛对齐）。"""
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
            qr_method=None,
            qr_kkt_verified=None,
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
            qr_method=None,
            qr_kkt_verified=None,
            covar_stress=None,
            covar_median=None,
            delta_covar=None,
            delta_covar_ci_low=None,
            delta_covar_ci_high=None,
            empirical_covar_stress=None,
            empirical_covar_ci_low=None,
            empirical_covar_ci_high=None,
            warnings=(
                f"Effective tail event count ({n_tail}) is below exploratory minimum ({min_tail_events}) "
                f"for {tau * 100:.1f}% conditional tail estimation.",
            ),
        )

    rho = float(np.corrcoef(li, lj)[0, 1])
    mean_lj = float(np.mean(lj))
    std_lj = float(np.std(lj))
    tail_lj = lj[tail_mask]
    mes = float(np.mean(tail_lj))
    amp = float(mes / std_lj) if std_lj > 0.0 else None
    emp_covar = float(np.quantile(tail_lj, tau))

    warnings_list: List[str] = []
    qr = quantile_regression_irls(li, lj, tau=tau, max_iter=irls_max_iter)
    if not qr.converged and fallback_to_exact_qr:
        warnings_list.append(
            f"IRLS did not converge in {qr.iterations} iterations; fell back to exact KKT-verified QR solver."
        )
        qr = quantile_regression_exact(li, lj, tau=tau)

    if not qr.converged:
        warnings_list.append(
            f"QR_NOT_CONVERGED: Quantile regression ({qr.method}) failed to converge; "
            "Delta-CoVaR suppressed and status never marked OK."
        )
        return ContagionMetricsResult(
            status="QR_NOT_CONVERGED",
            n_samples=n,
            tail_q=tail_q,
            n_tail_events=n_tail,
            min_tail_events_hard=min_tail_events,
            pearson_rho=rho,
            trigger_var=var_i,
            trigger_median=med_i,
            target_mean_loss=mean_lj,
            mes=mes,
            mes_ci_low=None,
            mes_ci_high=None,
            mes_amplification_ratio=amp,
            qr_intercept=None,
            qr_beta=None,
            qr_converged=False,
            qr_iterations=qr.iterations,
            qr_pinball_loss=qr.pinball_loss,
            qr_max_weight_step=qr.max_weight_step,
            qr_method=qr.method,
            qr_kkt_verified=qr.kkt_verified,
            covar_stress=None,
            covar_median=None,
            delta_covar=None,
            delta_covar_ci_low=None,
            delta_covar_ci_high=None,
            empirical_covar_stress=emp_covar,
            empirical_covar_ci_low=None,
            empirical_covar_ci_high=None,
            warnings=tuple(warnings_list),
        )

    covar_stress = float(qr.intercept + qr.slope * var_i)
    covar_median = float(qr.intercept + qr.slope * med_i)
    delta_covar = float(covar_stress - covar_median)

    mes_lo = mes_hi = dc_lo = dc_hi = ec_lo = ec_hi = None
    eff_boot_rate: Optional[float] = None
    failure_reasons: Dict[str, int] = {}

    if compute_ci:
        pair_data = np.column_stack([li, lj])

        def _stat_mes(d: np.ndarray) -> Tuple[Optional[float], Optional[str]]:
            vi = float(np.quantile(d[:, 0], tau))
            m = d[:, 0] >= vi
            if int(np.sum(m)) < min_tail_events:
                return (None, "INSUFFICIENT_TAIL_EVENTS_MES")
            return (float(np.mean(d[m, 1])), None)

        def _stat_ecovar(d: np.ndarray) -> Tuple[Optional[float], Optional[str]]:
            vi = float(np.quantile(d[:, 0], tau))
            m = d[:, 0] >= vi
            # P0-2: 与主门槛严格对齐（>= min_tail_events，绝不用 5）
            if int(np.sum(m)) < min_tail_events:
                return (None, "INSUFFICIENT_TAIL_EVENTS_ECOVAR")
            return (float(np.quantile(d[m, 1], tau)), None)

        def _stat_dcovar(d: np.ndarray) -> Tuple[Optional[float], Optional[str]]:
            if float(np.ptp(d[:, 0])) == 0.0:
                return (None, "DEGENERATE_BOOT_TRIGGER")
            vi = float(np.quantile(d[:, 0], tau))
            mi = float(np.median(d[:, 0]))
            qres = quantile_regression_irls(d[:, 0], d[:, 1], tau=tau, max_iter=80, tol=1e-6)
            if not qres.converged:
                if fallback_to_exact_qr:
                    qres = quantile_regression_exact(d[:, 0], d[:, 1], tau=tau)
                if not qres.converged:
                    return (None, "BOOT_QR_NOT_CONVERGED")
            return (float(qres.slope * (vi - mi)), None)

        b_mes = circular_block_bootstrap_ci_detailed(pair_data, _stat_mes, n_boot=n_boot, seed=boot_seed)
        b_eco = circular_block_bootstrap_ci_detailed(pair_data, _stat_ecovar, n_boot=n_boot, seed=boot_seed + 1)
        b_dc = circular_block_bootstrap_ci_detailed(
            pair_data, _stat_dcovar, n_boot=min(n_boot, 120), seed=boot_seed + 2
        )
        mes_lo, mes_hi = b_mes.ci_low, b_mes.ci_high
        ec_lo, ec_hi = b_eco.ci_low, b_eco.ci_high
        dc_lo, dc_hi = b_dc.ci_low, b_dc.ci_high
        eff_boot_rate = min(
            b_mes.effective_bootstrap_rate,
            b_eco.effective_bootstrap_rate,
            b_dc.effective_bootstrap_rate,
        )
        for src in (b_mes.failure_reasons, b_eco.failure_reasons, b_dc.failure_reasons):
            for k_r, v_r in src.items():
                failure_reasons[k_r] = failure_reasons.get(k_r, 0) + v_r

    status = "OK"
    if n_tail < recommended_tail_events:
        status = "LOW_SAMPLE_WARNING"
        warnings_list.append(
            f"Effective tail event count ({n_tail}) meets exploratory minimum ({min_tail_events}) "
            f"but is below recommended ({recommended_tail_events}); not proof of 95% conditional quantile reliability."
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
        qr_method=qr.method,
        qr_kkt_verified=qr.kkt_verified,
        covar_stress=covar_stress,
        covar_median=covar_median,
        delta_covar=delta_covar,
        delta_covar_ci_low=dc_lo,
        delta_covar_ci_high=dc_hi,
        empirical_covar_stress=emp_covar,
        empirical_covar_ci_low=ec_lo,
        empirical_covar_ci_high=ec_hi,
        effective_bootstrap_rate=eff_boot_rate,
        bootstrap_failure_reasons=failure_reasons,
        warnings=tuple(warnings_list),
    )


def causal_rolling_contagion(
    trigger_returns: Sequence[float],
    target_returns: Sequence[float],
    window: Optional[int] = 400,
    min_periods: int = 300,
    tail_q: float = 0.05,
    min_tail_events: int = EXPLORATORY_MIN_TAIL_EVENTS,
    event_times: Optional[Sequence[float]] = None,
    available_at_x: Optional[Sequence[float]] = None,
    available_at_y: Optional[Sequence[float]] = None,
    duplicate_policy: str = "reject",
) -> CausalRollingContagionSeries:
    """严格因果 + 双资产 PIT 对齐滚动/扩展跨资产尾部传染序列估计器。"""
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
    ev, av_x, av_y = validate_pit_inputs(
        n=n,
        event_times=event_times,
        available_at_x=available_at_x,
        available_at_y=available_at_y,
        duplicate_policy=duplicate_policy,
    )
    pit_enforced = ev is not None
    win_def = (
        f"TRAILING_{window}_VISIBLE_PIT_OBSERVATIONS"
        if window is not None
        else "EXPANDING_ALL_VISIBLE_PIT_OBSERVATIONS"
    )

    rho_arr = np.full(n, np.nan, dtype=np.float64)
    mes_arr = np.full(n, np.nan, dtype=np.float64)
    dcovar_arr = np.full(n, np.nan, dtype=np.float64)
    ecovar_arr = np.full(n, np.nan, dtype=np.float64)
    n_tail_arr = np.zeros(n, dtype=np.int64)
    qr_conv_list: List[Optional[bool]] = []
    statuses: List[str] = []
    warns: List[Tuple[str, ...]] = []

    for t in range(n):
        idx = select_pit_indices_validated(
            t=t,
            window=window,
            ev=ev,
            av_x=av_x,
            av_y=av_y,
            duplicate_policy=duplicate_policy,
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
        window_definition=win_def,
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
    duplicate_policy: str = "reject",
) -> CausalRollingEVTSeries:
    """严格因果 + PIT 对齐滚动/扩展 EVT-VaR 与 ES 时间序列。"""
    losses = returns_to_losses(returns)
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1)")
    if min_periods < 20:
        raise ValueError("min_periods must be >= 20")
    if window is not None and window < min_periods:
        raise ValueError("window must be >= min_periods or None")

    n = losses.size
    ev, av_x, _ = validate_pit_inputs(
        n=n,
        event_times=event_times,
        available_at_x=available_at,
        duplicate_policy=duplicate_policy,
    )
    pit_enforced = ev is not None
    win_def = (
        f"TRAILING_{window}_VISIBLE_PIT_OBSERVATIONS"
        if window is not None
        else "EXPANDING_ALL_VISIBLE_PIT_OBSERVATIONS"
    )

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
        idx = select_pit_indices_validated(
            t=t,
            window=window,
            ev=ev,
            av_x=av_x,
            duplicate_policy=duplicate_policy,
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
        window_definition=win_def,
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
