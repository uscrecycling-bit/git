"""SQRC V3.1 G-MATH03: 极端风险数学研究模块（Extreme Risk Mathematics）。

所属框架：SQRC V3.0 统一框架（shared/设计/SQRC-V3.0-统一框架.md）
  - 对应第八引擎「风险」及 SQRC-OIE O11（情景压力测试）/ O14（尾部风险）/ O18（相关性与离散度）
  - 严格遵守研究纪律：PRODUCTION_WEIGHT = 0.0, CALIBRATION_STATUS = "UNCALIBRATED"
  - 不修改 V3.0 主框架、不触碰已封存 O02/O03/O04、不接入付费数据、不进行未经批准的历史回测或实盘交易。

核心数学组件：
  1. 极值理论（EVT）— 超阈值模型（POT / GPD）：
     - 广义帕累托分布（GPD）概率加权矩（PWM）与 Grimshaw 1D 剖面极大似然估计（MLE）
     - 阈值稳定性诊断与最小超额样本数门控（N_u < 10 拒算，10 <= N_u < 30 警告，N_u >= 30 正常）
     - 闭式 EVT-VaR 与期望亏空（Expected Shortfall, ES/CVaR），显式校验 xi < 1 有限均值条件（xi >= 1 标记 INFINITE_MEAN_TAIL）
     - Hill 尾部指数估计器（Pareto 厚尾幂律衰减率）
  2. Copula 尾部相依理论（Sklar 定理）：
     - 秩均匀伪观测变换（margin-free separation）与 O(N log N) Kendall tau_b
     - Gaussian Copula（渐近尾部独立 lambda_L = lambda_U = 0）vs Student-t Copula（对称厚尾相依）vs Clayton Copula（非对称左尾崩盘相依）
     - 精确纯 Python 正则化不完全 Beta 函数实现 Student-t CDF（零 scipy 依赖）
     - 经验下尾/上尾联合超额概率估计器
  3. 跨资产尾部传染与压力度量（严格因果）：
     - 边际期望亏空 MES（Acharya et al. 2017）
     - 条件在险价值增量 Delta-CoVaR（Adrian & Brunnermeier 2016，基于分位数回归与经验条件分位对照）
     - 严格因果滚动/扩展窗口估计器（保证前缀不变性，杜绝前视泄漏）
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# SQRC V3.0 / V3.1 严格研究纪律常量
# ---------------------------------------------------------------------------
MODULE_ID: str = "G-MATH03"
MODULE_VERSION: str = "0.1.0"
PRODUCTION_WEIGHT: float = 0.0
CALIBRATION_STATUS: str = "UNCALIBRATED"
RESEARCH_ONLY: bool = True

MIN_EXCEEDANCES_HARD: int = 10
MIN_EXCEEDANCES_RECOMMENDED: int = 30


# ---------------------------------------------------------------------------
# 数据结构定义
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class GPDFitResult:
    """广义帕累托分布（GPD）拟合结果。"""

    status: str  # "OK" | "LOW_SAMPLE_WARNING" | "INSUFFICIENT_EXCEEDANCES" | "DEGENERATE_CONSTANT"
    method: str  # "mle" | "pwm"
    threshold: float
    total_n: int
    n_exceedances: int
    exceedance_rate: float
    xi: Optional[float]
    beta: Optional[float]
    log_likelihood: Optional[float]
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
    warnings: Tuple[str, ...] = field(default_factory=tuple)
    production_weight: float = PRODUCTION_WEIGHT
    calibration_status: str = CALIBRATION_STATUS


@dataclass(frozen=True)
class HillEstimateResult:
    """Hill 尾部指数估计结果。"""

    status: str
    k: int
    threshold_order_stat: Optional[float]
    gamma_hill: Optional[float]  # 尾部形状指数 xi = 1 / alpha
    alpha_hill: Optional[float]  # Pareto 衰减指数 alpha
    std_error_gamma: Optional[float]
    warnings: Tuple[str, ...] = field(default_factory=tuple)
    production_weight: float = PRODUCTION_WEIGHT
    calibration_status: str = CALIBRATION_STATUS


@dataclass(frozen=True)
class CopulaComparisonResult:
    """Gaussian / Student-t / Clayton Copula 尾部相依性对比结果。"""

    n_samples: int
    pearson_rho: float
    kendall_tau: float
    rank_implied_rho: float
    gaussian_lambda_l: float
    gaussian_lambda_u: float
    student_t_df: float
    student_t_lambda_l: float
    student_t_lambda_u: float
    clayton_theta_mom: Optional[float]
    clayton_theta_mle: Optional[float]
    clayton_lambda_l_mom: Optional[float]
    clayton_lambda_l_mle: Optional[float]
    clayton_lambda_u: float
    empirical_q: float
    empirical_lambda_l: float
    empirical_lambda_u: float
    gaussian_blind_spot_gap: Optional[float]
    warnings: Tuple[str, ...] = field(default_factory=tuple)
    production_weight: float = PRODUCTION_WEIGHT
    calibration_status: str = CALIBRATION_STATUS


@dataclass(frozen=True)
class ContagionMetricsResult:
    """单窗口跨资产尾部传染度量（MES 与 Delta-CoVaR）。"""

    status: str
    n_samples: int
    tail_q: float
    n_tail_events: int
    pearson_rho: Optional[float]
    trigger_var: Optional[float]
    trigger_median: Optional[float]
    target_mean_loss: Optional[float]
    mes: Optional[float]
    mes_amplification_ratio: Optional[float]
    qr_intercept: Optional[float]
    qr_beta: Optional[float]
    covar_stress: Optional[float]
    covar_median: Optional[float]
    delta_covar: Optional[float]
    empirical_covar_stress: Optional[float]
    warnings: Tuple[str, ...] = field(default_factory=tuple)
    production_weight: float = PRODUCTION_WEIGHT
    calibration_status: str = CALIBRATION_STATUS


@dataclass(frozen=True)
class CausalRollingContagionSeries:
    """严格因果滚动/扩展跨资产尾部传染时间序列。"""

    window: Optional[int]  # None 表示扩展窗口（expanding）
    min_periods: int
    tail_q: float
    pearson_rho: np.ndarray
    mes: np.ndarray
    delta_covar: np.ndarray
    empirical_covar_stress: np.ndarray
    status: Tuple[str, ...]
    production_weight: float = PRODUCTION_WEIGHT
    calibration_status: str = CALIBRATION_STATUS


# ---------------------------------------------------------------------------
# 内部输入校验与特殊数学函数（纯 Python/NumPy，零外部脆弱依赖）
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
# 一、极值理论（EVT）：GPD 拟合、EVT-VaR、ES 与 Hill 估计器
# ---------------------------------------------------------------------------
def _gpd_loglik(excesses: np.ndarray, xi: float, beta: float) -> float:
    """给定 (xi, beta) 计算 GPD 对数似然值。"""
    if beta <= 0.0 or not (math.isfinite(xi) and math.isfinite(beta)):
        return -math.inf
    n = excesses.size
    if abs(xi) < 1e-8:
        return float(-n * math.log(beta) - np.sum(excesses) / beta)
    z = 1.0 + xi * excesses / beta
    if np.any(z <= 0.0):
        return -math.inf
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


def _golden_maximize(func, lo: float, hi: float, tol: float = 1e-10, max_iter: int = 80) -> float:
    inv_phi = (math.sqrt(5.0) - 1.0) / 2.0
    inv_phi2 = (3.0 - math.sqrt(5.0)) / 2.0
    a, b = lo, hi
    h = b - a
    if h <= tol:
        return 0.5 * (a + b)
    c = a + inv_phi2 * h
    d = a + inv_phi * h
    fc = func(c)
    fd = func(d)
    for _ in range(max_iter):
        if b - a <= tol:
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
    return 0.5 * (a + b)


def _fit_gpd_pwm_raw(excesses: np.ndarray) -> Tuple[float, float]:
    """Hosking & Wallis (1987) 概率加权矩估计（PWM）。"""
    y = np.sort(excesses)
    n = y.size
    a0 = float(np.mean(y))
    p = (np.arange(1, n + 1, dtype=np.float64) - 0.35) / n
    a1 = float(np.mean((1.0 - p) * y))
    denom = a0 - 2.0 * a1
    if abs(denom) < 1e-15:
        return (0.0, max(a0, 1e-12))
    xi = 2.0 - a0 / denom
    beta = 2.0 * a0 * a1 / denom
    if beta <= 0.0:
        # 极端退化情形回退至指数矩估计
        return (0.0, max(a0, 1e-12))
    return (float(xi), float(beta))


def _fit_gpd_mle_raw(excesses: np.ndarray, xi_min: float = -0.49) -> Tuple[float, float, float]:
    """Grimshaw (1993) 1D 剖面极大似然估计（在正则域 xi >= xi_min 上全局搜索）。"""
    y_max = float(np.max(excesses))
    y_mean = float(np.mean(excesses))
    if y_max <= 0.0 or y_mean <= 0.0:
        return (0.0, 0.0, -math.inf)

    # 构造覆盖负半轴 (-1/y_max, 0) 与正半轴 (0, +inf) 的多尺度网格
    lower_bound = -1.0 / y_max * (1.0 - 1e-9)
    neg_grid = lower_bound * np.geomspace(1e-6, 1.0, 60)
    pos_scale = 1.0 / y_mean
    pos_grid = pos_scale * np.geomspace(1e-6, 1e4, 80)
    grid = np.concatenate([neg_grid[::-1], np.array([0.0]), pos_grid])

    def obj(th: float) -> float:
        ll, xi_val, _ = _gpd_profile_ll(excesses, th)
        if not math.isfinite(ll) or xi_val < xi_min:
            return -math.inf
        return ll

    vals = np.array([obj(float(t)) for t in grid], dtype=np.float64)
    best_idx = int(np.argmax(vals))

    # 对局部极大值邻域进行黄金分割精细化
    candidates: List[Tuple[float, float, float]] = []
    # 包含最优网格点以及 PWM 初值点
    xi_pwm, beta_pwm = _fit_gpd_pwm_raw(excesses)
    if beta_pwm > 0.0 and xi_pwm >= xi_min:
        th_pwm = xi_pwm / beta_pwm
        ll_p, xi_p, b_p = _gpd_profile_ll(excesses, th_pwm)
        if math.isfinite(ll_p) and xi_p >= xi_min:
            candidates.append((ll_p, xi_p, b_p))

    lo_idx = max(0, best_idx - 1)
    hi_idx = min(grid.size - 1, best_idx + 1)
    th_opt = _golden_maximize(obj, float(grid[lo_idx]), float(grid[hi_idx]))
    ll_opt, xi_opt, beta_opt = _gpd_profile_ll(excesses, th_opt)
    if math.isfinite(ll_opt) and xi_opt >= xi_min:
        candidates.append((ll_opt, xi_opt, beta_opt))

    # 也显式检验指数分布边界 theta = 0
    ll0, xi0, beta0 = _gpd_profile_ll(excesses, 0.0)
    candidates.append((ll0, xi0, beta0))

    best = max(candidates, key=lambda item: item[0])
    return (best[1], best[2], best[0])


def fit_gpd(
    losses: Sequence[float],
    threshold: Optional[float] = None,
    threshold_quantile: float = 0.90,
    method: str = "mle",
    min_exceedances: int = MIN_EXCEEDANCES_HARD,
    recommended_exceedances: int = MIN_EXCEEDANCES_RECOMMENDED,
) -> GPDFitResult:
    """对损失序列 L_t 拟合超阈值广义帕累托分布（GPD）。

    参数：
      losses: 1D 损失序列（正值代表亏损）。
      threshold: 显式指定阈值 u；若为 None 则按 threshold_quantile 计算经验分位数。
      threshold_quantile: 当 threshold 为 None 时的分位数，必须在 (0, 1) 内。
      method: "mle"（Grimshaw 剖面极大似然，默认）或 "pwm"（概率加权矩）。
      min_exceedances: 硬性最小超额样本数门控（默认 10）。
      recommended_exceedances: 推荐最小超额样本数警告线（默认 30）。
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
    # 常数序列检查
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
            warnings=("All excesses above threshold are zero.",),
        )

    warnings_list: List[str] = []
    status = "OK"
    if n_u < recommended_exceedances:
        status = "LOW_SAMPLE_WARNING"
        warnings_list.append(
            f"Exceedance count N_u={n_u} is below recommended threshold ({recommended_exceedances}); "
            "tail shape parameter xi has elevated estimation variance."
        )

    if method == "pwm":
        xi, beta = _fit_gpd_pwm_raw(excesses)
        ll = _gpd_loglik(excesses, xi, beta)
    else:
        xi, beta, ll = _fit_gpd_mle_raw(excesses)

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
) -> EVTRiskResult:
    """计算基于 POT-GPD 的闭式 EVT-VaR 与 Expected Shortfall（ES）。

    公式（McNeil & Frey 2000）：
      VaR_alpha = u + (beta / xi) * [ ((N / N_u) * (1 - alpha))^(-xi) - 1 ]
      ES_alpha  = (VaR_alpha + beta - xi * u) / (1 - xi)   （仅当 xi < 1 有限）
    若 xi >= 1，则显式返回 es = +inf, es_finite = False, tail_flag = "INFINITE_MEAN_TAIL"。
    """
    if not (0.0 < alpha < 1.0) or not math.isfinite(alpha):
        raise ValueError(f"Confidence level alpha must be in (0, 1), got {alpha}")

    fit = fit_gpd(
        losses=losses,
        threshold=threshold,
        threshold_quantile=threshold_quantile,
        method=method,
        min_exceedances=min_exceedances,
        recommended_exceedances=recommended_exceedances,
    )

    if fit.xi is None or fit.beta is None or fit.n_exceedances == 0:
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
) -> EVTRiskResult:
    """给定已估计的 GPD 参数 (u, xi, beta) 计算闭式 EVT-VaR 与 ES。"""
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
        warnings=tuple(warnings_list),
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
            if (fit.beta is not None and fit.xi is not None)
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
            }
        )
    return rows


def hill_estimator(losses: Sequence[float], k: int) -> HillEstimateResult:
    """Hill (1975) 重尾指数估计器（适用于正尾 Pareto 型幂律衰减分布）。

    公式：
      gamma_Hill(k) = (1 / k) * sum_{i=1}^k ln(L_(i) / L_(k+1))
      alpha_Hill(k) = 1 / gamma_Hill(k)
    其中 L_(1) >= L_(2) >= ... >= L_(n) 为降序排列的顺序统计量。
    """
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
        avg_rank = 0.5 * (i + 1 + j)  # 1-based average rank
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

    # 按 (x, y) 字典序排序
    order = np.lexsort((ay, ax))
    sx = ax[order]
    sy = ay[order]

    total_pairs = n * (n - 1) // 2

    # 统计 x 结值对数与 (x, y) 联合结值对数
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
            # 同一 x 组内按 sy 已排序，统计联合结值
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

    # 统计 y 结值对数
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
    """Gaussian Copula 解析尾部相依系数 (lambda_L, lambda_U)。

    对任意 rho < 1，Gaussian Copula 满足渐近尾部独立：lambda_L = lambda_U = 0。
    """
    if not (-1.0 <= rho <= 1.0) or not math.isfinite(rho):
        raise ValueError(f"rho must be in [-1, 1], got {rho}")
    if rho >= 1.0:
        return (1.0, 1.0)
    return (0.0, 0.0)


def student_t_tail_dependence(rho: float, df: float) -> Tuple[float, float]:
    """Student-t Copula 解析对称尾部相依系数 (lambda_L, lambda_U)。

    公式（Embrechts, McNeil & Straumann 2002）：
      lambda_L = lambda_U = 2 * t_{df+1}( -sqrt((df + 1) * (1 - rho) / (1 + rho)) )
    """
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
    """Clayton Copula 解析尾部相依系数 (lambda_L, lambda_U)。

    对 theta > 0：
      lambda_L = 2^(-1 / theta) > 0（强左尾崩盘相依）
      lambda_U = 0.0（右上尾渐近独立）
    """
    if theta <= 0.0 or not math.isfinite(theta):
        raise ValueError(f"Clayton theta must be > 0, got {theta}")
    return (float(2.0 ** (-1.0 / theta)), 0.0)


def _clayton_loglik(u: np.ndarray, v: np.ndarray, theta: float) -> float:
    """Clayton Copula 对数似然（对数空间稳定计算）。"""
    if theta <= 0.0 or not math.isfinite(theta):
        return -math.inf
    lu = np.log(u)
    lv = np.log(v)
    # 计算 ln(u^{-theta} + v^{-theta} - 1) 避免大 theta 溢出
    a = -theta * lu
    b = -theta * lv
    m = np.maximum(a, b)
    # exp(a - m) + exp(b - m) - exp(-m) > 0 因为 u, v in (0, 1) => a > 0, b > 0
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

    # 在对数网格 + 黄金分割上搜索 MLE
    grid = np.geomspace(1e-3, 50.0, 90)
    vals = np.array([_clayton_loglik(au, av, float(th)) for th in grid], dtype=np.float64)
    best_idx = int(np.argmax(vals))
    lo = float(grid[max(0, best_idx - 1)])
    hi = float(grid[min(grid.size - 1, best_idx + 1)])
    theta_mle = _golden_maximize(lambda th: _clayton_loglik(au, av, th), lo, hi)
    ll_mle = _clayton_loglik(au, av, theta_mle)
    ll_indep = 0.0  # 独立 Copula 对数似然为 0

    if not math.isfinite(ll_mle) or ll_mle <= ll_indep:
        return {
            "kendall_tau": tau,
            "theta_mom": theta_mom,
            "theta_mle": None,
            "lambda_l_mom": lambda_l_mom,
            "lambda_l_mle": None,
            "log_likelihood": ll_indep,
        }

    return {
        "kendall_tau": tau,
        "theta_mom": theta_mom,
        "theta_mle": float(theta_mle),
        "lambda_l_mom": lambda_l_mom,
        "lambda_l_mle": clayton_tail_dependence(theta_mle)[0],
        "log_likelihood": float(ll_mle),
    }


def empirical_tail_dependence(
    x: Sequence[float],
    y: Sequence[float],
    q: float = 0.05,
) -> Tuple[float, float]:
    """经验下尾/上尾联合超额概率估计器：
      lambda_L_hat(q) = P(U_2 <= q | U_1 <= q)
      lambda_U_hat(q) = P(U_2 > 1 - q | U_1 > 1 - q)
    """
    if not (0.0 < q < 0.5) or not math.isfinite(q):
        raise ValueError(f"q must be in (0, 0.5), got {q}")
    u = pseudo_observations(x)
    v = pseudo_observations(y)
    if u.size != v.size:
        raise ValueError("x and y must have the same length")

    low_u = u <= q
    n_low_u = int(np.sum(low_u))
    lam_l = float(np.sum(low_u & (v <= q)) / n_low_u) if n_low_u > 0 else 0.0

    high_u = u > (1.0 - q)
    n_high_u = int(np.sum(high_u))
    lam_u = float(np.sum(high_u & (v > (1.0 - q))) / n_high_u) if n_high_u > 0 else 0.0
    return (lam_l, lam_u)


def compare_copula_tail_dependence(
    x: Sequence[float],
    y: Sequence[float],
    student_t_df: float = 4.0,
    empirical_q: float = 0.05,
) -> CopulaComparisonResult:
    """对两资产收益率序列综合对比 Gaussian、Student-t、Clayton 与经验尾部相依系数。"""
    ax = _validate_1d_finite(x, "x")
    ay = _validate_1d_finite(y, "y")
    if ax.size != ay.size:
        raise ValueError("x and y must have the same length")
    if ax.size < 5:
        raise ValueError("At least 5 observations are required for copula comparison")

    if float(np.ptp(ax)) == 0.0 or float(np.ptp(ay)) == 0.0:
        raise ValueError("Constant series detected; copula correlation is undefined")

    pearson_rho = float(np.corrcoef(ax, ay)[0, 1])
    pearson_rho = max(-1.0, min(1.0, pearson_rho))

    u = pseudo_observations(ax)
    v = pseudo_observations(ay)
    tau = kendall_tau(ax, ay)
    # 椭圆族 Copula 中 rho = sin(pi * tau / 2)
    rank_rho = max(-0.999999, min(0.999999, math.sin(0.5 * math.pi * tau)))

    g_l, g_u = gaussian_tail_dependence(rank_rho)
    t_l, t_u = student_t_tail_dependence(rank_rho, student_t_df)
    clayton_fit = fit_clayton_copula(u, v)
    emp_l, emp_u = empirical_tail_dependence(ax, ay, q=empirical_q)

    warnings_list: List[str] = []
    if ax.size < 100:
        warnings_list.append(
            f"Sample size N={ax.size} is small for extreme tail co-exceedance estimation at q={empirical_q}."
        )
    if tau <= 0.0:
        warnings_list.append(
            "Non-positive Kendall tau; standard Clayton Copula (theta > 0) applies only to positive dependence."
        )

    c_lam_mle = clayton_fit["lambda_l_mle"]
    gap = (c_lam_mle - g_l) if c_lam_mle is not None else None

    return CopulaComparisonResult(
        n_samples=int(ax.size),
        pearson_rho=pearson_rho,
        kendall_tau=tau,
        rank_implied_rho=rank_rho,
        gaussian_lambda_l=g_l,
        gaussian_lambda_u=g_u,
        student_t_df=student_t_df,
        student_t_lambda_l=t_l,
        student_t_lambda_u=t_u,
        clayton_theta_mom=clayton_fit["theta_mom"],
        clayton_theta_mle=clayton_fit["theta_mle"],
        clayton_lambda_l_mom=clayton_fit["lambda_l_mom"],
        clayton_lambda_l_mle=c_lam_mle,
        clayton_lambda_u=0.0,
        empirical_q=empirical_q,
        empirical_lambda_l=emp_l,
        empirical_lambda_u=emp_u,
        gaussian_blind_spot_gap=gap,
        warnings=tuple(warnings_list),
    )


def sample_gaussian_copula(
    n: int, rho: float, rng: Optional[np.random.Generator] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """生成二元 Gaussian Copula 样本 (U, V)。"""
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
    """生成二元 Student-t Copula 样本 (U, V)。"""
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
    """通过条件逆变换精确生成二元 Clayton Copula 样本 (U, V)。"""
    if theta <= 0.0:
        raise ValueError("theta must be > 0")
    gen = rng if rng is not None else np.random.default_rng()
    u = gen.uniform(1e-12, 1.0 - 1e-12, size=n)
    w = gen.uniform(1e-12, 1.0 - 1e-12, size=n)
    # V = ( U^{-theta} * (W^{-theta/(1+theta)} - 1) + 1 )^{-1/theta}
    v = np.power(
        np.power(u, -theta) * (np.power(w, -theta / (1.0 + theta)) - 1.0) + 1.0,
        -1.0 / theta,
    )
    return (u, np.clip(v, 1e-12, 1.0 - 1e-12))


# ---------------------------------------------------------------------------
# 三、跨资产尾部传染与压力度量（MES & Delta-CoVaR，严格因果）
# ---------------------------------------------------------------------------
def _quantile_regression_1d(
    x: np.ndarray,
    y: np.ndarray,
    tau: float,
    max_iter: int = 80,
    tol: float = 1e-8,
) -> Tuple[float, float]:
    """纯 NumPy IRLS 求解一元分位数回归 min sum rho_tau(y_t - a - b * x_t)。"""
    n = x.size
    X = np.column_stack([np.ones(n, dtype=np.float64), x])
    # OLS 初值
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    eps_smooth = max(float(np.std(y)) * 1e-4, 1e-8)

    for _ in range(max_iter):
        resid = y - X @ beta
        # 非对称绝对值权重：tau/|r| for r >= 0, (1-tau)/|r| for r < 0
        abs_r = np.maximum(np.abs(resid), eps_smooth)
        w = np.where(resid >= 0.0, tau / abs_r, (1.0 - tau) / abs_r)
        XtW = X.T * w
        lhs = XtW @ X + 1e-12 * np.eye(2)
        rhs = XtW @ y
        beta_new = np.linalg.solve(lhs, rhs)
        if float(np.max(np.abs(beta_new - beta))) < tol:
            beta = beta_new
            break
        beta = beta_new

    return (float(beta[0]), float(beta[1]))


def estimate_cross_asset_contagion(
    trigger_returns: Sequence[float],
    target_returns: Sequence[float],
    tail_q: float = 0.05,
    min_tail_events: int = 5,
) -> ContagionMetricsResult:
    """估计资产 i（如 SPY/QQQ）左尾冲击对资产 j（如 IWM/TSLA 或 Wheel 卖 Put 组合）的尾部传染。

    定义（损失口径 L = -r，正值代表亏损，tau = 1 - tail_q）：
      - MES_{j|i}(q) = E[L_j | L_i >= VaR_{i, 1-q}]  （Acharya et al. 2017）
      - Delta-CoVaR_{j|i}(q) = beta_tau * (VaR_{i, tau} - Median(L_i))  （Adrian & Brunnermeier 2016）
      - 同步输出经验条件分位 CoVaR_emp = Quantile_tau(L_j | L_i >= VaR_{i, 1-q}) 以捕捉非线性跳跃。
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
            pearson_rho=None,
            trigger_var=None,
            trigger_median=None,
            target_mean_loss=float(np.mean(lj)),
            mes=None,
            mes_amplification_ratio=None,
            qr_intercept=None,
            qr_beta=None,
            covar_stress=None,
            covar_median=None,
            delta_covar=None,
            empirical_covar_stress=None,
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
            pearson_rho=float(np.corrcoef(li, lj)[0, 1]),
            trigger_var=var_i,
            trigger_median=med_i,
            target_mean_loss=float(np.mean(lj)),
            mes=None,
            mes_amplification_ratio=None,
            qr_intercept=None,
            qr_beta=None,
            covar_stress=None,
            covar_median=None,
            delta_covar=None,
            empirical_covar_stress=None,
            warnings=(
                f"Tail event count ({n_tail}) is below minimum ({min_tail_events}).",
            ),
        )

    rho = float(np.corrcoef(li, lj)[0, 1])
    mean_lj = float(np.mean(lj))
    std_lj = float(np.std(lj))
    tail_lj = lj[tail_mask]
    mes = float(np.mean(tail_lj))
    amp = float(mes / std_lj) if std_lj > 0.0 else None

    alpha_q, beta_q = _quantile_regression_1d(li, lj, tau=tau)
    covar_stress = float(alpha_q + beta_q * var_i)
    covar_median = float(alpha_q + beta_q * med_i)
    delta_covar = float(covar_stress - covar_median)
    emp_covar = float(np.quantile(tail_lj, tau))

    warnings_list: List[str] = []
    status = "OK"
    if n_tail < 15:
        status = "LOW_SAMPLE_WARNING"
        warnings_list.append(
            f"Tail event count ({n_tail}) is small; MES and Delta-CoVaR estimates have elevated variance."
        )

    return ContagionMetricsResult(
        status=status,
        n_samples=n,
        tail_q=tail_q,
        n_tail_events=n_tail,
        pearson_rho=rho,
        trigger_var=var_i,
        trigger_median=med_i,
        target_mean_loss=mean_lj,
        mes=mes,
        mes_amplification_ratio=amp,
        qr_intercept=alpha_q,
        qr_beta=beta_q,
        covar_stress=covar_stress,
        covar_median=covar_median,
        delta_covar=delta_covar,
        empirical_covar_stress=emp_covar,
        warnings=tuple(warnings_list),
    )


def causal_rolling_contagion(
    trigger_returns: Sequence[float],
    target_returns: Sequence[float],
    window: Optional[int] = 120,
    min_periods: int = 60,
    tail_q: float = 0.05,
    min_tail_events: int = 5,
) -> CausalRollingContagionSeries:
    """严格因果滚动/扩展跨资产尾部传染序列估计器。

    抗前视泄漏保证：
      时刻 t 的输出仅使用 [start_t, t] 历史观测（绝不使用 t+1 及之后数据），
      满足严格前缀不变性（Causal-Prefix Invariance）。
    """
    ri = _validate_1d_finite(trigger_returns, "trigger_returns")
    rj = _validate_1d_finite(target_returns, "target_returns")
    if ri.size != rj.size:
        raise ValueError("trigger_returns and target_returns must have the same length")
    if min_periods < 10:
        raise ValueError("min_periods must be >= 10")
    if window is not None and window < min_periods:
        raise ValueError("window must be >= min_periods or None (expanding)")
    if not (0.0 < tail_q < 0.5):
        raise ValueError("tail_q must be in (0, 0.5)")

    n = ri.size
    rho_arr = np.full(n, np.nan, dtype=np.float64)
    mes_arr = np.full(n, np.nan, dtype=np.float64)
    dcovar_arr = np.full(n, np.nan, dtype=np.float64)
    ecovar_arr = np.full(n, np.nan, dtype=np.float64)
    statuses: List[str] = []

    for t in range(n):
        start = 0 if window is None else max(0, t - window + 1)
        length = t - start + 1
        if length < min_periods:
            statuses.append("WARMUP")
            continue
        res = estimate_cross_asset_contagion(
            ri[start : t + 1],
            rj[start : t + 1],
            tail_q=tail_q,
            min_tail_events=min_tail_events,
        )
        statuses.append(res.status)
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
        pearson_rho=rho_arr,
        mes=mes_arr,
        delta_covar=dcovar_arr,
        empirical_covar_stress=ecovar_arr,
        status=tuple(statuses),
    )


def causal_rolling_evt_risk(
    returns: Sequence[float],
    alpha: float = 0.99,
    window: Optional[int] = 250,
    min_periods: int = 120,
    threshold_quantile: float = 0.85,
    method: str = "pwm",
) -> Dict[str, np.ndarray]:
    """严格因果滚动/扩展 EVT-VaR 与 ES 时间序列（仅使用 <= t 观测）。"""
    losses = returns_to_losses(returns)
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1)")
    if min_periods < 20:
        raise ValueError("min_periods must be >= 20")
    if window is not None and window < min_periods:
        raise ValueError("window must be >= min_periods or None")

    n = losses.size
    var_arr = np.full(n, np.nan, dtype=np.float64)
    es_arr = np.full(n, np.nan, dtype=np.float64)
    xi_arr = np.full(n, np.nan, dtype=np.float64)

    for t in range(n):
        start = 0 if window is None else max(0, t - window + 1)
        if t - start + 1 < min_periods:
            continue
        res = evt_var_es(
            losses[start : t + 1],
            alpha=alpha,
            threshold_quantile=threshold_quantile,
            method=method,
        )
        if res.var is not None:
            var_arr[t] = res.var
        if res.es is not None:
            es_arr[t] = res.es
        if res.xi is not None:
            xi_arr[t] = res.xi

    return {"var": var_arr, "es": es_arr, "xi": xi_arr}
