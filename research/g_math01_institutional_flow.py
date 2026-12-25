"""SQRC V3.1 G-MATH01: 机构资金数学研究模块（独立研究模块，PRODUCTION_WEIGHT = 0.0）。

所属框架：SQRC V3.1 数学升级任务（遵循 SQRC V3.0 统一框架，不修改主框架与已封存 O02/O03/O04）。
核心数学方法：
  1. 单变量与双变量标记 Hawkes 自激励/互激励随机点过程（O(N) 严格因果递归强度、谱半径平稳性检验、
     闭式对数似然、Ogata 稀疏化合成仿真、时间重标度 KS 残差诊断、内生/外生资金流分解）。
  2. 严格因果的在线 Hawkes 强度爆发聚类（带迟滞双阈值，替代固定 100ms 硬窗口，满足因果前缀不变性）。
  3. 严格因果的序贯贝叶斯机构行为推断（在潜在状态空间 ACCUMULATION_BUY / DISTRIBUTION_SELL /
     HEDGE_OR_SPREAD / NOISE_RETAIL 上输出后验概率、95% 可信区间、贝叶斯因子与香农熵，
     严格分离观测与推断，强制标注 UNCALIBRATED_MODEL_POSTERIOR）。

纪律声明：
  - PRODUCTION_WEIGHT = 0.0，CALIBRATION_STATUS = "UNCALIBRATED"
  - 公开逐笔成交无法确认真实对手盘身份，严禁将后验概率解读为已确认机构身份。
  - 禁止未来数据泄漏（严格因果前缀不变性）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Any, Literal, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# 模块治理常量（强制冻结为研究权重 0.0）
# ---------------------------------------------------------------------------
MODULE_ID: str = "SQRC-G-MATH01"
MODULE_VERSION: str = "1.0.0-research"
FRAMEWORK_REF: str = "SQRC-V3.1 (compatible with SQRC-V3.0)"
PRODUCTION_WEIGHT: float = 0.0
CALIBRATION_STATUS: str = "UNCALIBRATED"
POSTERIOR_TAG: str = "UNCALIBRATED_MODEL_POSTERIOR"

_EXP_CLIP_MAX: float = 700.0
_EPS: float = 1e-12


def _safe_exp_neg(x: float) -> float:
    """安全计算 exp(-x)，对 x >= 0 防止下溢或异常输入溢出。"""
    if x < 0.0:
        raise ValueError(f"Decay exponent must be non-negative, got {x}")
    if x > _EXP_CLIP_MAX:
        return 0.0
    return math.exp(-x)


def _validate_finite_positive(value: float, name: str) -> None:
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value}")


def _validate_finite_nonnegative(value: float, name: str) -> None:
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value}")


# ---------------------------------------------------------------------------
# 枚举与观测数据结构（严格分离观测与推断）
# ---------------------------------------------------------------------------
class HawkesRegime(str, Enum):
    POISSON = "POISSON"
    SUBCRITICAL_STATIONARY = "SUBCRITICAL_STATIONARY"
    CRITICAL_OR_SUPERCRITICAL = "CRITICAL_OR_SUPERCRITICAL"


class InstitutionalState(str, Enum):
    ACCUMULATION_BUY = "ACCUMULATION_BUY"
    DISTRIBUTION_SELL = "DISTRIBUTION_SELL"
    HEDGE_OR_SPREAD = "HEDGE_OR_SPREAD"
    NOISE_RETAIL = "NOISE_RETAIL"


class GMath01ReasonCode(str, Enum):
    UNCALIBRATED_MODEL_POSTERIOR = "UNCALIBRATED_MODEL_POSTERIOR"
    COUNTERPARTY_IDENTITY_UNOBSERVABLE = "COUNTERPARTY_IDENTITY_UNOBSERVABLE"
    QUOTE_GATED_UNINFORMATIVE = "QUOTE_GATED_UNINFORMATIVE"
    OI_INTERVAL_AMBIGUOUS_UNINFORMATIVE = "OI_INTERVAL_AMBIGUOUS_UNINFORMATIVE"
    OI_INTERVAL_APPLIED = "OI_INTERVAL_APPLIED"
    MULTI_LEG_CANDIDATE_PRIOR_SHIFT = "MULTI_LEG_CANDIDATE_PRIOR_SHIFT"
    SUPERCRITICAL_HAWKES_WARNING = "SUPERCRITICAL_HAWKES_WARNING"
    EMPTY_EVENT_STREAM = "EMPTY_EVENT_STREAM"


@dataclass(frozen=True)
class MarkSpec:
    """成交量标记函数 g(v) 规范（带数值上界保护）。

    - unit:  g(v) = 1.0
    - log:   g(v) = 1.0 + kappa * ln(1.0 + v / scale)
    - power: g(v) = (v / scale) ** gamma
    """

    mode: Literal["unit", "log", "power"] = "log"
    scale: float = 100.0
    kappa: float = 0.5
    gamma: float = 0.5
    max_mark: float = 50.0

    def __post_init__(self) -> None:
        if self.mode not in ("unit", "log", "power"):
            raise ValueError(f"Unsupported mark mode: {self.mode}")
        _validate_finite_positive(self.scale, "scale")
        _validate_finite_nonnegative(self.kappa, "kappa")
        _validate_finite_nonnegative(self.gamma, "gamma")
        _validate_finite_positive(self.max_mark, "max_mark")

    def evaluate(self, size: float) -> float:
        _validate_finite_positive(size, "size")
        if self.mode == "unit":
            val = 1.0
        elif self.mode == "log":
            val = 1.0 + self.kappa * math.log1p(size / self.scale)
        else:
            ratio = size / self.scale
            if self.gamma == 0.0:
                val = 1.0
            else:
                log_val = self.gamma * math.log(max(ratio, _EPS))
                if log_val > math.log(self.max_mark):
                    val = self.max_mark
                else:
                    val = math.exp(log_val)
        return float(min(max(val, _EPS), self.max_mark))


@dataclass(frozen=True)
class OrderFlowEvent:
    """单笔逐笔成交观测输入（仅包含观测与上游只读区间，不含推断结果）。"""

    timestamp: float
    side: int  # +1 = buy-initiated (dim 0), -1 = sell-initiated (dim 1)
    size: float
    aggressor_score: float | None = None  # [-1, +1], None if unavailable
    quote_valid: bool = True
    oi_open_min_frac: float | None = None  # O04 可行开仓占比下界 [0, 1]
    oi_open_max_frac: float | None = None  # O04 可行开仓占比上界 [0, 1]
    is_multi_leg_candidate: bool = False

    def __post_init__(self) -> None:
        if not math.isfinite(self.timestamp):
            raise ValueError(f"timestamp must be finite, got {self.timestamp}")
        if self.side not in (-1, 1):
            raise ValueError(f"side must be +1 (buy) or -1 (sell), got {self.side}")
        _validate_finite_positive(self.size, "size")
        if self.aggressor_score is not None:
            if not math.isfinite(self.aggressor_score) or not (-1.0 <= self.aggressor_score <= 1.0):
                raise ValueError(
                    f"aggressor_score must be in [-1.0, 1.0], got {self.aggressor_score}"
                )
        if (self.oi_open_min_frac is None) != (self.oi_open_max_frac is None):
            raise ValueError("oi_open_min_frac and oi_open_max_frac must both be set or both None")
        if self.oi_open_min_frac is not None and self.oi_open_max_frac is not None:
            if (
                not math.isfinite(self.oi_open_min_frac)
                or not math.isfinite(self.oi_open_max_frac)
                or self.oi_open_min_frac < 0.0
                or self.oi_open_max_frac > 1.0
                or self.oi_open_min_frac > self.oi_open_max_frac
            ):
                raise ValueError(
                    f"Invalid O04 OI open fraction interval: "
                    f"[{self.oi_open_min_frac}, {self.oi_open_max_frac}]"
                )

    @property
    def dim(self) -> int:
        return 0 if self.side == 1 else 1


def _validate_monotonic_timestamps(timestamps: Sequence[float]) -> None:
    """校验时间戳单调非降（允许同时戳 dt == 0，严禁负时间差）。"""
    for i, t in enumerate(timestamps):
        if not math.isfinite(t):
            raise ValueError(f"Non-finite timestamp at index {i}: {t}")
        if i > 0 and t < timestamps[i - 1]:
            raise ValueError(
                f"Non-monotonic timestamps at index {i}: {t} < {timestamps[i - 1]}"
            )


# ---------------------------------------------------------------------------
# 1A. 单变量标记 Hawkes 过程
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class UnivariateHawkesParams:
    mu: float
    alpha: float
    beta: float
    mark_spec: MarkSpec = field(default_factory=MarkSpec)
    expected_mark: float = 1.0

    def __post_init__(self) -> None:
        _validate_finite_positive(self.mu, "mu")
        _validate_finite_nonnegative(self.alpha, "alpha")
        _validate_finite_positive(self.beta, "beta")
        _validate_finite_positive(self.expected_mark, "expected_mark")

    @property
    def branching_ratio(self) -> float:
        """有效分支比 rho = alpha * E[g(V)] / beta。"""
        return float((self.alpha * self.expected_mark) / self.beta)

    @property
    def regime(self) -> HawkesRegime:
        rho = self.branching_ratio
        if self.alpha == 0.0 or rho == 0.0:
            return HawkesRegime.POISSON
        if rho < 1.0:
            return HawkesRegime.SUBCRITICAL_STATIONARY
        return HawkesRegime.CRITICAL_OR_SUPERCRITICAL

    @property
    def is_stationary(self) -> bool:
        return self.branching_ratio < 1.0


@dataclass(frozen=True)
class UnivariateIntensityStep:
    index: int
    timestamp: float
    size: float
    mark: float
    lambda_pre: float
    lambda_post: float
    endogenous_prob: float


@dataclass(frozen=True)
class TimeRescalingDiagnostic:
    n_intervals: int
    mean_tau: float | None
    std_tau: float | None
    ks_statistic: float | None
    ks_p_value_approx: float | None
    residuals: tuple[float, ...]


@dataclass(frozen=True)
class UnivariateHawkesReport:
    params: UnivariateHawkesParams
    branching_ratio: float
    regime: HawkesRegime
    is_stationary: bool
    endogenous_fraction_theoretical: float | None
    exogenous_fraction_theoretical: float | None
    mean_empirical_endogenous_prob: float | None
    log_likelihood: float | None
    steps: tuple[UnivariateIntensityStep, ...]
    time_rescaling: TimeRescalingDiagnostic
    reason_codes: tuple[GMath01ReasonCode, ...]
    production_weight: float = PRODUCTION_WEIGHT
    calibration_status: str = CALIBRATION_STATUS


def _kolmogorov_pvalue(d_stat: float, n: int) -> float:
    """单样本 KS 检验渐近 p 值近似（Kolmogorov 级数，含 Stephens 有限样本修正）。"""
    if n <= 0 or not math.isfinite(d_stat) or d_stat <= 0.0:
        return 1.0
    en = math.sqrt(n)
    lam = (en + 0.12 + 0.11 / en) * d_stat
    if lam > 6.0:
        return 0.0
    total = 0.0
    for k in range(1, 100):
        term = ((-1) ** (k - 1)) * math.exp(-2.0 * (k * k) * (lam * lam))
        total += term
        if abs(term) < 1e-12:
            break
    p = 2.0 * total
    return float(min(max(p, 0.0), 1.0))


def compute_exp1_ks_diagnostic(taus: Sequence[float]) -> TimeRescalingDiagnostic:
    """对时间重标度增量 tau_i 执行 Exp(1) 拟合优度诊断（Ogata 1988）。"""
    n = len(taus)
    if n == 0:
        return TimeRescalingDiagnostic(
            n_intervals=0,
            mean_tau=None,
            std_tau=None,
            ks_statistic=None,
            ks_p_value_approx=None,
            residuals=(),
        )
    arr = np.asarray(taus, dtype=np.float64)
    sorted_u = np.sort(1.0 - np.exp(-np.clip(arr, 0.0, _EXP_CLIP_MAX)))
    idx = np.arange(1, n + 1, dtype=np.float64)
    d_plus = float(np.max(idx / n - sorted_u))
    d_minus = float(np.max(sorted_u - (idx - 1.0) / n))
    d_stat = max(d_plus, d_minus, 0.0)
    p_val = _kolmogorov_pvalue(d_stat, n)
    return TimeRescalingDiagnostic(
        n_intervals=n,
        mean_tau=float(np.mean(arr)),
        std_tau=float(np.std(arr, ddof=1)) if n > 1 else 0.0,
        ks_statistic=d_stat,
        ks_p_value_approx=p_val,
        residuals=tuple(float(x) for x in arr),
    )


def evaluate_univariate_hawkes(
    timestamps: Sequence[float],
    sizes: Sequence[float] | None,
    params: UnivariateHawkesParams,
    t_start: float | None = None,
    t_end: float | None = None,
) -> UnivariateHawkesReport:
    """O(N) 严格因果评估单变量标记 Hawkes 过程（递归强度、闭式似然、时间重标度）。"""
    n = len(timestamps)
    if sizes is not None and len(sizes) != n:
        raise ValueError(f"timestamps length ({n}) != sizes length ({len(sizes)})")
    _validate_monotonic_timestamps(timestamps)

    reasons: list[GMath01ReasonCode] = [
        GMath01ReasonCode.UNCALIBRATED_MODEL_POSTERIOR,
        GMath01ReasonCode.COUNTERPARTY_IDENTITY_UNOBSERVABLE,
    ]
    if not params.is_stationary:
        reasons.append(GMath01ReasonCode.SUPERCRITICAL_HAWKES_WARNING)

    if n == 0:
        reasons.append(GMath01ReasonCode.EMPTY_EVENT_STREAM)
        return UnivariateHawkesReport(
            params=params,
            branching_ratio=params.branching_ratio,
            regime=params.regime,
            is_stationary=params.is_stationary,
            endogenous_fraction_theoretical=params.branching_ratio if params.is_stationary else None,
            exogenous_fraction_theoretical=(1.0 - params.branching_ratio) if params.is_stationary else None,
            mean_empirical_endogenous_prob=None,
            log_likelihood=None,
            steps=(),
            time_rescaling=compute_exp1_ks_diagnostic([]),
            reason_codes=tuple(reasons),
        )

    t0 = timestamps[0] if t_start is None else float(t_start)
    t_max = timestamps[-1] if t_end is None else float(t_end)
    if t0 > timestamps[0]:
        raise ValueError(f"t_start ({t0}) cannot exceed first timestamp ({timestamps[0]})")
    if t_max < timestamps[-1]:
        raise ValueError(f"t_end ({t_max}) cannot be less than last timestamp ({timestamps[-1]})")

    mu, alpha, beta = params.mu, params.alpha, params.beta
    steps: list[UnivariateIntensityStep] = []
    taus: list[float] = []

    r_prev = 0.0
    g_prev = 0.0
    log_sum_lambda = 0.0
    compensator_exc = 0.0

    for i in range(n):
        ti = float(timestamps[i])
        si = 1.0 if sizes is None else float(sizes[i])
        gi = params.mark_spec.evaluate(si)

        if i == 0:
            r_cur = 0.0
            dt_first = ti - t0
            if dt_first > 0.0:
                taus.append(mu * dt_first)
        else:
            dt = ti - float(timestamps[i - 1])
            decay = _safe_exp_neg(beta * dt)
            r_post_prev = r_prev + g_prev
            r_cur = decay * r_post_prev
            tau_i = mu * dt + (alpha / beta) * r_post_prev * (1.0 - decay)
            taus.append(tau_i)

        lam_pre = mu + alpha * r_cur
        lam_post = lam_pre + alpha * gi
        endo_prob = max(0.0, (lam_pre - mu) / lam_pre) if lam_pre > 0.0 else 0.0

        log_sum_lambda += math.log(max(lam_pre, _EPS))
        compensator_exc += (alpha / beta) * gi * (1.0 - _safe_exp_neg(beta * (t_max - ti)))

        steps.append(
            UnivariateIntensityStep(
                index=i,
                timestamp=ti,
                size=si,
                mark=gi,
                lambda_pre=lam_pre,
                lambda_post=lam_post,
                endogenous_prob=endo_prob,
            )
        )
        r_prev = r_cur
        g_prev = gi

    duration = t_max - t0
    ll = log_sum_lambda - mu * duration - compensator_exc
    mean_endo = float(np.mean([s.endogenous_prob for s in steps]))
    rho = params.branching_ratio

    return UnivariateHawkesReport(
        params=params,
        branching_ratio=rho,
        regime=params.regime,
        is_stationary=params.is_stationary,
        endogenous_fraction_theoretical=rho if params.is_stationary else None,
        exogenous_fraction_theoretical=(1.0 - rho) if params.is_stationary else None,
        mean_empirical_endogenous_prob=mean_endo,
        log_likelihood=float(ll),
        steps=tuple(steps),
        time_rescaling=compute_exp1_ks_diagnostic(taus),
        reason_codes=tuple(reasons),
    )


def simulate_univariate_hawkes(
    params: UnivariateHawkesParams,
    horizon: float,
    seed: int = 42,
    size_sampler: Literal["unit", "lognormal"] = "unit",
    lognormal_mu: float = 4.6,
    lognormal_sigma: float = 0.6,
    max_events: int = 200_000,
) -> tuple[list[float], list[float]]:
    """Ogata (1981) 稀疏化算法合成单变量标记 Hawkes 过程（仅允许平稳 rho < 1）。"""
    _validate_finite_positive(horizon, "horizon")
    if not params.is_stationary:
        raise ValueError(
            f"Refusing to simulate non-stationary Hawkes process with branching ratio "
            f"rho={params.branching_ratio:.4f} >= 1.0"
        )
    rng = np.random.default_rng(seed)
    mu, alpha, beta = params.mu, params.alpha, params.beta

    t = 0.0
    r_post = 0.0  # 当前时刻 t 处 R(t+)
    timestamps: list[float] = []
    sizes: list[float] = []

    while t < horizon and len(timestamps) < max_events:
        lam_bar = mu + alpha * r_post
        if lam_bar <= 0.0:
            break
        dt = float(rng.exponential(1.0 / lam_bar))
        t_cand = t + dt
        if t_cand >= horizon:
            break
        r_cand = r_post * _safe_exp_neg(beta * dt)
        lam_cand = mu + alpha * r_cand
        if float(rng.uniform(0.0, 1.0)) * lam_bar <= lam_cand:
            if size_sampler == "unit":
                size = 1.0
            else:
                size = float(rng.lognormal(mean=lognormal_mu, sigma=lognormal_sigma))
            g_val = params.mark_spec.evaluate(size)
            timestamps.append(t_cand)
            sizes.append(size)
            r_post = r_cand + g_val
        else:
            r_post = r_cand
        t = t_cand

    return timestamps, sizes


# ---------------------------------------------------------------------------
# 1B. 双变量标记 Hawkes 过程（买方/卖方自激励 + 互激励）
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class BivariateHawkesParams:
    """双变量标记 Hawkes 参数：维度 0 = Buy (+1)，维度 1 = Sell (-1)。"""

    mu: tuple[float, float]
    alpha: tuple[tuple[float, float], tuple[float, float]]
    beta: tuple[tuple[float, float], tuple[float, float]]
    mark_spec: MarkSpec = field(default_factory=MarkSpec)
    expected_marks: tuple[float, float] = (1.0, 1.0)

    def __post_init__(self) -> None:
        if len(self.mu) != 2:
            raise ValueError("mu must have length 2")
        for m in range(2):
            _validate_finite_positive(self.mu[m], f"mu[{m}]")
            _validate_finite_positive(self.expected_marks[m], f"expected_marks[{m}]")
            if len(self.alpha[m]) != 2 or len(self.beta[m]) != 2:
                raise ValueError("alpha and beta must be 2x2 tuples")
            for n in range(2):
                _validate_finite_nonnegative(self.alpha[m][n], f"alpha[{m}][{n}]")
                _validate_finite_positive(self.beta[m][n], f"beta[{m}][{n}]")

    @property
    def branching_matrix(self) -> np.ndarray:
        """2x2 分支矩阵 Gamma_{mn} = alpha_{mn} * E[g(V_n)] / beta_{mn}。"""
        mat = np.zeros((2, 2), dtype=np.float64)
        for m in range(2):
            for n in range(2):
                mat[m, n] = (self.alpha[m][n] * self.expected_marks[n]) / self.beta[m][n]
        return mat

    @property
    def spectral_radius(self) -> float:
        """2x2 非负分支矩阵的精确 Perron-Frobenius 谱半径 rho(Gamma)。"""
        g = self.branching_matrix
        trace = g[0, 0] + g[1, 1]
        diff = g[0, 0] - g[1, 1]
        disc = math.sqrt(max(0.0, diff * diff + 4.0 * g[0, 1] * g[1, 0]))
        return float(0.5 * (trace + disc))

    @property
    def is_stationary(self) -> bool:
        return self.spectral_radius < 1.0

    @property
    def regime(self) -> HawkesRegime:
        rho = self.spectral_radius
        if rho == 0.0:
            return HawkesRegime.POISSON
        if rho < 1.0:
            return HawkesRegime.SUBCRITICAL_STATIONARY
        return HawkesRegime.CRITICAL_OR_SUPERCRITICAL


@dataclass(frozen=True)
class BivariateIntensityStep:
    index: int
    timestamp: float
    side: int
    size: float
    mark: float
    lambda_buy_pre: float
    lambda_sell_pre: float
    lambda_buy_post: float
    lambda_sell_post: float
    total_endogenous_prob: float
    directional_imbalance_post: float  # (lam_buy_post - lam_sell_post) / (lam_buy_post + lam_sell_post)


@dataclass(frozen=True)
class BivariateHawkesReport:
    params: BivariateHawkesParams
    spectral_radius: float
    regime: HawkesRegime
    is_stationary: bool
    endogenous_fraction_spectral: float | None
    log_likelihood: float | None
    steps: tuple[BivariateIntensityStep, ...]
    time_rescaling_buy: TimeRescalingDiagnostic
    time_rescaling_sell: TimeRescalingDiagnostic
    reason_codes: tuple[GMath01ReasonCode, ...]
    production_weight: float = PRODUCTION_WEIGHT
    calibration_status: str = CALIBRATION_STATUS


def evaluate_bivariate_hawkes(
    events: Sequence[OrderFlowEvent],
    params: BivariateHawkesParams,
    t_start: float | None = None,
    t_end: float | None = None,
) -> BivariateHawkesReport:
    """O(N) 严格因果评估双变量（买/卖）标记 Hawkes 过程。"""
    n = len(events)
    timestamps = [e.timestamp for e in events]
    _validate_monotonic_timestamps(timestamps)

    reasons: list[GMath01ReasonCode] = [
        GMath01ReasonCode.UNCALIBRATED_MODEL_POSTERIOR,
        GMath01ReasonCode.COUNTERPARTY_IDENTITY_UNOBSERVABLE,
    ]
    if not params.is_stationary:
        reasons.append(GMath01ReasonCode.SUPERCRITICAL_HAWKES_WARNING)

    if n == 0:
        reasons.append(GMath01ReasonCode.EMPTY_EVENT_STREAM)
        empty_diag = compute_exp1_ks_diagnostic([])
        return BivariateHawkesReport(
            params=params,
            spectral_radius=params.spectral_radius,
            regime=params.regime,
            is_stationary=params.is_stationary,
            endogenous_fraction_spectral=params.spectral_radius if params.is_stationary else None,
            log_likelihood=None,
            steps=(),
            time_rescaling_buy=empty_diag,
            time_rescaling_sell=empty_diag,
            reason_codes=tuple(reasons),
        )

    t0 = timestamps[0] if t_start is None else float(t_start)
    t_max = timestamps[-1] if t_end is None else float(t_end)
    if t0 > timestamps[0]:
        raise ValueError(f"t_start ({t0}) cannot exceed first timestamp ({timestamps[0]})")
    if t_max < timestamps[-1]:
        raise ValueError(f"t_end ({t_max}) cannot be less than last timestamp ({timestamps[-1]})")

    # R[m][n]: 当前时刻（刚处理完上一事件后）维度 n 对维度 m 的核状态
    r_post = [[0.0, 0.0], [0.0, 0.0]]
    comp_accum = [0.0, 0.0]  # 自上次各自维度事件以来累积的补偿器增量
    taus_dim: list[list[float]] = [[], []]

    steps: list[BivariateIntensityStep] = []
    log_sum = 0.0
    comp_exc_total = 0.0
    t_prev = t0

    for i, ev in enumerate(events):
        ti = float(ev.timestamp)
        dt = ti - t_prev
        gi = params.mark_spec.evaluate(ev.size)

        # 精确推进 4 个核状态并累积两维补偿器增量
        r_pre = [[0.0, 0.0], [0.0, 0.0]]
        for m in range(2):
            comp_step = params.mu[m] * dt
            for col in range(2):
                decay = _safe_exp_neg(params.beta[m][col] * dt)
                r_pre[m][col] = r_post[m][col] * decay
                if r_post[m][col] > 0.0 and params.alpha[m][col] > 0.0:
                    comp_step += (
                        (params.alpha[m][col] / params.beta[m][col])
                        * r_post[m][col]
                        * (1.0 - decay)
                    )
            comp_accum[m] += comp_step

        lam_pre = [
            params.mu[0] + params.alpha[0][0] * r_pre[0][0] + params.alpha[0][1] * r_pre[0][1],
            params.mu[1] + params.alpha[1][0] * r_pre[1][0] + params.alpha[1][1] * r_pre[1][1],
        ]

        d = ev.dim
        if i > 0 or dt > 0.0:
            taus_dim[d].append(comp_accum[d])
        comp_accum[d] = 0.0

        log_sum += math.log(max(lam_pre[d], _EPS))

        # 施加事件跳跃到列 d
        r_post = [
            [r_pre[0][0], r_pre[0][1]],
            [r_pre[1][0], r_pre[1][1]],
        ]
        r_post[0][d] += gi
        r_post[1][d] += gi

        lam_post = [
            lam_pre[0] + params.alpha[0][d] * gi,
            lam_pre[1] + params.alpha[1][d] * gi,
        ]

        for m in range(2):
            comp_exc_total += (
                (params.alpha[m][d] / params.beta[m][d])
                * gi
                * (1.0 - _safe_exp_neg(params.beta[m][d] * (t_max - ti)))
            )

        mu_tot = params.mu[0] + params.mu[1]
        lam_tot_pre = lam_pre[0] + lam_pre[1]
        endo_prob = max(0.0, (lam_tot_pre - mu_tot) / lam_tot_pre) if lam_tot_pre > 0.0 else 0.0
        lam_tot_post = lam_post[0] + lam_post[1]
        imbalance = (lam_post[0] - lam_post[1]) / max(lam_tot_post, _EPS)

        steps.append(
            BivariateIntensityStep(
                index=i,
                timestamp=ti,
                side=ev.side,
                size=ev.size,
                mark=gi,
                lambda_buy_pre=lam_pre[0],
                lambda_sell_pre=lam_pre[1],
                lambda_buy_post=lam_post[0],
                lambda_sell_post=lam_post[1],
                total_endogenous_prob=endo_prob,
                directional_imbalance_post=imbalance,
            )
        )
        t_prev = ti

    duration = t_max - t0
    ll = log_sum - (params.mu[0] + params.mu[1]) * duration - comp_exc_total

    return BivariateHawkesReport(
        params=params,
        spectral_radius=params.spectral_radius,
        regime=params.regime,
        is_stationary=params.is_stationary,
        endogenous_fraction_spectral=params.spectral_radius if params.is_stationary else None,
        log_likelihood=float(ll),
        steps=tuple(steps),
        time_rescaling_buy=compute_exp1_ks_diagnostic(taus_dim[0]),
        time_rescaling_sell=compute_exp1_ks_diagnostic(taus_dim[1]),
        reason_codes=tuple(reasons),
    )


def simulate_bivariate_hawkes(
    params: BivariateHawkesParams,
    horizon: float,
    seed: int = 42,
    size_sampler: Literal["unit", "lognormal"] = "unit",
    lognormal_mu: float = 4.6,
    lognormal_sigma: float = 0.6,
    max_events: int = 200_000,
) -> list[OrderFlowEvent]:
    """双变量标记 Hawkes 的 Ogata 稀疏化合成仿真（仅允许平稳 rho(Gamma) < 1）。"""
    _validate_finite_positive(horizon, "horizon")
    if not params.is_stationary:
        raise ValueError(
            f"Refusing to simulate non-stationary bivariate Hawkes with spectral radius "
            f"rho={params.spectral_radius:.4f} >= 1.0"
        )
    rng = np.random.default_rng(seed)
    t = 0.0
    r_post = [[0.0, 0.0], [0.0, 0.0]]
    events: list[OrderFlowEvent] = []

    while t < horizon and len(events) < max_events:
        lam_bar_0 = params.mu[0] + params.alpha[0][0] * r_post[0][0] + params.alpha[0][1] * r_post[0][1]
        lam_bar_1 = params.mu[1] + params.alpha[1][0] * r_post[1][0] + params.alpha[1][1] * r_post[1][1]
        lam_bar = lam_bar_0 + lam_bar_1
        if lam_bar <= 0.0:
            break
        dt = float(rng.exponential(1.0 / lam_bar))
        t_cand = t + dt
        if t_cand >= horizon:
            break

        r_cand = [
            [
                r_post[0][0] * _safe_exp_neg(params.beta[0][0] * dt),
                r_post[0][1] * _safe_exp_neg(params.beta[0][1] * dt),
            ],
            [
                r_post[1][0] * _safe_exp_neg(params.beta[1][0] * dt),
                r_post[1][1] * _safe_exp_neg(params.beta[1][1] * dt),
            ],
        ]
        lam_0 = params.mu[0] + params.alpha[0][0] * r_cand[0][0] + params.alpha[0][1] * r_cand[0][1]
        lam_1 = params.mu[1] + params.alpha[1][0] * r_cand[1][0] + params.alpha[1][1] * r_cand[1][1]
        u = float(rng.uniform(0.0, 1.0)) * lam_bar

        if u <= lam_0 + lam_1:
            d = 0 if u <= lam_0 else 1
            side = 1 if d == 0 else -1
            size = (
                1.0
                if size_sampler == "unit"
                else float(rng.lognormal(mean=lognormal_mu, sigma=lognormal_sigma))
            )
            g_val = params.mark_spec.evaluate(size)
            events.append(OrderFlowEvent(timestamp=t_cand, side=side, size=size))
            r_cand[0][d] += g_val
            r_cand[1][d] += g_val
        r_post = r_cand
        t = t_cand

    return events


# ---------------------------------------------------------------------------
# 2. 严格因果的在线 Hawkes 强度爆发聚类（替代固定硬窗口）
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class BurstSegmentationConfig:
    """在线 Hawkes 强度爆发分割配置（带迟滞双阈值，满足严格因果前缀不变性）。"""

    enter_multiplier: float = 2.0  # lambda_post >= enter_multiplier * mu_total 进入爆发
    exit_multiplier: float = 1.25  # lambda_pre  <  exit_multiplier  * mu_total 退出爆发
    min_endogenous_prob_enter: float = 0.45  # 或 lambda_pre 内生概率 >= 阈值进入爆发

    def __post_init__(self) -> None:
        if not (math.isfinite(self.enter_multiplier) and self.enter_multiplier > 1.0):
            raise ValueError("enter_multiplier must be > 1.0")
        if not (math.isfinite(self.exit_multiplier) and 1.0 <= self.exit_multiplier <= self.enter_multiplier):
            raise ValueError("exit_multiplier must satisfy 1.0 <= exit_multiplier <= enter_multiplier")
        if not (0.0 < self.min_endogenous_prob_enter < 1.0):
            raise ValueError("min_endogenous_prob_enter must be in (0, 1)")


@dataclass(frozen=True)
class CausalBurstAssignment:
    index: int
    timestamp: float
    in_burst: bool
    burst_id: int | None
    lambda_pre_ratio: float
    lambda_post_ratio: float
    endogenous_prob: float


def segment_bursts_online_hawkes(
    bivariate_report: BivariateHawkesReport,
    config: BurstSegmentationConfig = BurstSegmentationConfig(),
) -> tuple[CausalBurstAssignment, ...]:
    """基于双变量 Hawkes 因果强度的在线爆发聚类。

    严格因果前缀不变性：第 i 个事件的 burst_id 与 in_burst 仅取决于事件 0..i，
    追加任意未来事件绝不修改历史分配。
    """
    mu_total = bivariate_report.params.mu[0] + bivariate_report.params.mu[1]
    assignments: list[CausalBurstAssignment] = []
    active_burst_id: int | None = None
    next_burst_id = 1

    for step in bivariate_report.steps:
        lam_pre_tot = step.lambda_buy_pre + step.lambda_sell_pre
        lam_post_tot = step.lambda_buy_post + step.lambda_sell_post
        pre_ratio = lam_pre_tot / mu_total
        post_ratio = lam_post_tot / mu_total

        if active_burst_id is not None:
            if pre_ratio >= config.exit_multiplier:
                burst_id = active_burst_id
                in_burst = True
            else:
                # 当前事件到来前强度已回落至基线附近，关闭旧爆发，再判断本事件是否触发新爆发
                active_burst_id = None
                if (
                    post_ratio >= config.enter_multiplier
                    or step.total_endogenous_prob >= config.min_endogenous_prob_enter
                ):
                    active_burst_id = next_burst_id
                    next_burst_id += 1
                    burst_id = active_burst_id
                    in_burst = True
                else:
                    burst_id = None
                    in_burst = False
        else:
            if (
                post_ratio >= config.enter_multiplier
                or step.total_endogenous_prob >= config.min_endogenous_prob_enter
            ):
                active_burst_id = next_burst_id
                next_burst_id += 1
                burst_id = active_burst_id
                in_burst = True
            else:
                burst_id = None
                in_burst = False

        assignments.append(
            CausalBurstAssignment(
                index=step.index,
                timestamp=step.timestamp,
                in_burst=in_burst,
                burst_id=burst_id,
                lambda_pre_ratio=pre_ratio,
                lambda_post_ratio=post_ratio,
                endogenous_prob=step.total_endogenous_prob,
            )
        )

    return tuple(assignments)


def naive_fixed_window_cluster(
    timestamps: Sequence[float],
    window_sec: float = 0.1,
) -> tuple[int, ...]:
    """基准对照：传统固定硬窗口聚类（仅用于演示边界分裂缺陷，不推荐用于机构流）。"""
    _validate_finite_positive(window_sec, "window_sec")
    _validate_monotonic_timestamps(timestamps)
    if not timestamps:
        return ()
    cluster_ids = [1]
    cid = 1
    for i in range(1, len(timestamps)):
        if timestamps[i] - timestamps[i - 1] > window_sec:
            cid += 1
        cluster_ids.append(cid)
    return tuple(cluster_ids)


# ---------------------------------------------------------------------------
# 3. 严格因果序贯贝叶斯机构行为推断
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class BayesianFilterConfig:
    """序贯贝叶斯滤波器配置（默认先验偏保守，给 NOISE_RETAIL 较高权重）。"""

    prior: tuple[float, float, float, float] = (0.15, 0.15, 0.20, 0.50)
    # 对应顺序：(ACCUMULATION_BUY, DISTRIBUTION_SELL, HEDGE_OR_SPREAD, NOISE_RETAIL)
    prior_reversion_rate: float = 0.05  # 静默期向先验回归速率 gamma (1/s)
    burst_weight: float = 1.6
    direction_weight: float = 1.8
    size_weight: float = 0.6
    aggressor_weight: float = 1.2
    oi_weight: float = 0.9
    multi_leg_hedge_boost: float = 1.2
    effective_sample_cap: float = 25.0  # 用于 Beta 可信区间的保守有效样本量上限

    def __post_init__(self) -> None:
        if len(self.prior) != 4:
            raise ValueError("prior must have 4 probabilities")
        if any((not math.isfinite(p) or p <= 0.0) for p in self.prior):
            raise ValueError("all prior probabilities must be finite and > 0")
        if abs(sum(self.prior) - 1.0) > 1e-6:
            raise ValueError(f"prior must sum to 1.0, got {sum(self.prior)}")
        _validate_finite_nonnegative(self.prior_reversion_rate, "prior_reversion_rate")
        _validate_finite_positive(self.effective_sample_cap, "effective_sample_cap")


_STATE_ORDER: tuple[InstitutionalState, ...] = (
    InstitutionalState.ACCUMULATION_BUY,
    InstitutionalState.DISTRIBUTION_SELL,
    InstitutionalState.HEDGE_OR_SPREAD,
    InstitutionalState.NOISE_RETAIL,
)


def _shannon_entropy_bits(probs: np.ndarray) -> float:
    h = 0.0
    for p in probs:
        if p > _EPS:
            h -= float(p) * math.log2(float(p))
    return float(max(0.0, h))


def _beta_normal_ci95(p: float, n_eff: float) -> tuple[float, float]:
    """基于 Beta(alpha, beta) 后验矩的 95% 可信区间（截断于 [0, 1]）。"""
    alpha = max(p * n_eff, _EPS)
    beta = max((1.0 - p) * n_eff, _EPS)
    mean = alpha / (alpha + beta)
    var = (alpha * beta) / (((alpha + beta) ** 2) * (alpha + beta + 1.0))
    half = 1.959963984540054 * math.sqrt(max(var, 0.0))
    return (float(max(0.0, mean - half)), float(min(1.0, mean + half)))


@dataclass(frozen=True)
class BayesianFlowPosterior:
    index: int
    timestamp: float
    posterior: dict[InstitutionalState, float]
    credible_intervals_95: dict[InstitutionalState, tuple[float, float]]
    bayes_factor_institutional_vs_noise: float
    bayes_factor_buy_vs_sell: float
    shannon_entropy_bits: float
    observation_summary: dict[str, Any]
    reason_codes: tuple[GMath01ReasonCode, ...]
    posterior_tag: str = POSTERIOR_TAG
    calibration_status: str = CALIBRATION_STATUS
    production_weight: float = PRODUCTION_WEIGHT


def run_sequential_bayesian_inference(
    events: Sequence[OrderFlowEvent],
    bivariate_report: BivariateHawkesReport,
    config: BayesianFilterConfig = BayesianFilterConfig(),
) -> tuple[BayesianFlowPosterior, ...]:
    """严格因果的序贯贝叶斯机构流推断。

    特征门控原则：
      - quote_valid == False 或 aggressor_score is None -> 报价似然严格为均匀分布（零信息注入）。
      - O04 oi_open 区间缺失或宽泛（覆盖 [0, 1] 或横跨 0.5 且宽度 > 0.5）-> OI 似然严格为均匀分布。
      - 任何输出均强制携带 UNCALIBRATED_MODEL_POSTERIOR 与 COUNTERPARTY_IDENTITY_UNOBSERVABLE。
    """
    if len(events) != len(bivariate_report.steps):
        raise ValueError("events length must match bivariate_report.steps length")
    if not events:
        return ()

    prior = np.asarray(config.prior, dtype=np.float64)
    p_cur = prior.copy()
    n_eff = 2.0  # 初始低有效样本量，反映高先验不确定性
    results: list[BayesianFlowPosterior] = []

    prior_inst_odds = float((prior[0] + prior[1] + prior[2]) / prior[3])
    prior_bs_odds = float(prior[0] / prior[1])

    for i, (ev, step) in enumerate(zip(events, bivariate_report.steps)):
        reasons: list[GMath01ReasonCode] = [
            GMath01ReasonCode.UNCALIBRATED_MODEL_POSTERIOR,
            GMath01ReasonCode.COUNTERPARTY_IDENTITY_UNOBSERVABLE,
        ]
        if not bivariate_report.is_stationary:
            reasons.append(GMath01ReasonCode.SUPERCRITICAL_HAWKES_WARNING)

        # 1. 连续时间马尔可夫向先验回归（严格因果）
        if i > 0:
            dt = ev.timestamp - events[i - 1].timestamp
            retain = _safe_exp_neg(config.prior_reversion_rate * dt)
            p_pred = retain * p_cur + (1.0 - retain) * prior
            n_eff = 2.0 + retain * (n_eff - 2.0)
        else:
            p_pred = prior.copy()

        # 2. 对数似然构造 [BUY, SELL, HEDGE, NOISE]
        log_lik = np.zeros(4, dtype=np.float64)

        # (a) Hawkes 爆发内生概率 + 买卖强度失衡
        endo = step.total_endogenous_prob  # [0, 1)
        imb = step.directional_imbalance_post  # [-1, +1]
        abs_imb = abs(imb)

        # 高内生爆发推高机构三类状态，低内生偏向 NOISE_RETAIL
        burst_signal = endo - 0.35
        log_lik[0] += config.burst_weight * burst_signal
        log_lik[1] += config.burst_weight * burst_signal
        log_lik[2] += config.burst_weight * burst_signal
        log_lik[3] -= config.burst_weight * burst_signal

        # 方向失衡：单边强失衡推高 BUY 或 SELL，双边均衡推高 HEDGE_OR_SPREAD
        log_lik[0] += config.direction_weight * imb
        log_lik[1] -= config.direction_weight * imb
        log_lik[2] += config.direction_weight * (0.4 - abs_imb)

        # (b) 成交量标记似然（相对于单位标记 g=1 的超额 log 标记）
        excess_mark = math.log(max(step.mark, 1.0))
        log_lik[0] += config.size_weight * excess_mark
        log_lik[1] += config.size_weight * excess_mark
        log_lik[2] += config.size_weight * excess_mark
        log_lik[3] -= config.size_weight * excess_mark

        # (c) 多腿组合候选标志（来自 O02 只读信号）
        if ev.is_multi_leg_candidate:
            log_lik[2] += config.multi_leg_hedge_boost
            reasons.append(GMath01ReasonCode.MULTI_LEG_CANDIDATE_PRIOR_SHIFT)

        # (d) 报价主动性似然（严格门控）
        if ev.quote_valid and ev.aggressor_score is not None:
            agg = ev.aggressor_score
            log_lik[0] += config.aggressor_weight * agg
            log_lik[1] -= config.aggressor_weight * agg
            log_lik[2] += config.aggressor_weight * (0.25 - 0.5 * abs(agg))
        else:
            reasons.append(GMath01ReasonCode.QUOTE_GATED_UNINFORMATIVE)

        # (e) O04 ΔOI 可行区间似然（严格保守，仅在区间紧致且明确偏向开/平时生效）
        if ev.oi_open_min_frac is not None and ev.oi_open_max_frac is not None:
            lo = ev.oi_open_min_frac
            hi = ev.oi_open_max_frac
            width = hi - lo
            if lo >= 0.5:
                # 可行区间完全处于高新开仓域：增强方向性建仓/派发相对噪声的似然
                strength = (lo - 0.5) * 2.0
                log_lik[0] += config.oi_weight * strength
                log_lik[1] += config.oi_weight * strength
                log_lik[3] -= config.oi_weight * 0.5 * strength
                reasons.append(GMath01ReasonCode.OI_INTERVAL_APPLIED)
            elif hi <= 0.25:
                # 可行区间完全处于低开仓/平仓换手域：增强对冲/平仓或噪声似然
                strength = (0.25 - hi) * 4.0
                log_lik[2] += config.oi_weight * 0.6 * strength
                reasons.append(GMath01ReasonCode.OI_INTERVAL_APPLIED)
            else:
                # 区间宽泛或跨边界：严格保持均匀似然（零虚假确定性）
                _ = width
                reasons.append(GMath01ReasonCode.OI_INTERVAL_AMBIGUOUS_UNINFORMATIVE)

        # 3. Log-sum-exp 精确归一化
        log_post_unnorm = np.log(np.clip(p_pred, _EPS, 1.0)) + log_lik
        max_lp = float(np.max(log_post_unnorm))
        w = np.exp(np.clip(log_post_unnorm - max_lp, -_EXP_CLIP_MAX, 0.0))
        p_cur = w / float(np.sum(w))
        n_eff = min(config.effective_sample_cap, n_eff + 1.0)

        post_dict = {_STATE_ORDER[k]: float(p_cur[k]) for k in range(4)}
        ci_dict = {_STATE_ORDER[k]: _beta_normal_ci95(float(p_cur[k]), n_eff) for k in range(4)}

        inst_prob = float(p_cur[0] + p_cur[1] + p_cur[2])
        noise_prob = max(float(p_cur[3]), _EPS)
        bf_inst_noise = (inst_prob / noise_prob) / max(prior_inst_odds, _EPS)
        bf_buy_sell = (float(p_cur[0]) / max(float(p_cur[1]), _EPS)) / max(prior_bs_odds, _EPS)

        obs_summary = {
            "timestamp": ev.timestamp,
            "side": ev.side,
            "size": ev.size,
            "mark": step.mark,
            "quote_valid": ev.quote_valid,
            "aggressor_score": ev.aggressor_score,
            "oi_open_interval": (
                (ev.oi_open_min_frac, ev.oi_open_max_frac)
                if ev.oi_open_min_frac is not None
                else None
            ),
            "is_multi_leg_candidate": ev.is_multi_leg_candidate,
            "hawkes_endogenous_prob": endo,
            "hawkes_directional_imbalance": imb,
        }

        results.append(
            BayesianFlowPosterior(
                index=i,
                timestamp=ev.timestamp,
                posterior=post_dict,
                credible_intervals_95=ci_dict,
                bayes_factor_institutional_vs_noise=float(bf_inst_noise),
                bayes_factor_buy_vs_sell=float(bf_buy_sell),
                shannon_entropy_bits=_shannon_entropy_bits(p_cur),
                observation_summary=obs_summary,
                reason_codes=tuple(dict.fromkeys(reasons)),
            )
        )

    return tuple(results)


# ---------------------------------------------------------------------------
# 4. 端到端 G-MATH01 机构资金流研究流水线
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class InstitutionalFlowPipelineResult:
    bivariate_hawkes: BivariateHawkesReport
    burst_assignments: tuple[CausalBurstAssignment, ...]
    bayesian_posteriors: tuple[BayesianFlowPosterior, ...]
    burst_count: int
    burst_event_fraction: float
    production_weight: float = PRODUCTION_WEIGHT
    calibration_status: str = CALIBRATION_STATUS
    posterior_tag: str = POSTERIOR_TAG


def analyze_institutional_flow(
    events: Sequence[OrderFlowEvent],
    hawkes_params: BivariateHawkesParams,
    burst_config: BurstSegmentationConfig = BurstSegmentationConfig(),
    bayes_config: BayesianFilterConfig = BayesianFilterConfig(),
    t_start: float | None = None,
    t_end: float | None = None,
) -> InstitutionalFlowPipelineResult:
    """运行完整的 G-MATH01 严格因果研究流水线（研究权重 0.0）。"""
    biv = evaluate_bivariate_hawkes(events, hawkes_params, t_start=t_start, t_end=t_end)
    bursts = segment_bursts_online_hawkes(biv, burst_config)
    posteriors = run_sequential_bayesian_inference(events, biv, bayes_config)

    burst_ids = {b.burst_id for b in bursts if b.burst_id is not None}
    n_burst_events = sum(1 for b in bursts if b.in_burst)
    frac = (n_burst_events / len(bursts)) if bursts else 0.0

    return InstitutionalFlowPipelineResult(
        bivariate_hawkes=biv,
        burst_assignments=bursts,
        bayesian_posteriors=posteriors,
        burst_count=len(burst_ids),
        burst_event_fraction=float(frac),
    )
