"""SQRC V3.1 G-MATH01 V0.2: 机构资金数学研究模块（静态复审整改版，PRODUCTION_WEIGHT = 0.0）。

所属框架：SQRC V3.1 数学升级任务（遵循 SQRC V3.0 统一框架，不修改主框架与已封存 O02/O03/O04）。
V0.2 整改摘要（逐条响应 Issue #283 ChatGPT 静态复审意见 comment 8069625662）：
  1. 启发式状态分数 / 伪后验重构：手工加权对数打分非规范化观测似然模型，明确重命名为
     heuristic_state_score / pseudo_posterior，标记 MODEL_TYPE = "HEURISTIC_STATE_FILTER_PSEUDO_POSTERIOR"。
  2. 删除 _beta_normal_ci95 与“95% 可信区间”声称，替换为显式标注 NOT_A_PROBABILITY_CREDIBLE_INTERVAL
     的未校准启发式范围（uncalibrated_heuristic_band）与香农熵。
  3. 修正动态先验回归下的赔率比称谓：删除 Bayes factor 声称，改称 pseudo_odds_ratio_vs_baseline_*
     与单步启发式得分比 step_score_ratio_buy_vs_sell。
  4. 增加事件/OI 的 event_time 与 available_at PIT（Point-in-Time）对齐检查，阻断日终 OI 盘中泄漏；
     quote_valid=False 或未知方向成交按 UNKNOWN（effective_side=0）处理，不再注入虚假 ±1 方向激励。
  5. 双变量内生比例改用精确稳态强度 bar_lambda = (I - Gamma)^(-1) mu 与
     bar_lambda_endo = Gamma (I - Gamma)^(-1) mu，谱半径 rho(Gamma) 仅用于平稳性判定。
  6. 强制 expected_mark / expected_marks 与实际 MarkSpec 变换一致（提供经验均值与 LogNormal
     Gauss-Hermite 数值期望计算），禁止非 unit 标记静默默认 1.0。
  7. 明确同时戳（dt == 0）确定性处理策略：默认 simultaneous_mode="batch"（置换不变批处理），
     并显式支持 "ordered"（要求上游按交易所序号预排序）。
  8. 补齐非有限参数/边界校验、空窗口精确闭式似然 -mu*T、PIT 对齐与各类反例/负例测试。

纪律声明：
  - PRODUCTION_WEIGHT = 0.0，CALIBRATION_STATUS = "UNCALIBRATED"，RESEARCH_ONLY = True
  - 公开逐笔成交无法确认真实对手盘身份，严禁将伪后验解读为已确认机构身份或校准概率。
  - 禁止未来数据泄漏（严格因果前缀不变性 + PIT available_at 门控）。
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
MODULE_VERSION: str = "0.2.0-research"
FRAMEWORK_REF: str = "SQRC-V3.1 (compatible with SQRC-V3.0)"
PRODUCTION_WEIGHT: float = 0.0
CALIBRATION_STATUS: str = "UNCALIBRATED"
RESEARCH_ONLY: bool = True
MODEL_TYPE: str = "HEURISTIC_STATE_FILTER_PSEUDO_POSTERIOR"
POSTERIOR_TAG: str = "UNCALIBRATED_HEURISTIC_PSEUDO_POSTERIOR"
UNCERTAINTY_BAND_WARNING: str = "NOT_A_PROBABILITY_CREDIBLE_INTERVAL"

_EXP_CLIP_MAX: float = 700.0
_EPS: float = 1e-12


def _safe_exp_neg(x: float) -> float:
    """安全计算 exp(-x)，对 x >= 0 防止下溢或异常输入溢出。"""
    if not math.isfinite(x) or x < 0.0:
        raise ValueError(f"Decay exponent must be finite and non-negative, got {x}")
    if x > _EXP_CLIP_MAX:
        return 0.0
    return math.exp(-x)


def _validate_finite(value: float, name: str) -> None:
    if not isinstance(value, (int, float, np.floating, np.integer)) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be finite, got {value}")


def _validate_finite_positive(value: float, name: str) -> None:
    if not isinstance(value, (int, float, np.floating, np.integer)) or not math.isfinite(float(value)) or float(value) <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value}")


def _validate_finite_nonnegative(value: float, name: str) -> None:
    if not isinstance(value, (int, float, np.floating, np.integer)) or not math.isfinite(float(value)) or float(value) < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value}")


# ---------------------------------------------------------------------------
# 枚举与观测数据结构（严格分离观测、PIT 元数据与启发式推断）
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
    UNCALIBRATED_HEURISTIC_PSEUDO_POSTERIOR = "UNCALIBRATED_HEURISTIC_PSEUDO_POSTERIOR"
    NOT_A_PROBABILITY_CREDIBLE_INTERVAL = "NOT_A_PROBABILITY_CREDIBLE_INTERVAL"
    COUNTERPARTY_IDENTITY_UNOBSERVABLE = "COUNTERPARTY_IDENTITY_UNOBSERVABLE"
    QUOTE_GATED_UNINFORMATIVE = "QUOTE_GATED_UNINFORMATIVE"
    UNKNOWN_SIDE_EXCLUDED_FROM_DIRECTIONAL_HAWKES = "UNKNOWN_SIDE_EXCLUDED_FROM_DIRECTIONAL_HAWKES"
    OI_INTERVAL_AMBIGUOUS_UNINFORMATIVE = "OI_INTERVAL_AMBIGUOUS_UNINFORMATIVE"
    OI_INTERVAL_APPLIED = "OI_INTERVAL_APPLIED"
    OI_PIT_FUTURE_LEAK_BLOCKED = "OI_PIT_FUTURE_LEAK_BLOCKED"
    OI_MISSING_AVAILABLE_AT_BLOCKED = "OI_MISSING_AVAILABLE_AT_BLOCKED"
    MULTI_LEG_CANDIDATE_SCORE_SHIFT = "MULTI_LEG_CANDIDATE_SCORE_SHIFT"
    SUPERCRITICAL_HAWKES_WARNING = "SUPERCRITICAL_HAWKES_WARNING"
    EMPTY_EVENT_STREAM = "EMPTY_EVENT_STREAM"
    SIMULTANEOUS_TIMESTAMPS_BATCHED = "SIMULTANEOUS_TIMESTAMPS_BATCHED"
    MARK_EXPECTATION_MISMATCH_WARNING = "MARK_EXPECTATION_MISMATCH_WARNING"


@dataclass(frozen=True)
class MarkSpec:
    """成交量标记函数 g(v) 规范（带数值上界保护与一致期望计算）。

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
        if self.mode == "unit" and self.max_mark < 1.0:
            raise ValueError(f"max_mark must be >= 1.0 for unit mark mode, got {self.max_mark}")
        if self.mode == "log" and self.max_mark <= 1.0 and self.kappa > 0.0:
            raise ValueError(f"max_mark must be > 1.0 for log mark mode with kappa > 0, got {self.max_mark}")

    def evaluate(self, size: float) -> float:
        _validate_finite_positive(size, "size")
        if self.mode == "unit":
            val = 1.0
        elif self.mode == "log":
            val = 1.0 + self.kappa * math.log1p(float(size) / self.scale)
        else:
            ratio = float(size) / self.scale
            if self.gamma == 0.0:
                val = 1.0
            else:
                log_val = self.gamma * math.log(max(ratio, _EPS))
                if log_val > math.log(self.max_mark):
                    val = self.max_mark
                else:
                    val = math.exp(log_val)
        return float(min(max(val, _EPS), self.max_mark))

    def empirical_expected_mark(self, sizes: Sequence[float]) -> float:
        """基于给定样本成交量计算一致的经验标记均值 E_hat[g(V)]。"""
        if not sizes:
            raise ValueError("sizes must be non-empty to compute empirical_expected_mark")
        vals = [self.evaluate(float(s)) for s in sizes]
        return float(np.mean(vals))

    def expected_mark_lognormal(
        self,
        lognormal_mu: float,
        lognormal_sigma: float,
        n_quad: int = 64,
    ) -> float:
        """使用 Gauss-Hermite 数值积分精确计算 V ~ LogNormal(mu, sigma^2) 下的 E[g(V)]。"""
        _validate_finite(lognormal_mu, "lognormal_mu")
        _validate_finite_nonnegative(lognormal_sigma, "lognormal_sigma")
        if n_quad < 4:
            raise ValueError(f"n_quad must be >= 4, got {n_quad}")
        if self.mode == "unit":
            return 1.0
        if lognormal_sigma == 0.0:
            return self.evaluate(math.exp(lognormal_mu))
        xs, ws = np.polynomial.hermite.hermgauss(n_quad)
        # V = exp(mu + sqrt(2) * sigma * x), weight = w / sqrt(pi)
        total = 0.0
        inv_sqrt_pi = 1.0 / math.sqrt(math.pi)
        sqrt2 = math.sqrt(2.0)
        for x, w in zip(xs, ws):
            exponent = lognormal_mu + sqrt2 * lognormal_sigma * float(x)
            if exponent > _EXP_CLIP_MAX:
                g_val = self.max_mark
            elif exponent < -_EXP_CLIP_MAX:
                g_val = self.evaluate(math.exp(-_EXP_CLIP_MAX))
            else:
                g_val = self.evaluate(math.exp(exponent))
            total += float(w) * inv_sqrt_pi * g_val
        return float(total)

    def validate_expected_mark(self, expected_mark: float, name: str = "expected_mark") -> None:
        """校验 expected_mark 与 MarkSpec 变换值域的数学一致性。"""
        _validate_finite_positive(expected_mark, name)
        if expected_mark > self.max_mark + 1e-9:
            raise ValueError(
                f"{name} ({expected_mark}) exceeds mark_spec.max_mark ({self.max_mark})"
            )
        if self.mode == "unit":
            if abs(expected_mark - 1.0) > 1e-9:
                raise ValueError(
                    f"For unit MarkSpec, {name} must equal 1.0, got {expected_mark}"
                )
        elif self.mode == "log" and self.kappa > 0.0:
            if expected_mark <= 1.0:
                raise ValueError(
                    f"For log MarkSpec with kappa={self.kappa} > 0, g(v) > 1 for all v > 0; "
                    f"{name} must be > 1.0 (got {expected_mark}). Use MarkSpec.empirical_expected_mark "
                    f"or MarkSpec.expected_mark_lognormal."
                )


@dataclass(frozen=True)
class OrderFlowEvent:
    """单笔逐笔成交观测输入（含 PIT 时间戳与未知方向保护，不含推断结果）。

    字段说明：
      - timestamp: 成交事件时间（兼容 V0.1，亦为 event_time 默认值）。
      - side: 原始主动方向，+1=买方主动，-1=卖方主动，0 或 None=未知方向。
      - quote_valid: 报价是否有效；当 quote_valid=False 时，effective_side 强制降级为 0（UNKNOWN），
        严禁以虚假 ±1 方向驱动双变量买/卖 Hawkes 激励。
      - event_time: 显式事件发生时间（若 None 默认等于 timestamp）。
      - available_at: 该逐笔记录可观测时间（若 None 默认等于 event_time；必须 >= event_time）。
      - oi_open_min_frac / oi_open_max_frac: 上游 O04 只读可行开仓占比区间 [0, 1]。
      - oi_available_at: OI 区间实际可观测时间（PIT 门控）。例如日终 OI 往往在盘后或次日早盘才可得；
        若提供 OI 区间但 oi_available_at > as_of（或缺失），在盘中严格阻断以防未来数据泄漏。
    """

    timestamp: float
    side: int | None  # +1 = buy, -1 = sell, 0 or None = unknown
    size: float
    aggressor_score: float | None = None  # [-1, +1], None if unavailable
    quote_valid: bool = True
    oi_open_min_frac: float | None = None
    oi_open_max_frac: float | None = None
    is_multi_leg_candidate: bool = False
    event_time: float | None = None
    available_at: float | None = None
    oi_available_at: float | None = None

    def __post_init__(self) -> None:
        _validate_finite(self.timestamp, "timestamp")
        if self.side not in (-1, 0, 1, None):
            raise ValueError(f"side must be +1 (buy), -1 (sell), 0, or None (unknown), got {self.side}")
        _validate_finite_positive(self.size, "size")
        if self.aggressor_score is not None:
            _validate_finite(self.aggressor_score, "aggressor_score")
            if not (-1.0 <= self.aggressor_score <= 1.0):
                raise ValueError(
                    f"aggressor_score must be in [-1.0, 1.0], got {self.aggressor_score}"
                )
        if (self.oi_open_min_frac is None) != (self.oi_open_max_frac is None):
            raise ValueError("oi_open_min_frac and oi_open_max_frac must both be set or both None")
        if self.oi_open_min_frac is not None and self.oi_open_max_frac is not None:
            _validate_finite(self.oi_open_min_frac, "oi_open_min_frac")
            _validate_finite(self.oi_open_max_frac, "oi_open_max_frac")
            if (
                self.oi_open_min_frac < 0.0
                or self.oi_open_max_frac > 1.0
                or self.oi_open_min_frac > self.oi_open_max_frac
            ):
                raise ValueError(
                    f"Invalid O04 OI open fraction interval: "
                    f"[{self.oi_open_min_frac}, {self.oi_open_max_frac}]"
                )
        if self.event_time is not None:
            _validate_finite(self.event_time, "event_time")
        eff_event_time = self.timestamp if self.event_time is None else self.event_time
        if self.available_at is not None:
            _validate_finite(self.available_at, "available_at")
            if self.available_at < eff_event_time:
                raise ValueError(
                    f"available_at ({self.available_at}) cannot precede event_time ({eff_event_time})"
                )
        if self.oi_available_at is not None:
            _validate_finite(self.oi_available_at, "oi_available_at")

    @property
    def resolved_event_time(self) -> float:
        return float(self.timestamp if self.event_time is None else self.event_time)

    @property
    def resolved_available_at(self) -> float:
        return float(self.resolved_event_time if self.available_at is None else self.available_at)

    @property
    def effective_side(self) -> Literal[1, -1, 0]:
        """考虑 quote_valid 后的有效方向：quote_valid=False 或 side in (0, None) 强制返回 0（UNKNOWN）。"""
        if not self.quote_valid or self.side in (0, None):
            return 0
        return 1 if self.side == 1 else -1

    @property
    def dim(self) -> int | None:
        """双变量方向通道索引：0=Buy, 1=Sell, None=UNKNOWN（不注入方向性 Hawkes 激励）。"""
        es = self.effective_side
        if es == 1:
            return 0
        if es == -1:
            return 1
        return None


def filter_events_pit(
    events: Sequence[OrderFlowEvent],
    as_of: float,
) -> tuple[OrderFlowEvent, ...]:
    """严格 PIT（Point-in-Time）过滤：仅保留 resolved_available_at <= as_of 的观测记录。"""
    _validate_finite(as_of, "as_of")
    return tuple(ev for ev in events if ev.resolved_available_at <= as_of)


def _validate_monotonic_timestamps(timestamps: Sequence[float]) -> None:
    """校验时间戳有限且单调非降（允许同时戳 dt == 0，严禁负时间差）。"""
    for i, t in enumerate(timestamps):
        _validate_finite(t, f"timestamps[{i}]")
        if i > 0 and float(t) < float(timestamps[i - 1]):
            raise ValueError(
                f"Non-monotonic timestamps at index {i}: {t} < {timestamps[i - 1]}"
            )


def _validate_window_bounds(
    t_start: float | None,
    t_end: float | None,
    timestamps: Sequence[float],
) -> tuple[float | None, float | None]:
    if t_start is not None:
        _validate_finite(t_start, "t_start")
    if t_end is not None:
        _validate_finite(t_end, "t_end")
    if t_start is not None and t_end is not None and float(t_end) < float(t_start):
        raise ValueError(f"t_end ({t_end}) cannot be less than t_start ({t_start})")
    if timestamps:
        t0 = float(timestamps[0]) if t_start is None else float(t_start)
        t_max = float(timestamps[-1]) if t_end is None else float(t_end)
        if t0 > float(timestamps[0]):
            raise ValueError(f"t_start ({t0}) cannot exceed first timestamp ({timestamps[0]})")
        if t_max < float(timestamps[-1]):
            raise ValueError(f"t_end ({t_max}) cannot be less than last timestamp ({timestamps[-1]})")
        return t0, t_max
    return (
        None if t_start is None else float(t_start),
        None if t_end is None else float(t_end),
    )


# ---------------------------------------------------------------------------
# 1A. 单变量标记 Hawkes 过程
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class UnivariateHawkesParams:
    mu: float
    alpha: float
    beta: float
    mark_spec: MarkSpec = field(default_factory=lambda: MarkSpec(mode="unit"))
    expected_mark: float | None = None

    def __post_init__(self) -> None:
        _validate_finite_positive(self.mu, "mu")
        _validate_finite_nonnegative(self.alpha, "alpha")
        _validate_finite_positive(self.beta, "beta")
        if self.expected_mark is None:
            if self.mark_spec.mode == "unit":
                object.__setattr__(self, "expected_mark", 1.0)
            else:
                raise ValueError(
                    f"Non-unit MarkSpec (mode={self.mark_spec.mode!r}) requires explicit expected_mark "
                    "consistent with the mark distribution (e.g., MarkSpec.empirical_expected_mark "
                    "or MarkSpec.expected_mark_lognormal)."
                )
        self.mark_spec.validate_expected_mark(float(self.expected_mark), "expected_mark")

    @property
    def resolved_expected_mark(self) -> float:
        return float(self.expected_mark if self.expected_mark is not None else 1.0)

    @property
    def branching_ratio(self) -> float:
        """有效分支比 rho = alpha * E[g(V)] / beta。"""
        return float((self.alpha * self.resolved_expected_mark) / self.beta)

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

    @property
    def stationary_intensity(self) -> float | None:
        """稳态平均强度 bar_lambda = mu / (1 - rho)（仅平稳 rho < 1 时定义）。"""
        if not self.is_stationary:
            return None
        return float(self.mu / (1.0 - self.branching_ratio))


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
    simultaneous_mode: Literal["batch", "ordered"]
    simultaneous_event_count: int
    endogenous_fraction_theoretical: float | None
    exogenous_fraction_theoretical: float | None
    mean_empirical_endogenous_prob: float | None
    empirical_mean_mark: float | None
    expected_mark_relative_mismatch: float | None
    log_likelihood: float | None
    steps: tuple[UnivariateIntensityStep, ...]
    time_rescaling: TimeRescalingDiagnostic
    reason_codes: tuple[GMath01ReasonCode, ...]
    production_weight: float = PRODUCTION_WEIGHT
    calibration_status: str = CALIBRATION_STATUS
    research_only: bool = RESEARCH_ONLY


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
    if not np.all(np.isfinite(arr)):
        raise ValueError("Time-rescaling residuals contain non-finite values")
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
    simultaneous_mode: Literal["batch", "ordered"] = "batch",
) -> UnivariateHawkesReport:
    """O(N) 严格因果评估单变量标记 Hawkes 过程（递归强度、闭式似然、时间重标度）。

    simultaneous_mode:
      - "batch"（默认）：同时戳事件构成一个批，共享批前左极限强度 lambda(t^-) 并一起更新 R(t^+)，
        对同时戳事件输入顺序严格置换不变。
      - "ordered"：按输入顺序逐笔递归更新（要求上游已按交易所撮合序号确定性排序）。
    空窗口闭式似然：若 timestamps 为空且显式提供 [t_start, t_end]，精确返回 ll = -mu * (t_end - t_start)。
    """
    if simultaneous_mode not in ("batch", "ordered"):
        raise ValueError(f"simultaneous_mode must be 'batch' or 'ordered', got {simultaneous_mode!r}")

    n = len(timestamps)
    if sizes is not None and len(sizes) != n:
        raise ValueError(f"timestamps length ({n}) != sizes length ({len(sizes)})")
    _validate_monotonic_timestamps(timestamps)
    t0, t_max = _validate_window_bounds(t_start, t_end, timestamps)

    reasons: list[GMath01ReasonCode] = [
        GMath01ReasonCode.UNCALIBRATED_HEURISTIC_PSEUDO_POSTERIOR,
        GMath01ReasonCode.COUNTERPARTY_IDENTITY_UNOBSERVABLE,
    ]
    if not params.is_stationary:
        reasons.append(GMath01ReasonCode.SUPERCRITICAL_HAWKES_WARNING)

    if n == 0:
        reasons.append(GMath01ReasonCode.EMPTY_EVENT_STREAM)
        empty_ll = (
            float(-params.mu * (t_max - t0))
            if (t0 is not None and t_max is not None)
            else None
        )
        return UnivariateHawkesReport(
            params=params,
            branching_ratio=params.branching_ratio,
            regime=params.regime,
            is_stationary=params.is_stationary,
            simultaneous_mode=simultaneous_mode,
            simultaneous_event_count=0,
            endogenous_fraction_theoretical=params.branching_ratio if params.is_stationary else None,
            exogenous_fraction_theoretical=(1.0 - params.branching_ratio) if params.is_stationary else None,
            mean_empirical_endogenous_prob=None,
            empirical_mean_mark=None,
            expected_mark_relative_mismatch=None,
            log_likelihood=empty_ll,
            steps=(),
            time_rescaling=compute_exp1_ks_diagnostic([]),
            reason_codes=tuple(reasons),
        )

    assert t0 is not None and t_max is not None
    mu, alpha, beta = params.mu, params.alpha, params.beta
    steps: list[UnivariateIntensityStep] = []
    taus: list[float] = []
    marks_all: list[float] = []

    log_sum_lambda = 0.0
    compensator_exc = 0.0
    simultaneous_count = 0

    if simultaneous_mode == "ordered":
        r_prev = 0.0
        g_prev = 0.0
        for i in range(n):
            ti = float(timestamps[i])
            si = 1.0 if sizes is None else float(sizes[i])
            gi = params.mark_spec.evaluate(si)
            marks_all.append(gi)

            if i == 0:
                r_cur = 0.0
                dt_first = ti - t0
                if dt_first > 0.0:
                    taus.append(mu * dt_first)
            else:
                dt = ti - float(timestamps[i - 1])
                if dt == 0.0:
                    simultaneous_count += 1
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
    else:
        # simultaneous_mode == "batch"：同时戳事件共享批前左极限强度并整体推进 R(t^+)
        r_post_prev = 0.0
        t_prev = t0
        i = 0
        while i < n:
            ti = float(timestamps[i])
            j = i + 1
            while j < n and float(timestamps[j]) == ti:
                j += 1
            batch_size = j - i
            if batch_size > 1:
                simultaneous_count += batch_size - 1

            dt = ti - t_prev
            decay = _safe_exp_neg(beta * dt)
            r_pre = decay * r_post_prev
            if i > 0 or dt > 0.0:
                tau_batch = mu * dt + (alpha / beta) * r_post_prev * (1.0 - decay)
                taus.append(tau_batch)

            lam_pre = mu + alpha * r_pre
            endo_prob = max(0.0, (lam_pre - mu) / lam_pre) if lam_pre > 0.0 else 0.0

            batch_sizes_val = [1.0 if sizes is None else float(sizes[k]) for k in range(i, j)]
            batch_marks = [params.mark_spec.evaluate(sv) for sv in batch_sizes_val]
            marks_all.extend(batch_marks)
            sum_g = float(sum(batch_marks))

            lam_post = lam_pre + alpha * sum_g
            log_sum_lambda += batch_size * math.log(max(lam_pre, _EPS))
            compensator_exc += (alpha / beta) * sum_g * (1.0 - _safe_exp_neg(beta * (t_max - ti)))

            for offset, k in enumerate(range(i, j)):
                steps.append(
                    UnivariateIntensityStep(
                        index=k,
                        timestamp=ti,
                        size=batch_sizes_val[offset],
                        mark=batch_marks[offset],
                        lambda_pre=lam_pre,
                        lambda_post=lam_post,
                        endogenous_prob=endo_prob,
                    )
                )

            r_post_prev = r_pre + sum_g
            t_prev = ti
            i = j

        if simultaneous_count > 0:
            reasons.append(GMath01ReasonCode.SIMULTANEOUS_TIMESTAMPS_BATCHED)

    duration = t_max - t0
    ll = log_sum_lambda - mu * duration - compensator_exc
    mean_endo = float(np.mean([s.endogenous_prob for s in steps]))
    emp_mark = float(np.mean(marks_all))
    rel_mismatch = abs(emp_mark - params.resolved_expected_mark) / max(params.resolved_expected_mark, _EPS)
    if n >= 20 and rel_mismatch > 0.25:
        reasons.append(GMath01ReasonCode.MARK_EXPECTATION_MISMATCH_WARNING)
    rho = params.branching_ratio

    return UnivariateHawkesReport(
        params=params,
        branching_ratio=rho,
        regime=params.regime,
        is_stationary=params.is_stationary,
        simultaneous_mode=simultaneous_mode,
        simultaneous_event_count=simultaneous_count,
        endogenous_fraction_theoretical=rho if params.is_stationary else None,
        exogenous_fraction_theoretical=(1.0 - rho) if params.is_stationary else None,
        mean_empirical_endogenous_prob=mean_endo,
        empirical_mean_mark=emp_mark,
        expected_mark_relative_mismatch=float(rel_mismatch),
        log_likelihood=float(ll),
        steps=tuple(steps),
        time_rescaling=compute_exp1_ks_diagnostic(taus),
        reason_codes=tuple(dict.fromkeys(reasons)),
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
    if size_sampler not in ("unit", "lognormal"):
        raise ValueError(f"size_sampler must be 'unit' or 'lognormal', got {size_sampler!r}")
    if not params.is_stationary:
        raise ValueError(
            f"Refusing to simulate non-stationary Hawkes process with branching ratio "
            f"rho={params.branching_ratio:.4f} >= 1.0"
        )
    rng = np.random.default_rng(seed)
    mu, alpha, beta = params.mu, params.alpha, params.beta

    t = 0.0
    r_post = 0.0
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
# 1B. 双变量标记 Hawkes 过程（买方/卖方自激励 + 互激励，精确稳态内生比例）
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class BivariateHawkesParams:
    """双变量标记 Hawkes 参数：维度 0 = Buy (+1)，维度 1 = Sell (-1)。"""

    mu: tuple[float, float]
    alpha: tuple[tuple[float, float], tuple[float, float]]
    beta: tuple[tuple[float, float], tuple[float, float]]
    mark_spec: MarkSpec = field(default_factory=lambda: MarkSpec(mode="unit"))
    expected_marks: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        if len(self.mu) != 2:
            raise ValueError("mu must have length 2")
        if len(self.alpha) != 2 or len(self.beta) != 2:
            raise ValueError("alpha and beta must be 2x2 tuples")
        if self.expected_marks is None:
            if self.mark_spec.mode == "unit":
                object.__setattr__(self, "expected_marks", (1.0, 1.0))
            else:
                raise ValueError(
                    f"Non-unit MarkSpec (mode={self.mark_spec.mode!r}) requires explicit expected_marks "
                    "consistent with the mark distribution."
                )
        assert self.expected_marks is not None
        if len(self.expected_marks) != 2:
            raise ValueError("expected_marks must have length 2")
        for m in range(2):
            _validate_finite_positive(self.mu[m], f"mu[{m}]")
            self.mark_spec.validate_expected_mark(float(self.expected_marks[m]), f"expected_marks[{m}]")
            if len(self.alpha[m]) != 2 or len(self.beta[m]) != 2:
                raise ValueError("alpha and beta must be 2x2 tuples")
            for n in range(2):
                _validate_finite_nonnegative(self.alpha[m][n], f"alpha[{m}][{n}]")
                _validate_finite_positive(self.beta[m][n], f"beta[{m}][{n}]")

    @property
    def resolved_expected_marks(self) -> tuple[float, float]:
        em = self.expected_marks if self.expected_marks is not None else (1.0, 1.0)
        return (float(em[0]), float(em[1]))

    @property
    def branching_matrix(self) -> np.ndarray:
        """2x2 分支矩阵 Gamma_{mn} = alpha_{mn} * E[g(V_n)] / beta_{mn}。"""
        em = self.resolved_expected_marks
        mat = np.zeros((2, 2), dtype=np.float64)
        for m in range(2):
            for n in range(2):
                mat[m, n] = (self.alpha[m][n] * em[n]) / self.beta[m][n]
        return mat

    @property
    def spectral_radius(self) -> float:
        """2x2 非负分支矩阵的精确 Perron-Frobenius 谱半径 rho(Gamma)（仅用于平稳性判定）。"""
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

    @property
    def stationary_intensity(self) -> tuple[float, float] | None:
        """精确稳态平均强度向量 bar_lambda = (I - Gamma)^(-1) mu（仅 rho(Gamma) < 1 时定义）。"""
        if not self.is_stationary:
            return None
        eye_minus_g = np.eye(2, dtype=np.float64) - self.branching_matrix
        mu_vec = np.asarray(self.mu, dtype=np.float64)
        lam_bar = np.linalg.solve(eye_minus_g, mu_vec)
        return (float(lam_bar[0]), float(lam_bar[1]))

    @property
    def stationary_endogenous_intensity(self) -> tuple[float, float] | None:
        """稳态内生强度向量 bar_lambda_endo = bar_lambda - mu = Gamma (I - Gamma)^(-1) mu。"""
        lam_bar = self.stationary_intensity
        if lam_bar is None:
            return None
        return (float(max(0.0, lam_bar[0] - self.mu[0])), float(max(0.0, lam_bar[1] - self.mu[1])))

    @property
    def endogenous_fraction_per_channel(self) -> tuple[float, float] | None:
        """各通道精确稳态内生事件比例 eta_i = bar_lambda_{endo,i} / bar_lambda_i。"""
        lam_bar = self.stationary_intensity
        lam_endo = self.stationary_endogenous_intensity
        if lam_bar is None or lam_endo is None:
            return None
        return (
            float(lam_endo[0] / max(lam_bar[0], _EPS)),
            float(lam_endo[1] / max(lam_bar[1], _EPS)),
        )

    @property
    def endogenous_fraction_total(self) -> float | None:
        """总稳态内生事件比例 eta_total = (1^T bar_lambda_endo) / (1^T bar_lambda)（一般不等于 rho(Gamma)）。"""
        lam_bar = self.stationary_intensity
        lam_endo = self.stationary_endogenous_intensity
        if lam_bar is None or lam_endo is None:
            return None
        tot_bar = lam_bar[0] + lam_bar[1]
        tot_endo = lam_endo[0] + lam_endo[1]
        return float(tot_endo / max(tot_bar, _EPS))


@dataclass(frozen=True)
class BivariateIntensityStep:
    index: int
    timestamp: float
    side_raw: int | None
    side_effective: Literal[1, -1, 0]  # 0 = UNKNOWN（未注入方向性 Hawkes 激励）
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
    simultaneous_mode: Literal["batch", "ordered"]
    simultaneous_event_count: int
    unknown_side_count: int
    side_uncertainty_ratio: float
    stationary_intensity: tuple[float, float] | None
    stationary_endogenous_intensity: tuple[float, float] | None
    endogenous_fraction_per_channel: tuple[float, float] | None
    endogenous_fraction_total: float | None
    empirical_mean_marks: tuple[float | None, float | None]
    log_likelihood: float | None
    steps: tuple[BivariateIntensityStep, ...]
    time_rescaling_buy: TimeRescalingDiagnostic
    time_rescaling_sell: TimeRescalingDiagnostic
    reason_codes: tuple[GMath01ReasonCode, ...]
    production_weight: float = PRODUCTION_WEIGHT
    calibration_status: str = CALIBRATION_STATUS
    research_only: bool = RESEARCH_ONLY


def evaluate_bivariate_hawkes(
    events: Sequence[OrderFlowEvent],
    params: BivariateHawkesParams,
    t_start: float | None = None,
    t_end: float | None = None,
    simultaneous_mode: Literal["batch", "ordered"] = "batch",
) -> BivariateHawkesReport:
    """O(N) 严格因果评估双变量（买/卖）标记 Hawkes 过程。

    重要整改语义：
      1. quote_valid=False 或 side in (0, None) 的事件 effective_side=0（UNKNOWN）：
         推进强度至当前时刻但不对买/卖方向通道注入虚假激励跳跃，同时统计 unknown_side_count。
      2. simultaneous_mode="batch"（默认）对同时戳事件保持严格置换不变性。
      3. 空窗口且给定 [t_start, t_end] 时返回精确闭式似然 -(mu_0 + mu_1) * (t_end - t_start)。
    """
    if simultaneous_mode not in ("batch", "ordered"):
        raise ValueError(f"simultaneous_mode must be 'batch' or 'ordered', got {simultaneous_mode!r}")

    n = len(events)
    timestamps = [e.timestamp for e in events]
    _validate_monotonic_timestamps(timestamps)
    t0, t_max = _validate_window_bounds(t_start, t_end, timestamps)

    reasons: list[GMath01ReasonCode] = [
        GMath01ReasonCode.UNCALIBRATED_HEURISTIC_PSEUDO_POSTERIOR,
        GMath01ReasonCode.COUNTERPARTY_IDENTITY_UNOBSERVABLE,
    ]
    if not params.is_stationary:
        reasons.append(GMath01ReasonCode.SUPERCRITICAL_HAWKES_WARNING)

    if n == 0:
        reasons.append(GMath01ReasonCode.EMPTY_EVENT_STREAM)
        empty_diag = compute_exp1_ks_diagnostic([])
        empty_ll = (
            float(-(params.mu[0] + params.mu[1]) * (t_max - t0))
            if (t0 is not None and t_max is not None)
            else None
        )
        return BivariateHawkesReport(
            params=params,
            spectral_radius=params.spectral_radius,
            regime=params.regime,
            is_stationary=params.is_stationary,
            simultaneous_mode=simultaneous_mode,
            simultaneous_event_count=0,
            unknown_side_count=0,
            side_uncertainty_ratio=0.0,
            stationary_intensity=params.stationary_intensity,
            stationary_endogenous_intensity=params.stationary_endogenous_intensity,
            endogenous_fraction_per_channel=params.endogenous_fraction_per_channel,
            endogenous_fraction_total=params.endogenous_fraction_total,
            empirical_mean_marks=(None, None),
            log_likelihood=empty_ll,
            steps=(),
            time_rescaling_buy=empty_diag,
            time_rescaling_sell=empty_diag,
            reason_codes=tuple(reasons),
        )

    assert t0 is not None and t_max is not None

    r_post = [[0.0, 0.0], [0.0, 0.0]]
    comp_accum = [0.0, 0.0]
    taus_dim: list[list[float]] = [[], []]
    marks_by_dim: list[list[float]] = [[], []]

    steps: list[BivariateIntensityStep] = []
    log_sum = 0.0
    comp_exc_total = 0.0
    t_prev = t0
    simultaneous_count = 0
    unknown_side_count = 0
    mu_tot = params.mu[0] + params.mu[1]

    if simultaneous_mode == "ordered":
        for i, ev in enumerate(events):
            ti = float(ev.timestamp)
            dt = ti - t_prev
            if i > 0 and dt == 0.0:
                simultaneous_count += 1
            gi = params.mark_spec.evaluate(ev.size)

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
            r_post = [
                [r_pre[0][0], r_pre[0][1]],
                [r_pre[1][0], r_pre[1][1]],
            ]

            if d is None:
                unknown_side_count += 1
                lam_post = [lam_pre[0], lam_pre[1]]
            else:
                marks_by_dim[d].append(gi)
                if i > 0 or dt > 0.0:
                    taus_dim[d].append(comp_accum[d])
                comp_accum[d] = 0.0
                log_sum += math.log(max(lam_pre[d], _EPS))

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

            lam_tot_pre = lam_pre[0] + lam_pre[1]
            endo_prob = max(0.0, (lam_tot_pre - mu_tot) / lam_tot_pre) if lam_tot_pre > 0.0 else 0.0
            lam_tot_post = lam_post[0] + lam_post[1]
            imbalance = (lam_post[0] - lam_post[1]) / max(lam_tot_post, _EPS)

            steps.append(
                BivariateIntensityStep(
                    index=i,
                    timestamp=ti,
                    side_raw=ev.side,
                    side_effective=ev.effective_side,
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
    else:
        # simultaneous_mode == "batch"：对同时戳批内所有事件共享批前左极限强度并聚合跳跃
        i = 0
        while i < n:
            ti = float(events[i].timestamp)
            j = i + 1
            while j < n and float(events[j].timestamp) == ti:
                j += 1
            batch_size = j - i
            if batch_size > 1:
                simultaneous_count += batch_size - 1

            dt = ti - t_prev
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

            batch_marks: list[float] = []
            jump_by_dim = [0.0, 0.0]
            count_by_dim = [0, 0]

            for k in range(i, j):
                ev = events[k]
                gi = params.mark_spec.evaluate(ev.size)
                batch_marks.append(gi)
                d = ev.dim
                if d is None:
                    unknown_side_count += 1
                else:
                    marks_by_dim[d].append(gi)
                    jump_by_dim[d] += gi
                    count_by_dim[d] += 1

            for d in (0, 1):
                if count_by_dim[d] > 0:
                    if i > 0 or dt > 0.0:
                        taus_dim[d].append(comp_accum[d])
                    comp_accum[d] = 0.0
                    log_sum += count_by_dim[d] * math.log(max(lam_pre[d], _EPS))
                    for m in range(2):
                        comp_exc_total += (
                            (params.alpha[m][d] / params.beta[m][d])
                            * jump_by_dim[d]
                            * (1.0 - _safe_exp_neg(params.beta[m][d] * (t_max - ti)))
                        )

            r_post = [
                [r_pre[0][0] + jump_by_dim[0], r_pre[0][1] + jump_by_dim[1]],
                [r_pre[1][0] + jump_by_dim[0], r_pre[1][1] + jump_by_dim[1]],
            ]
            lam_post = [
                lam_pre[0] + params.alpha[0][0] * jump_by_dim[0] + params.alpha[0][1] * jump_by_dim[1],
                lam_pre[1] + params.alpha[1][0] * jump_by_dim[0] + params.alpha[1][1] * jump_by_dim[1],
            ]

            lam_tot_pre = lam_pre[0] + lam_pre[1]
            endo_prob = max(0.0, (lam_tot_pre - mu_tot) / lam_tot_pre) if lam_tot_pre > 0.0 else 0.0
            lam_tot_post = lam_post[0] + lam_post[1]
            imbalance = (lam_post[0] - lam_post[1]) / max(lam_tot_post, _EPS)

            for offset, k in enumerate(range(i, j)):
                ev = events[k]
                steps.append(
                    BivariateIntensityStep(
                        index=k,
                        timestamp=ti,
                        side_raw=ev.side,
                        side_effective=ev.effective_side,
                        size=ev.size,
                        mark=batch_marks[offset],
                        lambda_buy_pre=lam_pre[0],
                        lambda_sell_pre=lam_pre[1],
                        lambda_buy_post=lam_post[0],
                        lambda_sell_post=lam_post[1],
                        total_endogenous_prob=endo_prob,
                        directional_imbalance_post=imbalance,
                    )
                )

            t_prev = ti
            i = j

        if simultaneous_count > 0:
            reasons.append(GMath01ReasonCode.SIMULTANEOUS_TIMESTAMPS_BATCHED)

    if unknown_side_count > 0:
        reasons.append(GMath01ReasonCode.UNKNOWN_SIDE_EXCLUDED_FROM_DIRECTIONAL_HAWKES)

    emp_marks = (
        float(np.mean(marks_by_dim[0])) if marks_by_dim[0] else None,
        float(np.mean(marks_by_dim[1])) if marks_by_dim[1] else None,
    )
    em_cfg = params.resolved_expected_marks
    for d in (0, 1):
        if emp_marks[d] is not None and len(marks_by_dim[d]) >= 20:
            if abs(emp_marks[d] - em_cfg[d]) / max(em_cfg[d], _EPS) > 0.25:
                reasons.append(GMath01ReasonCode.MARK_EXPECTATION_MISMATCH_WARNING)

    duration = t_max - t0
    ll = log_sum - (params.mu[0] + params.mu[1]) * duration - comp_exc_total

    return BivariateHawkesReport(
        params=params,
        spectral_radius=params.spectral_radius,
        regime=params.regime,
        is_stationary=params.is_stationary,
        simultaneous_mode=simultaneous_mode,
        simultaneous_event_count=simultaneous_count,
        unknown_side_count=unknown_side_count,
        side_uncertainty_ratio=float(unknown_side_count / n),
        stationary_intensity=params.stationary_intensity,
        stationary_endogenous_intensity=params.stationary_endogenous_intensity,
        endogenous_fraction_per_channel=params.endogenous_fraction_per_channel,
        endogenous_fraction_total=params.endogenous_fraction_total,
        empirical_mean_marks=emp_marks,
        log_likelihood=float(ll),
        steps=tuple(steps),
        time_rescaling_buy=compute_exp1_ks_diagnostic(taus_dim[0]),
        time_rescaling_sell=compute_exp1_ks_diagnostic(taus_dim[1]),
        reason_codes=tuple(dict.fromkeys(reasons)),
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
    if size_sampler not in ("unit", "lognormal"):
        raise ValueError(f"size_sampler must be 'unit' or 'lognormal', got {size_sampler!r}")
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

    enter_multiplier: float = 2.0
    exit_multiplier: float = 1.25
    min_endogenous_prob_enter: float = 0.45

    def __post_init__(self) -> None:
        if not (math.isfinite(self.enter_multiplier) and self.enter_multiplier > 1.0):
            raise ValueError("enter_multiplier must be finite and > 1.0")
        if not (math.isfinite(self.exit_multiplier) and 1.0 <= self.exit_multiplier <= self.enter_multiplier):
            raise ValueError("exit_multiplier must satisfy 1.0 <= exit_multiplier <= enter_multiplier")
        if not (math.isfinite(self.min_endogenous_prob_enter) and 0.0 < self.min_endogenous_prob_enter < 1.0):
            raise ValueError("min_endogenous_prob_enter must be finite and in (0, 1)")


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
    """基于双变量 Hawkes 因果强度的在线爆发聚类（严格因果前缀不变性）。"""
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
        if float(timestamps[i]) - float(timestamps[i - 1]) > window_sec:
            cid += 1
        cluster_ids.append(cid)
    return tuple(cluster_ids)


# ---------------------------------------------------------------------------
# 3. 严格因果的序贯启发式状态滤波器（伪后验，非规范化贝叶斯观测似然）
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class HeuristicStateFilterConfig:
    """序贯启发式状态滤波器配置（非规范化观测似然模型，仅输出未校准伪后验）。

    baseline_prior: 基准状态权重，顺序为 (ACCUMULATION_BUY, DISTRIBUTION_SELL, HEDGE_OR_SPREAD, NOISE_RETAIL)。
    """

    baseline_prior: tuple[float, float, float, float] = (0.15, 0.15, 0.20, 0.50)
    prior_reversion_rate: float = 0.05  # 静默期向基准权重回归速率 gamma (1/s)
    burst_weight: float = 1.6
    direction_weight: float = 1.8
    size_weight: float = 0.6
    aggressor_weight: float = 1.2
    oi_weight: float = 0.9
    multi_leg_hedge_boost: float = 1.2
    heuristic_band_halfwidth_scale: float = 0.15  # 未校准启发式离散度包络缩放系数（非概率可信区间）

    def __post_init__(self) -> None:
        if len(self.baseline_prior) != 4:
            raise ValueError("baseline_prior must have 4 probabilities")
        if any((not math.isfinite(p) or p <= 0.0) for p in self.baseline_prior):
            raise ValueError("all baseline_prior probabilities must be finite and > 0")
        if abs(sum(self.baseline_prior) - 1.0) > 1e-6:
            raise ValueError(f"baseline_prior must sum to 1.0, got {sum(self.baseline_prior)}")
        _validate_finite_nonnegative(self.prior_reversion_rate, "prior_reversion_rate")
        for attr in (
            "burst_weight",
            "direction_weight",
            "size_weight",
            "aggressor_weight",
            "oi_weight",
            "multi_leg_hedge_boost",
            "heuristic_band_halfwidth_scale",
        ):
            _validate_finite_nonnegative(getattr(self, attr), attr)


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


def _uncalibrated_heuristic_band(
    q: float,
    entropy_bits: float,
    scale: float,
) -> tuple[float, float]:
    """未校准启发式敏感性包络（严格非 95% 概率可信区间）。

    利用归一化香农熵 H / 2 ∈ [0, 1] 与单纯形边界因子 sqrt(q(1-q)) 给出直觉敏感性区间，
    严禁将其解释为任何频率学派置信区间或贝叶斯可信区间。
    """
    norm_h = min(max(entropy_bits / 2.0, 0.0), 1.0)
    half = scale * (0.25 + 0.75 * norm_h) * math.sqrt(max(q * (1.0 - q), 0.0))
    return (float(max(0.0, q - half)), float(min(1.0, q + half)))


@dataclass(frozen=True)
class HeuristicFlowPseudoPosterior:
    """序贯启发式状态滤波输出（伪后验 + 相对基准赔率比 + 非可信区间诊断）。"""

    index: int
    timestamp: float
    heuristic_state_score: dict[InstitutionalState, float]
    pseudo_posterior: dict[InstitutionalState, float]
    uncalibrated_heuristic_band: dict[InstitutionalState, tuple[float, float]]
    pseudo_odds_ratio_vs_baseline_inst_vs_noise: float
    pseudo_odds_ratio_vs_baseline_buy_vs_sell: float
    step_score_ratio_buy_vs_sell: float
    shannon_entropy_bits: float
    observation_summary: dict[str, Any]
    reason_codes: tuple[GMath01ReasonCode, ...]
    model_type: str = MODEL_TYPE
    posterior_tag: str = POSTERIOR_TAG
    uncertainty_band_warning: str = UNCERTAINTY_BAND_WARNING
    calibration_status: str = CALIBRATION_STATUS
    production_weight: float = PRODUCTION_WEIGHT
    research_only: bool = RESEARCH_ONLY


def _compute_single_event_heuristic_score(
    ev: OrderFlowEvent,
    step: BivariateIntensityStep,
    config: HeuristicStateFilterConfig,
    is_stationary: bool,
) -> tuple[np.ndarray, list[GMath01ReasonCode], dict[str, Any]]:
    """构造单步手工加权启发式状态得分 s_t(k)（非规范化观测似然）。"""
    reasons: list[GMath01ReasonCode] = [
        GMath01ReasonCode.UNCALIBRATED_HEURISTIC_PSEUDO_POSTERIOR,
        GMath01ReasonCode.NOT_A_PROBABILITY_CREDIBLE_INTERVAL,
        GMath01ReasonCode.COUNTERPARTY_IDENTITY_UNOBSERVABLE,
    ]
    if not is_stationary:
        reasons.append(GMath01ReasonCode.SUPERCRITICAL_HAWKES_WARNING)

    score = np.zeros(4, dtype=np.float64)

    # (a) Hawkes 爆发内生概率 + 买卖强度失衡
    endo = step.total_endogenous_prob
    imb = step.directional_imbalance_post
    abs_imb = abs(imb)

    burst_signal = endo - 0.35
    score[0] += config.burst_weight * burst_signal
    score[1] += config.burst_weight * burst_signal
    score[2] += config.burst_weight * burst_signal
    score[3] -= config.burst_weight * burst_signal

    score[0] += config.direction_weight * imb
    score[1] -= config.direction_weight * imb
    score[2] += config.direction_weight * (0.4 - abs_imb)

    # (b) 成交量超额标记得分
    excess_mark = math.log(max(step.mark, 1.0))
    score[0] += config.size_weight * excess_mark
    score[1] += config.size_weight * excess_mark
    score[2] += config.size_weight * excess_mark
    score[3] -= config.size_weight * excess_mark

    # (c) 多腿组合候选标志（来自 O02 只读信号）
    if ev.is_multi_leg_candidate:
        score[2] += config.multi_leg_hedge_boost
        reasons.append(GMath01ReasonCode.MULTI_LEG_CANDIDATE_SCORE_SHIFT)

    # (d) 报价主动性与未知方向门控
    if step.side_effective == 0:
        reasons.append(GMath01ReasonCode.UNKNOWN_SIDE_EXCLUDED_FROM_DIRECTIONAL_HAWKES)
    if ev.quote_valid and ev.aggressor_score is not None:
        agg = ev.aggressor_score
        score[0] += config.aggressor_weight * agg
        score[1] -= config.aggressor_weight * agg
        score[2] += config.aggressor_weight * (0.25 - 0.5 * abs(agg))
    else:
        reasons.append(GMath01ReasonCode.QUOTE_GATED_UNINFORMATIVE)

    # (e) O04 ΔOI 可行区间得分（强制 PIT available_at <= event_time 门控）
    oi_pit_status = "ABSENT"
    if ev.oi_open_min_frac is not None and ev.oi_open_max_frac is not None:
        as_of_t = ev.resolved_event_time
        if ev.oi_available_at is None:
            oi_pit_status = "BLOCKED_MISSING_AVAILABLE_AT"
            reasons.append(GMath01ReasonCode.OI_MISSING_AVAILABLE_AT_BLOCKED)
        elif ev.oi_available_at > as_of_t:
            oi_pit_status = "BLOCKED_FUTURE_AVAILABLE_AT"
            reasons.append(GMath01ReasonCode.OI_PIT_FUTURE_LEAK_BLOCKED)
        else:
            lo = ev.oi_open_min_frac
            hi = ev.oi_open_max_frac
            if lo >= 0.5:
                strength = (lo - 0.5) * 2.0
                score[0] += config.oi_weight * strength
                score[1] += config.oi_weight * strength
                score[3] -= config.oi_weight * 0.5 * strength
                oi_pit_status = "APPLIED_HIGH_OPEN"
                reasons.append(GMath01ReasonCode.OI_INTERVAL_APPLIED)
            elif hi <= 0.25:
                strength = (0.25 - hi) * 4.0
                score[2] += config.oi_weight * 0.6 * strength
                oi_pit_status = "APPLIED_LOW_OPEN"
                reasons.append(GMath01ReasonCode.OI_INTERVAL_APPLIED)
            else:
                oi_pit_status = "AMBIGUOUS_UNINFORMATIVE"
                reasons.append(GMath01ReasonCode.OI_INTERVAL_AMBIGUOUS_UNINFORMATIVE)

    obs_summary = {
        "timestamp": ev.timestamp,
        "event_time": ev.resolved_event_time,
        "available_at": ev.resolved_available_at,
        "side_raw": ev.side,
        "side_effective": step.side_effective,
        "size": ev.size,
        "mark": step.mark,
        "quote_valid": ev.quote_valid,
        "aggressor_score": ev.aggressor_score,
        "oi_open_interval": (
            (ev.oi_open_min_frac, ev.oi_open_max_frac)
            if ev.oi_open_min_frac is not None
            else None
        ),
        "oi_available_at": ev.oi_available_at,
        "oi_pit_status": oi_pit_status,
        "is_multi_leg_candidate": ev.is_multi_leg_candidate,
        "hawkes_endogenous_prob": endo,
        "hawkes_directional_imbalance": imb,
    }
    return score, reasons, obs_summary


def run_sequential_heuristic_state_filter(
    events: Sequence[OrderFlowEvent],
    bivariate_report: BivariateHawkesReport,
    config: HeuristicStateFilterConfig = HeuristicStateFilterConfig(),
) -> tuple[HeuristicFlowPseudoPosterior, ...]:
    """严格因果的序贯启发式状态滤波（输出未校准伪后验，非规范化贝叶斯后验）。

    同时戳策略一致性：
      - 当 bivariate_report.simultaneous_mode == "batch" 时，同一时间戳批内所有事件的启发式得分
        以求和聚合后一次性更新伪后验，保证对同时戳事件输入顺序严格置换不变。
    """
    if len(events) != len(bivariate_report.steps):
        raise ValueError("events length must match bivariate_report.steps length")
    if not events:
        return ()

    baseline = np.asarray(config.baseline_prior, dtype=np.float64)
    q_cur = baseline.copy()
    results: list[HeuristicFlowPseudoPosterior] = []

    baseline_inst_odds = float((baseline[0] + baseline[1] + baseline[2]) / baseline[3])
    baseline_bs_odds = float(baseline[0] / baseline[1])
    n = len(events)

    if bivariate_report.simultaneous_mode == "batch":
        i = 0
        prev_t: float | None = None
        while i < n:
            ti = float(events[i].timestamp)
            j = i + 1
            while j < n and float(events[j].timestamp) == ti:
                j += 1

            if prev_t is not None:
                dt = ti - prev_t
                retain = _safe_exp_neg(config.prior_reversion_rate * dt)
                q_pred = retain * q_cur + (1.0 - retain) * baseline
            else:
                q_pred = baseline.copy()

            batch_scores: list[np.ndarray] = []
            batch_reasons: list[list[GMath01ReasonCode]] = []
            batch_obs: list[dict[str, Any]] = []
            agg_score = np.zeros(4, dtype=np.float64)
            for k in range(i, j):
                sc, rs, ob = _compute_single_event_heuristic_score(
                    events[k], bivariate_report.steps[k], config, bivariate_report.is_stationary
                )
                if j - i > 1:
                    rs.append(GMath01ReasonCode.SIMULTANEOUS_TIMESTAMPS_BATCHED)
                batch_scores.append(sc)
                batch_reasons.append(rs)
                batch_obs.append(ob)
                agg_score += sc

            log_unnorm = np.log(np.clip(q_pred, _EPS, 1.0)) + agg_score
            max_lp = float(np.max(log_unnorm))
            w = np.exp(np.clip(log_unnorm - max_lp, -_EXP_CLIP_MAX, 0.0))
            q_cur = w / float(np.sum(w))

            ent = _shannon_entropy_bits(q_cur)
            post_dict = {_STATE_ORDER[m]: float(q_cur[m]) for m in range(4)}
            band_dict = {
                _STATE_ORDER[m]: _uncalibrated_heuristic_band(
                    float(q_cur[m]), ent, config.heuristic_band_halfwidth_scale
                )
                for m in range(4)
            }
            inst_prob = float(q_cur[0] + q_cur[1] + q_cur[2])
            noise_prob = max(float(q_cur[3]), _EPS)
            por_inst_noise = (inst_prob / noise_prob) / max(baseline_inst_odds, _EPS)
            por_buy_sell = (float(q_cur[0]) / max(float(q_cur[1]), _EPS)) / max(baseline_bs_odds, _EPS)
            step_sr_bs = math.exp(float(np.clip(agg_score[0] - agg_score[1], -_EXP_CLIP_MAX, _EXP_CLIP_MAX)))

            for offset, k in enumerate(range(i, j)):
                score_dict = {_STATE_ORDER[m]: float(batch_scores[offset][m]) for m in range(4)}
                results.append(
                    HeuristicFlowPseudoPosterior(
                        index=k,
                        timestamp=ti,
                        heuristic_state_score=score_dict,
                        pseudo_posterior=post_dict,
                        uncalibrated_heuristic_band=band_dict,
                        pseudo_odds_ratio_vs_baseline_inst_vs_noise=float(por_inst_noise),
                        pseudo_odds_ratio_vs_baseline_buy_vs_sell=float(por_buy_sell),
                        step_score_ratio_buy_vs_sell=float(step_sr_bs),
                        shannon_entropy_bits=ent,
                        observation_summary=batch_obs[offset],
                        reason_codes=tuple(dict.fromkeys(batch_reasons[offset])),
                    )
                )

            prev_t = ti
            i = j
    else:
        for i, (ev, step) in enumerate(zip(events, bivariate_report.steps)):
            if i > 0:
                dt = ev.timestamp - events[i - 1].timestamp
                retain = _safe_exp_neg(config.prior_reversion_rate * dt)
                q_pred = retain * q_cur + (1.0 - retain) * baseline
            else:
                q_pred = baseline.copy()

            score, reasons, obs_summary = _compute_single_event_heuristic_score(
                ev, step, config, bivariate_report.is_stationary
            )

            log_unnorm = np.log(np.clip(q_pred, _EPS, 1.0)) + score
            max_lp = float(np.max(log_unnorm))
            w = np.exp(np.clip(log_unnorm - max_lp, -_EXP_CLIP_MAX, 0.0))
            q_cur = w / float(np.sum(w))

            ent = _shannon_entropy_bits(q_cur)
            score_dict = {_STATE_ORDER[m]: float(score[m]) for m in range(4)}
            post_dict = {_STATE_ORDER[m]: float(q_cur[m]) for m in range(4)}
            band_dict = {
                _STATE_ORDER[m]: _uncalibrated_heuristic_band(
                    float(q_cur[m]), ent, config.heuristic_band_halfwidth_scale
                )
                for m in range(4)
            }

            inst_prob = float(q_cur[0] + q_cur[1] + q_cur[2])
            noise_prob = max(float(q_cur[3]), _EPS)
            por_inst_noise = (inst_prob / noise_prob) / max(baseline_inst_odds, _EPS)
            por_buy_sell = (float(q_cur[0]) / max(float(q_cur[1]), _EPS)) / max(baseline_bs_odds, _EPS)
            step_sr_bs = math.exp(float(np.clip(score[0] - score[1], -_EXP_CLIP_MAX, _EXP_CLIP_MAX)))

            results.append(
                HeuristicFlowPseudoPosterior(
                    index=i,
                    timestamp=ev.timestamp,
                    heuristic_state_score=score_dict,
                    pseudo_posterior=post_dict,
                    uncalibrated_heuristic_band=band_dict,
                    pseudo_odds_ratio_vs_baseline_inst_vs_noise=float(por_inst_noise),
                    pseudo_odds_ratio_vs_baseline_buy_vs_sell=float(por_buy_sell),
                    step_score_ratio_buy_vs_sell=float(step_sr_bs),
                    shannon_entropy_bits=ent,
                    observation_summary=obs_summary,
                    reason_codes=tuple(dict.fromkeys(reasons)),
                )
            )

    return tuple(results)


# ---------------------------------------------------------------------------
# 4. 端到端 G-MATH01 V0.2 机构资金流研究流水线
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class InstitutionalFlowPipelineResult:
    bivariate_hawkes: BivariateHawkesReport
    burst_assignments: tuple[CausalBurstAssignment, ...]
    heuristic_pseudo_posteriors: tuple[HeuristicFlowPseudoPosterior, ...]
    burst_count: int
    burst_event_fraction: float
    model_type: str = MODEL_TYPE
    production_weight: float = PRODUCTION_WEIGHT
    calibration_status: str = CALIBRATION_STATUS
    posterior_tag: str = POSTERIOR_TAG
    research_only: bool = RESEARCH_ONLY


def analyze_institutional_flow(
    events: Sequence[OrderFlowEvent],
    hawkes_params: BivariateHawkesParams,
    burst_config: BurstSegmentationConfig = BurstSegmentationConfig(),
    filter_config: HeuristicStateFilterConfig = HeuristicStateFilterConfig(),
    t_start: float | None = None,
    t_end: float | None = None,
    simultaneous_mode: Literal["batch", "ordered"] = "batch",
    as_of: float | None = None,
) -> InstitutionalFlowPipelineResult:
    """运行完整的 G-MATH01 V0.2 严格因果研究流水线（研究权重 0.0）。

    若传入 as_of，先执行 filter_events_pit(events, as_of) 过滤掉 available_at > as_of 的未来记录。
    """
    working_events = filter_events_pit(events, as_of) if as_of is not None else events
    biv = evaluate_bivariate_hawkes(
        working_events,
        hawkes_params,
        t_start=t_start,
        t_end=t_end,
        simultaneous_mode=simultaneous_mode,
    )
    bursts = segment_bursts_online_hawkes(biv, burst_config)
    posteriors = run_sequential_heuristic_state_filter(working_events, biv, filter_config)

    burst_ids = {b.burst_id for b in bursts if b.burst_id is not None}
    n_burst_events = sum(1 for b in bursts if b.in_burst)
    frac = (n_burst_events / len(bursts)) if bursts else 0.0

    return InstitutionalFlowPipelineResult(
        bivariate_hawkes=biv,
        burst_assignments=bursts,
        heuristic_pseudo_posteriors=posteriors,
        burst_count=len(burst_ids),
        burst_event_fraction=float(frac),
    )
