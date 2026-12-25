"""SQRC-OIE O03: 期权资金流数学研究模块（独立研究模块，权重 0.0）。

所属框架：SQRC V3.0 统一框架（shared/设计/SQRC-V3.0-统一框架.md，第五引擎 SQRC-OIE -> O03 期权资金流）
上游只读衔接（绝对不修改已封存代码）：
  - 已封存 O02：SQRC-OCIM V2.3.1（research/option_combo_v2_3.py，PR #270，合并提交 9a783fa）
  - 已封存 O04：SQRC-OIE O04 V1.1（research/o04_oi_behavior.py，PR #272，合并提交 0a1ce1c）

核心研究内容（六大数学支柱）：
  1. 四维严格分离：成交金额（Gross/Net Notional）、风险敞口（全候选净 Delta/Gamma/Vega 包络）、
     开平仓约束（O04 可行区间）与真实资金流区间（区间算术精确传播）。
  2. 全候选净 Delta 风险敞口聚合：绝不用参考候选 Greeks 冒充全候选包络，缺失显式计入未界定计数而非 0。
  3. 期权资金流方向及不确定性区间：三层可识别性分层、显式原因码、报价质量全门控与方向反转对称性。
  4. 严格因果大单拆单与重复统计控制：仅使用 t' <= t（零未来数据泄漏），逐笔 Print ID 去重守恒。
  5. 多日资金流持续性：复用 O04 V1.1 美股交易日历严格对齐相邻交易日，跨日缺口强制断链，不宣称确认机构身份。
  6. O02 + O04 只读组合适配器：端到端消费 V2.3.1 记录与 O04AnalysisOutput，零修改上游代码。

严格研究纪律：
  - PRODUCTION_WEIGHT = 0.0（仅观察、0 票、不进入正式模型 SQM，不自动交易）。
  - CALIBRATION_STATUS = "UNCALIBRATED"（未校准评分绝不报告为真实概率或准确率）。
  - 不将净 ΔOI 视为单笔开平仓真实标签，不将聚合资金流宣称为已确认单一机构身份。
  - 当前仅开展数学公式、可识别性边界与合成/反例测试；不购买数据，不新增历史回测。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import math
from typing import Any, Mapping, Sequence

# 只读导入已封存的 O04 V1.1 公开接口（绝不修改 o04_oi_behavior.py）
from research.o04_oi_behavior import (
    BehaviorClass,
    DEFAULT_MAX_QUOTE_DELAY_MS,
    DEFAULT_MIN_QUOTE_DELAY_MS,
    IdentifiabilityTier,
    O04AnalysisOutput,
    OIStatus,
    QuoteQualityResult,
    ReasonCode as O04ReasonCode,
    evaluate_quote_quality,
    is_trading_day,
    trading_days_between,
)

# ---------------------------------------------------------------------------
# 研究纪律与版本常量
# ---------------------------------------------------------------------------
MODULE_ID = "SQRC-OIE-O03"
MODULE_VERSION = "1.0.0-research"
FRAMEWORK_REF = "SQRC-V3.0 (main@0a1ce1c)"
OCIM_COMPAT_VERSION = "V2.3.1-frozen (9a783fa)"
O04_COMPAT_VERSION = "V1.1.0-frozen (0a1ce1c)"
PRODUCTION_WEIGHT: float = 0.0  # 强制为 0.0，未经 AQMRE 晋级门与用户批准不得修改
CALIBRATION_STATUS = "UNCALIBRATED"
ENTITY_IDENTITY_STATUS = "HYPOTHETICAL_UNVERIFIED_AGGREGATE_FLOW"

DEFAULT_CONTRACT_MULTIPLIER: float = 100.0
DEFAULT_CAUSAL_CLUSTER_WINDOW_MS: float = 100.0  # 与 OCIM V2.3.1 因果 100ms 拆单窗一致

_UNIQUE_TIERS = frozenset({"UNIQUE", "DECOMPOSED_UNIQUE"})
_EPS = 1e-12


# ---------------------------------------------------------------------------
# 枚举定义：可识别性分层、资金流方向状态、开平仓资金流类别与原因码
# ---------------------------------------------------------------------------
class FlowIdentifiabilityTier(str, Enum):
    """三层资金流可识别性分层。"""

    IDENTIFIABLE_BOUND = "IDENTIFIABLE_BOUND"
    PARTIALLY_IDENTIFIABLE = "PARTIALLY_IDENTIFIABLE"
    NON_IDENTIFIABLE = "NON_IDENTIFIABLE"


class FlowDirectionRegime(str, Enum):
    """资金流方向区间状态。"""

    STRICT_POSITIVE_FLOW = "STRICT_POSITIVE_FLOW"
    STRICT_NEGATIVE_FLOW = "STRICT_NEGATIVE_FLOW"
    ZERO_EXACT = "ZERO_EXACT"
    AMBIGUOUS_CROSSES_ZERO = "AMBIGUOUS_CROSSES_ZERO"
    UNCERTAIN_QUOTE_GATED = "UNCERTAIN_QUOTE_GATED"
    UNCERTAIN_UNBOUNDED = "UNCERTAIN_UNBOUNDED"


class OpenCloseFlowCategory(str, Enum):
    """基于 O04 开平仓可行区间的资金流性质分类。"""

    NEW_RISK_FLOW = "NEW_RISK_FLOW"
    RISK_REDUCTION_UNWIND = "RISK_REDUCTION_UNWIND"
    PARTIAL_NEW_RISK_BOUNDED = "PARTIAL_NEW_RISK_BOUNDED"
    UNIDENTIFIED_OPEN_CLOSE_FLOW = "UNIDENTIFIED_OPEN_CLOSE_FLOW"


class O03ReasonCode(str, Enum):
    """显式不确定性、门控、去重与跨日对齐原因码。"""

    QUOTE_TS_STALE_OR_MISSING = "QUOTE_TS_STALE_OR_MISSING"
    MULTI_CANDIDATE_DISAGREEMENT = "MULTI_CANDIDATE_DISAGREEMENT"
    ALL_CANDIDATE_ENVELOPE_MISSING = "ALL_CANDIDATE_ENVELOPE_MISSING"
    ALL_CANDIDATE_GAMMA_ENVELOPE_MISSING = "ALL_CANDIDATE_GAMMA_ENVELOPE_MISSING"
    ALL_CANDIDATE_VEGA_ENVELOPE_MISSING = "ALL_CANDIDATE_VEGA_ENVELOPE_MISSING"
    REFERENCE_GREEKS_NOT_SUBSTITUTED = "REFERENCE_GREEKS_NOT_SUBSTITUTED"
    OI_PENDING_T1_LAG = "OI_PENDING_T1_LAG"
    OI_GAP_MULTI_DAY = "OI_GAP_MULTI_DAY"
    OPEN_CLOSE_AMBIGUOUS = "OPEN_CLOSE_AMBIGUOUS"
    PURE_CLOSE_UNWIND_EXCLUDED_FROM_NEW_RISK = "PURE_CLOSE_UNWIND_EXCLUDED_FROM_NEW_RISK"
    UNCALIBRATED_DIRECTION_SCORE = "UNCALIBRATED_DIRECTION_SCORE"
    DUPLICATE_PRINT_EXCLUDED = "DUPLICATE_PRINT_EXCLUDED"
    PARTIAL_DUPLICATE_LEGS_EXCLUDED = "PARTIAL_DUPLICATE_LEGS_EXCLUDED"
    SPLIT_ORDER_CLUSTERED = "SPLIT_ORDER_CLUSTERED"
    TRADING_DAY_GAP = "TRADING_DAY_GAP"
    INVALID_DATE_ORDER = "INVALID_DATE_ORDER"
    NON_TRADING_DAY_OBSERVATION = "NON_TRADING_DAY_OBSERVATION"
    SAME_ENTITY_UNVERIFIED = "SAME_ENTITY_UNVERIFIED"
    MISSING_EXPOSURE_EXCLUDED_FROM_SUM = "MISSING_EXPOSURE_EXCLUDED_FROM_SUM"
    UNBOUNDED_EXPOSURE_BREAKS_STREAK = "UNBOUNDED_EXPOSURE_BREAKS_STREAK"


# ---------------------------------------------------------------------------
# 精确区间算术（闭区间 [low, high]）
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Interval:
    """有限闭区间 [low, high]，保证 low <= high。"""

    low: float
    high: float

    def __post_init__(self) -> None:
        if math.isnan(self.low) or math.isnan(self.high) or math.isinf(self.low) or math.isinf(self.high):
            raise ValueError(f"Interval endpoints must be finite, got ({self.low}, {self.high})")
        if self.low > self.high + _EPS:
            raise ValueError(f"Interval requires low <= high, got ({self.low}, {self.high})")
        if self.low > self.high:
            mid = 0.5 * (self.low + self.high)
            object.__setattr__(self, "low", mid)
            object.__setattr__(self, "high", mid)

    @property
    def width(self) -> float:
        return self.high - self.low

    def contains_zero(self) -> bool:
        return self.low <= _EPS and self.high >= -_EPS

    def is_strictly_positive(self) -> bool:
        return self.low > _EPS

    def is_strictly_negative(self) -> bool:
        return self.high < -_EPS

    def is_zero_exact(self) -> bool:
        return abs(self.low) <= _EPS and abs(self.high) <= _EPS

    def as_tuple(self) -> tuple[float, float]:
        return (self.low, self.high)


def interval_neg(a: Interval) -> Interval:
    """-[low, high] = [-high, -low]。"""
    return Interval(-a.high, -a.low)


def interval_add(a: Interval, b: Interval) -> Interval:
    """[a1, a2] + [b1, b2] = [a1 + b1, a2 + b2]。"""
    return Interval(a.low + b.low, a.high + b.high)


def interval_scale(a: Interval, c: float) -> Interval:
    """标量乘法 c * [low, high]。"""
    if math.isnan(c) or math.isinf(c):
        raise ValueError(f"Scale factor must be finite, got {c}")
    p1 = a.low * c
    p2 = a.high * c
    return Interval(min(p1, p2), max(p1, p2))


def interval_mul(a: Interval, b: Interval) -> Interval:
    """闭区间精确乘法 [a1, a2] * [b1, b2]。"""
    products = (a.low * b.low, a.low * b.high, a.high * b.low, a.high * b.high)
    return Interval(min(products), max(products))


def interval_hull(intervals: Sequence[Interval]) -> Interval:
    """多个闭区间的最小凸包 [min low, max high]。"""
    if not intervals:
        raise ValueError("Cannot take hull of empty interval sequence")
    return Interval(min(x.low for x in intervals), max(x.high for x in intervals))


# ---------------------------------------------------------------------------
# 输入数据结构
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FlowLegSpec:
    """单腿成交明细（用于四维分离与逐笔去重）。"""

    contract: str
    qty: int  # 正整数张数
    price: float  # 成交单价（美元/股）
    multiplier: float = DEFAULT_CONTRACT_MULTIPLIER
    ref_sign: int | None = None  # 参考候选方向 (+1/-1)，缺失为 None
    print_id: str | None = None  # 逐笔唯一成交 ID（用于防止多腿/单腿重复统计）

    @property
    def gross_notional(self) -> float:
        return abs(int(self.qty)) * float(self.price) * float(self.multiplier)


@dataclass(frozen=True)
class CandidateExposureSpec:
    """单个合理组合候选的独立风险敞口与未校准方向评分区间（对齐 OCIM V2.3.1）。"""

    candidate_id: str
    fwd_dollar_delta: float
    buy_score_low: float | None = None  # 未校准买方评分区间下界 in [0, 1]
    buy_score_high: float | None = None  # 未校准买方评分区间上界 in [0, 1]
    fwd_gamma: float | None = None
    fwd_vega: float | None = None
    leg_signs: tuple[int, ...] = ()  # 与 ticket.legs 一一对应的候选符号向量 (+1/-1)
    direction_regime: str = "UNCLEAR"


@dataclass(frozen=True)
class O03TicketInput:
    """O03 单票标准输入（可由 adapt_o02_o04_to_o03 直接从 O02 V2.3.1 + O04 V1.1 构造）。"""

    ticket_id: str
    symbol: str
    trade_date: str  # YYYY-MM-DD
    timestamp_ms: float  # 单调或按时间排序的成交时间戳（毫秒）
    legs: tuple[FlowLegSpec, ...] = ()
    raw_notional_fallback: float | None = None  # 无腿明细时的原始合计成交金额
    # O02 V2.3.1 结构与全候选字段
    v23_structure_match_tier: str = "UNKNOWN"
    v23_structure: str = "UNKNOWN"
    reasonable_candidate_count: int = 1
    candidate_regime_consensus: str = "UNCLEAR"
    buy_score_low: float | None = None
    buy_score_high: float | None = None
    calibration_status: str = CALIBRATION_STATUS
    # 全候选风险敞口包络（严格不与参考候选混用）
    allcand_dollar_delta_min: float | None = None
    allcand_dollar_delta_max: float | None = None
    allcand_expected_dollar_delta_min: float | None = None
    allcand_expected_dollar_delta_max: float | None = None
    allcand_gamma_min: float | None = None
    allcand_gamma_max: float | None = None
    allcand_vega_min: float | None = None
    allcand_vega_max: float | None = None
    # 参考候选字段（仅用于唯一单候选且无全候选包络时，多候选绝对禁止代用）
    ref_fwd_dollar_delta: float | None = None
    ref_rev_dollar_delta: float | None = None
    ref_fwd_gamma: float | None = None
    ref_fwd_vega: float | None = None
    # 可选逐候选独立明细（如提供，优先用于精确逐候选区间传播与反转对称性）
    candidate_exposures: tuple[CandidateExposureSpec, ...] = ()
    # 报价质量（PR #268）
    quote_time: str | None = None
    quote_delay_ms: float | None = None
    # O04 V1.1 开平仓约束（可直接传入 O04AnalysisOutput 或显式开仓比例区间）
    o04_output: O04AnalysisOutput | None = None
    open_ratio_min_override: float | None = None
    open_ratio_max_override: float | None = None
    oi_status_override: OIStatus | None = None
    # 逐笔去重与因果拆单字段
    trade_print_ids: tuple[str, ...] = ()


# ---------------------------------------------------------------------------
# 输出数据结构：四维分离 + 因果去重/拆单 + 聚合 + 多日持续性
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class NotionalDecomposition:
    """维度 1：成交金额分解（严格区别于风险敞口与真实资金流）。"""

    raw_gross_leg_notional: float
    dedup_gross_leg_notional: float
    net_combo_premium_ref: float | None
    net_combo_premium_allcand_interval: tuple[float, float] | None
    dedup_weight: float
    note: str = "Gross leg notional double-counts multi-leg spreads and is NOT directional flow."


@dataclass(frozen=True)
class RiskExposureEnvelope:
    """维度 2：全候选净 Delta/Gamma/Vega 风险敞口包络（绝不用参考候选冒充全候选）。"""

    allcand_dollar_delta_interval: tuple[float, float] | None
    allcand_gamma_interval: tuple[float, float] | None
    allcand_vega_interval: tuple[float, float] | None
    is_delta_bounded: bool
    delta_envelope_source: str  # CANDIDATE_LIST / ALLCAND_V231 / UNIQUE_SINGLE_CANDIDATE / MISSING_UNBOUNDED
    exposure_span: float | None
    reason_codes: tuple[O03ReasonCode, ...] = ()


@dataclass(frozen=True)
class OpenCloseConstraint:
    """维度 3：来自 O04 V1.1 的开平仓约束（不把 ΔOI 当作单笔标签）。"""

    oi_status: OIStatus
    open_ratio_min: float
    open_ratio_max: float
    close_ratio_min: float
    close_ratio_max: float
    category: OpenCloseFlowCategory
    feasible_behaviors: tuple[BehaviorClass, ...] = ()
    reason_codes: tuple[O03ReasonCode, ...] = ()


@dataclass(frozen=True)
class TrueFlowInterval:
    """维度 4：真实资金流区间（联合全候选敞口、方向评分区间、报价门控、去重与开平仓约束）。"""

    directional_delta_flow_interval: tuple[float, float] | None
    new_risk_flow_interval: tuple[float, float] | None
    unwind_flow_interval: tuple[float, float] | None
    net_premium_cashflow_interval: tuple[float, float] | None
    direction_regime: FlowDirectionRegime
    identifiability_tier: FlowIdentifiabilityTier
    calibration_status: str = CALIBRATION_STATUS
    reason_codes: tuple[O03ReasonCode, ...] = ()


@dataclass(frozen=True)
class CausalClusterState:
    """严格因果拆单聚类与去重状态（仅使用 t' <= t，零未来数据泄漏）。"""

    is_duplicate_excluded: bool
    duplicate_print_ids: tuple[str, ...]
    unseen_print_ids: tuple[str, ...]
    dedup_weight: float
    cluster_id: str
    cluster_signature: str
    cluster_member_index: int  # 1-based，仅统计 <= t 的因果成员
    causal_cluster_count_so_far: int
    causal_cluster_cum_gross_notional: float
    causal_cluster_cum_flow_interval: tuple[float, float] | None


@dataclass(frozen=True)
class O03TicketOutput:
    """O03 单票完整研究输出。"""

    module_id: str
    module_version: str
    framework_ref: str
    production_weight: float
    calibration_status: str
    entity_identity_status: str
    ticket_id: str
    symbol: str
    trade_date: str
    timestamp_ms: float
    quote_quality: QuoteQualityResult
    notional: NotionalDecomposition
    exposure: RiskExposureEnvelope
    open_close: OpenCloseConstraint
    true_flow: TrueFlowInterval
    causal_cluster: CausalClusterState
    overall_identifiability: FlowIdentifiabilityTier
    all_reason_codes: tuple[O03ReasonCode, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class O03AggregateFlow:
    """标的/组合级 O03 聚合资金流（严格区分四维并显式保留缺失未界定计数）。"""

    symbol: str  # 单标的代码或 "ALL"
    total_ticket_count: int
    non_duplicate_ticket_count: int
    duplicate_excluded_count: int
    bounded_exposure_count: int
    missing_exposure_count: int
    has_unbounded_missing_tickets: bool
    # 维度 1：成交金额
    raw_gross_notional_sum: float
    dedup_gross_notional_sum: float
    # 维度 2：全候选风险敞口包络（仅对有界且非重复票求和；缺失票绝不视为 0）
    allcand_dollar_delta_envelope_sum: tuple[float, float] | None
    exposure_uncertainty_span_sum: float | None
    # 维度 4：真实资金流区间
    directional_delta_flow_interval_sum: tuple[float, float] | None
    new_risk_flow_interval_sum: tuple[float, float] | None
    unwind_flow_interval_sum: tuple[float, float] | None
    direction_regime: FlowDirectionRegime
    overall_identifiability: FlowIdentifiabilityTier
    reason_codes: tuple[O03ReasonCode, ...]
    production_weight: float = PRODUCTION_WEIGHT
    calibration_status: str = CALIBRATION_STATUS
    entity_identity_status: str = ENTITY_IDENTITY_STATUS


@dataclass(frozen=True)
class O03PipelineResult:
    """因果资金流流水线完整输出。"""

    module_id: str
    module_version: str
    production_weight: float
    calibration_status: str
    ticket_outputs: tuple[O03TicketOutput, ...]
    by_symbol: Mapping[str, O03AggregateFlow]
    overall: O03AggregateFlow


@dataclass(frozen=True)
class DailyFlowObservation:
    """单日资金流观测输入（用于多日持续性追踪）。"""

    trade_date: str  # YYYY-MM-DD
    directional_flow_interval: tuple[float, float] | None
    new_risk_flow_interval: tuple[float, float] | None = None
    dedup_gross_notional: float = 0.0
    missing_exposure_count: int = 0
    quote_valid_ratio: float = 1.0
    oi_status: OIStatus = OIStatus.PENDING_OI


@dataclass(frozen=True)
class MultiDayFlowState:
    """单日多日持续性演化状态。"""

    trade_date: str
    trading_day_gap_from_prev: int | None
    gap_reset: bool
    daily_direction_regime: FlowDirectionRegime
    signed_persistence_streak: int  # >0 连续严格正流天数，<0 连续严格负流天数，0 中断/不确定
    cumulative_flow_interval: tuple[float, float] | None
    ema_flow_interval: tuple[float, float] | None
    rolling_flow_interval: tuple[float, float] | None
    identifiability_tier: FlowIdentifiabilityTier
    reason_codes: tuple[O03ReasonCode, ...]


@dataclass(frozen=True)
class MultiDayFlowPersistenceResult:
    """多日资金流持续性追踪结果（明确声明不确认单一机构身份）。"""

    symbol: str
    states: tuple[MultiDayFlowState, ...]
    final_persistence_streak: int
    max_abs_persistence_streak: int
    gap_reset_count: int
    final_cumulative_flow_interval: tuple[float, float] | None
    entity_identity_status: str = ENTITY_IDENTITY_STATUS
    institutional_identity_confirmed: bool = False
    production_weight: float = PRODUCTION_WEIGHT
    calibration_status: str = CALIBRATION_STATUS
    reason_codes: tuple[O03ReasonCode, ...] = ()


# ---------------------------------------------------------------------------
# 辅助解析与规范化
# ---------------------------------------------------------------------------
def _parse_float(val: Any) -> float | None:
    if val is None:
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else f
    s = str(val).strip()
    if s == "" or s.lower() in {"nan", "none", "null", "n/a"}:
        return None
    try:
        f = float(s)
    except ValueError:
        return None
    return None if (math.isnan(f) or math.isinf(f)) else f


def _parse_int(val: Any, default: int = 0) -> int:
    if val is None:
        return default
    if isinstance(val, bool):
        return int(val)
    if isinstance(val, int):
        return val
    f = _parse_float(val)
    return default if f is None else int(round(f))


def _dedup_reasons(codes: Sequence[O03ReasonCode]) -> tuple[O03ReasonCode, ...]:
    seen: list[O03ReasonCode] = []
    for c in codes:
        if c not in seen:
            seen.append(c)
    return tuple(seen)


def _canonical_cluster_signature(ticket: O03TicketInput) -> str:
    """构造仅依赖标的、合约集合与整数张数最简比例的因果拆单签名。"""
    if not ticket.legs:
        return f"{ticket.symbol}|NO_LEGS|{ticket.v23_structure}"
    sorted_legs = sorted(ticket.legs, key=lambda lg: lg.contract)
    qtys = [max(1, abs(int(lg.qty))) for lg in sorted_legs]
    g = qtys[0]
    for q in qtys[1:]:
        g = math.gcd(g, q)
    ratios = tuple(q // g for q in qtys)
    contracts = tuple(lg.contract for lg in sorted_legs)
    return f"{ticket.symbol}|" + ",".join(f"{c}:{r}" for c, r in zip(contracts, ratios))


def _classify_interval_regime(
    iv: Interval | None,
    *,
    quote_valid: bool,
    is_duplicate_zero: bool = False,
) -> FlowDirectionRegime:
    if is_duplicate_zero:
        return FlowDirectionRegime.ZERO_EXACT
    if iv is None:
        return FlowDirectionRegime.UNCERTAIN_UNBOUNDED
    if not quote_valid:
        return FlowDirectionRegime.UNCERTAIN_QUOTE_GATED
    if iv.is_zero_exact():
        return FlowDirectionRegime.ZERO_EXACT
    if iv.is_strictly_positive():
        return FlowDirectionRegime.STRICT_POSITIVE_FLOW
    if iv.is_strictly_negative():
        return FlowDirectionRegime.STRICT_NEGATIVE_FLOW
    return FlowDirectionRegime.AMBIGUOUS_CROSSES_ZERO


# ---------------------------------------------------------------------------
# 维度 1：成交金额分解
# ---------------------------------------------------------------------------
def compute_notional_decomposition(
    ticket: O03TicketInput,
    *,
    dedup_weight: float = 1.0,
) -> NotionalDecomposition:
    """计算毛成交金额、去重毛金额、参考净权利金及全候选净权利金区间。

    数学事实：
      对多腿价差（如 +1 买 100C @ $10，-1 卖 105C @ $8，乘数 100）：
        - 毛成交金额 = ($10 + $8) * 100 = $1,800（双边重复计入，绝非真实净投入或方向性敞口）；
        - 净组合权利金 = ($10 - $8) * 100 = +$200（仅反映净借记/贷记现金流，仍非 Delta 风险敞口）。
    """
    w = max(0.0, min(1.0, float(dedup_weight)))
    if ticket.legs:
        raw_gross = sum(lg.gross_notional for lg in ticket.legs)
    elif ticket.raw_notional_fallback is not None:
        raw_gross = max(0.0, float(ticket.raw_notional_fallback))
    else:
        raw_gross = 0.0

    dedup_gross = raw_gross * w

    net_ref: float | None = None
    if ticket.legs and all(lg.ref_sign in (-1, 1) for lg in ticket.legs):
        net_ref = sum(int(lg.ref_sign) * lg.gross_notional for lg in ticket.legs) * w  # type: ignore[arg-type]

    net_allcand_iv: tuple[float, float] | None = None
    if ticket.legs and ticket.candidate_exposures:
        vals: list[float] = []
        for cand in ticket.candidate_exposures:
            if len(cand.leg_signs) == len(ticket.legs) and all(s in (-1, 1) for s in cand.leg_signs):
                vals.append(
                    sum(s * lg.gross_notional for s, lg in zip(cand.leg_signs, ticket.legs)) * w
                )
        if vals:
            net_allcand_iv = (min(vals), max(vals))
    elif net_ref is not None and ticket.reasonable_candidate_count == 1 and ticket.v23_structure_match_tier in _UNIQUE_TIERS:
        net_allcand_iv = (net_ref, net_ref)

    return NotionalDecomposition(
        raw_gross_leg_notional=raw_gross,
        dedup_gross_leg_notional=dedup_gross,
        net_combo_premium_ref=net_ref,
        net_combo_premium_allcand_interval=net_allcand_iv,
        dedup_weight=w,
    )


# ---------------------------------------------------------------------------
# 维度 2：全候选净 Delta / Gamma / Vega 风险敞口包络
# ---------------------------------------------------------------------------
def compute_all_candidate_exposure(ticket: O03TicketInput) -> RiskExposureEnvelope:
    """提取全候选风险敞口包络，严格禁止将参考候选 Greeks 冒充多候选包络。"""
    reasons: list[O03ReasonCode] = []
    is_unique_single = (
        ticket.reasonable_candidate_count == 1
        and ticket.v23_structure_match_tier in _UNIQUE_TIERS
    )

    delta_iv: Interval | None = None
    gamma_iv: Interval | None = None
    vega_iv: Interval | None = None
    delta_source = "MISSING_UNBOUNDED"

    # 优先 1：逐候选完整明细（最精确，直接覆盖全部候选的正反敞口）
    if ticket.candidate_exposures:
        d_vals: list[float] = []
        g_vals: list[float] = []
        v_vals: list[float] = []
        all_have_gamma = True
        all_have_vega = True
        for c in ticket.candidate_exposures:
            d_vals.extend([c.fwd_dollar_delta, -c.fwd_dollar_delta])
            if c.fwd_gamma is not None:
                g_vals.extend([c.fwd_gamma, -c.fwd_gamma])
            else:
                all_have_gamma = False
            if c.fwd_vega is not None:
                v_vals.extend([c.fwd_vega, -c.fwd_vega])
            else:
                all_have_vega = False
        delta_iv = Interval(min(d_vals), max(d_vals))
        delta_source = "CANDIDATE_LIST"
        if all_have_gamma and g_vals:
            gamma_iv = Interval(min(g_vals), max(g_vals))
        else:
            reasons.append(O03ReasonCode.ALL_CANDIDATE_GAMMA_ENVELOPE_MISSING)
        if all_have_vega and v_vals:
            vega_iv = Interval(min(v_vals), max(v_vals))
        else:
            reasons.append(O03ReasonCode.ALL_CANDIDATE_VEGA_ENVELOPE_MISSING)

    # 优先 2：OCIM V2.3.1 显式输出的全候选包络 AllCand_Dollar_Delta_Min/Max
    elif ticket.allcand_dollar_delta_min is not None and ticket.allcand_dollar_delta_max is not None:
        lo = min(ticket.allcand_dollar_delta_min, ticket.allcand_dollar_delta_max)
        hi = max(ticket.allcand_dollar_delta_min, ticket.allcand_dollar_delta_max)
        delta_iv = Interval(lo, hi)
        delta_source = "ALLCAND_V231"
        if ticket.allcand_gamma_min is not None and ticket.allcand_gamma_max is not None:
            gamma_iv = Interval(
                min(ticket.allcand_gamma_min, ticket.allcand_gamma_max),
                max(ticket.allcand_gamma_min, ticket.allcand_gamma_max),
            )
        elif is_unique_single and ticket.ref_fwd_gamma is not None:
            gamma_iv = Interval(-abs(ticket.ref_fwd_gamma), abs(ticket.ref_fwd_gamma))
        else:
            reasons.append(O03ReasonCode.ALL_CANDIDATE_GAMMA_ENVELOPE_MISSING)
            if ticket.ref_fwd_gamma is not None and not is_unique_single:
                reasons.append(O03ReasonCode.REFERENCE_GREEKS_NOT_SUBSTITUTED)

        if ticket.allcand_vega_min is not None and ticket.allcand_vega_max is not None:
            vega_iv = Interval(
                min(ticket.allcand_vega_min, ticket.allcand_vega_max),
                max(ticket.allcand_vega_min, ticket.allcand_vega_max),
            )
        elif is_unique_single and ticket.ref_fwd_vega is not None:
            vega_iv = Interval(-abs(ticket.ref_fwd_vega), abs(ticket.ref_fwd_vega))
        else:
            reasons.append(O03ReasonCode.ALL_CANDIDATE_VEGA_ENVELOPE_MISSING)
            if ticket.ref_fwd_vega is not None and not is_unique_single:
                reasons.append(O03ReasonCode.REFERENCE_GREEKS_NOT_SUBSTITUTED)

    # 优先 3：仅当严格唯一单候选（UNIQUE/DECOMPOSED_UNIQUE 且 count==1）时，单候选参考值等于全候选值
    elif is_unique_single and ticket.ref_fwd_dollar_delta is not None:
        rev = (
            ticket.ref_rev_dollar_delta
            if ticket.ref_rev_dollar_delta is not None
            else -ticket.ref_fwd_dollar_delta
        )
        delta_iv = Interval(min(ticket.ref_fwd_dollar_delta, rev), max(ticket.ref_fwd_dollar_delta, rev))
        delta_source = "UNIQUE_SINGLE_CANDIDATE"
        if ticket.ref_fwd_gamma is not None:
            gamma_iv = Interval(-abs(ticket.ref_fwd_gamma), abs(ticket.ref_fwd_gamma))
        else:
            reasons.append(O03ReasonCode.ALL_CANDIDATE_GAMMA_ENVELOPE_MISSING)
        if ticket.ref_fwd_vega is not None:
            vega_iv = Interval(-abs(ticket.ref_fwd_vega), abs(ticket.ref_fwd_vega))
        else:
            reasons.append(O03ReasonCode.ALL_CANDIDATE_VEGA_ENVELOPE_MISSING)

    # 否则：严格保持未界定，绝不回退到参考候选或 0.0
    else:
        reasons.append(O03ReasonCode.ALL_CANDIDATE_ENVELOPE_MISSING)
        if ticket.ref_fwd_dollar_delta is not None and not is_unique_single:
            reasons.append(O03ReasonCode.REFERENCE_GREEKS_NOT_SUBSTITUTED)
        if ticket.allcand_gamma_min is None or ticket.allcand_gamma_max is None:
            reasons.append(O03ReasonCode.ALL_CANDIDATE_GAMMA_ENVELOPE_MISSING)
        if ticket.allcand_vega_min is None or ticket.allcand_vega_max is None:
            reasons.append(O03ReasonCode.ALL_CANDIDATE_VEGA_ENVELOPE_MISSING)

    return RiskExposureEnvelope(
        allcand_dollar_delta_interval=delta_iv.as_tuple() if delta_iv is not None else None,
        allcand_gamma_interval=gamma_iv.as_tuple() if gamma_iv is not None else None,
        allcand_vega_interval=vega_iv.as_tuple() if vega_iv is not None else None,
        is_delta_bounded=delta_iv is not None,
        delta_envelope_source=delta_source,
        exposure_span=delta_iv.width if delta_iv is not None else None,
        reason_codes=_dedup_reasons(reasons),
    )


# ---------------------------------------------------------------------------
# 维度 3：消费已封存 O04 V1.1 的开平仓约束
# ---------------------------------------------------------------------------
def extract_open_close_constraint(ticket: O03TicketInput) -> OpenCloseConstraint:
    """从 O04AnalysisOutput 或显式界提取开仓/平仓比例区间 [α_open_min, α_open_max]。"""
    reasons: list[O03ReasonCode] = []
    feasible_behaviors: tuple[BehaviorClass, ...] = ()

    if ticket.o04_output is not None:
        o04 = ticket.o04_output
        oi_status = o04.oi_status
        feasible_behaviors = o04.behavior.feasible_behaviors
        leg_bounds = o04.behavior.leg_bounds
        if leg_bounds:
            # 保守整票开仓比例区间：跨腿取 [min(r_min), max(r_max)] 防止多腿部分平仓被低估不确定性
            open_min = min(lb.open_ratio_min for lb in leg_bounds)
            open_max = max(lb.open_ratio_max for lb in leg_bounds)
        else:
            open_min, open_max = 0.0, 1.0

        if oi_status == OIStatus.PENDING_OI:
            reasons.append(O03ReasonCode.OI_PENDING_T1_LAG)
        elif oi_status == OIStatus.OI_GAP_MULTI_DAY:
            reasons.append(O03ReasonCode.OI_GAP_MULTI_DAY)
    else:
        oi_status = ticket.oi_status_override or OIStatus.PENDING_OI
        open_min = 0.0 if ticket.open_ratio_min_override is None else max(0.0, min(1.0, float(ticket.open_ratio_min_override)))
        open_max = 1.0 if ticket.open_ratio_max_override is None else max(0.0, min(1.0, float(ticket.open_ratio_max_override)))
        if open_min > open_max:
            raise ValueError(f"open_ratio_min ({open_min}) > open_ratio_max ({open_max})")
        if oi_status == OIStatus.PENDING_OI:
            reasons.append(O03ReasonCode.OI_PENDING_T1_LAG)
        elif oi_status == OIStatus.OI_GAP_MULTI_DAY:
            reasons.append(O03ReasonCode.OI_GAP_MULTI_DAY)

    close_min = max(0.0, 1.0 - open_max)
    close_max = min(1.0, 1.0 - open_min)

    if open_min >= 1.0 - _EPS:
        cat = OpenCloseFlowCategory.NEW_RISK_FLOW
    elif open_max <= _EPS:
        cat = OpenCloseFlowCategory.RISK_REDUCTION_UNWIND
        reasons.append(O03ReasonCode.PURE_CLOSE_UNWIND_EXCLUDED_FROM_NEW_RISK)
    elif open_min > _EPS or open_max < 1.0 - _EPS:
        cat = OpenCloseFlowCategory.PARTIAL_NEW_RISK_BOUNDED
        reasons.append(O03ReasonCode.OPEN_CLOSE_AMBIGUOUS)
    else:
        cat = OpenCloseFlowCategory.UNIDENTIFIED_OPEN_CLOSE_FLOW
        reasons.append(O03ReasonCode.OPEN_CLOSE_AMBIGUOUS)

    return OpenCloseConstraint(
        oi_status=oi_status,
        open_ratio_min=open_min,
        open_ratio_max=open_max,
        close_ratio_min=close_min,
        close_ratio_max=close_max,
        category=cat,
        feasible_behaviors=feasible_behaviors,
        reason_codes=_dedup_reasons(reasons),
    )


# ---------------------------------------------------------------------------
# 维度 4：真实资金流方向与不确定性区间
# ---------------------------------------------------------------------------
def _score_to_signed_multiplier(low: float | None, high: float | None) -> Interval:
    """将未校准买方评分区间 [L, H] ⊆ [0, 1] 映射为有符号方向乘子 [2L - 1, 2H - 1] ⊆ [-1, +1]。

    反转对称性：
      若方向反转 (L, H) -> (1 - H, 1 - L)，则
      [2(1-H)-1, 2(1-L)-1] = [1 - 2H, 1 - 2L] = -[2L - 1, 2H - 1]。
    """
    if low is None or high is None:
        return Interval(-1.0, 1.0)
    lo = max(0.0, min(1.0, float(low)))
    hi = max(0.0, min(1.0, float(high)))
    if lo > hi:
        lo, hi = hi, lo
    return Interval(2.0 * lo - 1.0, 2.0 * hi - 1.0)


def compute_true_flow_interval(
    ticket: O03TicketInput,
    quote_quality: QuoteQualityResult,
    notional: NotionalDecomposition,
    exposure: RiskExposureEnvelope,
    open_close: OpenCloseConstraint,
    *,
    dedup_weight: float = 1.0,
) -> TrueFlowInterval:
    """联立全候选风险敞口、未校准方向评分区间、报价质量门控、去重权重与 O04 开平仓约束计算真实资金流区间。"""
    reasons: list[O03ReasonCode] = list(exposure.reason_codes) + list(open_close.reason_codes)
    reasons.append(O03ReasonCode.UNCALIBRATED_DIRECTION_SCORE)

    w = max(0.0, min(1.0, float(dedup_weight)))
    if w <= _EPS:
        reasons.append(O03ReasonCode.DUPLICATE_PRINT_EXCLUDED)
        return TrueFlowInterval(
            directional_delta_flow_interval=(0.0, 0.0),
            new_risk_flow_interval=(0.0, 0.0),
            unwind_flow_interval=(0.0, 0.0),
            net_premium_cashflow_interval=(0.0, 0.0) if notional.net_combo_premium_allcand_interval is not None else None,
            direction_regime=FlowDirectionRegime.ZERO_EXACT,
            identifiability_tier=FlowIdentifiabilityTier.IDENTIFIABLE_BOUND,
            calibration_status=ticket.calibration_status,
            reason_codes=_dedup_reasons(reasons),
        )

    if not quote_quality.is_valid:
        reasons.append(O03ReasonCode.QUOTE_TS_STALE_OR_MISSING)

    # 未界定全候选敞口：绝不伪造 0.0 资金流
    if not exposure.is_delta_bounded or exposure.allcand_dollar_delta_interval is None:
        return TrueFlowInterval(
            directional_delta_flow_interval=None,
            new_risk_flow_interval=None,
            unwind_flow_interval=None,
            net_premium_cashflow_interval=None,
            direction_regime=FlowDirectionRegime.UNCERTAIN_UNBOUNDED,
            identifiability_tier=FlowIdentifiabilityTier.NON_IDENTIFIABLE,
            calibration_status=ticket.calibration_status,
            reason_codes=_dedup_reasons(reasons),
        )

    full_env = Interval(*exposure.allcand_dollar_delta_interval)
    dir_iv: Interval
    net_prem_iv: Interval | None = None

    # 情况 A：提供逐候选完整明细 -> 逐候选独立区间乘法后取凸包（严格满足反转对称性）
    if ticket.candidate_exposures:
        cand_dir_ivs: list[Interval] = []
        cand_prem_ivs: list[Interval] = []
        cand_signs_seen: set[int] = set()

        for c in ticket.candidate_exposures:
            if not quote_quality.is_valid:
                mult = Interval(-1.0, 1.0)
            else:
                mult = _score_to_signed_multiplier(c.buy_score_low, c.buy_score_high)
            c_flow = interval_scale(mult, c.fwd_dollar_delta * w)
            cand_dir_ivs.append(c_flow)
            if c_flow.is_strictly_positive():
                cand_signs_seen.add(1)
            elif c_flow.is_strictly_negative():
                cand_signs_seen.add(-1)
            else:
                cand_signs_seen.add(0)

            if ticket.legs and len(c.leg_signs) == len(ticket.legs):
                net_prem_fwd = sum(s * lg.gross_notional for s, lg in zip(c.leg_signs, ticket.legs))
                cand_prem_ivs.append(interval_scale(mult, net_prem_fwd * w))

        if 1 in cand_signs_seen and -1 in cand_signs_seen:
            reasons.append(O03ReasonCode.MULTI_CANDIDATE_DISAGREEMENT)

        dir_iv = interval_hull(cand_dir_ivs)
        if cand_prem_ivs:
            net_prem_iv = interval_hull(cand_prem_ivs)

    # 情况 B：仅提供 V2.3.1 票级摘要字段
    else:
        scaled_full_env = interval_scale(full_env, w)
        if not quote_quality.is_valid:
            # 报价门控阻断：强制退化为全候选最大不确定包络
            dir_iv = scaled_full_env
        elif ticket.candidate_regime_consensus.upper() in {"DISAGREEMENT", "CONFLICT", "MIXED"}:
            reasons.append(O03ReasonCode.MULTI_CANDIDATE_DISAGREEMENT)
            dir_iv = scaled_full_env
        elif (
            ticket.allcand_expected_dollar_delta_min is not None
            and ticket.allcand_expected_dollar_delta_max is not None
            and ticket.buy_score_low is not None
            and ticket.buy_score_high is not None
        ):
            mult = _score_to_signed_multiplier(ticket.buy_score_low, ticket.buy_score_high)
            exp_lo = min(ticket.allcand_expected_dollar_delta_min, ticket.allcand_expected_dollar_delta_max) * w
            exp_hi = max(ticket.allcand_expected_dollar_delta_min, ticket.allcand_expected_dollar_delta_max) * w
            if mult.contains_zero():
                # 评分区间跨 0.5 时，真实资金流区间必须包含 0（取期望包络与 0 的凸包）
                dir_iv = Interval(min(exp_lo, 0.0), max(exp_hi, 0.0))
            else:
                # 评分区间严格在 0.5 单侧：以全候选期望包络为界，并截断于全候选物理包络内
                lo = max(scaled_full_env.low, exp_lo)
                hi = min(scaled_full_env.high, exp_hi)
                if lo > hi:
                    dir_iv = scaled_full_env
                else:
                    dir_iv = Interval(lo, hi)
        elif (
            ticket.reasonable_candidate_count == 1
            and ticket.v23_structure_match_tier in _UNIQUE_TIERS
            and ticket.ref_fwd_dollar_delta is not None
        ):
            mult = _score_to_signed_multiplier(ticket.buy_score_low, ticket.buy_score_high)
            dir_iv = interval_scale(mult, ticket.ref_fwd_dollar_delta * w)
        else:
            dir_iv = scaled_full_env

        if notional.net_combo_premium_allcand_interval is not None:
            p_env = Interval(*notional.net_combo_premium_allcand_interval)
            if not quote_quality.is_valid:
                net_prem_iv = interval_mul(Interval(-1.0, 1.0), p_env)
            else:
                mult = _score_to_signed_multiplier(ticket.buy_score_low, ticket.buy_score_high)
                net_prem_iv = interval_mul(mult, p_env)

    # 联合 O04 开平仓可行区间：精确区间乘法分离「新风险流入」与「平仓去风险流」
    open_iv = Interval(open_close.open_ratio_min, open_close.open_ratio_max)
    close_iv = Interval(open_close.close_ratio_min, open_close.close_ratio_max)
    new_risk_iv = interval_mul(open_iv, dir_iv)
    unwind_iv = interval_mul(close_iv, dir_iv)

    regime = _classify_interval_regime(dir_iv, quote_valid=quote_quality.is_valid)

    # 三层可识别性分层
    if not quote_quality.is_valid:
        tier = FlowIdentifiabilityTier.NON_IDENTIFIABLE
    elif regime in (FlowDirectionRegime.STRICT_POSITIVE_FLOW, FlowDirectionRegime.STRICT_NEGATIVE_FLOW):
        if open_close.category in (OpenCloseFlowCategory.NEW_RISK_FLOW, OpenCloseFlowCategory.RISK_REDUCTION_UNWIND):
            tier = FlowIdentifiabilityTier.IDENTIFIABLE_BOUND
        else:
            tier = FlowIdentifiabilityTier.PARTIALLY_IDENTIFIABLE
    else:
        tier = FlowIdentifiabilityTier.PARTIALLY_IDENTIFIABLE

    return TrueFlowInterval(
        directional_delta_flow_interval=dir_iv.as_tuple(),
        new_risk_flow_interval=new_risk_iv.as_tuple(),
        unwind_flow_interval=unwind_iv.as_tuple(),
        net_premium_cashflow_interval=net_prem_iv.as_tuple() if net_prem_iv is not None else None,
        direction_regime=regime,
        identifiability_tier=tier,
        calibration_status=ticket.calibration_status,
        reason_codes=_dedup_reasons(reasons),
    )


# ---------------------------------------------------------------------------
# 单票评估 + 严格因果流水线（拆单聚类与重复统计控制）
# ---------------------------------------------------------------------------
def evaluate_o03_ticket(
    ticket: O03TicketInput,
    *,
    dedup_weight: float = 1.0,
    causal_cluster: CausalClusterState | None = None,
    max_quote_delay_ms: float = DEFAULT_MAX_QUOTE_DELAY_MS,
    min_quote_delay_ms: float = DEFAULT_MIN_QUOTE_DELAY_MS,
) -> O03TicketOutput:
    """对单张期权票据执行 O03 四维分离与不确定性区间评估。"""
    qq = evaluate_quote_quality(
        ticket.quote_time,
        ticket.quote_delay_ms,
        max_delay_ms=max_quote_delay_ms,
        min_delay_ms=min_quote_delay_ms,
    )
    notional = compute_notional_decomposition(ticket, dedup_weight=dedup_weight)
    exposure = compute_all_candidate_exposure(ticket)
    open_close = extract_open_close_constraint(ticket)
    true_flow = compute_true_flow_interval(
        ticket,
        qq,
        notional,
        exposure,
        open_close,
        dedup_weight=dedup_weight,
    )

    if causal_cluster is None:
        sig = _canonical_cluster_signature(ticket)
        print_ids = _extract_ticket_print_ids(ticket)
        causal_cluster = CausalClusterState(
            is_duplicate_excluded=(dedup_weight <= _EPS),
            duplicate_print_ids=(),
            unseen_print_ids=print_ids,
            dedup_weight=dedup_weight,
            cluster_id=f"{sig}#1",
            cluster_signature=sig,
            cluster_member_index=1,
            causal_cluster_count_so_far=1 if dedup_weight > _EPS else 0,
            causal_cluster_cum_gross_notional=notional.dedup_gross_leg_notional,
            causal_cluster_cum_flow_interval=true_flow.directional_delta_flow_interval,
        )

    all_reasons = list(true_flow.reason_codes)
    if causal_cluster.is_duplicate_excluded:
        all_reasons.append(O03ReasonCode.DUPLICATE_PRINT_EXCLUDED)
    elif causal_cluster.duplicate_print_ids:
        all_reasons.append(O03ReasonCode.PARTIAL_DUPLICATE_LEGS_EXCLUDED)
    if causal_cluster.causal_cluster_count_so_far > 1:
        all_reasons.append(O03ReasonCode.SPLIT_ORDER_CLUSTERED)
    all_reasons.append(O03ReasonCode.SAME_ENTITY_UNVERIFIED)

    return O03TicketOutput(
        module_id=MODULE_ID,
        module_version=MODULE_VERSION,
        framework_ref=FRAMEWORK_REF,
        production_weight=PRODUCTION_WEIGHT,
        calibration_status=ticket.calibration_status,
        entity_identity_status=ENTITY_IDENTITY_STATUS,
        ticket_id=ticket.ticket_id,
        symbol=ticket.symbol,
        trade_date=ticket.trade_date,
        timestamp_ms=ticket.timestamp_ms,
        quote_quality=qq,
        notional=notional,
        exposure=exposure,
        open_close=open_close,
        true_flow=true_flow,
        causal_cluster=causal_cluster,
        overall_identifiability=true_flow.identifiability_tier,
        all_reason_codes=_dedup_reasons(all_reasons),
    )


def _extract_ticket_print_ids(ticket: O03TicketInput) -> tuple[str, ...]:
    ids: list[str] = []
    for pid in ticket.trade_print_ids:
        if pid and pid not in ids:
            ids.append(pid)
    for lg in ticket.legs:
        if lg.print_id and lg.print_id not in ids:
            ids.append(lg.print_id)
    return tuple(ids)


def _compute_causal_dedup_weight(
    ticket: O03TicketInput,
    seen_print_ids: set[str],
) -> tuple[float, tuple[str, ...], tuple[str, ...]]:
    """计算严格因果的逐笔去重权重（支持整票去重与多腿/单腿部分重叠去重）。"""
    all_ids = _extract_ticket_print_ids(ticket)
    if not all_ids:
        return 1.0, (), ()

    dup_ids = tuple(pid for pid in all_ids if pid in seen_print_ids)
    unseen_ids = tuple(pid for pid in all_ids if pid not in seen_print_ids)

    if not dup_ids:
        return 1.0, (), unseen_ids
    if not unseen_ids:
        return 0.0, dup_ids, ()

    # 部分重叠：按未见腿的毛金额占比精确折算权重（无腿明细时按 print_id 占比）
    if ticket.legs and all(lg.print_id is not None for lg in ticket.legs):
        total_notional = sum(lg.gross_notional for lg in ticket.legs)
        if total_notional > _EPS:
            unseen_notional = sum(
                lg.gross_notional for lg in ticket.legs if lg.print_id not in seen_print_ids
            )
            return max(0.0, min(1.0, unseen_notional / total_notional)), dup_ids, unseen_ids

    return len(unseen_ids) / len(all_ids), dup_ids, unseen_ids


def aggregate_o03_flow(
    outputs: Sequence[O03TicketOutput],
    *,
    symbol: str = "ALL",
) -> O03AggregateFlow:
    """聚合全候选风险敞口与真实资金流区间。

    关键纪律：
      1. 缺失全候选包络的票据计入 missing_exposure_count，绝不静默当作 0.0。
      2. 已去重排除的重复成交不重复计入毛金额或资金流区间。
      3. 严格保证 dedup_gross_notional_sum <= raw_gross_notional_sum。
    """
    total_cnt = len(outputs)
    dup_cnt = sum(1 for o in outputs if o.causal_cluster.is_duplicate_excluded)
    non_dup = [o for o in outputs if not o.causal_cluster.is_duplicate_excluded]

    raw_notional_sum = sum(o.notional.raw_gross_leg_notional for o in outputs)
    dedup_notional_sum = sum(o.notional.dedup_gross_leg_notional for o in outputs)

    bounded = [o for o in non_dup if o.exposure.is_delta_bounded and o.exposure.allcand_dollar_delta_interval is not None]
    missing_cnt = len(non_dup) - len(bounded)

    reasons: list[O03ReasonCode] = [O03ReasonCode.UNCALIBRATED_DIRECTION_SCORE, O03ReasonCode.SAME_ENTITY_UNVERIFIED]
    if dup_cnt > 0:
        reasons.append(O03ReasonCode.DUPLICATE_PRINT_EXCLUDED)
    if missing_cnt > 0:
        reasons.append(O03ReasonCode.MISSING_EXPOSURE_EXCLUDED_FROM_SUM)
        reasons.append(O03ReasonCode.ALL_CANDIDATE_ENVELOPE_MISSING)
    if any(not o.quote_quality.is_valid for o in non_dup):
        reasons.append(O03ReasonCode.QUOTE_TS_STALE_OR_MISSING)

    if not bounded:
        env_sum = None
        span_sum = None
        dir_sum = None
        new_sum = None
        unw_sum = None
        regime = FlowDirectionRegime.ZERO_EXACT if not non_dup else FlowDirectionRegime.UNCERTAIN_UNBOUNDED
        tier = FlowIdentifiabilityTier.IDENTIFIABLE_BOUND if not non_dup else FlowIdentifiabilityTier.NON_IDENTIFIABLE
    else:
        env_acc = Interval(0.0, 0.0)
        dir_acc = Interval(0.0, 0.0)
        new_acc = Interval(0.0, 0.0)
        unw_acc = Interval(0.0, 0.0)
        span_acc = 0.0
        for o in bounded:
            w = o.causal_cluster.dedup_weight
            e_iv = interval_scale(Interval(*o.exposure.allcand_dollar_delta_interval), w)  # type: ignore[arg-type]
            env_acc = interval_add(env_acc, e_iv)
            span_acc += e_iv.width
            if o.true_flow.directional_delta_flow_interval is not None:
                dir_acc = interval_add(dir_acc, Interval(*o.true_flow.directional_delta_flow_interval))
            if o.true_flow.new_risk_flow_interval is not None:
                new_acc = interval_add(new_acc, Interval(*o.true_flow.new_risk_flow_interval))
            if o.true_flow.unwind_flow_interval is not None:
                unw_acc = interval_add(unw_acc, Interval(*o.true_flow.unwind_flow_interval))

        env_sum = env_acc.as_tuple()
        span_sum = span_acc
        dir_sum = dir_acc.as_tuple()
        new_sum = new_acc.as_tuple()
        unw_sum = unw_acc.as_tuple()

        if missing_cnt > 0:
            # 存在未界定缺失票据时，组合真实方向无法断言为严格单边
            regime = FlowDirectionRegime.UNCERTAIN_UNBOUNDED
            tier = FlowIdentifiabilityTier.NON_IDENTIFIABLE
        elif all(not o.quote_quality.is_valid for o in bounded):
            regime = FlowDirectionRegime.UNCERTAIN_QUOTE_GATED
            tier = FlowIdentifiabilityTier.NON_IDENTIFIABLE
        else:
            all_quote_ok = all(o.quote_quality.is_valid for o in bounded)
            regime = _classify_interval_regime(dir_acc, quote_valid=True)
            if regime in (FlowDirectionRegime.STRICT_POSITIVE_FLOW, FlowDirectionRegime.STRICT_NEGATIVE_FLOW) and all_quote_ok:
                tier = FlowIdentifiabilityTier.IDENTIFIABLE_BOUND
            else:
                tier = FlowIdentifiabilityTier.PARTIALLY_IDENTIFIABLE

    return O03AggregateFlow(
        symbol=symbol,
        total_ticket_count=total_cnt,
        non_duplicate_ticket_count=len(non_dup),
        duplicate_excluded_count=dup_cnt,
        bounded_exposure_count=len(bounded),
        missing_exposure_count=missing_cnt,
        has_unbounded_missing_tickets=(missing_cnt > 0),
        raw_gross_notional_sum=raw_notional_sum,
        dedup_gross_notional_sum=dedup_notional_sum,
        allcand_dollar_delta_envelope_sum=env_sum,
        exposure_uncertainty_span_sum=span_sum,
        directional_delta_flow_interval_sum=dir_sum,
        new_risk_flow_interval_sum=new_sum,
        unwind_flow_interval_sum=unw_sum,
        direction_regime=regime,
        overall_identifiability=tier,
        reason_codes=_dedup_reasons(reasons),
    )


def run_o03_flow_pipeline(
    tickets: Sequence[O03TicketInput],
    *,
    cluster_window_ms: float = DEFAULT_CAUSAL_CLUSTER_WINDOW_MS,
    max_quote_delay_ms: float = DEFAULT_MAX_QUOTE_DELAY_MS,
    min_quote_delay_ms: float = DEFAULT_MIN_QUOTE_DELAY_MS,
) -> O03PipelineResult:
    """严格因果执行 O03 资金流去重、拆单聚类与多票聚合流水线。

    因果不变性定理：
      输入按 (timestamp_ms, 原始顺序索引) 稳定排序后单遍前向扫描；
      任意时刻 t 的去重状态与拆单聚类仅依赖 t' <= t 的已到达事件，
      追加或修改任意 t'' > t 的未来成交不会改变任何 t' <= t 的输出。
    """
    if cluster_window_ms < 0.0:
        raise ValueError(f"cluster_window_ms must be >= 0, got {cluster_window_ms}")

    indexed = sorted(enumerate(tickets), key=lambda pair: (pair[1].timestamp_ms, pair[0]))

    seen_print_ids: set[str] = set()
    # 每个 signature 维护当前活跃因果簇状态（仅保留 <= t 的历史）
    active_clusters: dict[str, dict[str, Any]] = {}
    cluster_seq_counter: dict[str, int] = {}

    outputs_by_orig_idx: dict[int, O03TicketOutput] = {}

    for orig_idx, ticket in indexed:
        dedup_w, dup_ids, unseen_ids = _compute_causal_dedup_weight(ticket, seen_print_ids)
        is_dup_excl = dedup_w <= _EPS
        sig = _canonical_cluster_signature(ticket)

        # 先计算本票基础评估以获取本票净流区间与毛金额
        prelim = evaluate_o03_ticket(
            ticket,
            dedup_weight=dedup_w,
            max_quote_delay_ms=max_quote_delay_ms,
            min_quote_delay_ms=min_quote_delay_ms,
        )

        # 严格因果拆单聚类：[t - cluster_window_ms, t]
        prev = active_clusters.get(sig)
        if is_dup_excl:
            # 重复成交不开启新簇，也不增加因果簇计数与金额
            cid = prev["cluster_id"] if prev is not None else f"{sig}#DUP"
            c_state = CausalClusterState(
                is_duplicate_excluded=True,
                duplicate_print_ids=dup_ids,
                unseen_print_ids=unseen_ids,
                dedup_weight=0.0,
                cluster_id=cid,
                cluster_signature=sig,
                cluster_member_index=0,
                causal_cluster_count_so_far=prev["count"] if prev is not None else 0,
                causal_cluster_cum_gross_notional=prev["cum_notional"] if prev is not None else 0.0,
                causal_cluster_cum_flow_interval=prev["cum_flow"] if prev is not None else None,
            )
        else:
            if prev is not None and (ticket.timestamp_ms - prev["last_ts_ms"]) <= cluster_window_ms + _EPS:
                new_count = prev["count"] + 1
                new_notional = prev["cum_notional"] + prelim.notional.dedup_gross_leg_notional
                if prev["cum_flow"] is not None and prelim.true_flow.directional_delta_flow_interval is not None:
                    new_flow: tuple[float, float] | None = interval_add(
                        Interval(*prev["cum_flow"]),
                        Interval(*prelim.true_flow.directional_delta_flow_interval),
                    ).as_tuple()
                else:
                    new_flow = None
                cid = prev["cluster_id"]
            else:
                seq = cluster_seq_counter.get(sig, 0) + 1
                cluster_seq_counter[sig] = seq
                cid = f"{sig}#{seq}"
                new_count = 1
                new_notional = prelim.notional.dedup_gross_leg_notional
                new_flow = prelim.true_flow.directional_delta_flow_interval

            active_clusters[sig] = {
                "cluster_id": cid,
                "last_ts_ms": ticket.timestamp_ms,
                "count": new_count,
                "cum_notional": new_notional,
                "cum_flow": new_flow,
            }
            c_state = CausalClusterState(
                is_duplicate_excluded=False,
                duplicate_print_ids=dup_ids,
                unseen_print_ids=unseen_ids,
                dedup_weight=dedup_w,
                cluster_id=cid,
                cluster_signature=sig,
                cluster_member_index=new_count,
                causal_cluster_count_so_far=new_count,
                causal_cluster_cum_gross_notional=new_notional,
                causal_cluster_cum_flow_interval=new_flow,
            )

        # 将本票未见 print_id 记入因果已见集合（仅影响后续 t' >= t）
        for pid in unseen_ids:
            seen_print_ids.add(pid)

        final_out = evaluate_o03_ticket(
            ticket,
            dedup_weight=dedup_w,
            causal_cluster=c_state,
            max_quote_delay_ms=max_quote_delay_ms,
            min_quote_delay_ms=min_quote_delay_ms,
        )
        outputs_by_orig_idx[orig_idx] = final_out

    ordered_outputs = tuple(outputs_by_orig_idx[i] for i in range(len(tickets)))

    by_sym_groups: dict[str, list[O03TicketOutput]] = {}
    for o in ordered_outputs:
        by_sym_groups.setdefault(o.symbol, []).append(o)

    by_symbol = {
        sym: aggregate_o03_flow(group, symbol=sym)
        for sym, group in sorted(by_sym_groups.items())
    }
    overall = aggregate_o03_flow(ordered_outputs, symbol="ALL")

    return O03PipelineResult(
        module_id=MODULE_ID,
        module_version=MODULE_VERSION,
        production_weight=PRODUCTION_WEIGHT,
        calibration_status=CALIBRATION_STATUS,
        ticket_outputs=ordered_outputs,
        by_symbol=by_symbol,
        overall=overall,
    )


# ---------------------------------------------------------------------------
# 支柱 5：多日资金流持续性追踪（严格美股交易日历对齐 + 跨日断链）
# ---------------------------------------------------------------------------
def track_multiday_flow_persistence(
    symbol: str,
    observations: Sequence[DailyFlowObservation],
    *,
    trading_calendar: Sequence[str] | None = None,
    decay_lambda: float = 0.85,
    rolling_window: int = 5,
) -> MultiDayFlowPersistenceResult:
    """追踪多日真实资金流区间持续性。

    严格数学纪律：
      1. 复用 O04 V1.1 的 trading_days_between 校验相邻交易日（自动识别周末与 NYSE 节假日）；
         若相邻观测间存在缺失交易日（gap > 1），强制断链（streak 重置为 0，标记 TRADING_DAY_GAP）。
      2. 仅当某日完整资金流区间严格 > 0（或严格 < 0）且 missing_exposure_count == 0 时，
         持续性连击数才递增；区间跨零或存在未界定缺失票据时连击归零。
      3. 明确标注 entity_identity_status = HYPOTHETICAL_UNVERIFIED_AGGREGATE_FLOW，
         institutional_identity_confirmed = False（不宣称已确认单一机构身份）。
    """
    if not (0.0 < decay_lambda <= 1.0):
        raise ValueError(f"decay_lambda must be in (0, 1], got {decay_lambda}")
    if rolling_window < 1:
        raise ValueError(f"rolling_window must be >= 1, got {rolling_window}")

    states: list[MultiDayFlowState] = []
    global_reasons: list[O03ReasonCode] = [
        O03ReasonCode.SAME_ENTITY_UNVERIFIED,
        O03ReasonCode.UNCALIBRATED_DIRECTION_SCORE,
    ]

    prev_date: str | None = None
    streak = 0
    max_abs_streak = 0
    gap_reset_count = 0

    cum_iv: Interval | None = Interval(0.0, 0.0)
    ema_iv: Interval | None = None
    rolling_buf: list[Interval] = []

    for obs in observations:
        day_reasons: list[O03ReasonCode] = [O03ReasonCode.SAME_ENTITY_UNVERIFIED]
        gap: int | None = None
        gap_reset = False

        if not is_trading_day(obs.trade_date, trading_calendar=trading_calendar):
            day_reasons.append(O03ReasonCode.NON_TRADING_DAY_OBSERVATION)

        if prev_date is not None:
            gap = trading_days_between(prev_date, obs.trade_date, trading_calendar=trading_calendar)
            if gap is None or gap <= 0:
                gap_reset = True
                gap_reset_count += 1
                day_reasons.append(O03ReasonCode.INVALID_DATE_ORDER)
                streak = 0
                ema_iv = None
                rolling_buf.clear()
            elif gap > 1:
                gap_reset = True
                gap_reset_count += 1
                day_reasons.append(O03ReasonCode.TRADING_DAY_GAP)
                streak = 0
                ema_iv = None
                rolling_buf.clear()

        has_missing = obs.missing_exposure_count > 0
        if has_missing:
            day_reasons.append(O03ReasonCode.MISSING_EXPOSURE_EXCLUDED_FROM_SUM)
            day_reasons.append(O03ReasonCode.UNBOUNDED_EXPOSURE_BREAKS_STREAK)

        if obs.oi_status == OIStatus.PENDING_OI:
            day_reasons.append(O03ReasonCode.OI_PENDING_T1_LAG)
        elif obs.oi_status == OIStatus.OI_GAP_MULTI_DAY:
            day_reasons.append(O03ReasonCode.OI_GAP_MULTI_DAY)

        day_iv = Interval(*obs.directional_flow_interval) if obs.directional_flow_interval is not None else None

        if day_iv is None or has_missing:
            regime = FlowDirectionRegime.UNCERTAIN_UNBOUNDED
            tier = FlowIdentifiabilityTier.NON_IDENTIFIABLE
            streak = 0
            # 一旦当日存在未界定敞口，累计/EMA/滚动区间无法继续保持紧致有界，显式置 None
            cum_iv = None
            ema_iv = None
            rolling_buf.clear()
            roll_out = None
        else:
            regime = _classify_interval_regime(day_iv, quote_valid=(obs.quote_valid_ratio > _EPS))
            if regime == FlowDirectionRegime.STRICT_POSITIVE_FLOW:
                streak = (streak + 1) if streak > 0 else 1
                tier = FlowIdentifiabilityTier.IDENTIFIABLE_BOUND
            elif regime == FlowDirectionRegime.STRICT_NEGATIVE_FLOW:
                streak = (streak - 1) if streak < 0 else -1
                tier = FlowIdentifiabilityTier.IDENTIFIABLE_BOUND
            else:
                streak = 0
                tier = (
                    FlowIdentifiabilityTier.NON_IDENTIFIABLE
                    if regime == FlowDirectionRegime.UNCERTAIN_QUOTE_GATED
                    else FlowIdentifiabilityTier.PARTIALLY_IDENTIFIABLE
                )

            if cum_iv is not None:
                cum_iv = interval_add(cum_iv, day_iv)
            ema_iv = day_iv if ema_iv is None else interval_add(interval_scale(ema_iv, decay_lambda), day_iv)
            rolling_buf.append(day_iv)
            if len(rolling_buf) > rolling_window:
                rolling_buf.pop(0)
            r_acc = Interval(0.0, 0.0)
            for riv in rolling_buf:
                r_acc = interval_add(r_acc, riv)
            roll_out = r_acc.as_tuple()

        max_abs_streak = max(max_abs_streak, abs(streak))
        global_reasons.extend(day_reasons)

        states.append(
            MultiDayFlowState(
                trade_date=obs.trade_date,
                trading_day_gap_from_prev=gap,
                gap_reset=gap_reset,
                daily_direction_regime=regime,
                signed_persistence_streak=streak,
                cumulative_flow_interval=cum_iv.as_tuple() if cum_iv is not None else None,
                ema_flow_interval=ema_iv.as_tuple() if ema_iv is not None else None,
                rolling_flow_interval=roll_out,
                identifiability_tier=tier,
                reason_codes=_dedup_reasons(day_reasons),
            )
        )
        prev_date = obs.trade_date

    return MultiDayFlowPersistenceResult(
        symbol=symbol,
        states=tuple(states),
        final_persistence_streak=streak,
        max_abs_persistence_streak=max_abs_streak,
        gap_reset_count=gap_reset_count,
        final_cumulative_flow_interval=cum_iv.as_tuple() if cum_iv is not None else None,
        entity_identity_status=ENTITY_IDENTITY_STATUS,
        institutional_identity_confirmed=False,
        production_weight=PRODUCTION_WEIGHT,
        calibration_status=CALIBRATION_STATUS,
        reason_codes=_dedup_reasons(global_reasons),
    )


# ---------------------------------------------------------------------------
# 支柱 6：已封存 O02 V2.3.1 + O04 V1.1 只读组合适配器
# ---------------------------------------------------------------------------
def adapt_o02_o04_to_o03(
    v231_record: Mapping[str, Any],
    o04_output: O04AnalysisOutput | None = None,
    *,
    timestamp_ms: float = 0.0,
    legs: Sequence[FlowLegSpec] = (),
    candidate_exposures: Sequence[CandidateExposureSpec] = (),
    trade_print_ids: Sequence[str] = (),
    quote_time: str | None = None,
    quote_delay_ms: float | None = None,
) -> O03TicketInput:
    """只读消费已封存 OCIM V2.3.1 记录字典与 O04 V1.1 输出对象，构造 O03TicketInput。"""
    q_time = quote_time if quote_time is not None else (
        str(v231_record.get("报价时间")) if v231_record.get("报价时间") is not None else None
    )
    q_delay = quote_delay_ms if quote_delay_ms is not None else _parse_float(v231_record.get("报价延迟ms"))

    # 若未显式传入报价质量但 O04 腿记录中已带有效报价质量，则只读继承最差腿状态
    if q_time is None and q_delay is None and o04_output is not None and o04_output.behavior.leg_bounds:
        leg_qqs = [lb.quote_quality for lb in o04_output.behavior.leg_bounds if lb.quote_quality is not None]
        if leg_qqs:
            if all(q.is_valid for q in leg_qqs):
                worst = max(leg_qqs, key=lambda q: abs(q.quote_delay_ms or 0.0))
                q_time = worst.quote_time
                q_delay = worst.quote_delay_ms
            else:
                bad = next(q for q in leg_qqs if not q.is_valid)
                q_time = bad.quote_time
                q_delay = bad.quote_delay_ms

    return O03TicketInput(
        ticket_id=str(v231_record.get("Ticket_ID", "")),
        symbol=str(v231_record.get("Symbol", "")),
        trade_date=str(v231_record.get("Date", "")),
        timestamp_ms=float(timestamp_ms),
        legs=tuple(legs),
        raw_notional_fallback=_parse_float(v231_record.get("Notional")),
        v23_structure_match_tier=str(v231_record.get("V23_Structure_Match_Tier", "UNKNOWN")),
        v23_structure=str(v231_record.get("V23_Structure", "UNKNOWN")),
        reasonable_candidate_count=max(1, _parse_int(v231_record.get("Reasonable_Candidate_Count"), 1)),
        candidate_regime_consensus=str(v231_record.get("Candidate_Regime_Consensus", "UNCLEAR")),
        buy_score_low=_parse_float(v231_record.get("Buy_Score_Interval_Low")),
        buy_score_high=_parse_float(v231_record.get("Buy_Score_Interval_High")),
        calibration_status=str(v231_record.get("Calibration_Status", CALIBRATION_STATUS)),
        allcand_dollar_delta_min=_parse_float(v231_record.get("AllCand_Dollar_Delta_Min")),
        allcand_dollar_delta_max=_parse_float(v231_record.get("AllCand_Dollar_Delta_Max")),
        allcand_expected_dollar_delta_min=_parse_float(v231_record.get("AllCand_Expected_Dollar_Delta_Min")),
        allcand_expected_dollar_delta_max=_parse_float(v231_record.get("AllCand_Expected_Dollar_Delta_Max")),
        allcand_gamma_min=_parse_float(v231_record.get("AllCand_Gamma_Min")),
        allcand_gamma_max=_parse_float(v231_record.get("AllCand_Gamma_Max")),
        allcand_vega_min=_parse_float(v231_record.get("AllCand_Vega_Min")),
        allcand_vega_max=_parse_float(v231_record.get("AllCand_Vega_Max")),
        ref_fwd_dollar_delta=_parse_float(v231_record.get("Fwd_Dollar_Delta")),
        ref_rev_dollar_delta=_parse_float(v231_record.get("Rev_Dollar_Delta")),
        ref_fwd_gamma=_parse_float(v231_record.get("Fwd_Gamma")),
        ref_fwd_vega=_parse_float(v231_record.get("Fwd_Vega")),
        candidate_exposures=tuple(candidate_exposures),
        quote_time=q_time,
        quote_delay_ms=q_delay,
        o04_output=o04_output,
        trade_print_ids=tuple(trade_print_ids),
    )
