"""SQRC-OIE O03 V1.1: 期权资金流数学研究模块（独立研究模块，权重 0.0）。

所属框架：SQRC V3.0 统一框架（shared/设计/SQRC-V3.0-统一框架.md，第五引擎 SQRC-OIE -> O03 期权资金流）
上游只读衔接（绝对不修改已封存代码）：
  - 已封存 O02：SQRC-OCIM V2.3.1（research/option_combo_v2_3.py，PR #270，合并提交 9a783fa）
  - 已封存 O04：SQRC-OIE O04 V1.1（research/o04_oi_behavior.py，PR #272，合并提交 0a1ce1c）

V1.1 八项核心数学整改：
  1. 未校准评分加权 Delta（UncalibratedScoreWeightedDelta）与物理可行敞口（PhysicalFeasibleExposure）、
     真实资金流区间（TrueFlowInterval）三者严格分离，绝不用未校准点评分或评分区间收窄物理可行边界。
  2. 新开仓敞口与平仓敞口必须逐腿使用 O04 单腿开平仓精确界 [q_open_min, q_open_max] / [q_close_min, q_close_max]
     及单腿单位 Greeks 计算，再按全候选聚合；缺失逐腿 Greeks 或逐腿界时显式置 None，严禁用整票开仓比例乘净 Delta。
  3. 部分重复成交必须逐腿去重（dedup_qty_i = q_i - dup_qty_i）并按剩余腿重算净权利金与 Greeks，
     彻底废除以成交金额占比折算风险敞口的错误做法；无法逐腿重算时显式置 None。
  4. 全候选明细严格校验完整性（len(observed) == Reasonable_Candidate_Count 且所有候选 Greeks 有限可算）；
     缺失候选时严禁输出虚假完整包络，完整包络置 None，已观测子集仅记录在独立诊断字段。
  5. 聚合层缺失敞口时，严格分离输出「已覆盖样本部分合计（covered_sample_partial_*）」与
     「完整总量状态（complete_total_status = COMPLETE | UNKNOWN_INCOMPLETE_COVERAGE, complete_total_* = None）」。
  6. 完善五大工程/数学校验：美股交易日校验、逐腿报价覆盖率门控、跨日完整日期时间戳隔离、
     Print ID 作用域限定为 (trade_date, contract, print_id)、严格因果 100ms 拆单聚类校验。
  7. 严格对齐已封存 O02 V2.3.1 真实输出字段与枚举（V23_Direction_Regime / Candidate_Regime_Consensus /
     Candidate_Regimes / Reasonable_Candidate_Count / AllCand_Exposure_Candidate_Count）及已封存 O04 V1.1
     逐腿 TicketLegBound 接口。
  8. 保持研究纪律：PRODUCTION_WEIGHT = 0.0，CALIBRATION_STATUS = "UNCALIBRATED"，不动已封存 O02/O04。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from math import gcd
from typing import Any, Mapping, Sequence

try:
    from research.o04_oi_behavior import (
        BehaviorClass,
        DEFAULT_MAX_QUOTE_DELAY_MS,
        DEFAULT_MIN_QUOTE_DELAY_MS,
        O04AnalysisOutput,
        OIStatus,
        QuoteQualityResult,
        TicketLegBound,
        evaluate_quote_quality,
        is_trading_day,
        trading_days_between,
    )
except ImportError:  # pragma: no cover - 支持从 research/ 目录直接运行
    from o04_oi_behavior import (  # type: ignore[no-redef]
        BehaviorClass,
        DEFAULT_MAX_QUOTE_DELAY_MS,
        DEFAULT_MIN_QUOTE_DELAY_MS,
        O04AnalysisOutput,
        OIStatus,
        QuoteQualityResult,
        TicketLegBound,
        evaluate_quote_quality,
        is_trading_day,
        trading_days_between,
    )


# ---------------------------------------------------------------------------
# 治理与研究纪律常量（硬约束）
# ---------------------------------------------------------------------------
MODULE_ID: str = "SQRC-OIE-O03"
MODULE_VERSION: str = "1.1.0-research"
RESEARCH_MODE: bool = True
PRODUCTION_WEIGHT: float = 0.0
CALIBRATION_STATUS: str = "UNCALIBRATED"
ENTITY_IDENTITY_STATUS: str = "HYPOTHETICAL_UNVERIFIED_AGGREGATE_FLOW"
DEFAULT_CAUSAL_CLUSTER_WINDOW_MS: float = 100.0

_EPS: float = 1e-9
_UNIQUE_TIERS: frozenset[str] = frozenset({"UNIQUE", "DECOMPOSED_UNIQUE"})

# 已封存 O02 V2.3.1（research/option_combo_v2_3.py）真实输出的方向枚举集合
O02_DIRECTION_REGIMES: frozenset[str] = frozenset(
    {
        "INTERVAL_BUY",
        "INTERVAL_SELL",
        "SCORE_LEAN_BUY",
        "SCORE_LEAN_SELL",
        "AMBIGUOUS_OR_UNOBSERVED",
    }
)
O02_STRICT_DIRECTION_REGIMES: frozenset[str] = frozenset({"INTERVAL_BUY", "INTERVAL_SELL"})


# ---------------------------------------------------------------------------
# 核心枚举
# ---------------------------------------------------------------------------
class FlowIdentifiabilityTier(str, Enum):
    """三层可识别性分层。"""

    IDENTIFIABLE_BOUND = "IDENTIFIABLE_BOUND"
    PARTIALLY_IDENTIFIABLE = "PARTIALLY_IDENTIFIABLE"
    NON_IDENTIFIABLE = "NON_IDENTIFIABLE"


class FlowDirectionRegime(str, Enum):
    """资金流方向分类（绝不将未校准评分报告为真实概率）。"""

    STRICT_POSITIVE_FLOW = "STRICT_POSITIVE_FLOW"
    STRICT_NEGATIVE_FLOW = "STRICT_NEGATIVE_FLOW"
    ZERO_EXACT = "ZERO_EXACT"
    AMBIGUOUS_CROSS_ZERO = "AMBIGUOUS_CROSS_ZERO"
    UNCERTAIN_QUOTE_GATED = "UNCERTAIN_QUOTE_GATED"
    UNCERTAIN_UNBOUNDED = "UNCERTAIN_UNBOUNDED"


class OpenCloseFlowCategory(str, Enum):
    """联合 O04 后的开平仓资金流定性。"""

    NEW_RISK_FLOW = "NEW_RISK_FLOW"
    RISK_REDUCTION_UNWIND = "RISK_REDUCTION_UNWIND"
    PARTIAL_NEW_RISK_BOUNDED = "PARTIAL_NEW_RISK_BOUNDED"
    UNIDENTIFIED_OPEN_CLOSE_FLOW = "UNIDENTIFIED_OPEN_CLOSE_FLOW"


class CompletenessStatus(str, Enum):
    """全候选明细或聚合总量的完整性状态。"""

    COMPLETE = "COMPLETE"
    INCOMPLETE = "INCOMPLETE"
    UNKNOWN_INCOMPLETE_COVERAGE = "UNKNOWN_INCOMPLETE_COVERAGE"


class O03ReasonCode(str, Enum):
    """显式不确定性与阻断原因码。"""

    ALL_CANDIDATE_ENVELOPE_MISSING = "ALL_CANDIDATE_ENVELOPE_MISSING"
    ALL_CANDIDATE_PHYSICAL_DETAILS_MISSING = "ALL_CANDIDATE_PHYSICAL_DETAILS_MISSING"
    INCOMPLETE_CANDIDATE_ENVELOPE = "INCOMPLETE_CANDIDATE_ENVELOPE"
    ALL_CANDIDATE_GAMMA_ENVELOPE_MISSING = "ALL_CANDIDATE_GAMMA_ENVELOPE_MISSING"
    ALL_CANDIDATE_VEGA_ENVELOPE_MISSING = "ALL_CANDIDATE_VEGA_ENVELOPE_MISSING"
    REFERENCE_GREEKS_NOT_SUBSTITUTED = "REFERENCE_GREEKS_NOT_SUBSTITUTED"
    MULTI_CANDIDATE_DISAGREEMENT = "MULTI_CANDIDATE_DISAGREEMENT"
    QUOTE_TS_STALE_OR_MISSING = "QUOTE_TS_STALE_OR_MISSING"
    QUOTE_COVERAGE_INCOMPLETE = "QUOTE_COVERAGE_INCOMPLETE"
    UNCALIBRATED_DIRECTION_SCORE = "UNCALIBRATED_DIRECTION_SCORE"
    SCORE_LEAN_NOT_CONFIRMED_DIRECTION = "SCORE_LEAN_NOT_CONFIRMED_DIRECTION"
    LEG_GREEKS_OR_BOUNDS_MISSING_NO_TICKET_RATIO_FALLBACK = (
        "LEG_GREEKS_OR_BOUNDS_MISSING_NO_TICKET_RATIO_FALLBACK"
    )
    PARTIAL_DEDUP_LEG_RECOMPUTE_UNAVAILABLE = "PARTIAL_DEDUP_LEG_RECOMPUTE_UNAVAILABLE"
    PARTIAL_DEDUP_LEG_RECOMPUTED = "PARTIAL_DEDUP_LEG_RECOMPUTED"
    OI_PENDING_T1_LAG = "OI_PENDING_T1_LAG"
    OI_GAP_MULTI_DAY = "OI_GAP_MULTI_DAY"
    OPEN_CLOSE_AMBIGUOUS = "OPEN_CLOSE_AMBIGUOUS"
    PURE_CLOSE_UNWIND_EXCLUDED_FROM_NEW_RISK = "PURE_CLOSE_UNWIND_EXCLUDED_FROM_NEW_RISK"
    DUPLICATE_PRINT_EXCLUDED = "DUPLICATE_PRINT_EXCLUDED"
    CAUSAL_CLUSTER_MEMBER = "CAUSAL_CLUSTER_MEMBER"
    MISSING_EXPOSURE_EXCLUDED_FROM_SUM = "MISSING_EXPOSURE_EXCLUDED_FROM_SUM"
    COMPLETE_TOTAL_UNKNOWN_DUE_TO_MISSING = "COMPLETE_TOTAL_UNKNOWN_DUE_TO_MISSING"
    TRADING_DAY_GAP = "TRADING_DAY_GAP"
    NON_TRADING_DAY_OBSERVATION = "NON_TRADING_DAY_OBSERVATION"
    INVALID_DATE_ORDER = "INVALID_DATE_ORDER"
    INVALID_TIMESTAMP = "INVALID_TIMESTAMP"
    SAME_ENTITY_UNVERIFIED = "SAME_ENTITY_UNVERIFIED"
    UNBOUNDED_EXPOSURE_BREAKS_STREAK = "UNBOUNDED_EXPOSURE_BREAKS_STREAK"


# ---------------------------------------------------------------------------
# 精确区间算术
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Interval:
    """闭区间 [low, high]，严格保证 low <= high。"""

    low: float
    high: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.low) and math.isfinite(self.high)):
            raise ValueError(f"Interval bounds must be finite, got [{self.low}, {self.high}]")
        if self.low > self.high + _EPS:
            raise ValueError(f"Interval requires low <= high, got [{self.low}, {self.high}]")
        if self.low > self.high:
            mid = 0.5 * (self.low + self.high)
            object.__setattr__(self, "low", mid)
            object.__setattr__(self, "high", mid)

    @property
    def width(self) -> float:
        return max(0.0, self.high - self.low)

    def as_tuple(self) -> tuple[float, float]:
        return (self.low, self.high)

    def is_strictly_positive(self) -> bool:
        return self.low > _EPS

    def is_strictly_negative(self) -> bool:
        return self.high < -_EPS

    def is_exact_zero(self) -> bool:
        return abs(self.low) <= _EPS and abs(self.high) <= _EPS

    def contains_zero(self) -> bool:
        return self.low <= _EPS and self.high >= -_EPS


def interval_neg(a: Interval) -> Interval:
    return Interval(-a.high, -a.low)


def interval_add(a: Interval, b: Interval) -> Interval:
    return Interval(a.low + b.low, a.high + b.high)


def interval_scale(a: Interval, c: float) -> Interval:
    if not math.isfinite(c):
        raise ValueError(f"Scale factor must be finite, got {c}")
    p1 = a.low * c
    p2 = a.high * c
    return Interval(min(p1, p2), max(p1, p2))


def interval_mul(a: Interval, b: Interval) -> Interval:
    prods = (a.low * b.low, a.low * b.high, a.high * b.low, a.high * b.high)
    return Interval(min(prods), max(prods))


def interval_hull(intervals: Sequence[Interval]) -> Interval:
    if not intervals:
        raise ValueError("interval_hull requires at least one interval")
    return Interval(min(iv.low for iv in intervals), max(iv.high for iv in intervals))


# ---------------------------------------------------------------------------
# 输入与输出数据结构
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FlowLegSpec:
    """组合中单腿成交规格（支持逐腿去重、逐腿 Greeks 重算、逐腿报价覆盖率与逐腿开平仓敞口）。

    单位约定：
      - unit_dollar_delta：1 张多头合约的 Dollar Delta（= long_delta_per_share * multiplier * spot），
        Call 通常 > 0，Put 通常 < 0。
      - unit_gamma / unit_vega：1 张多头合约的 Gamma / Vega（已乘 multiplier）。
    """

    contract: str
    qty: int
    price: float
    multiplier: float = 100.0
    unit_dollar_delta: float | None = None
    unit_gamma: float | None = None
    unit_vega: float | None = None
    print_id: str | None = None
    quote_time: str | None = None
    quote_delay_ms: float | None = None
    # 可选显式单腿 O04 开平仓张数界（当未传入完整 O04AnalysisOutput 时使用）
    q_open_min: int | None = None
    q_open_max: int | None = None
    q_close_min: int | None = None
    q_close_max: int | None = None

    def __post_init__(self) -> None:
        if self.qty < 0:
            raise ValueError(f"Leg qty must be >= 0, got {self.qty}")
        if self.price < 0 or not math.isfinite(self.price):
            raise ValueError(f"Leg price must be finite and >= 0, got {self.price}")
        if self.multiplier <= 0 or not math.isfinite(self.multiplier):
            raise ValueError(f"Leg multiplier must be > 0, got {self.multiplier}")

    @property
    def gross_notional(self) -> float:
        return float(self.qty) * float(self.price) * float(self.multiplier)


@dataclass(frozen=True)
class CandidateExposureSpec:
    """单个合理组合候选的独立风险敞口与方向评分明细（对应 O02 V2.3.1 evaluate_candidate_direction_and_exposure）。"""

    name: str
    fwd_dollar_delta: float | None
    fwd_gamma: float | None = None
    fwd_vega: float | None = None
    buy_score_point: float | None = None
    buy_score_low: float | None = None
    buy_score_high: float | None = None
    direction_regime: str = ""  # O02 真实枚举：INTERVAL_BUY / INTERVAL_SELL / SCORE_LEAN_* / AMBIGUOUS_OR_UNOBSERVED
    leg_signs: tuple[int, ...] = ()  # 每腿在正向候选下的符号 (+1 / -1)


@dataclass(frozen=True)
class O03TicketInput:
    """单张期权大单/组合票据的 O03 统一输入。"""

    ticket_id: str
    symbol: str
    trade_date: str  # YYYY-MM-DD（必须进行美股交易日校验与跨日隔离）
    timestamp_ms: float  # 日内毫秒时间戳（或完整 epoch ms，严格按 trade_date 隔离）
    legs: tuple[FlowLegSpec, ...] = ()
    raw_notional_fallback: float | None = None

    # 来自已封存 O02 V2.3.1 的只读摘要字段
    v23_structure_match_tier: str = "UNKNOWN"
    v23_structure: str = "UNKNOWN"
    v23_direction_regime: str = ""  # O02 真实枚举 V23_Direction_Regime
    reasonable_candidate_count: int = 0
    candidate_regime_consensus: str = ""  # O02 真实枚举 Candidate_Regime_Consensus
    candidate_regimes: tuple[str, ...] = ()  # O02 真实逐候选枚举 Candidate_Regimes
    buy_score_point: float | None = None
    buy_score_low: float | None = None
    buy_score_high: float | None = None
    calibration_status: str = CALIBRATION_STATUS

    # O02 V2.3.1 评分加权包络字段（严格归类为 UncalibratedScoreWeightedDelta，绝不冒充物理可行敞口）
    allcand_score_dollar_delta_min: float | None = None
    allcand_score_dollar_delta_max: float | None = None
    allcand_expected_dollar_delta_min: float | None = None
    allcand_expected_dollar_delta_max: float | None = None
    allcand_exposure_candidate_count: int | None = None

    # 参考候选物理 Greeks（仅在严格 UNIQUE/DECOMPOSED_UNIQUE 且 candidate_count == 1 时等于全候选物理敞口）
    ref_fwd_dollar_delta: float | None = None
    ref_rev_dollar_delta: float | None = None
    ref_fwd_gamma: float | None = None
    ref_fwd_vega: float | None = None

    # 逐候选完整明细（最精确，支持完整性校验、逐腿重算与全候选物理包络）
    candidate_exposures: tuple[CandidateExposureSpec, ...] = ()

    # 票级报价质量（当腿级未单独提供报价时间戳时作为回退）
    quote_time: str | None = None
    quote_delay_ms: float | None = None

    # 来自已封存 O04 V1.1 的只读输出
    o04_output: O04AnalysisOutput | None = None
    oi_status_override: OIStatus | None = None

    # 票级 Print ID 列表（无腿级 print_id 时的去重键，作用域仍严格限定为 (trade_date, symbol, pid)）
    trade_print_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class LegQuoteCoverageResult:
    """逐腿报价覆盖率与门控校验结果。"""

    total_leg_count: int
    quoted_leg_count: int
    valid_quote_leg_count: int
    quote_coverage_ratio: float
    is_fully_covered_and_valid: bool
    ticket_quote_quality: QuoteQualityResult
    leg_quote_qualities: tuple[QuoteQualityResult, ...] = ()
    reason_codes: tuple[O03ReasonCode, ...] = ()


@dataclass(frozen=True)
class NotionalDecomposition:
    """维度 1：成交金额拆解（严格独立于风险敞口与资金流）。"""

    raw_gross_leg_notional: float
    dedup_gross_leg_notional: float
    net_combo_premium_allcand_interval: tuple[float, float] | None
    dedup_leg_quantities: tuple[int, ...] = ()
    is_duplicate_excluded: bool = False
    is_partial_duplicate: bool = False


@dataclass(frozen=True)
class PhysicalFeasibleExposure:
    """维度 2A：物理可行风险敞口包络（完全独立于未校准评分权重）。"""

    allcand_physical_dollar_delta_interval: tuple[float, float] | None
    allcand_physical_gamma_interval: tuple[float, float] | None
    allcand_physical_vega_interval: tuple[float, float] | None
    completeness_status: CompletenessStatus
    expected_candidate_count: int
    observed_candidate_count: int
    is_delta_bounded: bool
    source: str  # CANDIDATE_LIST / UNIQUE_SINGLE_REF / LEG_RECOMPUTED_DEDUP / MISSING_UNBOUNDED
    # 缺失候选时的诊断子集（严禁作为完整包络使用）
    partial_observed_candidate_subset_delta_interval: tuple[float, float] | None = None
    reason_codes: tuple[O03ReasonCode, ...] = ()


@dataclass(frozen=True)
class UncalibratedScoreWeightedDelta:
    """维度 2B：未校准评分加权 Delta（纯诊断字段，严禁当作真实资金流或收窄物理可行边界）。"""

    expected_dollar_delta_interval: tuple[float, float] | None
    score_interval_dollar_delta: tuple[float, float] | None
    calibration_status: str = CALIBRATION_STATUS
    is_true_flow: bool = False
    is_physical_bound: bool = False
    source: str = "NONE"
    reason_codes: tuple[O03ReasonCode, ...] = ()


@dataclass(frozen=True)
class LegOpenCloseBoundSummary:
    """单腿开平仓张数界（来自 O04 TicketLegBound 或显式单腿界）。"""

    contract: str
    dedup_qty: int
    q_open_min: int
    q_open_max: int
    q_close_min: int
    q_close_max: int
    open_ratio_min: float
    open_ratio_max: float


@dataclass(frozen=True)
class OpenCloseConstraint:
    """维度 3：开平仓约束（只读消费 O04 逐腿可行解，不将整票开仓比例直接乘净 Delta）。"""

    oi_status: OIStatus
    leg_bounds: tuple[LegOpenCloseBoundSummary, ...]
    all_legs_bounded: bool
    category: OpenCloseFlowCategory
    feasible_behaviors: tuple[BehaviorClass, ...] = ()
    reason_codes: tuple[O03ReasonCode, ...] = ()


@dataclass(frozen=True)
class TrueFlowInterval:
    """维度 4：真实资金流区间（严格分离于未校准评分加权 Delta；开平仓流严格逐腿聚合）。"""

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
    """严格因果拆单聚类与去重状态（仅依赖同日且 t' <= t 的历史，零未来泄漏）。"""

    is_duplicate_excluded: bool
    is_partial_duplicate: bool
    duplicate_print_keys: tuple[tuple[str, str, str], ...]  # (trade_date, contract_or_sym, print_id)
    unseen_print_keys: tuple[tuple[str, str, str], ...]
    dedup_leg_quantities: tuple[int, ...]
    cluster_id: str
    cluster_signature: str
    cluster_member_index: int
    causal_cluster_count_so_far: int
    causal_cluster_cum_gross_notional: float
    causal_cluster_cum_flow_interval: tuple[float, float] | None


@dataclass(frozen=True)
class O03TicketOutput:
    """单张期权票据的 O03 V1.1 完整输出。"""

    ticket_id: str
    symbol: str
    trade_date: str
    timestamp_ms: float
    is_valid_trading_day: bool
    quote_coverage: LegQuoteCoverageResult
    notional: NotionalDecomposition
    physical_exposure: PhysicalFeasibleExposure
    uncalibrated_score_delta: UncalibratedScoreWeightedDelta
    open_close: OpenCloseConstraint
    true_flow: TrueFlowInterval
    causal_cluster: CausalClusterState
    overall_identifiability: FlowIdentifiabilityTier
    all_reason_codes: tuple[O03ReasonCode, ...]
    production_weight: float = PRODUCTION_WEIGHT
    calibration_status: str = CALIBRATION_STATUS


@dataclass(frozen=True)
class O03AggregateFlow:
    """多票聚合结果：严格分离「已覆盖样本部分合计」与「完整总量未知状态」。"""

    symbol: str
    total_ticket_count: int
    non_duplicate_ticket_count: int
    duplicate_excluded_count: int
    partial_duplicate_count: int
    covered_ticket_count: int
    missing_exposure_count: int
    new_risk_covered_count: int
    new_risk_missing_count: int
    raw_gross_notional_sum: float
    dedup_gross_notional_sum: float

    # --- 1) 已覆盖样本部分合计（明确标注为局部样本，绝不冒充完整组合总量） ---
    covered_sample_partial_physical_exposure_sum: tuple[float, float] | None
    covered_sample_partial_directional_flow_sum: tuple[float, float] | None
    covered_sample_partial_new_risk_flow_sum: tuple[float, float] | None
    covered_sample_partial_unwind_flow_sum: tuple[float, float] | None
    covered_sample_partial_uncalibrated_score_delta_sum: tuple[float, float] | None

    # --- 2) 完整总量状态（仅当 missing == 0 时为 COMPLETE，否则 UNKNOWN_INCOMPLETE_COVERAGE 且总量置 None） ---
    complete_total_status: CompletenessStatus
    complete_total_physical_exposure_interval: tuple[float, float] | None
    complete_total_directional_flow_interval: tuple[float, float] | None
    complete_total_new_risk_flow_status: CompletenessStatus
    complete_total_new_risk_flow_interval: tuple[float, float] | None
    complete_total_unwind_flow_interval: tuple[float, float] | None

    overall_direction_regime: FlowDirectionRegime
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
    quote_valid_ratio: float = 1.0  # 1.0 表示当日全部有效腿通过报价门控
    oi_status: OIStatus = OIStatus.PENDING_OI


@dataclass(frozen=True)
class MultiDayFlowState:
    """单日多日持续性演化状态。"""

    trade_date: str
    is_valid_trading_day: bool
    trading_day_gap_from_prev: int | None
    gap_reset: bool
    daily_direction_regime: FlowDirectionRegime
    signed_persistence_streak: int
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
# 内部辅助工具
# ---------------------------------------------------------------------------
def _parse_float(val: Any) -> float | None:
    if val is None:
        return None
    if isinstance(val, str):
        s = val.strip()
        if not s or s.upper() in {"NA", "N/A", "NONE", "NAN"}:
            return None
        try:
            f = float(s)
        except ValueError:
            return None
        return f if math.isfinite(f) else None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _parse_int(val: Any, default: int = 0) -> int:
    if val is None:
        return default
    if isinstance(val, str) and not val.strip():
        return default
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return default


def _dedup_reasons(codes: Sequence[O03ReasonCode]) -> tuple[O03ReasonCode, ...]:
    seen: set[O03ReasonCode] = set()
    out: list[O03ReasonCode] = []
    for c in codes:
        if c not in seen:
            seen.add(c)
            out.append(c)
    return tuple(out)


def _canonical_cluster_signature(ticket: O03TicketInput) -> str:
    """构建同日 100ms 因果拆单簇签名：(trade_date, symbol, sorted_contracts, reduced_qty_ratio)。"""
    if ticket.legs:
        pairs = sorted((lg.contract.strip().upper(), lg.qty) for lg in ticket.legs)
        g = 0
        for _, q in pairs:
            if q > 0:
                g = q if g == 0 else gcd(g, q)
        if g <= 0:
            g = 1
        contracts_key = "+".join(c for c, _ in pairs)
        ratio_key = ":".join(str(q // g) for _, q in pairs)
        return f"{ticket.trade_date}|{ticket.symbol.upper()}|{contracts_key}|R{ratio_key}"
    return f"{ticket.trade_date}|{ticket.symbol.upper()}|{ticket.v23_structure.upper()}|T{ticket.ticket_id}"


def _classify_interval_regime(
    iv: Interval | None,
    *,
    quote_valid: bool,
) -> FlowDirectionRegime:
    if iv is None:
        return FlowDirectionRegime.UNCERTAIN_UNBOUNDED
    if not quote_valid:
        return FlowDirectionRegime.UNCERTAIN_QUOTE_GATED
    if iv.is_exact_zero():
        return FlowDirectionRegime.ZERO_EXACT
    if iv.is_strictly_positive():
        return FlowDirectionRegime.STRICT_POSITIVE_FLOW
    if iv.is_strictly_negative():
        return FlowDirectionRegime.STRICT_NEGATIVE_FLOW
    return FlowDirectionRegime.AMBIGUOUS_CROSS_ZERO


def _resolve_candidate_regime(c: CandidateExposureSpec) -> str:
    """解析单候选方向枚举（严格对齐已封存 O02 V2.3.1 真实枚举）。"""
    raw = c.direction_regime.strip().upper()
    if raw in O02_DIRECTION_REGIMES:
        return raw
    if c.buy_score_low is not None and c.buy_score_high is not None:
        lo = min(c.buy_score_low, c.buy_score_high)
        hi = max(c.buy_score_low, c.buy_score_high)
        if lo > 0.5 + _EPS:
            return "INTERVAL_BUY"
        if hi < 0.5 - _EPS:
            return "INTERVAL_SELL"
    return "AMBIGUOUS_OR_UNOBSERVED"


def _score_to_signed_multiplier(low: float | None, high: float | None) -> Interval:
    """将未校准买方评分区间 [L, H] ⊆ [0, 1] 映射为 [2L - 1, 2H - 1]（仅用于 UncalibratedScoreWeightedDelta）。"""
    if low is None or high is None:
        return Interval(-1.0, 1.0)
    lo = max(0.0, min(1.0, float(low)))
    hi = max(0.0, min(1.0, float(high)))
    if lo > hi:
        lo, hi = hi, lo
    return Interval(2.0 * lo - 1.0, 2.0 * hi - 1.0)


# ---------------------------------------------------------------------------
# 校验 6A：逐腿报价覆盖率与门控校验
# ---------------------------------------------------------------------------
def evaluate_leg_quote_coverage(
    ticket: O03TicketInput,
    *,
    max_quote_delay_ms: float = DEFAULT_MAX_QUOTE_DELAY_MS,
    min_quote_delay_ms: float = DEFAULT_MIN_QUOTE_DELAY_MS,
) -> LegQuoteCoverageResult:
    """校验票级与逐腿报价覆盖率：任一腿缺报价或超 1500ms 窗口即统一门控。"""
    reasons: list[O03ReasonCode] = []
    ticket_qq = evaluate_quote_quality(
        ticket.quote_time,
        ticket.quote_delay_ms,
        max_delay_ms=max_quote_delay_ms,
        min_delay_ms=min_quote_delay_ms,
    )

    if not ticket.legs:
        valid_cnt = 1 if ticket_qq.is_valid else 0
        if not ticket_qq.is_valid:
            reasons.append(O03ReasonCode.QUOTE_TS_STALE_OR_MISSING)
        return LegQuoteCoverageResult(
            total_leg_count=0,
            quoted_leg_count=valid_cnt,
            valid_quote_leg_count=valid_cnt,
            quote_coverage_ratio=1.0 if ticket_qq.is_valid else 0.0,
            is_fully_covered_and_valid=ticket_qq.is_valid,
            ticket_quote_quality=ticket_qq,
            leg_quote_qualities=(),
            reason_codes=_dedup_reasons(reasons),
        )

    any_leg_has_explicit_quote = any(
        (lg.quote_time is not None or lg.quote_delay_ms is not None) for lg in ticket.legs
    )

    leg_qqs: list[QuoteQualityResult] = []
    quoted_cnt = 0
    valid_cnt = 0
    for lg in ticket.legs:
        if any_leg_has_explicit_quote:
            has_q = lg.quote_time is not None or lg.quote_delay_ms is not None
            if has_q:
                quoted_cnt += 1
            lqq = evaluate_quote_quality(
                lg.quote_time,
                lg.quote_delay_ms,
                max_delay_ms=max_quote_delay_ms,
                min_delay_ms=min_quote_delay_ms,
            )
        else:
            has_q = ticket.quote_time is not None or ticket.quote_delay_ms is not None
            if has_q:
                quoted_cnt += 1
            lqq = ticket_qq
        if lqq.is_valid:
            valid_cnt += 1
        leg_qqs.append(lqq)

    total = len(ticket.legs)
    cov = valid_cnt / total if total > 0 else 0.0
    # 必须全部腿有有效报价，且当票级明确给出超时/无效延迟时也一并阻断
    ticket_explicitly_bad = (
        (ticket.quote_time is not None or ticket.quote_delay_ms is not None)
        and not ticket_qq.is_valid
    )
    fully_valid = (valid_cnt == total) and not ticket_explicitly_bad

    if quoted_cnt < total or valid_cnt < total:
        reasons.append(O03ReasonCode.QUOTE_COVERAGE_INCOMPLETE)
    if not fully_valid:
        reasons.append(O03ReasonCode.QUOTE_TS_STALE_OR_MISSING)

    return LegQuoteCoverageResult(
        total_leg_count=total,
        quoted_leg_count=quoted_cnt,
        valid_quote_leg_count=valid_cnt,
        quote_coverage_ratio=cov,
        is_fully_covered_and_valid=fully_valid,
        ticket_quote_quality=ticket_qq,
        leg_quote_qualities=tuple(leg_qqs),
        reason_codes=_dedup_reasons(reasons),
    )


# ---------------------------------------------------------------------------
# 校验 3 & 6B：Print ID 作用域（(trade_date, contract, print_id)）与逐腿去重
# ---------------------------------------------------------------------------
def _extract_scoped_print_keys(
    ticket: O03TicketInput,
) -> tuple[tuple[tuple[str, str, str], ...], tuple[tuple[str, str, str] | None, ...]]:
    """提取带完整作用域的 Print 键：(trade_date, contract_or_symbol, print_id)。

    返回 (all_unique_keys, per_leg_keys)。
    """
    date_key = ticket.trade_date.strip()
    sym_key = ticket.symbol.strip().upper()
    all_keys: list[tuple[str, str, str]] = []
    leg_keys: list[tuple[str, str, str] | None] = []

    for lg in ticket.legs:
        if lg.print_id:
            k = (date_key, lg.contract.strip().upper(), lg.print_id.strip())
            leg_keys.append(k)
            if k not in all_keys:
                all_keys.append(k)
        else:
            leg_keys.append(None)

    for pid in ticket.trade_print_ids:
        if pid and pid.strip():
            k = (date_key, sym_key, pid.strip())
            if k not in all_keys:
                all_keys.append(k)

    return tuple(all_keys), tuple(leg_keys)


@dataclass(frozen=True)
class _CausalDedupResolution:
    is_duplicate_excluded: bool
    is_partial_duplicate: bool
    duplicate_print_keys: tuple[tuple[str, str, str], ...]
    unseen_print_keys: tuple[tuple[str, str, str], ...]
    dedup_leg_quantities: tuple[int, ...]
    leg_level_dedup_exact: bool


def _resolve_causal_leg_dedup(
    ticket: O03TicketInput,
    seen_print_keys: set[tuple[str, str, str]],
) -> _CausalDedupResolution:
    """严格因果的逐腿去重解析（仅使用同日已见 Print 键，严禁用成交金额占比折算敞口）。"""
    all_keys, leg_keys = _extract_scoped_print_keys(ticket)
    orig_qtys = tuple(lg.qty for lg in ticket.legs)

    if not all_keys:
        return _CausalDedupResolution(
            is_duplicate_excluded=False,
            is_partial_duplicate=False,
            duplicate_print_keys=(),
            unseen_print_keys=(),
            dedup_leg_quantities=orig_qtys,
            leg_level_dedup_exact=True,
        )

    dup_keys = tuple(k for k in all_keys if k in seen_print_keys)
    unseen_keys = tuple(k for k in all_keys if k not in seen_print_keys)

    if not dup_keys:
        return _CausalDedupResolution(
            is_duplicate_excluded=False,
            is_partial_duplicate=False,
            duplicate_print_keys=(),
            unseen_print_keys=unseen_keys,
            dedup_leg_quantities=orig_qtys,
            leg_level_dedup_exact=True,
        )

    if not unseen_keys:
        return _CausalDedupResolution(
            is_duplicate_excluded=True,
            is_partial_duplicate=False,
            duplicate_print_keys=dup_keys,
            unseen_print_keys=(),
            dedup_leg_quantities=tuple(0 for _ in ticket.legs),
            leg_level_dedup_exact=True,
        )

    # 部分重复：仅当每条腿都有明确 print_id 时才能精确逐腿清零重复腿并重算 Greeks
    if ticket.legs and all(k is not None for k in leg_keys):
        dedup_qtys = tuple(
            0 if (lk in seen_print_keys) else lg.qty
            for lg, lk in zip(ticket.legs, leg_keys)
        )
        return _CausalDedupResolution(
            is_duplicate_excluded=False,
            is_partial_duplicate=True,
            duplicate_print_keys=dup_keys,
            unseen_print_keys=unseen_keys,
            dedup_leg_quantities=dedup_qtys,
            leg_level_dedup_exact=True,
        )

    # 缺少逐腿 print_id 映射：无法安全逐腿重算 Greeks，标记 leg_level_dedup_exact = False
    return _CausalDedupResolution(
        is_duplicate_excluded=False,
        is_partial_duplicate=True,
        duplicate_print_keys=dup_keys,
        unseen_print_keys=unseen_keys,
        dedup_leg_quantities=orig_qtys,
        leg_level_dedup_exact=False,
    )


def _recompute_candidates_for_dedup_legs(
    ticket: O03TicketInput,
    dedup_res: _CausalDedupResolution,
) -> tuple[tuple[CandidateExposureSpec, ...] | None, bool]:
    """部分重复时逐腿重算每个候选的 fwd_dollar_delta / fwd_gamma / fwd_vega。

    返回 (recomputed_candidates, ok)。若缺少单腿 unit_dollar_delta 或候选 leg_signs 不完整，返回 (None, False)。
    """
    if not dedup_res.is_partial_duplicate:
        return ticket.candidate_exposures, True

    if not dedup_res.leg_level_dedup_exact or not ticket.legs:
        return None, False

    if not ticket.candidate_exposures:
        return None, False

    if any(lg.unit_dollar_delta is None or not math.isfinite(lg.unit_dollar_delta) for lg in ticket.legs):
        return None, False

    recomputed: list[CandidateExposureSpec] = []
    for c in ticket.candidate_exposures:
        if len(c.leg_signs) != len(ticket.legs):
            return None, False
        dd_fwd = sum(
            float(s) * float(dq) * float(lg.unit_dollar_delta)  # type: ignore[arg-type]
            for s, dq, lg in zip(c.leg_signs, dedup_res.dedup_leg_quantities, ticket.legs)
        )
        g_fwd: float | None = None
        if all(lg.unit_gamma is not None and math.isfinite(lg.unit_gamma) for lg in ticket.legs):
            g_fwd = sum(
                float(s) * float(dq) * float(lg.unit_gamma)  # type: ignore[arg-type]
                for s, dq, lg in zip(c.leg_signs, dedup_res.dedup_leg_quantities, ticket.legs)
            )
        v_fwd: float | None = None
        if all(lg.unit_vega is not None and math.isfinite(lg.unit_vega) for lg in ticket.legs):
            v_fwd = sum(
                float(s) * float(dq) * float(lg.unit_vega)  # type: ignore[arg-type]
                for s, dq, lg in zip(c.leg_signs, dedup_res.dedup_leg_quantities, ticket.legs)
            )
        recomputed.append(
            CandidateExposureSpec(
                name=c.name,
                fwd_dollar_delta=dd_fwd,
                fwd_gamma=g_fwd,
                fwd_vega=v_fwd,
                buy_score_point=c.buy_score_point,
                buy_score_low=c.buy_score_low,
                buy_score_high=c.buy_score_high,
                direction_regime=c.direction_regime,
                leg_signs=c.leg_signs,
            )
        )
    return tuple(recomputed), True


# ---------------------------------------------------------------------------
# 维度 1：成交金额拆解
# ---------------------------------------------------------------------------
def compute_notional_decomposition(
    ticket: O03TicketInput,
    dedup_res: _CausalDedupResolution,
    effective_candidates: Sequence[CandidateExposureSpec] | None,
) -> NotionalDecomposition:
    """严格区分单腿毛成交金额、逐腿去重后毛成交金额与全候选组合净权利金区间。"""
    if ticket.legs:
        raw_gross = sum(lg.gross_notional for lg in ticket.legs)
    elif ticket.raw_notional_fallback is not None and ticket.raw_notional_fallback >= 0:
        raw_gross = float(ticket.raw_notional_fallback)
    else:
        raw_gross = 0.0

    if dedup_res.is_duplicate_excluded:
        dedup_gross = 0.0
    elif ticket.legs and dedup_res.leg_level_dedup_exact:
        dedup_gross = sum(
            float(dq) * float(lg.price) * float(lg.multiplier)
            for dq, lg in zip(dedup_res.dedup_leg_quantities, ticket.legs)
        )
    elif dedup_res.is_partial_duplicate:
        # 无法逐腿归因时的部分重复：毛成交金额按未见 print_id 比例保守下界，但敞口严禁折算
        total_k = len(dedup_res.duplicate_print_keys) + len(dedup_res.unseen_print_keys)
        dedup_gross = raw_gross * (len(dedup_res.unseen_print_keys) / total_k) if total_k > 0 else 0.0
    else:
        dedup_gross = raw_gross

    net_prem_iv: tuple[float, float] | None = None
    expected_cnt = ticket.reasonable_candidate_count
    if dedup_res.is_duplicate_excluded:
        net_prem_iv = (0.0, 0.0)
    elif (
        ticket.legs
        and dedup_res.leg_level_dedup_exact
        and effective_candidates
        and expected_cnt > 0
        and len(effective_candidates) == expected_cnt
    ):
        cand_nets: list[float] = []
        valid_all = True
        for c in effective_candidates:
            if len(c.leg_signs) != len(ticket.legs):
                valid_all = False
                break
            net_fwd = sum(
                float(s) * float(dq) * float(lg.price) * float(lg.multiplier)
                for s, dq, lg in zip(c.leg_signs, dedup_res.dedup_leg_quantities, ticket.legs)
            )
            cand_nets.extend([net_fwd, -net_fwd])
        if valid_all and cand_nets:
            net_prem_iv = (min(cand_nets), max(cand_nets))
    elif len(ticket.legs) == 1 and dedup_res.leg_level_dedup_exact:
        net_prem_iv = (-dedup_gross, dedup_gross)

    return NotionalDecomposition(
        raw_gross_leg_notional=raw_gross,
        dedup_gross_leg_notional=dedup_gross,
        net_combo_premium_allcand_interval=net_prem_iv,
        dedup_leg_quantities=dedup_res.dedup_leg_quantities,
        is_duplicate_excluded=dedup_res.is_duplicate_excluded,
        is_partial_duplicate=dedup_res.is_partial_duplicate,
    )


# ---------------------------------------------------------------------------
# 维度 2A & 2B：物理可行风险敞口包络 与 未校准评分加权 Delta 严格分离
# ---------------------------------------------------------------------------
def compute_physical_and_score_exposures(
    ticket: O03TicketInput,
    dedup_res: _CausalDedupResolution,
    effective_candidates: Sequence[CandidateExposureSpec] | None,
    partial_dedup_recompute_ok: bool,
) -> tuple[PhysicalFeasibleExposure, UncalibratedScoreWeightedDelta]:
    """严格分离：
      - PhysicalFeasibleExposure：完全独立于未校准评分的物理正反全候选包络（校验候选完整性）
      - UncalibratedScoreWeightedDelta：未校准评分加权诊断字段（绝不混入物理包络或真实资金流）
    """
    phys_reasons: list[O03ReasonCode] = []
    score_reasons: list[O03ReasonCode] = [O03ReasonCode.UNCALIBRATED_DIRECTION_SCORE]
    expected_cnt = max(0, int(ticket.reasonable_candidate_count))
    is_unique_single = (
        expected_cnt == 1 and ticket.v23_structure_match_tier in _UNIQUE_TIERS
    )

    # 完整重复成交：零新增物理敞口与零评分加权 Delta
    if dedup_res.is_duplicate_excluded:
        phys_reasons.append(O03ReasonCode.DUPLICATE_PRINT_EXCLUDED)
        return (
            PhysicalFeasibleExposure(
                allcand_physical_dollar_delta_interval=(0.0, 0.0),
                allcand_physical_gamma_interval=(0.0, 0.0),
                allcand_physical_vega_interval=(0.0, 0.0),
                completeness_status=CompletenessStatus.COMPLETE,
                expected_candidate_count=expected_cnt,
                observed_candidate_count=expected_cnt,
                is_delta_bounded=True,
                source="DUPLICATE_ZERO",
                reason_codes=_dedup_reasons(phys_reasons),
            ),
            UncalibratedScoreWeightedDelta(
                expected_dollar_delta_interval=(0.0, 0.0),
                score_interval_dollar_delta=(0.0, 0.0),
                calibration_status=ticket.calibration_status,
                source="DUPLICATE_ZERO",
                reason_codes=_dedup_reasons(score_reasons),
            ),
        )

    # 部分重复但无法逐腿重算 Greeks：严禁用成交金额占比折算，强制置 None
    if dedup_res.is_partial_duplicate and not partial_dedup_recompute_ok:
        phys_reasons.append(O03ReasonCode.PARTIAL_DEDUP_LEG_RECOMPUTE_UNAVAILABLE)
        phys_reasons.append(O03ReasonCode.ALL_CANDIDATE_ENVELOPE_MISSING)
        return (
            PhysicalFeasibleExposure(
                allcand_physical_dollar_delta_interval=None,
                allcand_physical_gamma_interval=None,
                allcand_physical_vega_interval=None,
                completeness_status=CompletenessStatus.INCOMPLETE,
                expected_candidate_count=expected_cnt,
                observed_candidate_count=0,
                is_delta_bounded=False,
                source="MISSING_UNBOUNDED",
                reason_codes=_dedup_reasons(phys_reasons),
            ),
            UncalibratedScoreWeightedDelta(
                expected_dollar_delta_interval=None,
                score_interval_dollar_delta=None,
                calibration_status=ticket.calibration_status,
                source="NONE",
                reason_codes=_dedup_reasons(score_reasons),
            ),
        )

    if dedup_res.is_partial_duplicate and partial_dedup_recompute_ok:
        phys_reasons.append(O03ReasonCode.PARTIAL_DEDUP_LEG_RECOMPUTED)

    # 1) 优先消费逐候选明细（同时严格校验完整性：len == expected_cnt 且全有限）
    if effective_candidates:
        valid_cands = [
            c
            for c in effective_candidates
            if c.fwd_dollar_delta is not None and math.isfinite(c.fwd_dollar_delta)
        ]
        observed_cnt = len(valid_cands)

        # 未校准评分加权 Delta（严格独立计算）
        exp_pts: list[float] = []
        score_ivs: list[Interval] = []
        for c in valid_cands:
            dd = float(c.fwd_dollar_delta)  # type: ignore[arg-type]
            if c.buy_score_point is not None and math.isfinite(c.buy_score_point):
                exp_pts.append((2.0 * float(c.buy_score_point) - 1.0) * dd)
            if c.buy_score_low is not None and c.buy_score_high is not None:
                m_iv = _score_to_signed_multiplier(c.buy_score_low, c.buy_score_high)
                score_ivs.append(interval_scale(m_iv, dd))

        is_complete = (expected_cnt > 0) and (observed_cnt == expected_cnt) and (len(effective_candidates) == expected_cnt)

        if not is_complete:
            phys_reasons.append(O03ReasonCode.INCOMPLETE_CANDIDATE_ENVELOPE)
            phys_reasons.append(O03ReasonCode.ALL_CANDIDATE_ENVELOPE_MISSING)
            subset_iv: tuple[float, float] | None = None
            if valid_cands:
                d_sub: list[float] = []
                for c in valid_cands:
                    dd = float(c.fwd_dollar_delta)  # type: ignore[arg-type]
                    d_sub.extend([dd, -dd])
                subset_iv = (min(d_sub), max(d_sub))
            return (
                PhysicalFeasibleExposure(
                    allcand_physical_dollar_delta_interval=None,
                    allcand_physical_gamma_interval=None,
                    allcand_physical_vega_interval=None,
                    completeness_status=CompletenessStatus.INCOMPLETE,
                    expected_candidate_count=expected_cnt,
                    observed_candidate_count=observed_cnt,
                    is_delta_bounded=False,
                    source="MISSING_UNBOUNDED",
                    partial_observed_candidate_subset_delta_interval=subset_iv,
                    reason_codes=_dedup_reasons(phys_reasons),
                ),
                UncalibratedScoreWeightedDelta(
                    expected_dollar_delta_interval=(min(exp_pts), max(exp_pts)) if (exp_pts and is_complete) else None,
                    score_interval_dollar_delta=interval_hull(score_ivs).as_tuple() if (score_ivs and is_complete) else None,
                    calibration_status=ticket.calibration_status,
                    source="INCOMPLETE_CANDIDATE_LIST",
                    reason_codes=_dedup_reasons(score_reasons),
                ),
            )

        # 完整候选集合：物理包络覆盖全部候选正反两向，完全不依赖未校准评分
        d_vals: list[float] = []
        g_vals: list[float] = []
        v_vals: list[float] = []
        all_gamma = True
        all_vega = True
        for c in valid_cands:
            dd = float(c.fwd_dollar_delta)  # type: ignore[arg-type]
            d_vals.extend([dd, -dd])
            if c.fwd_gamma is not None and math.isfinite(c.fwd_gamma):
                g_vals.extend([float(c.fwd_gamma), -float(c.fwd_gamma)])
            else:
                all_gamma = False
            if c.fwd_vega is not None and math.isfinite(c.fwd_vega):
                v_vals.extend([float(c.fwd_vega), -float(c.fwd_vega)])
            else:
                all_vega = False

        gamma_iv: tuple[float, float] | None = (min(g_vals), max(g_vals)) if (all_gamma and g_vals) else None
        vega_iv: tuple[float, float] | None = (min(v_vals), max(v_vals)) if (all_vega and v_vals) else None
        if gamma_iv is None:
            phys_reasons.append(O03ReasonCode.ALL_CANDIDATE_GAMMA_ENVELOPE_MISSING)
        if vega_iv is None:
            phys_reasons.append(O03ReasonCode.ALL_CANDIDATE_VEGA_ENVELOPE_MISSING)

        src = "LEG_RECOMPUTED_DEDUP" if dedup_res.is_partial_duplicate else "CANDIDATE_LIST"
        return (
            PhysicalFeasibleExposure(
                allcand_physical_dollar_delta_interval=(min(d_vals), max(d_vals)),
                allcand_physical_gamma_interval=gamma_iv,
                allcand_physical_vega_interval=vega_iv,
                completeness_status=CompletenessStatus.COMPLETE,
                expected_candidate_count=expected_cnt,
                observed_candidate_count=observed_cnt,
                is_delta_bounded=True,
                source=src,
                reason_codes=_dedup_reasons(phys_reasons),
            ),
            UncalibratedScoreWeightedDelta(
                expected_dollar_delta_interval=(min(exp_pts), max(exp_pts)) if len(exp_pts) == expected_cnt else None,
                score_interval_dollar_delta=interval_hull(score_ivs).as_tuple() if len(score_ivs) == expected_cnt else None,
                calibration_status=ticket.calibration_status,
                source=src,
                reason_codes=_dedup_reasons(score_reasons),
            ),
        )

    # 2) 无逐候选明细时：检查 O02 票级摘要字段
    # 先隔离记录 O02 评分加权字段（前提是 O02 AllCand_Exposure_Candidate_Count 完整）
    o02_exp_cnt = ticket.allcand_exposure_candidate_count
    o02_summary_complete = (
        expected_cnt > 0
        and (o02_exp_cnt is None or o02_exp_cnt == expected_cnt)
    )
    score_exp_iv: tuple[float, float] | None = None
    score_rng_iv: tuple[float, float] | None = None
    if o02_summary_complete:
        if (
            ticket.allcand_expected_dollar_delta_min is not None
            and ticket.allcand_expected_dollar_delta_max is not None
        ):
            score_exp_iv = (
                min(ticket.allcand_expected_dollar_delta_min, ticket.allcand_expected_dollar_delta_max),
                max(ticket.allcand_expected_dollar_delta_min, ticket.allcand_expected_dollar_delta_max),
            )
        if (
            ticket.allcand_score_dollar_delta_min is not None
            and ticket.allcand_score_dollar_delta_max is not None
        ):
            score_rng_iv = (
                min(ticket.allcand_score_dollar_delta_min, ticket.allcand_score_dollar_delta_max),
                max(ticket.allcand_score_dollar_delta_min, ticket.allcand_score_dollar_delta_max),
            )

    score_delta_obj = UncalibratedScoreWeightedDelta(
        expected_dollar_delta_interval=score_exp_iv,
        score_interval_dollar_delta=score_rng_iv,
        calibration_status=ticket.calibration_status,
        source="O02_V231_SUMMARY" if (score_exp_iv is not None or score_rng_iv is not None) else "NONE",
        reason_codes=_dedup_reasons(score_reasons),
    )

    # 仅当严格 UNIQUE/DECOMPOSED_UNIQUE 且 candidate_count == 1 时，单候选参考物理 Greeks 即为全候选物理包络
    if is_unique_single and ticket.ref_fwd_dollar_delta is not None and math.isfinite(ticket.ref_fwd_dollar_delta):
        fwd = float(ticket.ref_fwd_dollar_delta)
        rev = (
            float(ticket.ref_rev_dollar_delta)
            if (ticket.ref_rev_dollar_delta is not None and math.isfinite(ticket.ref_rev_dollar_delta))
            else -fwd
        )
        gamma_iv = (
            (-abs(float(ticket.ref_fwd_gamma)), abs(float(ticket.ref_fwd_gamma)))
            if (ticket.ref_fwd_gamma is not None and math.isfinite(ticket.ref_fwd_gamma))
            else None
        )
        vega_iv = (
            (-abs(float(ticket.ref_fwd_vega)), abs(float(ticket.ref_fwd_vega)))
            if (ticket.ref_fwd_vega is not None and math.isfinite(ticket.ref_fwd_vega))
            else None
        )
        if gamma_iv is None:
            phys_reasons.append(O03ReasonCode.ALL_CANDIDATE_GAMMA_ENVELOPE_MISSING)
        if vega_iv is None:
            phys_reasons.append(O03ReasonCode.ALL_CANDIDATE_VEGA_ENVELOPE_MISSING)

        return (
            PhysicalFeasibleExposure(
                allcand_physical_dollar_delta_interval=(min(fwd, rev), max(fwd, rev)),
                allcand_physical_gamma_interval=gamma_iv,
                allcand_physical_vega_interval=vega_iv,
                completeness_status=CompletenessStatus.COMPLETE,
                expected_candidate_count=1,
                observed_candidate_count=1,
                is_delta_bounded=True,
                source="UNIQUE_SINGLE_REF",
                reason_codes=_dedup_reasons(phys_reasons),
            ),
            score_delta_obj,
        )

    # 多候选或结构未识别且无逐候选物理明细：
    # 严禁将参考候选 Greeks 或 O02 评分加权 AllCand_Dollar_Delta_Min/Max 冒充物理可行敞口！
    if expected_cnt == 0 or (o02_exp_cnt is not None and o02_exp_cnt < expected_cnt):
        phys_reasons.append(O03ReasonCode.INCOMPLETE_CANDIDATE_ENVELOPE)
    if ticket.ref_fwd_dollar_delta is not None and not is_unique_single:
        phys_reasons.append(O03ReasonCode.REFERENCE_GREEKS_NOT_SUBSTITUTED)
    phys_reasons.append(O03ReasonCode.ALL_CANDIDATE_PHYSICAL_DETAILS_MISSING)
    phys_reasons.append(O03ReasonCode.ALL_CANDIDATE_ENVELOPE_MISSING)
    return (
        PhysicalFeasibleExposure(
            allcand_physical_dollar_delta_interval=None,
            allcand_physical_gamma_interval=None,
            allcand_physical_vega_interval=None,
            completeness_status=CompletenessStatus.INCOMPLETE,
            expected_candidate_count=expected_cnt,
            observed_candidate_count=0,
            is_delta_bounded=False,
            source="MISSING_UNBOUNDED",
            reason_codes=_dedup_reasons(phys_reasons),
        ),
        score_delta_obj,
    )


# ---------------------------------------------------------------------------
# 维度 3：逐腿 O04 开平仓可行界提取（绝不将整票开仓比例直接乘净 Delta）
# ---------------------------------------------------------------------------
def _adjust_leg_bounds_for_dedup(
    orig_qty: int,
    dedup_qty: int,
    q_open_min: int,
    q_open_max: int,
    q_close_min: int,
    q_close_max: int,
) -> tuple[int, int, int, int]:
    """在逐腿去重后保守调整单腿开平仓整数界，保持 0 <= q_open, q_close <= dedup_qty。"""
    if dedup_qty <= 0:
        return (0, 0, 0, 0)
    if dedup_qty >= orig_qty:
        return (q_open_min, q_open_max, q_close_min, q_close_max)
    dup_qty = orig_qty - dedup_qty
    o_lo = max(0, q_open_min - dup_qty)
    o_hi = min(dedup_qty, q_open_max)
    c_lo = max(0, q_close_min - dup_qty)
    c_hi = min(dedup_qty, q_close_max)
    return (o_lo, max(o_lo, o_hi), c_lo, max(c_lo, c_hi))


def extract_open_close_constraint(
    ticket: O03TicketInput,
    dedup_res: _CausalDedupResolution,
) -> OpenCloseConstraint:
    """从已封存 O04 V1.1 的逐腿 TicketLegBound（或显式单腿界）提取逐腿开平仓约束。"""
    reasons: list[O03ReasonCode] = []
    feasible_behaviors: tuple[BehaviorClass, ...] = ()

    if ticket.o04_output is not None:
        oi_status = ticket.o04_output.oi_status
        feasible_behaviors = ticket.o04_output.behavior.feasible_behaviors
        o04_leg_bounds: Sequence[TicketLegBound] = ticket.o04_output.behavior.leg_bounds
    else:
        oi_status = ticket.oi_status_override or OIStatus.PENDING_OI
        o04_leg_bounds = ()

    if oi_status == OIStatus.PENDING_OI:
        reasons.append(O03ReasonCode.OI_PENDING_T1_LAG)
    elif oi_status == OIStatus.OI_GAP_MULTI_DAY:
        reasons.append(O03ReasonCode.OI_GAP_MULTI_DAY)

    # 将 O04 逐腿 TicketLegBound 按 (contract 优先，否则按顺序) 精确匹配到 ticket.legs
    leg_summaries: list[LegOpenCloseBoundSummary] = []
    all_legs_bounded = bool(ticket.legs)

    if ticket.legs:
        o04_by_contract: dict[str, list[TicketLegBound]] = {}
        for lb in o04_leg_bounds:
            o04_by_contract.setdefault(lb.contract.strip().upper(), []).append(lb)

        for idx, lg in enumerate(ticket.legs):
            dq = dedup_res.dedup_leg_quantities[idx] if idx < len(dedup_res.dedup_leg_quantities) else lg.qty
            c_key = lg.contract.strip().upper()
            matched_lb: TicketLegBound | None = None
            if c_key in o04_by_contract and o04_by_contract[c_key]:
                matched_lb = o04_by_contract[c_key].pop(0)
            elif idx < len(o04_leg_bounds) and not o04_by_contract:
                matched_lb = o04_leg_bounds[idx]

            if matched_lb is not None:
                o_lo, o_hi, c_lo, c_hi = _adjust_leg_bounds_for_dedup(
                    lg.qty,
                    dq,
                    matched_lb.q_open_min,
                    matched_lb.q_open_max,
                    matched_lb.q_close_min,
                    matched_lb.q_close_max,
                )
                r_min = (o_lo / dq) if dq > 0 else 0.0
                r_max = (o_hi / dq) if dq > 0 else 0.0
                leg_summaries.append(
                    LegOpenCloseBoundSummary(
                        contract=lg.contract,
                        dedup_qty=dq,
                        q_open_min=o_lo,
                        q_open_max=o_hi,
                        q_close_min=c_lo,
                        q_close_max=c_hi,
                        open_ratio_min=r_min,
                        open_ratio_max=r_max,
                    )
                )
            elif (
                lg.q_open_min is not None
                and lg.q_open_max is not None
                and lg.q_close_min is not None
                and lg.q_close_max is not None
            ):
                o_lo, o_hi, c_lo, c_hi = _adjust_leg_bounds_for_dedup(
                    lg.qty, dq, lg.q_open_min, lg.q_open_max, lg.q_close_min, lg.q_close_max
                )
                r_min = (o_lo / dq) if dq > 0 else 0.0
                r_max = (o_hi / dq) if dq > 0 else 0.0
                leg_summaries.append(
                    LegOpenCloseBoundSummary(
                        contract=lg.contract,
                        dedup_qty=dq,
                        q_open_min=o_lo,
                        q_open_max=o_hi,
                        q_close_min=c_lo,
                        q_close_max=c_hi,
                        open_ratio_min=r_min,
                        open_ratio_max=r_max,
                    )
                )
            else:
                all_legs_bounded = False
    else:
        all_legs_bounded = False

    if all_legs_bounded and leg_summaries:
        active = [lb for lb in leg_summaries if lb.dedup_qty > 0]
        if not active:
            cat = OpenCloseFlowCategory.UNIDENTIFIED_OPEN_CLOSE_FLOW
        elif all(lb.q_open_min == lb.dedup_qty for lb in active):
            cat = OpenCloseFlowCategory.NEW_RISK_FLOW
        elif all(lb.q_open_max == 0 for lb in active):
            cat = OpenCloseFlowCategory.RISK_REDUCTION_UNWIND
            reasons.append(O03ReasonCode.PURE_CLOSE_UNWIND_EXCLUDED_FROM_NEW_RISK)
        elif any(lb.q_open_min > 0 or lb.q_open_max < lb.dedup_qty for lb in active):
            cat = OpenCloseFlowCategory.PARTIAL_NEW_RISK_BOUNDED
            reasons.append(O03ReasonCode.OPEN_CLOSE_AMBIGUOUS)
        else:
            cat = OpenCloseFlowCategory.UNIDENTIFIED_OPEN_CLOSE_FLOW
            reasons.append(O03ReasonCode.OPEN_CLOSE_AMBIGUOUS)
    else:
        cat = OpenCloseFlowCategory.UNIDENTIFIED_OPEN_CLOSE_FLOW
        reasons.append(O03ReasonCode.OPEN_CLOSE_AMBIGUOUS)

    return OpenCloseConstraint(
        oi_status=oi_status,
        leg_bounds=tuple(leg_summaries),
        all_legs_bounded=all_legs_bounded,
        category=cat,
        feasible_behaviors=feasible_behaviors,
        reason_codes=_dedup_reasons(reasons),
    )


# ---------------------------------------------------------------------------
# 维度 4：真实资金流方向与逐腿开平仓敞口聚合
# ---------------------------------------------------------------------------
def _resolve_allowed_orientation_signs(
    ticket: O03TicketInput,
    effective_candidates: Sequence[CandidateExposureSpec] | None,
    quote_valid: bool,
    reasons: list[O03ReasonCode],
) -> tuple[int, ...]:
    """根据报价门控与全候选严格共识决定允许的方向符号集合 (+1,) / (-1,) / (-1, +1)。

    严格规则：
      - 仅当报价完整有效 且 全部合理候选一致处于严格区间方向（INTERVAL_BUY 或 INTERVAL_SELL）时，
        才收窄至单向 (+1,) 或 (-1,)；
      - SCORE_LEAN_BUY / SCORE_LEAN_SELL 属于未校准弱倾向，绝不收窄真实物理方向包络；
      - 多候选分歧或 AMBIGUOUS_OR_UNOBSERVED 或报价门控阻断，一律保留双向 (-1, +1)。
    """
    if not quote_valid:
        return (-1, 1)

    if effective_candidates:
        regimes = [_resolve_candidate_regime(c) for c in effective_candidates]
        unique_r = set(regimes)
        if len(unique_r) > 1:
            reasons.append(O03ReasonCode.MULTI_CANDIDATE_DISAGREEMENT)
            return (-1, 1)
        only = next(iter(unique_r))
        if only == "INTERVAL_BUY":
            return (1,)
        if only == "INTERVAL_SELL":
            return (-1,)
        if only in {"SCORE_LEAN_BUY", "SCORE_LEAN_SELL"}:
            reasons.append(O03ReasonCode.SCORE_LEAN_NOT_CONFIRMED_DIRECTION)
        return (-1, 1)

    # 无逐候选明细时：检查 O02 真实字段 Candidate_Regimes / Candidate_Regime_Consensus / V23_Direction_Regime
    if ticket.candidate_regimes:
        norm = [r.strip().upper() for r in ticket.candidate_regimes if r.strip()]
        if len(set(norm)) > 1:
            reasons.append(O03ReasonCode.MULTI_CANDIDATE_DISAGREEMENT)
            return (-1, 1)

    cons = ticket.candidate_regime_consensus.strip().upper()
    v23_r = ticket.v23_direction_regime.strip().upper()
    effective_r = cons if cons in O02_DIRECTION_REGIMES else (v23_r if v23_r in O02_DIRECTION_REGIMES else "")

    if not effective_r and ticket.buy_score_low is not None and ticket.buy_score_high is not None:
        lo = min(ticket.buy_score_low, ticket.buy_score_high)
        hi = max(ticket.buy_score_low, ticket.buy_score_high)
        if lo > 0.5 + _EPS:
            effective_r = "INTERVAL_BUY"
        elif hi < 0.5 - _EPS:
            effective_r = "INTERVAL_SELL"

    if effective_r == "INTERVAL_BUY":
        return (1,)
    if effective_r == "INTERVAL_SELL":
        return (-1,)
    if effective_r in {"SCORE_LEAN_BUY", "SCORE_LEAN_SELL"}:
        reasons.append(O03ReasonCode.SCORE_LEAN_NOT_CONFIRMED_DIRECTION)
    return (-1, 1)


def _compute_leg_by_leg_open_close_flows(
    ticket: O03TicketInput,
    effective_candidates: Sequence[CandidateExposureSpec] | None,
    open_close: OpenCloseConstraint,
    allowed_signs: tuple[int, ...],
    reasons: list[O03ReasonCode],
) -> tuple[Interval | None, Interval | None]:
    """逐腿计算新开仓与平仓 Dollar Delta 敞口，再按全候选聚合。

    严禁用整票开仓比例乘以净 Delta！
    若任一腿缺少 unit_dollar_delta 或缺少逐腿 O04 界或缺少候选 leg_signs，显式返回 (None, None)。
    """
    if not open_close.all_legs_bounded or not ticket.legs:
        reasons.append(O03ReasonCode.LEG_GREEKS_OR_BOUNDS_MISSING_NO_TICKET_RATIO_FALLBACK)
        return None, None

    if any(lg.unit_dollar_delta is None or not math.isfinite(lg.unit_dollar_delta) for lg in ticket.legs):
        reasons.append(O03ReasonCode.LEG_GREEKS_OR_BOUNDS_MISSING_NO_TICKET_RATIO_FALLBACK)
        return None, None

    # 构造每个合理候选的 leg_signs（单腿唯一候选允许默认 (+1,)）
    cand_sign_vectors: list[tuple[int, ...]] = []
    if effective_candidates:
        for c in effective_candidates:
            if len(c.leg_signs) != len(ticket.legs):
                reasons.append(O03ReasonCode.LEG_GREEKS_OR_BOUNDS_MISSING_NO_TICKET_RATIO_FALLBACK)
                return None, None
            cand_sign_vectors.append(c.leg_signs)
    elif (
        len(ticket.legs) == 1
        and ticket.reasonable_candidate_count == 1
        and ticket.v23_structure_match_tier in _UNIQUE_TIERS
    ):
        cand_sign_vectors.append((1,))
    else:
        reasons.append(O03ReasonCode.LEG_GREEKS_OR_BOUNDS_MISSING_NO_TICKET_RATIO_FALLBACK)
        return None, None

    open_ivs: list[Interval] = []
    close_ivs: list[Interval] = []

    for leg_signs in cand_sign_vectors:
        for sigma in allowed_signs:
            cand_open = Interval(0.0, 0.0)
            cand_close = Interval(0.0, 0.0)
            for lg, lb, s_ci in zip(ticket.legs, open_close.leg_bounds, leg_signs):
                d_unit = float(sigma) * float(s_ci) * float(lg.unit_dollar_delta)  # type: ignore[arg-type]
                leg_open_iv = Interval(
                    min(d_unit * lb.q_open_min, d_unit * lb.q_open_max),
                    max(d_unit * lb.q_open_min, d_unit * lb.q_open_max),
                )
                leg_close_iv = Interval(
                    min(d_unit * lb.q_close_min, d_unit * lb.q_close_max),
                    max(d_unit * lb.q_close_min, d_unit * lb.q_close_max),
                )
                cand_open = interval_add(cand_open, leg_open_iv)
                cand_close = interval_add(cand_close, leg_close_iv)
            open_ivs.append(cand_open)
            close_ivs.append(cand_close)

    return interval_hull(open_ivs), interval_hull(close_ivs)


def compute_true_flow_interval(
    ticket: O03TicketInput,
    quote_coverage: LegQuoteCoverageResult,
    notional: NotionalDecomposition,
    physical_exposure: PhysicalFeasibleExposure,
    open_close: OpenCloseConstraint,
    dedup_res: _CausalDedupResolution,
    effective_candidates: Sequence[CandidateExposureSpec] | None,
) -> TrueFlowInterval:
    """计算真实资金流区间：严格分离未校准评分加权 Delta，逐腿聚合开平仓敞口。"""
    reasons: list[O03ReasonCode] = (
        list(quote_coverage.reason_codes)
        + list(physical_exposure.reason_codes)
        + list(open_close.reason_codes)
    )
    reasons.append(O03ReasonCode.UNCALIBRATED_DIRECTION_SCORE)

    if dedup_res.is_duplicate_excluded:
        reasons.append(O03ReasonCode.DUPLICATE_PRINT_EXCLUDED)
        return TrueFlowInterval(
            directional_delta_flow_interval=(0.0, 0.0),
            new_risk_flow_interval=(0.0, 0.0),
            unwind_flow_interval=(0.0, 0.0),
            net_premium_cashflow_interval=(0.0, 0.0),
            direction_regime=FlowDirectionRegime.ZERO_EXACT,
            identifiability_tier=FlowIdentifiabilityTier.IDENTIFIABLE_BOUND,
            calibration_status=ticket.calibration_status,
            reason_codes=_dedup_reasons(reasons),
        )

    if not physical_exposure.is_delta_bounded or physical_exposure.allcand_physical_dollar_delta_interval is None:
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

    allowed_signs = _resolve_allowed_orientation_signs(
        ticket, effective_candidates, quote_coverage.is_fully_covered_and_valid, reasons
    )

    # 1) 真实方向 Dollar Delta 流：严格落在物理可行敞口之内，且绝不用未校准点评分缩小量级
    if effective_candidates:
        vals: list[float] = []
        prem_vals: list[float] = []
        have_prem = bool(ticket.legs and dedup_res.leg_level_dedup_exact)
        for c in effective_candidates:
            dd = float(c.fwd_dollar_delta)  # type: ignore[arg-type]
            for sigma in allowed_signs:
                vals.append(float(sigma) * dd)
                if have_prem and len(c.leg_signs) == len(ticket.legs):
                    net_p = sum(
                        float(s) * float(dq) * float(lg.price) * float(lg.multiplier)
                        for s, dq, lg in zip(c.leg_signs, dedup_res.dedup_leg_quantities, ticket.legs)
                    )
                    prem_vals.append(float(sigma) * net_p)
        dir_iv = Interval(min(vals), max(vals))
        net_prem_iv: Interval | None = Interval(min(prem_vals), max(prem_vals)) if prem_vals else None
    else:
        # 唯一单候选参考物理敞口
        fwd = float(ticket.ref_fwd_dollar_delta)  # type: ignore[arg-type]
        vals = [float(sigma) * fwd for sigma in allowed_signs]
        dir_iv = Interval(min(vals), max(vals))
        if notional.net_combo_premium_allcand_interval is not None and len(ticket.legs) == 1:
            g_not = notional.dedup_gross_leg_notional
            p_vals = [float(sigma) * g_not for sigma in allowed_signs]
            net_prem_iv = Interval(min(p_vals), max(p_vals))
        else:
            net_prem_iv = None

    # 2) 逐腿计算新开仓与平仓 Dollar Delta 敞口（绝不回退到整票比例乘净 Delta）
    new_risk_iv, unwind_iv = _compute_leg_by_leg_open_close_flows(
        ticket, effective_candidates, open_close, allowed_signs, reasons
    )

    regime = _classify_interval_regime(dir_iv, quote_valid=quote_coverage.is_fully_covered_and_valid)

    if not quote_coverage.is_fully_covered_and_valid:
        tier = FlowIdentifiabilityTier.NON_IDENTIFIABLE
    elif regime in (FlowDirectionRegime.STRICT_POSITIVE_FLOW, FlowDirectionRegime.STRICT_NEGATIVE_FLOW):
        if (
            new_risk_iv is not None
            and unwind_iv is not None
            and open_close.category in (OpenCloseFlowCategory.NEW_RISK_FLOW, OpenCloseFlowCategory.RISK_REDUCTION_UNWIND)
        ):
            tier = FlowIdentifiabilityTier.IDENTIFIABLE_BOUND
        else:
            tier = FlowIdentifiabilityTier.PARTIALLY_IDENTIFIABLE
    else:
        tier = FlowIdentifiabilityTier.PARTIALLY_IDENTIFIABLE

    return TrueFlowInterval(
        directional_delta_flow_interval=dir_iv.as_tuple(),
        new_risk_flow_interval=new_risk_iv.as_tuple() if new_risk_iv is not None else None,
        unwind_flow_interval=unwind_iv.as_tuple() if unwind_iv is not None else None,
        net_premium_cashflow_interval=net_prem_iv.as_tuple() if net_prem_iv is not None else None,
        direction_regime=regime,
        identifiability_tier=tier,
        calibration_status=ticket.calibration_status,
        reason_codes=_dedup_reasons(reasons),
    )


# ---------------------------------------------------------------------------
# 单票评估 + 严格因果流水线
# ---------------------------------------------------------------------------
def evaluate_o03_ticket(
    ticket: O03TicketInput,
    *,
    dedup_res: _CausalDedupResolution | None = None,
    causal_cluster: CausalClusterState | None = None,
    max_quote_delay_ms: float = DEFAULT_MAX_QUOTE_DELAY_MS,
    min_quote_delay_ms: float = DEFAULT_MIN_QUOTE_DELAY_MS,
    trading_calendar: Sequence[str] | None = None,
) -> O03TicketOutput:
    """对单张期权票据执行 O03 V1.1 四维分离评估与合规校验。"""
    extra_reasons: list[O03ReasonCode] = []

    valid_td = is_trading_day(ticket.trade_date, trading_calendar=trading_calendar)
    if not valid_td:
        extra_reasons.append(O03ReasonCode.NON_TRADING_DAY_OBSERVATION)

    if not math.isfinite(ticket.timestamp_ms) or ticket.timestamp_ms < 0.0:
        extra_reasons.append(O03ReasonCode.INVALID_TIMESTAMP)

    if dedup_res is None:
        all_keys, _ = _extract_scoped_print_keys(ticket)
        dedup_res = _CausalDedupResolution(
            is_duplicate_excluded=False,
            is_partial_duplicate=False,
            duplicate_print_keys=(),
            unseen_print_keys=all_keys,
            dedup_leg_quantities=tuple(lg.qty for lg in ticket.legs),
            leg_level_dedup_exact=True,
        )

    eff_cands, recompute_ok = _recompute_candidates_for_dedup_legs(ticket, dedup_res)

    quote_cov = evaluate_leg_quote_coverage(
        ticket,
        max_quote_delay_ms=max_quote_delay_ms,
        min_quote_delay_ms=min_quote_delay_ms,
    )
    notional = compute_notional_decomposition(ticket, dedup_res, eff_cands)
    physical_exposure, uncal_score_delta = compute_physical_and_score_exposures(
        ticket, dedup_res, eff_cands, recompute_ok
    )
    open_close = extract_open_close_constraint(ticket, dedup_res)
    true_flow = compute_true_flow_interval(
        ticket, quote_cov, notional, physical_exposure, open_close, dedup_res, eff_cands
    )

    if causal_cluster is None:
        sig = _canonical_cluster_signature(ticket)
        causal_cluster = CausalClusterState(
            is_duplicate_excluded=dedup_res.is_duplicate_excluded,
            is_partial_duplicate=dedup_res.is_partial_duplicate,
            duplicate_print_keys=dedup_res.duplicate_print_keys,
            unseen_print_keys=dedup_res.unseen_print_keys,
            dedup_leg_quantities=dedup_res.dedup_leg_quantities,
            cluster_id=f"{sig}#1",
            cluster_signature=sig,
            cluster_member_index=0 if dedup_res.is_duplicate_excluded else 1,
            causal_cluster_count_so_far=0 if dedup_res.is_duplicate_excluded else 1,
            causal_cluster_cum_gross_notional=notional.dedup_gross_leg_notional,
            causal_cluster_cum_flow_interval=true_flow.directional_delta_flow_interval,
        )

    all_reasons: list[O03ReasonCode] = list(extra_reasons) + list(true_flow.reason_codes)
    if causal_cluster.cluster_member_index > 1:
        all_reasons.append(O03ReasonCode.CAUSAL_CLUSTER_MEMBER)

    return O03TicketOutput(
        ticket_id=ticket.ticket_id,
        symbol=ticket.symbol,
        trade_date=ticket.trade_date,
        timestamp_ms=ticket.timestamp_ms,
        is_valid_trading_day=valid_td,
        quote_coverage=quote_cov,
        notional=notional,
        physical_exposure=physical_exposure,
        uncalibrated_score_delta=uncal_score_delta,
        open_close=open_close,
        true_flow=true_flow,
        causal_cluster=causal_cluster,
        overall_identifiability=true_flow.identifiability_tier,
        all_reason_codes=_dedup_reasons(all_reasons),
    )


def aggregate_o03_flow(
    outputs: Sequence[O03TicketOutput],
    *,
    symbol: str = "ALL",
) -> O03AggregateFlow:
    """聚合全候选风险敞口与真实资金流区间。

    V1.1 关键纪律（整改 5）：
      1. 严格分离输出「已覆盖样本部分合计（covered_sample_partial_*）」与「完整总量状态（complete_total_*）」。
      2. 只要存在任意 1 张未界定敞口票据（missing_exposure_count > 0），
         complete_total_status 必须为 UNKNOWN_INCOMPLETE_COVERAGE 且 complete_total_* 必须为 None，
         绝不静默把缺失票据当作 0.0，也绝不把局部样本合计冒充完整组合总量。
      3. 未校准评分加权 Delta 仅单独汇总于 covered_sample_partial_uncalibrated_score_delta_sum，绝不混入真实流。
    """
    total_cnt = len(outputs)
    dup_cnt = sum(1 for o in outputs if o.causal_cluster.is_duplicate_excluded)
    partial_dup_cnt = sum(1 for o in outputs if o.causal_cluster.is_partial_duplicate)
    non_dup = [o for o in outputs if not o.causal_cluster.is_duplicate_excluded]

    raw_notional_sum = sum(o.notional.raw_gross_leg_notional for o in outputs)
    dedup_notional_sum = sum(o.notional.dedup_gross_leg_notional for o in outputs)

    covered = [
        o
        for o in non_dup
        if o.physical_exposure.is_delta_bounded
        and o.physical_exposure.allcand_physical_dollar_delta_interval is not None
        and o.true_flow.directional_delta_flow_interval is not None
    ]
    missing_cnt = len(non_dup) - len(covered)

    new_risk_covered = [
        o
        for o in non_dup
        if o.true_flow.new_risk_flow_interval is not None
        and o.true_flow.unwind_flow_interval is not None
    ]
    new_risk_missing_cnt = len(non_dup) - len(new_risk_covered)

    reasons: list[O03ReasonCode] = [
        O03ReasonCode.UNCALIBRATED_DIRECTION_SCORE,
        O03ReasonCode.SAME_ENTITY_UNVERIFIED,
    ]
    if dup_cnt > 0:
        reasons.append(O03ReasonCode.DUPLICATE_PRINT_EXCLUDED)
    if missing_cnt > 0:
        reasons.append(O03ReasonCode.MISSING_EXPOSURE_EXCLUDED_FROM_SUM)
        reasons.append(O03ReasonCode.COMPLETE_TOTAL_UNKNOWN_DUE_TO_MISSING)
        reasons.append(O03ReasonCode.ALL_CANDIDATE_ENVELOPE_MISSING)
    if any(not o.quote_coverage.is_fully_covered_and_valid for o in non_dup):
        reasons.append(O03ReasonCode.QUOTE_TS_STALE_OR_MISSING)
    if any(not o.is_valid_trading_day for o in non_dup):
        reasons.append(O03ReasonCode.NON_TRADING_DAY_OBSERVATION)

    # 1) 已覆盖样本部分合计
    if covered:
        phys_acc = Interval(0.0, 0.0)
        dir_acc = Interval(0.0, 0.0)
        for o in covered:
            phys_acc = interval_add(phys_acc, Interval(*o.physical_exposure.allcand_physical_dollar_delta_interval))  # type: ignore[arg-type]
            dir_acc = interval_add(dir_acc, Interval(*o.true_flow.directional_delta_flow_interval))  # type: ignore[arg-type]
        partial_phys: tuple[float, float] | None = phys_acc.as_tuple()
        partial_dir: tuple[float, float] | None = dir_acc.as_tuple()
    else:
        partial_phys = (0.0, 0.0) if not non_dup else None
        partial_dir = (0.0, 0.0) if not non_dup else None

    if new_risk_covered:
        new_acc = Interval(0.0, 0.0)
        unw_acc = Interval(0.0, 0.0)
        for o in new_risk_covered:
            new_acc = interval_add(new_acc, Interval(*o.true_flow.new_risk_flow_interval))  # type: ignore[arg-type]
            unw_acc = interval_add(unw_acc, Interval(*o.true_flow.unwind_flow_interval))  # type: ignore[arg-type]
        partial_new: tuple[float, float] | None = new_acc.as_tuple()
        partial_unw: tuple[float, float] | None = unw_acc.as_tuple()
    else:
        partial_new = (0.0, 0.0) if not non_dup else None
        partial_unw = (0.0, 0.0) if not non_dup else None

    score_covered = [
        o
        for o in non_dup
        if o.uncalibrated_score_delta.expected_dollar_delta_interval is not None
    ]
    if score_covered:
        s_acc = Interval(0.0, 0.0)
        for o in score_covered:
            s_acc = interval_add(s_acc, Interval(*o.uncalibrated_score_delta.expected_dollar_delta_interval))  # type: ignore[arg-type]
        partial_score: tuple[float, float] | None = s_acc.as_tuple()
    else:
        partial_score = None

    # 2) 完整总量状态（missing > 0 时必须置 UNKNOWN_INCOMPLETE_COVERAGE 且完整总量为 None）
    if missing_cnt == 0:
        complete_status = CompletenessStatus.COMPLETE
        complete_phys = partial_phys
        complete_dir = partial_dir
    else:
        complete_status = CompletenessStatus.UNKNOWN_INCOMPLETE_COVERAGE
        complete_phys = None
        complete_dir = None

    if new_risk_missing_cnt == 0:
        new_risk_status = CompletenessStatus.COMPLETE
        complete_new = partial_new
        complete_unw = partial_unw
    else:
        new_risk_status = CompletenessStatus.UNKNOWN_INCOMPLETE_COVERAGE
        complete_new = None
        complete_unw = None

    # 整体方向与可识别性
    if not non_dup:
        regime = FlowDirectionRegime.ZERO_EXACT
        tier = FlowIdentifiabilityTier.IDENTIFIABLE_BOUND
    elif missing_cnt > 0:
        regime = FlowDirectionRegime.UNCERTAIN_UNBOUNDED
        tier = FlowIdentifiabilityTier.NON_IDENTIFIABLE
    elif all(not o.quote_coverage.is_fully_covered_and_valid for o in covered):
        regime = FlowDirectionRegime.UNCERTAIN_QUOTE_GATED
        tier = FlowIdentifiabilityTier.NON_IDENTIFIABLE
    else:
        all_q_ok = all(o.quote_coverage.is_fully_covered_and_valid for o in covered)
        regime = _classify_interval_regime(Interval(*complete_dir), quote_valid=True)  # type: ignore[arg-type]
        if regime in (FlowDirectionRegime.STRICT_POSITIVE_FLOW, FlowDirectionRegime.STRICT_NEGATIVE_FLOW) and all_q_ok:
            tier = FlowIdentifiabilityTier.IDENTIFIABLE_BOUND
        else:
            tier = FlowIdentifiabilityTier.PARTIALLY_IDENTIFIABLE

    return O03AggregateFlow(
        symbol=symbol,
        total_ticket_count=total_cnt,
        non_duplicate_ticket_count=len(non_dup),
        duplicate_excluded_count=dup_cnt,
        partial_duplicate_count=partial_dup_cnt,
        covered_ticket_count=len(covered),
        missing_exposure_count=missing_cnt,
        new_risk_covered_count=len(new_risk_covered),
        new_risk_missing_count=new_risk_missing_cnt,
        raw_gross_notional_sum=raw_notional_sum,
        dedup_gross_notional_sum=dedup_notional_sum,
        covered_sample_partial_physical_exposure_sum=partial_phys,
        covered_sample_partial_directional_flow_sum=partial_dir,
        covered_sample_partial_new_risk_flow_sum=partial_new,
        covered_sample_partial_unwind_flow_sum=partial_unw,
        covered_sample_partial_uncalibrated_score_delta_sum=partial_score,
        complete_total_status=complete_status,
        complete_total_physical_exposure_interval=complete_phys,
        complete_total_directional_flow_interval=complete_dir,
        complete_total_new_risk_flow_status=new_risk_status,
        complete_total_new_risk_flow_interval=complete_new,
        complete_total_unwind_flow_interval=complete_unw,
        overall_direction_regime=regime,
        overall_identifiability=tier,
        reason_codes=_dedup_reasons(reasons),
    )


def run_o03_flow_pipeline(
    tickets: Sequence[O03TicketInput],
    *,
    cluster_window_ms: float = DEFAULT_CAUSAL_CLUSTER_WINDOW_MS,
    max_quote_delay_ms: float = DEFAULT_MAX_QUOTE_DELAY_MS,
    min_quote_delay_ms: float = DEFAULT_MIN_QUOTE_DELAY_MS,
    trading_calendar: Sequence[str] | None = None,
) -> O03PipelineResult:
    """严格因果执行 O03 V1.1 资金流逐腿去重、同日 100ms 拆单聚类与多票聚合流水线。

    因果与跨日隔离不变性：
      1. 按 (trade_date, timestamp_ms, orig_idx) 稳定排序，跨日事件严格隔离，绝不混聚。
      2. Print ID 去重键严格限定为 (trade_date, contract, print_id)，绝不跨日/跨合约碰撞。
      3. 100ms 拆单簇严格要求同 (trade_date, symbol, contracts, ratio) 且 0 <= t - prev_t <= 100ms。
      4. 任意时刻 t 仅依赖 t' <= t 的已到达事件，修改或追加未来事件 t'' > t 不影响任何 t' <= t 的输出。
    """
    if cluster_window_ms < 0.0 or not math.isfinite(cluster_window_ms):
        raise ValueError(f"cluster_window_ms must be finite and >= 0, got {cluster_window_ms}")

    indexed = sorted(
        enumerate(tickets),
        key=lambda pair: (pair[1].trade_date, pair[1].timestamp_ms, pair[0]),
    )

    seen_print_keys: set[tuple[str, str, str]] = set()
    active_clusters: dict[str, dict[str, Any]] = {}
    cluster_seq_counter: dict[str, int] = {}
    outputs_by_orig_idx: dict[int, O03TicketOutput] = {}

    for orig_idx, ticket in indexed:
        dedup_res = _resolve_causal_leg_dedup(ticket, seen_print_keys)
        sig = _canonical_cluster_signature(ticket)

        prelim = evaluate_o03_ticket(
            ticket,
            dedup_res=dedup_res,
            max_quote_delay_ms=max_quote_delay_ms,
            min_quote_delay_ms=min_quote_delay_ms,
            trading_calendar=trading_calendar,
        )

        prev = active_clusters.get(sig)
        if dedup_res.is_duplicate_excluded:
            cid = prev["cluster_id"] if prev is not None else f"{sig}#DUP"
            c_state = CausalClusterState(
                is_duplicate_excluded=True,
                is_partial_duplicate=False,
                duplicate_print_keys=dedup_res.duplicate_print_keys,
                unseen_print_keys=dedup_res.unseen_print_keys,
                dedup_leg_quantities=dedup_res.dedup_leg_quantities,
                cluster_id=cid,
                cluster_signature=sig,
                cluster_member_index=0,
                causal_cluster_count_so_far=prev["count"] if prev is not None else 0,
                causal_cluster_cum_gross_notional=prev["cum_notional"] if prev is not None else 0.0,
                causal_cluster_cum_flow_interval=prev["cum_flow"] if prev is not None else None,
            )
        else:
            ts_valid = math.isfinite(ticket.timestamp_ms) and ticket.timestamp_ms >= 0.0
            same_day_in_window = (
                prev is not None
                and ts_valid
                and prev["trade_date"] == ticket.trade_date
                and 0.0 - _EPS <= (ticket.timestamp_ms - prev["last_ts_ms"]) <= cluster_window_ms + _EPS
            )
            if same_day_in_window and prev is not None:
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

            if ts_valid:
                active_clusters[sig] = {
                    "cluster_id": cid,
                    "trade_date": ticket.trade_date,
                    "last_ts_ms": ticket.timestamp_ms,
                    "count": new_count,
                    "cum_notional": new_notional,
                    "cum_flow": new_flow,
                }
            c_state = CausalClusterState(
                is_duplicate_excluded=False,
                is_partial_duplicate=dedup_res.is_partial_duplicate,
                duplicate_print_keys=dedup_res.duplicate_print_keys,
                unseen_print_keys=dedup_res.unseen_print_keys,
                dedup_leg_quantities=dedup_res.dedup_leg_quantities,
                cluster_id=cid,
                cluster_signature=sig,
                cluster_member_index=new_count,
                causal_cluster_count_so_far=new_count,
                causal_cluster_cum_gross_notional=new_notional,
                causal_cluster_cum_flow_interval=new_flow,
            )

        for k in dedup_res.unseen_print_keys:
            seen_print_keys.add(k)

        final_out = evaluate_o03_ticket(
            ticket,
            dedup_res=dedup_res,
            causal_cluster=c_state,