"""SQRC-OIE O04: 期权持仓与机构行为识别数学研究模块（独立研究模块，权重 0.0）。

所属框架：SQRC V3.0 统一框架（shared/设计/SQRC-V3.0-统一框架.md，第五引擎 SQRC-OIE -> O04 持仓分析）
衔接模块：已封存的 SQRC-OCIM V2.3.1（research/option-combo-v2.3.1，只读适配，不修改任何 V2.3.1 代码）
上游数据源（只读契约，不重复开发录制系统）：
  - option_trades CSV（scripts/option_trades_store.py，含 PR #268 新增的 报价时间、报价延迟ms）
  - option_oi/history.csv（scripts/option_oi_track.py，含 1–2 交易日延迟的逐合约 OI）

严格研究纪律：
  1. PRODUCTION_WEIGHT = 0.0（仅观察、0 票、不进入正式模型 SQM，不自动交易）。
  2. 绝对禁止将净 ΔOI 直接视为单笔交易开平仓的真实标签（ΔOI 是全市场净值，非单笔标签）。
  3. 缺失值与中性值严格分离；未校准评分不得报告为真实概率或准确率。
  4. 当前阶段仅做数学公式、可识别性边界与合成测试；待真实次日 OI 与带时间戳数据积累后再验真。
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import date, timedelta
from enum import Enum
import math
from typing import Any, Mapping, Sequence

# ---------------------------------------------------------------------------
# 研究纪律与版本常量
# ---------------------------------------------------------------------------
MODULE_ID = "SQRC-OIE-O04"
MODULE_VERSION = "1.1.0-research"
FRAMEWORK_REF = "SQRC-V3.0 (main@5385d641)"
OCIM_COMPAT_VERSION = "V2.3.1-frozen"
PRODUCTION_WEIGHT: float = 0.0  # 强制为 0.0，未经 AQMRE 晋级门与用户批准不得修改
CALIBRATION_STATUS = "UNCALIBRATED"

# 与 quant_lab/option_sides.py 的 MAX_AFTER_NS = 1_500_000_000 (1.5s) 保持口径一致
DEFAULT_MAX_QUOTE_DELAY_MS: float = 1500.0
DEFAULT_MIN_QUOTE_DELAY_MS: float = -5000.0


# ---------------------------------------------------------------------------
# 枚举定义：可识别性分层、行为集合、意图集合、原因码与 OI 状态
# ---------------------------------------------------------------------------
class IdentifiabilityTier(str, Enum):
    """三层可识别性分类。"""

    IDENTIFIABLE_BOUND = "IDENTIFIABLE_BOUND"
    PARTIALLY_IDENTIFIABLE = "PARTIALLY_IDENTIFIABLE"
    NON_IDENTIFIABLE = "NON_IDENTIFIABLE"


class BehaviorClass(str, Enum):
    """多腿组合持仓行为可行解类别。"""

    OPEN = "OPEN"
    CLOSE = "CLOSE"
    ROLL = "ROLL"
    HEDGE = "HEDGE"
    MIXED_TRANSFER = "MIXED_TRANSFER"


class IntentClass(str, Enum):
    """结合 Greeks 与局部 ΔIV 的机构交易意图候选类别。"""

    DIRECTIONAL_BULLISH_RISK = "DIRECTIONAL_BULLISH_RISK"
    DIRECTIONAL_BEARISH_RISK = "DIRECTIONAL_BEARISH_RISK"
    VOLATILITY_LONG = "VOLATILITY_LONG"
    VOLATILITY_SHORT = "VOLATILITY_SHORT"
    CONVEXITY_LONG_GAMMA = "CONVEXITY_LONG_GAMMA"
    CONVEXITY_SHORT_GAMMA = "CONVEXITY_SHORT_GAMMA"
    DELTA_HEDGE_OR_OVERLAY = "DELTA_HEDGE_OR_OVERLAY"
    ROLL_MAINTENANCE = "ROLL_MAINTENANCE"
    RISK_REDUCTION_UNWIND = "RISK_REDUCTION_UNWIND"
    UNIDENTIFIED_INTENT = "UNIDENTIFIED_INTENT"


class OIStatus(str, Enum):
    """次日 OI 到齐状态（兼容 Alpaca 1–2 交易日公布延迟）。"""

    PENDING_OI = "PENDING_OI"
    OI_RECONCILED = "OI_RECONCILED"
    OI_DATA_INVALID = "OI_DATA_INVALID"
    OI_GAP_MULTI_DAY = "OI_GAP_MULTI_DAY"


class ReasonCode(str, Enum):
    """显式不确定性与不可识别原因码。"""

    OI_PENDING_T1_LAG = "OI_PENDING_T1_LAG"
    OI_DATA_INVALID = "OI_DATA_INVALID"
    CHURN_UNOBSERVABLE = "CHURN_UNOBSERVABLE"
    INTRA_DAY_OFFSET_POSSIBLE = "INTRA_DAY_OFFSET_POSSIBLE"
    MULTI_CANDIDATE_DISAGREEMENT = "MULTI_CANDIDATE_DISAGREEMENT"
    QUOTE_TS_STALE_OR_MISSING = "QUOTE_TS_STALE_OR_MISSING"
    IV_UNOBSERVED = "IV_UNOBSERVED"
    GREEKS_UNAVAILABLE = "GREEKS_UNAVAILABLE"
    EQUITY_INVENTORY_UNOBSERVABLE = "EQUITY_INVENTORY_UNOBSERVABLE"
    UNCALIBRATED_DIRECTION_SCORE = "UNCALIBRATED_DIRECTION_SCORE"
    SINGLE_LEG_NO_ROLL = "SINGLE_LEG_NO_ROLL"
    PRIOR_OI_EXCEEDED_FORCES_OPEN = "PRIOR_OI_EXCEEDED_FORCES_OPEN"
    PURE_OPEN_VOLUME_SATURATION = "PURE_OPEN_VOLUME_SATURATION"
    PURE_CLOSE_VOLUME_SATURATION = "PURE_CLOSE_VOLUME_SATURATION"
    # V1.1
    OI_GAP_MULTI_DAY = "OI_GAP_MULTI_DAY"
    INVALID_OI_DATE_ORDER = "INVALID_OI_DATE_ORDER"
    NON_TRADING_OI_ADJUSTMENT_APPLIED = "NON_TRADING_OI_ADJUSTMENT_APPLIED"
    NON_TRADING_OI_ADJUSTMENT_UNOBSERVED = "NON_TRADING_OI_ADJUSTMENT_UNOBSERVED"
    EXERCISE_ASSIGNMENT_POSSIBLE = "EXERCISE_ASSIGNMENT_POSSIBLE"
    EXPIRATION_REMOVAL_APPLIED = "EXPIRATION_REMOVAL_APPLIED"
    SAME_ENTITY_UNVERIFIED = "SAME_ENTITY_UNVERIFIED"
    UNOBSERVED_VOLUME_WIDENS_ENVELOPE = "UNOBSERVED_VOLUME_WIDENS_ENVELOPE"
    UNOBSERVED_FLOW_EXCLUDED_BY_SYNTHETIC_ASSUMPTION = "UNOBSERVED_FLOW_EXCLUDED_BY_SYNTHETIC_ASSUMPTION"
    ALL_CANDIDATE_DELTA_ENVELOPE_MISSING = "ALL_CANDIDATE_DELTA_ENVELOPE_MISSING"
    ALL_CANDIDATE_GAMMA_ENVELOPE_MISSING = "ALL_CANDIDATE_GAMMA_ENVELOPE_MISSING"
    ALL_CANDIDATE_VEGA_ENVELOPE_MISSING = "ALL_CANDIDATE_VEGA_ENVELOPE_MISSING"
    SIMULTANEOUS_CLOSE_OPEN_NOT_CONFIRMED_ROLL = "SIMULTANEOUS_CLOSE_OPEN_NOT_CONFIRMED_ROLL"
    ROLL_OPTION_TYPE_MISMATCH = "ROLL_OPTION_TYPE_MISMATCH"
    ROLL_UNDERLYING_MISMATCH = "ROLL_UNDERLYING_MISMATCH"


# ---------------------------------------------------------------------------
# 数据结构定义
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class QuoteQualityResult:
    """PR #268 报价时间戳与延迟质量门控结果。"""

    quote_time: str | None
    quote_delay_ms: float | None
    is_valid: bool
    reason_codes: tuple[ReasonCode, ...] = ()


@dataclass(frozen=True)
class DailyContractConservation:
    """单合约单日 (V_t, OI_{t-1}, OI_t) 守恒约束与精确可行多面体。

    四类成交配对（非负整数）：
      V_OO: BTO vs STO (ΔOI = +1)
      V_CC: BTC vs STC (ΔOI = -1)
      V_OC: BTO vs STC (ΔOI = 0)
      V_CO: BTC vs STO (ΔOI = 0)
      T = V_OC + V_CO (换手/所有权转移成交量，净 OI 贡献 0)

    精确守恒方程：
      V_OO + V_CC + T = V_t
      V_OO - V_CC = ΔOI_t
      OI_t = OI_{t-1} + ΔOI_t >= 0
    """

    contract: str
    volume: int
    oi_prev: int
    oi_curr: int | None
    delta_oi: int | None
    oi_status: OIStatus
    is_consistent: bool
    # Open-Open (V_OO) 精确可行区间
    v_oo_min: int | None
    v_oo_max: int | None
    # Close-Close (V_CC) 精确可行区间
    v_cc_min: int | None
    v_cc_max: int | None
    # 换手/转移量 T = V_OC + V_CO 精确可行区间
    transfer_min: int | None
    transfer_max: int | None
    # 至少一方开仓成交量 (V_OO + T = V_t - V_CC) 区间
    any_open_min: int | None
    any_open_max: int | None
    # 至少一方平仓成交量 (V_CC + T = V_t - V_OO) 区间
    any_close_min: int | None
    any_close_max: int | None
    identifiability_tier: IdentifiabilityTier
    reason_codes: tuple[ReasonCode, ...] = ()
    error_detail: str = ""
    # V1.1: 日期对齐与非交易 OI 调整
    oi_date_prev: str | None = None
    oi_date_next: str | None = None
    trading_day_gap: int | None = None
    delta_oi_observed: int | None = None  # 原始 OI_next - OI_prev；跨日缺口时不得当作单日 ΔOI
    nontrading_n: int | None = None  # 已知 N_t；未知时为 None
    nontrading_n_min: int | None = None
    nontrading_n_max: int | None = None
    trading_delta_oi_min: int | None = None  # ΔOI_t - N_t 的可行范围
    trading_delta_oi_max: int | None = None
    prior_oi_capacity_valid: bool = True


@dataclass(frozen=True)
class TicketLegBound:
    """单腿大单（张数 q）在全市场 (V_t, OI_{t-1}, OI_t, V_before) 约束下的精确开平仓界。"""

    contract: str
    expiry: str
    strike: float
    right: str  # "C" or "P"
    ticket_qty: int
    volume: int
    oi_prev: int
    oi_curr: int | None
    delta_oi: int | None
    volume_before_ticket: int | None
    oi_status: OIStatus
    q_open_min: int
    q_open_max: int
    q_close_min: int
    q_close_max: int
    can_be_pure_open: bool
    can_be_pure_close: bool
    open_ratio_min: float
    open_ratio_max: float
    identifiability_tier: IdentifiabilityTier
    quote_quality: QuoteQualityResult | None = None
    reason_codes: tuple[ReasonCode, ...] = ()
    prior_oi_capacity_valid: bool = True
    nontrading_n_min: int | None = None
    nontrading_n_max: int | None = None


@dataclass(frozen=True)
class ComboLegSpec:
    """多腿组合中单腿输入规格。"""

    contract: str
    expiry: str  # YYYY-MM-DD
    strike: float
    right: str  # "C" or "P"
    ticket_qty: int
    volume: int
    oi_prev: int
    oi_curr: int | None = None
    volume_before_ticket: int | None = None
    ref_side: int | None = None  # +1 buy / -1 sell in reference orientation (optional)
    quote_time: str | None = None
    quote_delay_ms: float | None = None
    # V1.1 可选日期与非交易调整（缺省时保持 V1.0 调用兼容）
    oi_date_prev: str | None = None
    oi_date_curr: str | None = None
    trade_date: str | None = None
    underlying: str | None = None
    nontrading_n: int | None = None
    nontrading_n_min: int | None = None
    nontrading_n_max: int | None = None
    expiration_removal_possible: bool = False
    exercise_assignment_possible: bool = False
    corporate_action_possible: bool = False


@dataclass(frozen=True)
class RollCandidate:
    """移仓仅是可行候选假设，不是已确认的真实移仓。"""

    close_contract: str
    open_contract: str
    structure_type: str
    direction: str
    option_type: str
    underlying: str
    close_ticket_qty: int
    open_ticket_qty: int
    roll_ratio: float | None
    ratio_class: str  # STANDARD_1_TO_1 / RATIO_ROLL
    close_feasible_max: int
    open_feasible_max: int
    quantity_ratio_feasible: bool
    status: str = "CANDIDATE_FEASIBLE_ONLY"
    reason_codes: tuple[ReasonCode, ...] = ()


@dataclass(frozen=True)
class MultiLegBehaviorResult:
    """多腿组合开仓、平仓、移仓及对冲行为的精确可行解集合。"""

    feasible_behaviors: tuple[BehaviorClass, ...]
    ruled_out_reasons: dict[str, str]
    leg_bounds: tuple[TicketLegBound, ...]
    roll_pairs: tuple[tuple[str, str, str], ...]  # (close_contract, open_contract, roll_type)
    has_explicit_stock_hedge: bool
    oi_status: OIStatus
    identifiability_tier: IdentifiabilityTier
    reason_codes: tuple[ReasonCode, ...] = ()
    roll_candidates: tuple[RollCandidate, ...] = ()
    roll_confirmation_status: str = "NOT_APPLICABLE"


@dataclass(frozen=True)
class MultiDayObservation:
    """连续多日追踪的单日输入观测。"""

    date: str
    contract: str
    volume: int
    oi_prev: int
    oi_curr: int | None
    tracked_ticket_qty: int = 0
    volume_before_ticket: int | None = None
    unobserved_flow_slack: int = 0  # 允许的未观测小单扰动上界（默认 0 仅追踪观测大单流）
    is_expiry_day: bool = False
    rolled_to_contract: str | None = None
    oi_date_prev: str | None = None
    oi_date_curr: str | None = None
    nontrading_n: int | None = None
    nontrading_n_min: int | None = None
    nontrading_n_max: int | None = None
    expiration_removal_possible: bool = False
    exercise_assignment_possible: bool = False
    corporate_action_possible: bool = False


@dataclass(frozen=True)
class MultiDayState:
    """连续多日追踪的单日状态包络。"""

    date: str
    contract: str
    oi_prev: int
    oi_curr: int | None
    oi_status: OIStatus
    tracked_ticket_qty: int
    delta_pos_min: int
    delta_pos_max: int
    pos_min: int
    pos_max: int
    envelope_width: int
    cum_volume: int
    cum_delta_oi: int | None
    regime: str  # CONFIRMED_BUILD / CONFIRMED_UNWIND / EXPIRED_ZERO / AMBIGUOUS_MULTI_DAY
    reason_codes: tuple[ReasonCode, ...] = ()
    unobserved_volume: int = 0
    entity_identity_status: str = "HYPOTHETICAL_UNVERIFIED_SINGLE_ENTITY"
    trading_day_gap: int | None = None


@dataclass(frozen=True)
class MultiDayTrackingResult:
    """连续多日机构持仓变化追踪输出。"""

    contract: str
    initial_pos_min: int
    initial_pos_max: int
    daily_states: tuple[MultiDayState, ...]
    final_pos_min: int
    final_pos_max: int
    overall_regime: str
    identifiability_tier: IdentifiabilityTier
    reason_codes: tuple[ReasonCode, ...] = ()
    entity_identity_status: str = "HYPOTHETICAL_UNVERIFIED_SINGLE_ENTITY"
    same_entity_assumption_required: bool = True
    institutional_identity_confirmed: bool = False
    unobserved_activity_assumption: str = "SYNTHETIC_EXCLUDE_UNOBSERVED_FROM_TRACKED_ENTITY"
    unobserved_volume_total: int = 0


@dataclass(frozen=True)
class GreeksIVInput:
    """结合 OCIM V2.3.1 多候选 Greeks 包络与因果局部 ΔIV 的输入。"""

    allcand_dollar_delta_min: float | None = None
    allcand_dollar_delta_max: float | None = None
    gamma_min: float | None = None
    gamma_max: float | None = None
    vega_min: float | None = None
    vega_max: float | None = None
    causal_delta_iv: float | None = None  # 仅允许成交前至成交时的因果局部 IV 变化
    candidate_regime_consensus: str | None = None
    reasonable_candidate_count: int = 1
    buy_score_low: float | None = None
    buy_score_high: float | None = None
    calibration_status: str = CALIBRATION_STATUS
    envelope_reason_codes: tuple[ReasonCode, ...] = ()
    gamma_envelope_source: str = "CALLER_SUPPLIED"
    vega_envelope_source: str = "CALLER_SUPPLIED"
    delta_envelope_source: str = "CALLER_SUPPLIED"


@dataclass(frozen=True)
class InstitutionalIntentResult:
    """结合净 Delta、Gamma、Vega、局部 ΔIV 与行为可行解的机构意图分析结果。"""

    feasible_intents: tuple[IntentClass, ...]
    dollar_delta_interval: tuple[float | None, float | None]
    gamma_interval: tuple[float | None, float | None]
    vega_interval: tuple[float | None, float | None]
    causal_delta_iv: float | None
    direction_score_interval: tuple[float | None, float | None]
    calibration_status: str
    identifiability_tier: IdentifiabilityTier
    reason_codes: tuple[ReasonCode, ...] = ()
    production_weight: float = PRODUCTION_WEIGHT
    quote_gate_status: str = "QUOTE_OK"
    delta_intent_status: str = "UNGATED"
    gamma_intent_status: str = "UNGATED"
    vega_intent_status: str = "UNGATED"


@dataclass(frozen=True)
class O04TicketInput:
    """已封存 OCIM V2.3.1 与 O04 模块之间的只读解耦适配对象。"""

    ticket_id: str
    date: str
    time: str
    symbol: str
    v23_structure_match_tier: str
    v23_structure: str
    v23_candidate_structures: tuple[str, ...]
    v23_direction_regime: str
    candidate_regime_consensus: str
    reasonable_candidate_count: int
    legs: tuple[ComboLegSpec, ...]
    greeks_iv: GreeksIVInput
    has_stock_leg: bool = False
    missing_evidence_fields: tuple[str, ...] = ()
    source_ocim_version: str = OCIM_COMPAT_VERSION


@dataclass(frozen=True)
class O04AnalysisOutput:
    """O04 单票完整研究输出（严格分离可识别界、可行解集、意图集与原因码）。"""

    module_id: str
    module_version: str
    framework_ref: str
    production_weight: float
    calibration_status: str
    ticket_id: str
    symbol: str
    date: str
    oi_status: OIStatus
    behavior: MultiLegBehaviorResult
    intent: InstitutionalIntentResult
    overall_identifiability: IdentifiabilityTier
    all_reason_codes: tuple[ReasonCode, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# 1. 报价时间戳与延迟质量门控（衔接 PR #268）
# ---------------------------------------------------------------------------
def evaluate_quote_quality(
    quote_time: str | None,
    quote_delay_ms: float | None,
    max_delay_ms: float = DEFAULT_MAX_QUOTE_DELAY_MS,
    min_delay_ms: float = DEFAULT_MIN_QUOTE_DELAY_MS,
) -> QuoteQualityResult:
    """检查 PR #268 录制的 报价时间 与 报价延迟ms。

    缺失或超窗绝不当作中性，而是显式标记 QUOTE_TS_STALE_OR_MISSING 以拓宽不确定性区间。
    """
    if quote_time is None or str(quote_time).strip() == "" or quote_delay_ms is None:
        return QuoteQualityResult(
            quote_time=quote_time,
            quote_delay_ms=quote_delay_ms,
            is_valid=False,
            reason_codes=(ReasonCode.QUOTE_TS_STALE_OR_MISSING,),
        )
    if math.isnan(quote_delay_ms) or math.isinf(quote_delay_ms):
        return QuoteQualityResult(
            quote_time=quote_time,
            quote_delay_ms=quote_delay_ms,
            is_valid=False,
            reason_codes=(ReasonCode.QUOTE_TS_STALE_OR_MISSING,),
        )
    if quote_delay_ms > max_delay_ms or quote_delay_ms < min_delay_ms:
        return QuoteQualityResult(
            quote_time=quote_time,
            quote_delay_ms=quote_delay_ms,
            is_valid=False,
            reason_codes=(ReasonCode.QUOTE_TS_STALE_OR_MISSING,),
        )
    return QuoteQualityResult(
        quote_time=str(quote_time).strip(),
        quote_delay_ms=float(quote_delay_ms),
        is_valid=True,
        reason_codes=(),
    )



# ---------------------------------------------------------------------------
# V1.1 交易日相邻性（美股/期权：周末 + 常规休市）
# ---------------------------------------------------------------------------
# 默认休市日覆盖 2024–2028 年 NYSE 全日休市。调用方可传入 trading_calendar
# （交易日 YYYY-MM-DD 集合）覆盖默认规则。
_US_MARKET_HOLIDAYS: frozenset[str] = frozenset({
    "2024-01-01", "2024-01-15", "2024-02-19", "2024-03-29", "2024-05-27",
    "2024-06-19", "2024-07-04", "2024-09-02", "2024-11-28", "2024-12-25",
    "2025-01-01", "2025-01-09", "2025-01-20", "2025-02-17", "2025-04-18",
    "2025-05-26", "2025-06-19", "2025-07-04", "2025-09-01", "2025-11-27",
    "2025-12-25",
    "2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25",
    "2026-06-19", "2026-07-03", "2026-09-07", "2026-11-26", "2026-12-25",
    "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31",
    "2027-06-18", "2027-07-05", "2027-09-06", "2027-11-25", "2027-12-24",
    "2027-12-31",
    "2028-01-17", "2028-02-21", "2028-04-14", "2028-05-29", "2028-06-19",
    "2028-07-04", "2028-09-04", "2028-11-23", "2028-12-25",
})


def _parse_iso_date(value: str | None) -> date | None:
    if value is None:
        return None
    text = str(value).strip()[:10]
    try:
        return date.fromisoformat(text)
    except ValueError:
        return None


def is_trading_day(day: str, trading_calendar: Sequence[str] | None = None) -> bool:
    parsed = _parse_iso_date(day)
    if parsed is None:
        return False
    if trading_calendar is not None:
        return parsed.isoformat() in {str(x).strip()[:10] for x in trading_calendar}
    if parsed.weekday() >= 5:
        return False
    return parsed.isoformat() not in _US_MARKET_HOLIDAYS


def next_trading_day(day: str, trading_calendar: Sequence[str] | None = None) -> str | None:
    parsed = _parse_iso_date(day)
    if parsed is None:
        return None
    cur = parsed
    for _ in range(15):
        cur = cur + timedelta(days=1)
        if is_trading_day(cur.isoformat(), trading_calendar):
            return cur.isoformat()
    return None


def previous_trading_day(day: str, trading_calendar: Sequence[str] | None = None) -> str | None:
    parsed = _parse_iso_date(day)
    if parsed is None:
        return None
    cur = parsed
    for _ in range(15):
        cur = cur - timedelta(days=1)
        if is_trading_day(cur.isoformat(), trading_calendar):
            return cur.isoformat()
    return None


def trading_days_between(
    oi_date_prev: str,
    oi_date_next: str,
    trading_calendar: Sequence[str] | None = None,
) -> int | None:
    """返回从 oi_date_prev 走到 oi_date_next 经过的交易日步数。

    相邻交易日返回 1。同日返回 0。逆序返回负数。无法解析返回 None。
    步数 = 严格位于 (prev, next] 内的交易日个数（next 本身若非交易日仍计入跨越，
    但若 next 不是交易日则结果不能视为合法单日对齐）。
    """
    a = _parse_iso_date(oi_date_prev)
    b = _parse_iso_date(oi_date_next)
    if a is None or b is None:
        return None
    if a == b:
        return 0
    sign = 1 if b > a else -1
    start, end = (a, b) if b > a else (b, a)
    steps = 0
    cur = start
    guard = 0
    while cur < end and guard < 4000:
        cur = cur + timedelta(days=1)
        if is_trading_day(cur.isoformat(), trading_calendar):
            steps += 1
        guard += 1
    return sign * steps


def classify_oi_date_alignment(
    oi_date_prev: str | None,
    oi_date_next: str | None,
    trade_date: str | None = None,
    trading_calendar: Sequence[str] | None = None,
) -> tuple[str, int | None, bool]:
    """判定 OI 日期是否构成单日相邻对齐。

    返回 (status, gap, prior_capacity_valid)：
      status: OK / MISSING_DATES / INVALID_OI_DATE_ORDER / OI_GAP_MULTI_DAY
      prior_capacity_valid: 前值 OI 是否为交易日前一交易日收盘，从而定理 1 容量界可用。
    未提供日期时返回 MISSING_DATES，保持 V1.0 调用兼容（由调用方保证对齐）。
    """
    if oi_date_prev is None and oi_date_next is None and trade_date is None:
        return "MISSING_DATES", None, True

    anchor_next = oi_date_next or trade_date
    if oi_date_prev is None or anchor_next is None:
        # 只有一侧日期，无法证明相邻，保守视为缺口，且前值容量不可验证。
        return "OI_GAP_MULTI_DAY", None, False

    prev_d = _parse_iso_date(oi_date_prev)
    next_d = _parse_iso_date(anchor_next)
    if prev_d is None or next_d is None:
        return "INVALID_OI_DATE_ORDER", None, False
    if prev_d >= next_d:
        return "INVALID_OI_DATE_ORDER", 0 if prev_d == next_d else -1, False
    if not is_trading_day(prev_d.isoformat(), trading_calendar) or not is_trading_day(next_d.isoformat(), trading_calendar):
        return "INVALID_OI_DATE_ORDER", None, False

    gap = trading_days_between(prev_d.isoformat(), next_d.isoformat(), trading_calendar)
    expected_prev = previous_trading_day((trade_date or anchor_next), trading_calendar)
    prior_ok = expected_prev == prev_d.isoformat()
    if gap != 1:
        return "OI_GAP_MULTI_DAY", gap, prior_ok
    return "OK", gap, prior_ok


def occ_underlying(contract: str, explicit: str | None = None) -> str:
    if explicit:
        return str(explicit).strip().upper()
    text = str(contract).strip().upper()
    i = 0
    while i < len(text) and not text[i].isdigit():
        i += 1
    return text[:i] if i else text


# ---------------------------------------------------------------------------
# 2. 支柱一：单合约 OI 变化与成交量的精确数学约束
# ---------------------------------------------------------------------------
def _polytope_for_trading_delta(volume: int, trading_delta: int) -> tuple[int, int, int, int, int, int] | None:
    """给定交易性净变化 d = V_OO - V_CC 且 |d| <= V，返回 V1.0 闭式区间。"""
    if abs(trading_delta) > volume:
        return None
    v_oo_min = max(0, trading_delta)
    v_oo_max = (volume + trading_delta) // 2
    v_cc_min = max(0, -trading_delta)
    v_cc_max = (volume - trading_delta) // 2
    transfer_max = volume - abs(trading_delta)
    transfer_min = (volume - abs(trading_delta)) % 2
    return v_oo_min, v_oo_max, v_cc_min, v_cc_max, transfer_min, transfer_max


def _nontrading_n_support(
    *,
    volume: int,
    oi_prev: int,
    delta_oi: int,
    nontrading_n: int | None,
    nontrading_n_min: int | None,
    nontrading_n_max: int | None,
    expiration_removal_possible: bool,
    exercise_assignment_possible: bool,
    corporate_action_possible: bool,
) -> tuple[list[int], bool, list[ReasonCode]]:
    """构造 N_t 的整数支撑。返回 (候选 N, 是否精确已知, 原因码)。

    恒等式：ΔOI_t = V_OO - V_CC + N_t，N_t = -E_t - X_t + A_t。
    未声明任何非交易调整时，N_t = 0，退化为 V1.0：ΔOI_t = V_OO - V_CC。
    """
    reasons: list[ReasonCode] = []
    if nontrading_n is not None:
        reasons.append(ReasonCode.NON_TRADING_OI_ADJUSTMENT_APPLIED)
        if expiration_removal_possible or nontrading_n < 0:
            if expiration_removal_possible:
                reasons.append(ReasonCode.EXPIRATION_REMOVAL_APPLIED)
        if exercise_assignment_possible:
            reasons.append(ReasonCode.EXERCISE_ASSIGNMENT_POSSIBLE)
        return [int(nontrading_n)], True, reasons

    explicit_bounds = nontrading_n_min is not None or nontrading_n_max is not None
    flagged = expiration_removal_possible or exercise_assignment_possible or corporate_action_possible
    if not explicit_bounds and not flagged:
        return [0], True, reasons

    # 未观测 N_t：用显式区间，或由事件标志给出保守区间。
    span = max(0, oi_prev) + max(0, volume)
    if explicit_bounds:
        lo = int(nontrading_n_min) if nontrading_n_min is not None else -span
        hi = int(nontrading_n_max) if nontrading_n_max is not None else span
    else:
        lo, hi = 0, 0
        if expiration_removal_possible or exercise_assignment_possible:
            lo = min(lo, -span)
            hi = min(hi, 0) if hi == 0 and lo <= 0 else hi
            # 行权/到期只减少 OI，N_t <= 0
            hi = 0
            lo = -span
        if corporate_action_possible:
            # 公司行为调整可正可负；覆盖所有可能使 |ΔOI - N| <= V 的 N
            lo = min(lo, delta_oi - volume)
            hi = max(hi, delta_oi + volume)
    if lo > hi:
        lo, hi = hi, lo
    reasons.append(ReasonCode.NON_TRADING_OI_ADJUSTMENT_UNOBSERVED)
    if expiration_removal_possible:
        reasons.append(ReasonCode.EXPIRATION_REMOVAL_APPLIED)
    if exercise_assignment_possible:
        reasons.append(ReasonCode.EXERCISE_ASSIGNMENT_POSSIBLE)
    # 限制枚举规模
    if hi - lo > 200000:
        lo = max(lo, delta_oi - volume - 1)
        hi = min(hi, delta_oi + volume + 1)
    return list(range(lo, hi + 1)), False, reasons


def _wide_conservation(
    *,
    contract: str,
    volume: int,
    oi_prev: int,
    oi_curr: int | None,
    status: OIStatus,
    reasons: tuple[ReasonCode, ...],
    oi_date_prev: str | None,
    oi_date_next: str | None,
    gap: int | None,
    observed: int | None,
    prior_ok: bool,
    consistent: bool = True,
    detail: str = "",
) -> DailyContractConservation:
    return DailyContractConservation(
        contract=contract,
        volume=volume,
        oi_prev=oi_prev,
        oi_curr=oi_curr,
        delta_oi=None,
        oi_status=status,
        is_consistent=consistent,
        v_oo_min=0 if consistent else None,
        v_oo_max=volume if consistent else None,
        v_cc_min=0 if consistent else None,
        v_cc_max=volume if consistent else None,
        transfer_min=0 if consistent else None,
        transfer_max=volume if consistent else None,
        any_open_min=0 if consistent else None,
        any_open_max=volume if consistent else None,
        any_close_min=0 if consistent else None,
        any_close_max=volume if consistent else None,
        identifiability_tier=IdentifiabilityTier.NON_IDENTIFIABLE,
        reason_codes=reasons,
        error_detail=detail,
        oi_date_prev=oi_date_prev,
        oi_date_next=oi_date_next,
        trading_day_gap=gap,
        delta_oi_observed=observed,
        prior_oi_capacity_valid=prior_ok,
    )


def solve_daily_oi_conservation(
    contract: str,
    volume: int,
    oi_prev: int,
    oi_curr: int | None,
    *,
    oi_date_prev: str | None = None,
    oi_date_next: str | None = None,
    trade_date: str | None = None,
    trading_calendar: Sequence[str] | None = None,
    nontrading_n: int | None = None,
    nontrading_n_min: int | None = None,
    nontrading_n_max: int | None = None,
    expiration_removal_possible: bool = False,
    exercise_assignment_possible: bool = False,
    corporate_action_possible: bool = False,
) -> DailyContractConservation:
    """求解单合约单日守恒多面体。

    V1.0 恒等式（N_t = 0）：
      V_OO + V_CC + T = V_t,   V_OO - V_CC = ΔOI_t

    V1.1 推广：
      ΔOI_t = V_OO - V_CC + N_t,   N_t = -E_t - X_t + A_t
      其中 E_t >= 0 为提前行权/指派，X_t >= 0 为到期摘牌，A_t 为公司行为/OCC 非交易调整。

    若提供了 OI 日期且二者不是相邻交易日，禁止把跨日 OI 差当作单日 ΔOI。
    未提供日期时保持 V1.0 行为，以兼容既有调用。
    """
    if volume < 0 or oi_prev < 0:
        return DailyContractConservation(
            contract=contract,
            volume=volume,
            oi_prev=oi_prev,
            oi_curr=oi_curr,
            delta_oi=None,
            oi_status=OIStatus.OI_DATA_INVALID,
            is_consistent=False,
            v_oo_min=None,
            v_oo_max=None,
            v_cc_min=None,
            v_cc_max=None,
            transfer_min=None,
            transfer_max=None,
            any_open_min=None,
            any_open_max=None,
            any_close_min=None,
            any_close_max=None,
            identifiability_tier=IdentifiabilityTier.NON_IDENTIFIABLE,
            reason_codes=(ReasonCode.OI_DATA_INVALID,),
            error_detail="volume and oi_prev must be non-negative integers",
        )

    align, gap, prior_ok = classify_oi_date_alignment(
        oi_date_prev, oi_date_next, trade_date, trading_calendar
    )
    observed = None if oi_curr is None else oi_curr - oi_prev

    if align in ("OI_GAP_MULTI_DAY", "INVALID_OI_DATE_ORDER"):
        code = ReasonCode.OI_GAP_MULTI_DAY if align == "OI_GAP_MULTI_DAY" else ReasonCode.INVALID_OI_DATE_ORDER
        status = OIStatus.OI_GAP_MULTI_DAY if align == "OI_GAP_MULTI_DAY" else OIStatus.OI_DATA_INVALID
        extra = (ReasonCode.CHURN_UNOBSERVABLE,) if align == "OI_GAP_MULTI_DAY" else ()
        return _wide_conservation(
            contract=contract,
            volume=max(0, volume),
            oi_prev=oi_prev,
            oi_curr=oi_curr,
            status=status,
            reasons=(code,) + extra,
            oi_date_prev=oi_date_prev,
            oi_date_next=oi_date_next or trade_date,
            gap=gap,
            observed=observed,
            prior_ok=prior_ok,
            consistent=align == "OI_GAP_MULTI_DAY",
            detail="OI dates are not adjacent trading days; single-day delta OI is forbidden",
        )

    if oi_curr is None:
        return DailyContractConservation(
            contract=contract,
            volume=volume,
            oi_prev=oi_prev,
            oi_curr=None,
            delta_oi=None,
            oi_status=OIStatus.PENDING_OI,
            is_consistent=True,
            v_oo_min=0,
            v_oo_max=volume,
            v_cc_min=0,
            v_cc_max=volume,
            transfer_min=0,
            transfer_max=volume,
            any_open_min=0,
            any_open_max=volume,
            any_close_min=0,
            any_close_max=volume,
            identifiability_tier=IdentifiabilityTier.NON_IDENTIFIABLE,
            reason_codes=(ReasonCode.OI_PENDING_T1_LAG, ReasonCode.CHURN_UNOBSERVABLE),
            oi_date_prev=oi_date_prev,
            oi_date_next=oi_date_next,
            trading_day_gap=gap,
            prior_oi_capacity_valid=prior_ok,
        )

    delta_oi = oi_curr - oi_prev
    n_support, n_exact, n_reasons = _nontrading_n_support(
        volume=volume,
        oi_prev=oi_prev,
        delta_oi=delta_oi,
        nontrading_n=nontrading_n,
        nontrading_n_min=nontrading_n_min,
        nontrading_n_max=nontrading_n_max,
        expiration_removal_possible=expiration_removal_possible,
        exercise_assignment_possible=exercise_assignment_possible,
        corporate_action_possible=corporate_action_possible,
    )

    feasible_n: list[int] = []
    pieces: list[tuple[int, int, int, int, int, int, int]] = []
    for n in n_support:
        d_trade = delta_oi - n
        poly = _polytope_for_trading_delta(volume, d_trade)
        if poly is None:
            continue
        if oi_curr < 0:
            continue
        feasible_n.append(n)
        pieces.append((n, *poly))

    if oi_curr < 0 or not pieces:
        return DailyContractConservation(
            contract=contract,
            volume=volume,
            oi_prev=oi_prev,
            oi_curr=oi_curr,
            delta_oi=delta_oi,
            oi_status=OIStatus.OI_DATA_INVALID,
            is_consistent=False,
            v_oo_min=None,
            v_oo_max=None,
            v_cc_min=None,
            v_cc_max=None,
            transfer_min=None,
            transfer_max=None,
            any_open_min=None,
            any_open_max=None,
            any_close_min=None,
            any_close_max=None,
            identifiability_tier=IdentifiabilityTier.NON_IDENTIFIABLE,
            reason_codes=(ReasonCode.OI_DATA_INVALID,),
            error_detail=f"Conservation violated: oi_curr={oi_curr}, |delta_oi|={abs(delta_oi)} > volume={volume}",
            oi_date_prev=oi_date_prev,
            oi_date_next=oi_date_next,
            trading_day_gap=gap,
            delta_oi_observed=delta_oi,
        )

    v_oo_min = min(p[1] for p in pieces)
    v_oo_max = max(p[2] for p in pieces)
    v_cc_min = min(p[3] for p in pieces)
    v_cc_max = max(p[4] for p in pieces)
    transfer_min = min(p[5] for p in pieces)
    transfer_max = max(p[6] for p in pieces)

    any_open_min = volume - v_cc_max
    any_open_max = volume - v_cc_min
    any_close_min = volume - v_oo_max
    any_close_max = volume - v_oo_min

    reasons: list[ReasonCode] = list(n_reasons)
    trading_ds = [delta_oi - n for n in feasible_n]
    # 可识别性按交易性净变化的并集判断；N 未观测时不得假装收紧。
    if len(feasible_n) > 1 or not n_exact:
        if v_oo_min == v_oo_max and v_cc_min == v_cc_max:
            tier = IdentifiabilityTier.IDENTIFIABLE_BOUND
        elif v_oo_min > 0 or v_cc_min > 0:
            tier = IdentifiabilityTier.PARTIALLY_IDENTIFIABLE
            reasons.extend([ReasonCode.CHURN_UNOBSERVABLE, ReasonCode.INTRA_DAY_OFFSET_POSSIBLE])
        else:
            tier = IdentifiabilityTier.NON_IDENTIFIABLE
            reasons.extend([ReasonCode.CHURN_UNOBSERVABLE, ReasonCode.INTRA_DAY_OFFSET_POSSIBLE])
    else:
        d_eff = trading_ds[0]
        if volume == 0:
            tier = IdentifiabilityTier.IDENTIFIABLE_BOUND
        elif d_eff == volume:
            tier = IdentifiabilityTier.IDENTIFIABLE_BOUND
            reasons.append(ReasonCode.PURE_OPEN_VOLUME_SATURATION)
        elif d_eff == -volume:
            tier = IdentifiabilityTier.IDENTIFIABLE_BOUND
            reasons.append(ReasonCode.PURE_CLOSE_VOLUME_SATURATION)
        elif abs(d_eff) > 0:
            tier = IdentifiabilityTier.PARTIALLY_IDENTIFIABLE
            reasons.extend([ReasonCode.CHURN_UNOBSERVABLE, ReasonCode.INTRA_DAY_OFFSET_POSSIBLE])
        else:
            tier = IdentifiabilityTier.NON_IDENTIFIABLE
            reasons.extend([ReasonCode.CHURN_UNOBSERVABLE, ReasonCode.INTRA_DAY_OFFSET_POSSIBLE])

    return DailyContractConservation(
        contract=contract,
        volume=volume,
        oi_prev=oi_prev,
        oi_curr=oi_curr,
        delta_oi=delta_oi,
        oi_status=OIStatus.OI_RECONCILED,
        is_consistent=True,
        v_oo_min=v_oo_min,
        v_oo_max=v_oo_max,
        v_cc_min=v_cc_min,
        v_cc_max=v_cc_max,
        transfer_min=transfer_min,
        transfer_max=transfer_max,
        any_open_min=any_open_min,
        any_open_max=any_open_max,
        any_close_min=any_close_min,
        any_close_max=any_close_max,
        identifiability_tier=tier,
        reason_codes=tuple(dict.fromkeys(reasons)),
        oi_date_prev=oi_date_prev,
        oi_date_next=oi_date_next or trade_date,
        trading_day_gap=gap,
        delta_oi_observed=delta_oi,
        nontrading_n=feasible_n[0] if n_exact and len(feasible_n) == 1 else None,
        nontrading_n_min=min(feasible_n),
        nontrading_n_max=max(feasible_n),
        trading_delta_oi_min=min(trading_ds),
        trading_delta_oi_max=max(trading_ds),
        prior_oi_capacity_valid=prior_ok,
    )


def compute_ticket_leg_bounds(leg: ComboLegSpec) -> TicketLegBound:
    """计算单腿大单（张数 q）在守恒约束下的精确开平仓界。

    设发起方在该笔 q 张中开仓 q_open 张、平仓 q_close = q - q_open 张：
    定理 1（先验 OI + 盘中先前成交容量界）：
      发起方在成交前最多持有 OI_{t-1} + V_before 张（若 V_before 未知，取最坏上界 V_t - q），
      故 q_close <= OI_{t-1} + V_before_max  ==>  q_open >= max(0, q - OI_{t-1} - V_before_max)。
    定理 2（当日剩余成交量与净 ΔOI 守恒界）：
      令 R = V_t - q 为当日其余成交量，其净 OI 贡献在 [-R, +R]；
      本笔 q 张的净 OI 贡献在 [-q_close, +q_open]。
      故 ΔOI_t <= q_open + R  ==>  q_open >= ΔOI_t - (V_t - q)
         ΔOI_t >= -q_close - R ==> q_close >= -ΔOI_t - (V_t - q)

    重要结论：若 q <= OI_{t-1} + V_before_max 且 |ΔOI_t| <= V_t - q，
    则 [q_open_min, q_open_max] = [0, q]，单笔开平仓在数学上完全不可识别！
    """
    q = leg.ticket_qty
    v = leg.volume
    oi_prev = leg.oi_prev
    oi_curr = leg.oi_curr
    qq = evaluate_quote_quality(leg.quote_time, leg.quote_delay_ms)

    if q <= 0 or v < q or oi_prev < 0:
        return TicketLegBound(
            contract=leg.contract,
            expiry=leg.expiry,
            strike=leg.strike,
            right=leg.right,
            ticket_qty=q,
            volume=v,
            oi_prev=oi_prev,
            oi_curr=oi_curr,
            delta_oi=None if oi_curr is None else oi_curr - oi_prev,
            volume_before_ticket=leg.volume_before_ticket,
            oi_status=OIStatus.OI_DATA_INVALID,
            q_open_min=0,
            q_open_max=max(0, q),
            q_close_min=0,
            q_close_max=max(0, q),
            can_be_pure_open=False,
            can_be_pure_close=False,
            open_ratio_min=0.0,
            open_ratio_max=1.0,
            identifiability_tier=IdentifiabilityTier.NON_IDENTIFIABLE,
            quote_quality=qq,
            reason_codes=(ReasonCode.OI_DATA_INVALID,) + qq.reason_codes,
        )

    rest_vol = v - q
    if leg.volume_before_ticket is not None:
        if leg.volume_before_ticket < 0 or leg.volume_before_ticket > rest_vol:
            return TicketLegBound(
                contract=leg.contract,
                expiry=leg.expiry,
                strike=leg.strike,
                right=leg.right,
                ticket_qty=q,
                volume=v,
                oi_prev=oi_prev,
                oi_curr=oi_curr,
                delta_oi=None if oi_curr is None else oi_curr - oi_prev,
                volume_before_ticket=leg.volume_before_ticket,
                oi_status=OIStatus.OI_DATA_INVALID,
                q_open_min=0,
                q_open_max=q,
                q_close_min=0,
                q_close_max=q,
                can_be_pure_open=False,
                can_be_pure_close=False,
                open_ratio_min=0.0,
                open_ratio_max=1.0,
                identifiability_tier=IdentifiabilityTier.NON_IDENTIFIABLE,
                quote_quality=qq,
                reason_codes=(ReasonCode.OI_DATA_INVALID,) + qq.reason_codes,
            )
        v_before_max = leg.volume_before_ticket
    else:
        v_before_max = rest_vol

    reasons: list[ReasonCode] = list(qq.reason_codes)

    # 定理 1：即使次日 OI 尚未公布（PENDING_OI），若 q > OI_{t-1} + V_before_max，仍可硬推出部分开仓下界
    prior_forced_open = max(0, q - (oi_prev + v_before_max))
    if prior_forced_open > 0:
        reasons.append(ReasonCode.PRIOR_OI_EXCEEDED_FORCES_OPEN)

    cons = solve_daily_oi_conservation(
        leg.contract,
        v,
        oi_prev,
        oi_curr,
        oi_date_prev=leg.oi_date_prev,
        oi_date_next=leg.oi_date_curr,
        trade_date=leg.trade_date,
        nontrading_n=leg.nontrading_n,
        nontrading_n_min=leg.nontrading_n_min,
        nontrading_n_max=leg.nontrading_n_max,
        expiration_removal_possible=leg.expiration_removal_possible,
        exercise_assignment_possible=leg.exercise_assignment_possible,
        corporate_action_possible=leg.corporate_action_possible,
    )
    if not cons.prior_oi_capacity_valid:
        # 前值 OI 不是交易日前一交易日收盘时，定理 1 的容量界不可用。
        prior_forced_open = 0
        reasons = [r for r in reasons if r != ReasonCode.PRIOR_OI_EXCEEDED_FORCES_OPEN]
    if cons.oi_status == OIStatus.OI_DATA_INVALID:
        return TicketLegBound(
            contract=leg.contract,
            expiry=leg.expiry,
            strike=leg.strike,
            right=leg.right,
            ticket_qty=q,
            volume=v,
            oi_prev=oi_prev,
            oi_curr=oi_curr,
            delta_oi=cons.delta_oi,
            volume_before_ticket=leg.volume_before_ticket,
            oi_status=OIStatus.OI_DATA_INVALID,
            q_open_min=0,
            q_open_max=q,
            q_close_min=0,
            q_close_max=q,
            can_be_pure_open=False,
            can_be_pure_close=False,
            open_ratio_min=0.0,
            open_ratio_max=1.0,
            identifiability_tier=IdentifiabilityTier.NON_IDENTIFIABLE,
            quote_quality=qq,
            reason_codes=tuple(dict.fromkeys([ReasonCode.OI_DATA_INVALID] + reasons)),
        )

    if cons.oi_status == OIStatus.OI_GAP_MULTI_DAY:
        # 跨日缺口：禁止单日 ΔOI 守恒（定理 2）。仅当前值 OI 仍是相邻前收盘时保留定理 1。
        q_open_min = prior_forced_open if cons.prior_oi_capacity_valid else 0
        q_close_min = 0
        q_open_max = q
        q_close_max = q - q_open_min
        reasons.append(ReasonCode.OI_GAP_MULTI_DAY)
        if q_open_min == q:
            tier = IdentifiabilityTier.IDENTIFIABLE_BOUND
        elif q_open_min > 0:
            tier = IdentifiabilityTier.PARTIALLY_IDENTIFIABLE
        else:
            tier = IdentifiabilityTier.NON_IDENTIFIABLE
            reasons.append(ReasonCode.INTRA_DAY_OFFSET_POSSIBLE)
        return TicketLegBound(
            contract=leg.contract,
            expiry=leg.expiry,
            strike=leg.strike,
            right=leg.right,
            ticket_qty=q,
            volume=v,
            oi_prev=oi_prev,
            oi_curr=oi_curr,
            delta_oi=None,
            volume_before_ticket=leg.volume_before_ticket,
            oi_status=OIStatus.OI_GAP_MULTI_DAY,
            q_open_min=q_open_min,
            q_open_max=q_open_max,
            q_close_min=q_close_min,
            q_close_max=q_close_max,
            can_be_pure_open=(q_close_min == 0),
            can_be_pure_close=(q_open_min == 0),
            open_ratio_min=q_open_min / q,
            open_ratio_max=q_open_max / q,
            identifiability_tier=tier,
            quote_quality=qq,
            reason_codes=tuple(dict.fromkeys(reasons)),
            prior_oi_capacity_valid=cons.prior_oi_capacity_valid,
        )

    if cons.oi_status == OIStatus.PENDING_OI:
        q_open_min = prior_forced_open
        q_close_min = 0
        q_open_max = q
        q_close_max = q - q_open_min
        reasons.append(ReasonCode.OI_PENDING_T1_LAG)
        if q_open_min == q:
            tier = IdentifiabilityTier.IDENTIFIABLE_BOUND
        elif q_open_min > 0:
            tier = IdentifiabilityTier.PARTIALLY_IDENTIFIABLE
        else:
            tier = IdentifiabilityTier.NON_IDENTIFIABLE
            reasons.append(ReasonCode.INTRA_DAY_OFFSET_POSSIBLE)
        return TicketLegBound(
            contract=leg.contract,
            expiry=leg.expiry,
            strike=leg.strike,
            right=leg.right,
            ticket_qty=q,
            volume=v,
            oi_prev=oi_prev,
            oi_curr=None,
            delta_oi=None,
            volume_before_ticket=leg.volume_before_ticket,
            oi_status=OIStatus.PENDING_OI,
            q_open_min=q_open_min,
            q_open_max=q_open_max,
            q_close_min=q_close_min,
            q_close_max=q_close_max,
            can_be_pure_open=(q_close_min == 0),
            can_be_pure_close=(q_open_min == 0),
            open_ratio_min=q_open_min / q,
            open_ratio_max=q_open_max / q,
            identifiability_tier=tier,
            quote_quality=qq,
            reason_codes=tuple(dict.fromkeys(reasons)),
        )

    # OI_RECONCILED: 联立定理 1 与定理 2
    # V1.1：定理 2 作用于交易性净变化 d = ΔOI_t - N_t。N_t 未知时对可行 N 取最弱保证下界。
    assert cons.delta_oi is not None
    d_oi = cons.delta_oi
    if cons.trading_delta_oi_min is None or cons.trading_delta_oi_max is None:
        d_lo = d_hi = d_oi
    else:
        d_lo, d_hi = cons.trading_delta_oi_min, cons.trading_delta_oi_max
    forced_opens = []
    forced_closes = []
    for d_trade in range(d_lo, d_hi + 1):
        # 仅保留能由某个可行 N 产生的交易性变化
        if cons.nontrading_n_min is not None and cons.nontrading_n_max is not None:
            n_implied = d_oi - d_trade
            if n_implied < cons.nontrading_n_min or n_implied > cons.nontrading_n_max:
                continue
        if abs(d_trade) > v:
            continue
        forced_opens.append(max(0, d_trade - rest_vol))
        forced_closes.append(max(0, -d_trade - rest_vol))
    if not forced_opens:
        forced_opens = [0]
        forced_closes = [0]
    oi_forced_open = min(forced_opens)
    oi_forced_close = min(forced_closes)
    reasons.extend(cons.reason_codes)

    q_open_min = max(prior_forced_open, oi_forced_open)
    q_close_min = oi_forced_close
    q_open_max = q - q_close_min
    q_close_max = q - q_open_min

    if d_oi == v:
        reasons.append(ReasonCode.PURE_OPEN_VOLUME_SATURATION)
    elif d_oi == -v:
        reasons.append(ReasonCode.PURE_CLOSE_VOLUME_SATURATION)

    if q_open_min == q_open_max:
        tier = IdentifiabilityTier.IDENTIFIABLE_BOUND
    elif q_open_min > 0 or q_close_min > 0:
        tier = IdentifiabilityTier.PARTIALLY_IDENTIFIABLE
        reasons.extend([ReasonCode.CHURN_UNOBSERVABLE, ReasonCode.INTRA_DAY_OFFSET_POSSIBLE])
    else:
        tier = IdentifiabilityTier.NON_IDENTIFIABLE
        reasons.extend([ReasonCode.CHURN_UNOBSERVABLE, ReasonCode.INTRA_DAY_OFFSET_POSSIBLE])

    return TicketLegBound(
        contract=leg.contract,
        expiry=leg.expiry,
        strike=leg.strike,
        right=leg.right,
        ticket_qty=q,
        volume=v,
        oi_prev=oi_prev,
        oi_curr=oi_curr,
        delta_oi=d_oi,
        volume_before_ticket=leg.volume_before_ticket,
        oi_status=OIStatus.OI_RECONCILED,
        q_open_min=q_open_min,
        q_open_max=q_open_max,
        q_close_min=q_close_min,
        q_close_max=q_close_max,
        can_be_pure_open=(q_close_min == 0),
        can_be_pure_close=(q_open_min == 0),
        open_ratio_min=q_open_min / q,
        open_ratio_max=q_open_max / q,
        identifiability_tier=tier,
        quote_quality=qq,
        reason_codes=tuple(dict.fromkeys(reasons)),
    )


# ---------------------------------------------------------------------------
# 3. 支柱二：多腿组合开仓、平仓、移仓及对冲行为的可行解集合
# ---------------------------------------------------------------------------

def _roll_direction(close_expiry: str, open_expiry: str, close_strike: float, open_strike: float) -> str | None:
    """按到期与行权价变化给出移仓方向。相同合约要素返回 None。"""
    if open_expiry > close_expiry:
        time_move = "OUT"
    elif open_expiry < close_expiry:
        time_move = "IN"
    else:
        time_move = "SAME"
    if open_strike > close_strike:
        strike_move = "UP"
    elif open_strike < close_strike:
        strike_move = "DOWN"
    else:
        strike_move = "SAME"
    if time_move == "SAME" and strike_move == "SAME":
        return None
    if time_move == "OUT" and strike_move == "SAME":
        return "ROLL_OUT"
    if time_move == "IN" and strike_move == "SAME":
        return "ROLL_IN"
    if time_move == "SAME" and strike_move == "UP":
        return "ROLL_UP"
    if time_move == "SAME" and strike_move == "DOWN":
        return "ROLL_DOWN"
    if time_move == "OUT" and strike_move == "UP":
        return "ROLL_UP_AND_OUT"
    if time_move == "OUT" and strike_move == "DOWN":
        return "ROLL_DOWN_AND_OUT"
    if time_move == "IN" and strike_move == "UP":
        return "ROLL_UP_AND_IN"
    if time_move == "IN" and strike_move == "DOWN":
        return "ROLL_DOWN_AND_IN"
    return None


def analyze_multileg_behavior(
    legs: Sequence[ComboLegSpec],
    has_stock_leg: bool = False,
) -> MultiLegBehaviorResult:
    """给定多腿组合各腿观测，输出全部数学上可行的持仓行为集合，并列明排除理由。

    绝不强行给出单一标签：凡是不违反守恒与结构约束的行为均保留在 feasible_behaviors 中。
    """
    if not legs:
        return MultiLegBehaviorResult(
            feasible_behaviors=(),
            ruled_out_reasons={"ALL": "no legs provided"},
            leg_bounds=(),
            roll_pairs=(),
            has_explicit_stock_hedge=has_stock_leg,
            oi_status=OIStatus.OI_DATA_INVALID,
            identifiability_tier=IdentifiabilityTier.NON_IDENTIFIABLE,
            reason_codes=(ReasonCode.OI_DATA_INVALID,),
        )

    bounds = tuple(compute_ticket_leg_bounds(leg) for leg in legs)
    statuses = {b.oi_status for b in bounds}
    if OIStatus.OI_DATA_INVALID in statuses:
        overall_oi = OIStatus.OI_DATA_INVALID
    elif OIStatus.OI_GAP_MULTI_DAY in statuses:
        overall_oi = OIStatus.OI_GAP_MULTI_DAY
    elif OIStatus.PENDING_OI in statuses:
        overall_oi = OIStatus.PENDING_OI
    else:
        overall_oi = OIStatus.OI_RECONCILED

    reasons: list[ReasonCode] = []
    for b in bounds:
        reasons.extend(b.reason_codes)

    if overall_oi == OIStatus.OI_DATA_INVALID:
        return MultiLegBehaviorResult(
            feasible_behaviors=(),
            ruled_out_reasons={"ALL": "one or more legs have invalid OI/volume conservation data"},
            leg_bounds=bounds,
            roll_pairs=(),
            has_explicit_stock_hedge=has_stock_leg,
            oi_status=OIStatus.OI_DATA_INVALID,
            identifiability_tier=IdentifiabilityTier.NON_IDENTIFIABLE,
            reason_codes=tuple(dict.fromkeys(reasons)),
        )

    feasible: list[BehaviorClass] = []
    ruled_out: dict[str, str] = {}

    # 1) OPEN 可行性：每条腿均允许纯开仓 (q_close_min == 0)
    open_blockers = [b for b in bounds if not b.can_be_pure_open]
    if not open_blockers:
        feasible.append(BehaviorClass.OPEN)
    else:
        ruled_out[BehaviorClass.OPEN.value] = "; ".join(
            f"{b.contract}: forced close >= {b.q_close_min}/{b.ticket_qty}" for b in open_blockers
        )

    # 2) CLOSE 可行性：每条腿均允许纯平仓 (q_open_min == 0)
    close_blockers = [b for b in bounds if not b.can_be_pure_close]
    if not close_blockers:
        feasible.append(BehaviorClass.CLOSE)
    else:
        ruled_out[BehaviorClass.CLOSE.value] = "; ".join(
            f"{b.contract}: forced open >= {b.q_open_min}/{b.ticket_qty}" for b in close_blockers
        )

    # 3) ROLL 可行性（V1.1）：
    #    同一标的、相同期权类型（Call→Call 或 Put→Put）、平仓腿可行平仓量 > 0、
    #    开仓腿可行开仓量 > 0，并给出方向分类与数量比例。
    #    即使全部满足，ROLL 也只是可行候选假设，不能由同时开平仓确认真实移仓。
    roll_pairs: list[tuple[str, str, str]] = []
    roll_candidates: list[RollCandidate] = []
    roll_reject_notes: list[str] = []
    if len(bounds) < 2:
        ruled_out[BehaviorClass.ROLL.value] = "single-leg trade cannot be a multi-leg roll"
        reasons.append(ReasonCode.SINGLE_LEG_NO_ROLL)
    else:
        for i, bi in enumerate(bounds):
            for j, bj in enumerate(bounds):
                if i == j or bi.contract == bj.contract:
                    continue
                li, lj = legs[i], legs[j]
                ui = occ_underlying(li.contract, li.underlying)
                uj = occ_underlying(lj.contract, lj.underlying)
                if ui != uj:
                    roll_reject_notes.append(f"{bi.contract}->{bj.contract}: underlying mismatch")
                    reasons.append(ReasonCode.ROLL_UNDERLYING_MISMATCH)
                    continue
                ri = str(li.right).upper()
                rj = str(lj.right).upper()
                if ri != rj or ri not in ("C", "P"):
                    roll_reject_notes.append(f"{bi.contract}->{bj.contract}: option type mismatch {ri}/{rj}")
                    reasons.append(ReasonCode.ROLL_OPTION_TYPE_MISMATCH)
                    continue
                # 平仓腿必须存在可行平仓量，开仓腿必须存在可行开仓量
                if bi.q_close_max <= 0 or bj.q_open_max <= 0:
                    roll_reject_notes.append(
                        f"{bi.contract}->{bj.contract}: close_feasible_max={bi.q_close_max}, open_feasible_max={bj.q_open_max}"
                    )
                    continue
                if not li.expiry or not lj.expiry:
                    continue
                direction = _roll_direction(li.expiry, lj.expiry, li.strike, lj.strike)
                if direction is None:
                    continue
                if li.expiry < lj.expiry and li.strike == lj.strike:
                    structure = "CALENDAR_ROLL"
                elif li.expiry != lj.expiry:
                    structure = "DIAGONAL_ROLL"
                else:
                    structure = "VERTICAL_ROLL"
                ratio = (lj.ticket_qty / li.ticket_qty) if li.ticket_qty else None
                ratio_class = "STANDARD_1_TO_1" if li.ticket_qty == lj.ticket_qty else "RATIO_ROLL"
                # 数量比例可行性：存在正的可平成交与可开成交，使比例落在两腿可行区间内。
                qty_ok = bi.q_close_max > 0 and bj.q_open_max > 0 and li.ticket_qty > 0 and lj.ticket_qty > 0
                roll_pairs.append((bi.contract, bj.contract, structure))
                roll_candidates.append(
                    RollCandidate(
                        close_contract=bi.contract,
                        open_contract=bj.contract,
                        structure_type=structure,
                        direction=direction,
                        option_type=ri,
                        underlying=ui,
                        close_ticket_qty=li.ticket_qty,
                        open_ticket_qty=lj.ticket_qty,
                        roll_ratio=ratio,
                        ratio_class=ratio_class,
                        close_feasible_max=bi.q_close_max,
                        open_feasible_max=bj.q_open_max,
                        quantity_ratio_feasible=qty_ok,
                        status="CANDIDATE_FEASIBLE_ONLY",
                        reason_codes=(
                            ReasonCode.SIMULTANEOUS_CLOSE_OPEN_NOT_CONFIRMED_ROLL,
                            ReasonCode.SAME_ENTITY_UNVERIFIED,
                        ),
                    )
                )
        if roll_pairs:
            feasible.append(BehaviorClass.ROLL)
            reasons.append(ReasonCode.SIMULTANEOUS_CLOSE_OPEN_NOT_CONFIRMED_ROLL)
            reasons.append(ReasonCode.SAME_ENTITY_UNVERIFIED)
        else:
            ruled_out[BehaviorClass.ROLL.value] = (
                "no feasible same-underlying same-type roll pair with closable old leg and openable new leg"
                + ("; " + "; ".join(roll_reject_notes) if roll_reject_notes else "")
            )

    # 4) HEDGE 可行性：
    #   - 若有显式带股腿 (has_stock_leg=True)，结构上直接支持 HEDGE；
    #   - 若无带股腿，公开期权成交无法观测机构现货库存（SQRC V3.0），只要存在新开仓或移仓可能，现货组合对冲不能被数学证伪。
    if has_stock_leg:
        feasible.append(BehaviorClass.HEDGE)
    elif any(b.q_open_max > 0 for b in bounds):
        feasible.append(BehaviorClass.HEDGE)
        reasons.append(ReasonCode.EQUITY_INVENTORY_UNOBSERVABLE)
    else:
        ruled_out[BehaviorClass.HEDGE.value] = "all legs forced to pure close with no stock leg"

    # 5) MIXED_TRANSFER 可行性：只要存在任意腿非完全锁定（q_open_min < q_open_max）或不同腿同时存在强制开与强制平
    any_partial = any(b.q_open_min < b.q_open_max for b in bounds)
    mixed_forced = any(b.q_open_min > 0 for b in bounds) and any(b.q_close_min > 0 for b in bounds)
    if any_partial or mixed_forced:
        feasible.append(BehaviorClass.MIXED_TRANSFER)
    else:
        ruled_out[BehaviorClass.MIXED_TRANSFER.value] = "all legs pinned to exact pure open or pure close"

    # 判定组合层面可识别性层级
    core_set = {b for b in feasible if b in (BehaviorClass.OPEN, BehaviorClass.CLOSE, BehaviorClass.ROLL)}
    all_pinned = all(b.q_open_min == b.q_open_max for b in bounds)
    if all_pinned and len(core_set) <= 1:
        tier = IdentifiabilityTier.IDENTIFIABLE_BOUND
    elif len(ruled_out) > 0 or any(b.identifiability_tier != IdentifiabilityTier.NON_IDENTIFIABLE for b in bounds):
        tier = IdentifiabilityTier.PARTIALLY_IDENTIFIABLE
    else:
        tier = IdentifiabilityTier.NON_IDENTIFIABLE

    return MultiLegBehaviorResult(
        feasible_behaviors=tuple(feasible),
        ruled_out_reasons=ruled_out,
        leg_bounds=bounds,
        roll_pairs=tuple(roll_pairs),
        has_explicit_stock_hedge=has_stock_leg,
        oi_status=overall_oi,
        identifiability_tier=tier,
        reason_codes=tuple(dict.fromkeys(reasons)),
        roll_candidates=tuple(roll_candidates),
        roll_confirmation_status=("CANDIDATE_FEASIBLE_ONLY" if roll_candidates else "NOT_APPLICABLE"),
    )


# ---------------------------------------------------------------------------
# 4. 支柱三：连续多日机构持仓变化追踪（区间算术演化）
# ---------------------------------------------------------------------------
def track_multiday_position(
    observations: Sequence[MultiDayObservation],
    initial_pos_bounds: tuple[int, int] | None = None,
    *,
    account_for_unobserved_volume: bool = False,
    trading_calendar: Sequence[str] | None = None,
) -> MultiDayTrackingResult:
    """基于区间算术的连续多日机构持仓包络 [P_min_t, P_max_t] 演化。

    原则：
      - 若未显式给定初始持仓界，默认 P_0 in [0, OI_0]（绝不无根据假设机构初始持仓为 0）。
      - 每日观测大单 Q_t 的净持仓变化 ΔP_t = q_open - q_close = 2*q_open - Q_t，
        故 ΔP_t in [2*q_open_min - Q_t, 2*q_open_max - Q_t]。
      - 每步用物理边界 [0, OI_t]（OI 未到齐时用 [0, OI_{t-1} + V_t]）截断，绝不坍缩为点估计。
      - 到期日清零（EXPIRED_ZERO）。
    """
    if not observations:
        return MultiDayTrackingResult(
            contract="",
            initial_pos_min=0,
            initial_pos_max=0,
            daily_states=(),
            final_pos_min=0,
            final_pos_max=0,
            overall_regime="EMPTY",
            identifiability_tier=IdentifiabilityTier.NON_IDENTIFIABLE,
            reason_codes=(ReasonCode.OI_DATA_INVALID,),
        )

    contract = observations[0].contract
    oi_0 = observations[0].oi_prev
    if initial_pos_bounds is not None:
        p_min, p_max = max(0, initial_pos_bounds[0]), min(oi_0, initial_pos_bounds[1])
        if p_min > p_max:
            p_min, p_max = 0, oi_0
    else:
        p_min, p_max = 0, oi_0

    init_min, init_max = p_min, p_max
    states: list[MultiDayState] = []
    all_reasons: list[ReasonCode] = []
    cum_vol = 0

    unobserved_total = 0
    prev_obs_date: str | None = None
    day_reasons_extra_assumption = (
        ReasonCode.UNOBSERVED_VOLUME_WIDENS_ENVELOPE
        if account_for_unobserved_volume
        else ReasonCode.UNOBSERVED_FLOW_EXCLUDED_BY_SYNTHETIC_ASSUMPTION
    )

    for obs in observations:
        cum_vol += max(0, obs.volume)
        day_reasons: list[ReasonCode] = [
            ReasonCode.SAME_ENTITY_UNVERIFIED,
            day_reasons_extra_assumption,
        ]
        u_t = max(0, obs.volume - max(0, obs.tracked_ticket_qty))
        unobserved_total += u_t

        seq_gap = None
        seq_broken = False
        if prev_obs_date is not None:
            seq_gap = trading_days_between(prev_obs_date, obs.date, trading_calendar)
            if seq_gap != 1:
                seq_broken = True
        prev_obs_date = obs.date

        if obs.tracked_ticket_qty > 0:
            leg_bound = compute_ticket_leg_bounds(
                ComboLegSpec(
                    contract=obs.contract,
                    expiry="",
                    strike=0.0,
                    right="C",
                    ticket_qty=obs.tracked_ticket_qty,
                    volume=obs.volume,
                    oi_prev=obs.oi_prev,
                    oi_curr=obs.oi_curr,
                    volume_before_ticket=obs.volume_before_ticket,
                    oi_date_prev=obs.oi_date_prev,
                    oi_date_curr=obs.oi_date_curr,
                    trade_date=obs.date if (obs.oi_date_prev or obs.oi_date_curr) else None,
                    nontrading_n=obs.nontrading_n,
                    nontrading_n_min=obs.nontrading_n_min,
                    nontrading_n_max=obs.nontrading_n_max,
                    expiration_removal_possible=obs.expiration_removal_possible,
                    exercise_assignment_possible=obs.exercise_assignment_possible,
                    corporate_action_possible=obs.corporate_action_possible,
                )
            )
            oi_status = leg_bound.oi_status
            day_reasons.extend(leg_bound.reason_codes)
            if oi_status == OIStatus.OI_DATA_INVALID:
                d_min, d_max = -obs.tracked_ticket_qty, obs.tracked_ticket_qty
            else:
                d_min = 2 * leg_bound.q_open_min - obs.tracked_ticket_qty
                d_max = 2 * leg_bound.q_open_max - obs.tracked_ticket_qty
        else:
            cons = solve_daily_oi_conservation(
                obs.contract,
                obs.volume,
                obs.oi_prev,
                obs.oi_curr,
                oi_date_prev=obs.oi_date_prev,
                oi_date_next=obs.oi_date_curr,
                trade_date=obs.date if (obs.oi_date_prev or obs.oi_date_curr) else None,
                trading_calendar=trading_calendar,
                nontrading_n=obs.nontrading_n,
                nontrading_n_min=obs.nontrading_n_min,
                nontrading_n_max=obs.nontrading_n_max,
                expiration_removal_possible=obs.expiration_removal_possible,
                exercise_assignment_possible=obs.exercise_assignment_possible,
                corporate_action_possible=obs.corporate_action_possible,
            )
            oi_status = cons.oi_status
            day_reasons.extend(cons.reason_codes)
            d_min, d_max = 0, 0

        slack = max(0, obs.unobserved_flow_slack)
        if account_for_unobserved_volume:
            slack += u_t
        if obs.is_expiry_day:
            next_min, next_max = 0, 0
            regime = "EXPIRED_ZERO"
        elif seq_broken or oi_status == OIStatus.OI_GAP_MULTI_DAY:
            # 缺失中间交易日：不得静默跨接，重置为物理界 [0, OI_t]
            phys_cap = obs.oi_curr if obs.oi_curr is not None else (obs.oi_prev + max(0, obs.volume))
            next_min, next_max = 0, max(0, phys_cap)
            regime = "GAP_RESET"
            day_reasons.append(ReasonCode.OI_GAP_MULTI_DAY)
        else:
            phys_cap = obs.oi_curr if obs.oi_curr is not None else (obs.oi_prev + max(0, obs.volume))
            next_min = max(0, p_min + d_min - slack)
            next_max = min(phys_cap, p_max + d_max + slack)
            if next_min > next_max:
                # 若观测约束与初始假设冲突，退回物理安全界并标记数据/假设异常
                next_min = 0
                next_max = max(0, phys_cap)
                day_reasons.append(ReasonCode.OI_DATA_INVALID)

            if next_min > p_max:
                regime = "CONFIRMED_BUILD"
            elif next_max < p_min:
                regime = "CONFIRMED_UNWIND"
            elif d_min > 0:
                regime = "NET_BUILD_STEP"
            elif d_max < 0:
                regime = "NET_UNWIND_STEP"
            else:
                regime = "AMBIGUOUS_MULTI_DAY"

        cum_delta_oi = None if obs.oi_curr is None else (obs.oi_curr - oi_0)
        p_min, p_max = next_min, next_max
        all_reasons.extend(day_reasons)

        states.append(
            MultiDayState(
                date=obs.date,
                contract=obs.contract,
                oi_prev=obs.oi_prev,
                oi_curr=obs.oi_curr,
                oi_status=oi_status,
                tracked_ticket_qty=obs.tracked_ticket_qty,
                delta_pos_min=d_min,
                delta_pos_max=d_max,
                pos_min=p_min,
                pos_max=p_max,
                envelope_width=p_max - p_min,
                cum_volume=cum_vol,
                cum_delta_oi=cum_delta_oi,
                regime=regime,
                reason_codes=tuple(dict.fromkeys(day_reasons)),
                unobserved_volume=u_t,
                entity_identity_status="HYPOTHETICAL_UNVERIFIED_SINGLE_ENTITY",
                trading_day_gap=seq_gap,
            )
        )

    if states[-1].regime == "EXPIRED_ZERO":
        overall_regime = "EXPIRED_ZERO"
    elif p_min > init_max:
        overall_regime = "CONFIRMED_BUILD"
    elif p_max < init_min:
        overall_regime = "CONFIRMED_UNWIND"
    elif any(s.delta_pos_min > 0 for s in states) and not any(s.delta_pos_max < 0 for s in states):
        overall_regime = "PARTIAL_BUILD_SIGNAL"
    elif any(s.delta_pos_max < 0 for s in states) and not any(s.delta_pos_min > 0 for s in states):
        overall_regime = "PARTIAL_UNWIND_SIGNAL"
    else:
        overall_regime = "AMBIGUOUS_MULTI_DAY"

    final_oi_cap = states[-1].oi_curr if states[-1].oi_curr is not None else (states[-1].oi_prev + states[-1].cum_volume)
    if p_min == p_max:
        tier = IdentifiabilityTier.IDENTIFIABLE_BOUND
    elif (final_oi_cap > 0 and (p_max - p_min) < final_oi_cap) or overall_regime in (
        "CONFIRMED_BUILD",
        "CONFIRMED_UNWIND",
        "PARTIAL_BUILD_SIGNAL",
        "PARTIAL_UNWIND_SIGNAL",
    ):
        tier = IdentifiabilityTier.PARTIALLY_IDENTIFIABLE
    else:
        tier = IdentifiabilityTier.NON_IDENTIFIABLE

    return MultiDayTrackingResult(
        contract=contract,
        initial_pos_min=init_min,
        initial_pos_max=init_max,
        daily_states=tuple(states),
        final_pos_min=p_min,
        final_pos_max=p_max,
        overall_regime=overall_regime,
        identifiability_tier=tier,
        reason_codes=tuple(dict.fromkeys(all_reasons + [ReasonCode.SAME_ENTITY_UNVERIFIED])),
        entity_identity_status="HYPOTHETICAL_UNVERIFIED_SINGLE_ENTITY",
        same_entity_assumption_required=True,
        institutional_identity_confirmed=False,
        unobserved_activity_assumption=(
            "ACCOUNT_FOR_UNOBSERVED_VOLUME"
            if account_for_unobserved_volume
            else "SYNTHETIC_EXCLUDE_UNOBSERVED_FROM_TRACKED_ENTITY_CONDITIONAL_UNVERIFIED"
        ),
        unobserved_volume_total=unobserved_total,
    )


def compute_roll_handover_bounds(
    close_leg: TicketLegBound,
    open_leg: TicketLegBound,
) -> tuple[int, int]:
    """计算移仓组合中由旧合约转移至新合约的可行移仓张数区间 [roll_min, roll_max]。"""
    roll_min = min(close_leg.q_close_min, open_leg.q_open_min)
    roll_max = min(close_leg.q_close_max, open_leg.q_open_max)
    return (max(0, roll_min), max(0, roll_max))


# ---------------------------------------------------------------------------
# 5. 支柱四：结合净 Delta、Gamma、Vega 及因果 ΔIV 的机构意图分析框架
# ---------------------------------------------------------------------------
def analyze_institutional_intent(
    behavior: MultiLegBehaviorResult,
    greeks_iv: GreeksIVInput,
) -> InstitutionalIntentResult:
    """将多候选 Greeks 包络、因果局部 ΔIV 与行为可行解集合联合映射至机构意图候选集。

    严格遵循 V2.3.1 与 SQRC V3.0 规范：
      - 方向风险敞口必须使用全候选包络 [AllCand_Dollar_Delta_Min, AllCand_Dollar_Delta_Max]。
      - 仅当整个区间严格同号（全正或全负）且未出现多候选分歧/报价失效时，才缩小方向意图集。
      - 未校准评分（UNCALIBRATED）绝不当作真实概率。
    """
    reasons: list[ReasonCode] = list(behavior.reason_codes) + list(greeks_iv.envelope_reason_codes)
    intents: list[IntentClass] = []

    if greeks_iv.calibration_status.upper() != "CALIBRATED":
        reasons.append(ReasonCode.UNCALIBRATED_DIRECTION_SCORE)

    # 多候选方向分歧检查（衔接 V2.3.1 Candidate_Regime_Consensus）
    multi_cand_disagree = (
        greeks_iv.reasonable_candidate_count > 1
        and greeks_iv.candidate_regime_consensus is not None
        and greeks_iv.candidate_regime_consensus.upper() not in ("UNANIMOUS", "AGREE", "CONSENSUS", "SINGLE")
    )
    if multi_cand_disagree:
        reasons.append(ReasonCode.MULTI_CANDIDATE_DISAGREEMENT)

    quote_blocked = ReasonCode.QUOTE_TS_STALE_OR_MISSING in reasons

    dd_min, dd_max = greeks_iv.allcand_dollar_delta_min, greeks_iv.allcand_dollar_delta_max
    g_min, g_max = greeks_iv.gamma_min, greeks_iv.gamma_max
    v_min, v_max = greeks_iv.vega_min, greeks_iv.vega_max
    d_iv = greeks_iv.causal_delta_iv

    if dd_min is None or dd_max is None:
        reasons.append(ReasonCode.GREEKS_UNAVAILABLE)
    if d_iv is None:
        reasons.append(ReasonCode.IV_UNOBSERVED)

    can_add_new_risk = (
        BehaviorClass.OPEN in behavior.feasible_behaviors
        or BehaviorClass.ROLL in behavior.feasible_behaviors
        or BehaviorClass.MIXED_TRANSFER in behavior.feasible_behaviors
    )

    # 1) 方向性风险承担意图（需存在新开/移仓可能、全候选 Dollar Delta 包络严格同号且未被报价质量/多候选分歧阻断）
    if can_add_new_risk and dd_min is not None and dd_max is not None and not multi_cand_disagree and not quote_blocked:
        if dd_min > 0:
            intents.append(IntentClass.DIRECTIONAL_BULLISH_RISK)
        elif dd_max < 0:
            intents.append(IntentClass.DIRECTIONAL_BEARISH_RISK)

    # 2) 波动率意图（Vega 区间严格同号；若因果 ΔIV 可观测且同向则增强一致性，缺失则保留不确定性原因码）
    if v_min is not None and v_max is not None and not multi_cand_disagree and not quote_blocked:
        if v_min > 0 and (d_iv is None or d_iv >= -1e-9):
            intents.append(IntentClass.VOLATILITY_LONG)
        elif v_max < 0 and (d_iv is None or d_iv <= 1e-9):
            intents.append(IntentClass.VOLATILITY_SHORT)

    # 3) 凸性 / Gamma 定位意图
    if g_min is not None and g_max is not None and not multi_cand_disagree and not quote_blocked:
        if g_min > 0:
            intents.append(IntentClass.CONVEXITY_LONG_GAMMA)
        elif g_max < 0:
            intents.append(IntentClass.CONVEXITY_SHORT_GAMMA)

    # 4) 行为驱动的结构意图
    if BehaviorClass.HEDGE in behavior.feasible_behaviors:
        intents.append(IntentClass.DELTA_HEDGE_OR_OVERLAY)
    if BehaviorClass.ROLL in behavior.feasible_behaviors:
        intents.append(IntentClass.ROLL_MAINTENANCE)
    if BehaviorClass.CLOSE in behavior.feasible_behaviors:
        intents.append(IntentClass.RISK_REDUCTION_UNWIND)

    has_directional_or_vol = any(
        x in intents
        for x in (
            IntentClass.DIRECTIONAL_BULLISH_RISK,
            IntentClass.DIRECTIONAL_BEARISH_RISK,
            IntentClass.VOLATILITY_LONG,
            IntentClass.VOLATILITY_SHORT,
        )
    )
    dd_straddles_zero = dd_min is not None and dd_max is not None and dd_min <= 0 <= dd_max
    if not intents or (
        not has_directional_or_vol
        and (multi_cand_disagree or quote_blocked or dd_min is None or dd_max is None or dd_straddles_zero)
    ):
        intents.append(IntentClass.UNIDENTIFIED_INTENT)

    unique_intents = tuple(dict.fromkeys(intents))

    # 可识别性分层
    has_sharp_greek_intent = any(
        x in unique_intents
        for x in (
            IntentClass.DIRECTIONAL_BULLISH_RISK,
            IntentClass.DIRECTIONAL_BEARISH_RISK,
            IntentClass.VOLATILITY_LONG,
            IntentClass.VOLATILITY_SHORT,
        )
    )
    if (
        behavior.identifiability_tier == IdentifiabilityTier.IDENTIFIABLE_BOUND
        and has_sharp_greek_intent
        and not quote_blocked
        and not multi_cand_disagree
        and d_iv is not None
    ):
        tier = IdentifiabilityTier.IDENTIFIABLE_BOUND
    elif has_sharp_greek_intent or behavior.identifiability_tier != IdentifiabilityTier.NON_IDENTIFIABLE:
        tier = IdentifiabilityTier.PARTIALLY_IDENTIFIABLE
    else:
        tier = IdentifiabilityTier.NON_IDENTIFIABLE

    return InstitutionalIntentResult(
        feasible_intents=unique_intents,
        dollar_delta_interval=(dd_min, dd_max),
        gamma_interval=(g_min, g_max),
        vega_interval=(v_min, v_max),
        causal_delta_iv=d_iv,
        direction_score_interval=(greeks_iv.buy_score_low, greeks_iv.buy_score_high),
        calibration_status=greeks_iv.calibration_status,
        identifiability_tier=tier,
        reason_codes=tuple(dict.fromkeys(reasons)),
        production_weight=PRODUCTION_WEIGHT,
        quote_gate_status="UNCERTAIN_QUOTE_GATED" if quote_blocked else "QUOTE_OK",
        delta_intent_status="UNCERTAIN_QUOTE_GATED" if quote_blocked else "UNGATED",
        gamma_intent_status="UNCERTAIN_QUOTE_GATED" if quote_blocked else "UNGATED",
        vega_intent_status="UNCERTAIN_QUOTE_GATED" if quote_blocked else "UNGATED",
    )


# ---------------------------------------------------------------------------
# 6. 支柱六：已封存 OCIM V2.3.1 只读解耦适配器
# ---------------------------------------------------------------------------
def _parse_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else f
    except (TypeError, ValueError):
        return None


def _parse_int(val: Any, default: int = 0) -> int:
    if val is None or val == "":
        return default
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return default


def index_oi_history(history_rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, int]]:
    """将 option_oi/history.csv（列名：合约, OI日期, OI）索引为 {合约: {OI日期: OI}}。"""
    idx: dict[str, dict[str, int]] = {}
    for row in history_rows:
        c = str(row.get("合约", "")).strip()
        d = str(row.get("OI日期", "")).strip()
        oi_raw = _parse_float(row.get("OI"))
        if c and d and oi_raw is not None and oi_raw >= 0:
            idx.setdefault(c, {})[d] = int(round(oi_raw))
    return idx


def lookup_contract_oi_pair(
    oi_index: Mapping[str, Mapping[str, int]],
    contract: str,
    trade_date: str,
) -> tuple[int | None, int | None]:
    """查询合约在 trade_date 对应的 (OI_prev, OI_curr)。

    - OI_prev：严格早于 trade_date 的最近一个 OI日期 的 OI；
    - OI_curr：等于 trade_date 的 OI（若 Alpaca 尚未公布则返回 None，即 PENDING_OI）。
    """
    by_date = oi_index.get(contract, {})
    if not by_date:
        return None, None
    prior_dates = sorted(d for d in by_date if d < trade_date)
    oi_prev = by_date[prior_dates[-1]] if prior_dates else None
    oi_curr = by_date.get(trade_date)
    return oi_prev, oi_curr


def lookup_contract_oi_pair_dated(
    oi_index: Mapping[str, Mapping[str, int]],
    contract: str,
    trade_date: str,
) -> tuple[int | None, int | None, str | None, str | None]:
    """同 lookup_contract_oi_pair，并返回 (OI_prev日期, OI_curr日期)。"""
    by_date = oi_index.get(contract, {})
    if not by_date:
        return None, None, None, None
    prior_dates = sorted(d for d in by_date if d < trade_date)
    prev_date = prior_dates[-1] if prior_dates else None
    oi_prev = by_date[prev_date] if prev_date else None
    oi_curr = by_date.get(trade_date)
    curr_date = trade_date if oi_curr is not None else None
    return oi_prev, oi_curr, prev_date, curr_date


def adapt_v231_record(
    v231_row: Mapping[str, Any],
    trade_legs: Sequence[Mapping[str, Any]],
    oi_history_rows: Sequence[Mapping[str, Any]] = (),
    causal_delta_iv: float | None = None,
    has_stock_leg: bool = False,
) -> O04TicketInput:
    """将已封存的 OCIM V2.3.1 输出记录 + option_trades 逐腿行 + option_oi/history.csv 适配为 O04 输入。

    完全只读，不修改或侵入 V2.3.1 代码。
    """
    trade_date = str(v231_row.get("Date", "")).strip()
    oi_idx = index_oi_history(oi_history_rows)

    legs: list[ComboLegSpec] = []
    for leg_row in trade_legs:
        contract = str(leg_row.get("合约", leg_row.get("contract", ""))).strip()
        oi_prev_hist, oi_curr_hist, oi_prev_date, oi_curr_date = lookup_contract_oi_pair_dated(
            oi_idx, contract, trade_date
        )
        oi_prev = oi_prev_hist if oi_prev_hist is not None else _parse_int(leg_row.get("oi_prev"), default=-1)
        oi_curr = oi_curr_hist if oi_curr_hist is not None else (
            None if leg_row.get("oi_curr") in (None, "") else _parse_int(leg_row.get("oi_curr"))
        )
        right_raw = str(leg_row.get("类型", leg_row.get("right", ""))).strip().upper()
        right = "C" if right_raw in ("C", "CALL", "看涨") else ("P" if right_raw in ("P", "PUT", "看跌") else right_raw)
        legs.append(
            ComboLegSpec(
                contract=contract,
                expiry=str(leg_row.get("到期", leg_row.get("expiry", ""))).strip(),
                strike=_parse_float(leg_row.get("行权价", leg_row.get("strike"))) or 0.0,
                right=right,
                ticket_qty=_parse_int(leg_row.get("张数", leg_row.get("ticket_qty")), default=0),
                volume=_parse_int(leg_row.get("当日总量", leg_row.get("volume")), default=0),
                oi_prev=oi_prev,
                oi_curr=oi_curr,
                volume_before_ticket=(
                    None
                    if leg_row.get("volume_before_ticket") in (None, "")
                    else _parse_int(leg_row.get("volume_before_ticket"))
                ),
                quote_time=(
                    None
                    if leg_row.get("报价时间", leg_row.get("quote_time")) in (None, "")
                    else str(leg_row.get("报价时间", leg_row.get("quote_time")))
                ),
                quote_delay_ms=_parse_float(leg_row.get("报价延迟ms", leg_row.get("quote_delay_ms"))),
                oi_date_prev=oi_prev_date,
                oi_date_curr=oi_curr_date,
                trade_date=(trade_date or None) if (oi_prev_date or oi_curr_date) else None,
                underlying=(str(leg_row.get("标的", leg_row.get("underlying", ""))).strip() or None),
            )
        )

    # V1.1：全候选包络只能来自 AllCand_*，或在严格唯一候选且 Greeks 已核验时来自该唯一候选。
    # 禁止把参考候选 Fwd_* / Dollar_Delta_* 冒充多候选全包络。缺失时保留 None。
    tier = str(v231_row.get("V23_Structure_Match_Tier", "")).strip().upper()
    cand_count = _parse_int(v231_row.get("Reasonable_Candidate_Count"), default=0)
    unique_verified = tier in ("UNIQUE", "DECOMPOSED_UNIQUE") and cand_count == 1
    envelope_reasons: list[ReasonCode] = []

    dd_min = _parse_float(v231_row.get("AllCand_Dollar_Delta_Min"))
    dd_max = _parse_float(v231_row.get("AllCand_Dollar_Delta_Max"))
    delta_source = "ALL_CANDIDATE"
    if dd_min is None or dd_max is None:
        if unique_verified:
            ref_min = _parse_float(v231_row.get("Dollar_Delta_Min"))
            ref_max = _parse_float(v231_row.get("Dollar_Delta_Max"))
            fwd_dd = _parse_float(v231_row.get("Fwd_Dollar_Delta"))
            if ref_min is not None and ref_max is not None:
                dd_min, dd_max = ref_min, ref_max
                delta_source = "UNIQUE_CANDIDATE"
            elif fwd_dd is not None:
                dd_min, dd_max = fwd_dd, fwd_dd
                delta_source = "UNIQUE_CANDIDATE"
            else:
                dd_min, dd_max = None, None
                delta_source = "MISSING"
                envelope_reasons.append(ReasonCode.ALL_CANDIDATE_DELTA_ENVELOPE_MISSING)
        else:
            dd_min, dd_max = None, None
            delta_source = "MISSING"
            envelope_reasons.append(ReasonCode.ALL_CANDIDATE_DELTA_ENVELOPE_MISSING)

    regime = str(v231_row.get("V23_Direction_Regime", "")).strip()

    def _signed_unique(fwd: float | None) -> tuple[float | None, float | None]:
        if fwd is None:
            return None, None
        if regime in ("BUY_STRICT", "BUY_LEAN", "BULLISH_BUY"):
            return fwd, fwd
        if regime in ("SELL_STRICT", "SELL_LEAN", "BEARISH_SELL"):
            return -fwd, -fwd
        return -abs(fwd), abs(fwd)

    g_min = _parse_float(v231_row.get("AllCand_Gamma_Min"))
    g_max = _parse_float(v231_row.get("AllCand_Gamma_Max"))
    gamma_source = "ALL_CANDIDATE"
    if g_min is None or g_max is None:
        if unique_verified:
            g_min, g_max = _signed_unique(_parse_float(v231_row.get("Fwd_Gamma")))
            gamma_source = "UNIQUE_CANDIDATE" if g_min is not None else "MISSING"
        else:
            g_min, g_max = None, None
            gamma_source = "MISSING"
        if g_min is None or g_max is None:
            envelope_reasons.append(ReasonCode.ALL_CANDIDATE_GAMMA_ENVELOPE_MISSING)
            gamma_source = "MISSING"

    v_min = _parse_float(v231_row.get("AllCand_Vega_Min"))
    v_max = _parse_float(v231_row.get("AllCand_Vega_Max"))
    vega_source = "ALL_CANDIDATE"
    if v_min is None or v_max is None:
        if unique_verified:
            v_min, v_max = _signed_unique(_parse_float(v231_row.get("Fwd_Vega")))
            vega_source = "UNIQUE_CANDIDATE" if v_min is not None else "MISSING"
        else:
            v_min, v_max = None, None
            vega_source = "MISSING"
        if v_min is None or v_max is None:
            envelope_reasons.append(ReasonCode.ALL_CANDIDATE_VEGA_ENVELOPE_MISSING)
            vega_source = "MISSING"

    cand_structs_raw = str(v231_row.get("V23_Candidate_Structures", "")).strip()
    cand_structs = tuple(s.strip() for s in cand_structs_raw.split("|") if s.strip())
    missing_raw = str(v231_row.get("Missing_Evidence_Fields", "")).strip()
    missing_fields = tuple(s.strip() for s in missing_raw.split(",") if s.strip())

    greeks_iv = GreeksIVInput(
        allcand_dollar_delta_min=dd_min,
        allcand_dollar_delta_max=dd_max,
        gamma_min=g_min,
        gamma_max=g_max,
        vega_min=v_min,
        vega_max=v_max,
        causal_delta_iv=causal_delta_iv,
        candidate_regime_consensus=str(v231_row.get("Candidate_Regime_Consensus", "")).strip() or None,
        reasonable_candidate_count=_parse_int(v231_row.get("Reasonable_Candidate_Count"), default=1),
        buy_score_low=_parse_float(v231_row.get("Buy_Score_Interval_Low")),
        buy_score_high=_parse_float(v231_row.get("Buy_Score_Interval_High")),
        calibration_status=str(v231_row.get("Calibration_Status", CALIBRATION_STATUS)).strip() or CALIBRATION_STATUS,
        envelope_reason_codes=tuple(dict.fromkeys(envelope_reasons)),
        gamma_envelope_source=gamma_source,
        vega_envelope_source=vega_source,
        delta_envelope_source=delta_source,
    )

    return O04TicketInput(
        ticket_id=str(v231_row.get("Ticket_ID", "")).strip(),
        date=trade_date,
        time=str(v231_row.get("Time", "")).strip(),
        symbol=str(v231_row.get("Symbol", "")).strip(),
        v23_structure_match_tier=str(v231_row.get("V23_Structure_Match_Tier", "")).strip(),
        v23_structure=str(v231_row.get("V23_Structure", "")).strip(),
        v23_candidate_structures=cand_structs,
        v23_direction_regime=regime,
        candidate_regime_consensus=str(v231_row.get("Candidate_Regime_Consensus", "")).strip(),
        reasonable_candidate_count=_parse_int(v231_row.get("Reasonable_Candidate_Count"), default=1),
        legs=tuple(legs),
        greeks_iv=greeks_iv,
        has_stock_leg=has_stock_leg,
        missing_evidence_fields=missing_fields,
        source_ocim_version=OCIM_COMPAT_VERSION,
    )


def run_o04_ticket_analysis(ticket: O04TicketInput) -> O04AnalysisOutput:
    """执行 O04 单票完整持仓与机构行为分析流水线。"""
    behavior = analyze_multileg_behavior(ticket.legs, has_stock_leg=ticket.has_stock_leg)
    intent = analyze_institutional_intent(behavior, ticket.greeks_iv)

    tiers = (behavior.identifiability_tier, intent.identifiability_tier)
    if IdentifiabilityTier.NON_IDENTIFIABLE in tiers:
        overall_tier = IdentifiabilityTier.NON_IDENTIFIABLE
    elif IdentifiabilityTier.PARTIALLY_IDENTIFIABLE in tiers:
        overall_tier = IdentifiabilityTier.PARTIALLY_IDENTIFIABLE
    else:
        overall_tier = IdentifiabilityTier.IDENTIFIABLE_BOUND

    all_reasons = tuple(dict.fromkeys(list(behavior.reason_codes) + list(intent.reason_codes)))

    return O04AnalysisOutput(
        module_id=MODULE_ID,
        module_version=MODULE_VERSION,
        framework_ref=FRAMEWORK_REF,
        production_weight=PRODUCTION_WEIGHT,
        calibration_status=ticket.greeks_iv.calibration_status,
        ticket_id=ticket.ticket_id,
        symbol=ticket.symbol,
        date=ticket.date,
        oi_status=behavior.oi_status,
        behavior=behavior,
        intent=intent,
        overall_identifiability=overall_tier,
        all_reason_codes=all_reasons,
    )
