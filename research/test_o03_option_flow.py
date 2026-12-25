"""SQRC-OIE O03 V1.1 单元测试、数学反例测试与 O02/O04 真实端到端集成测试。

覆盖全部 8 项 V1.1 整改验证：
  - 治理纪律：PRODUCTION_WEIGHT = 0.0，CALIBRATION_STATUS = "UNCALIBRATED"
  - 整改 1 反例：未校准评分加权 Delta 与物理可行敞口、真实资金流严格分离（含 SCORE_LEAN 不收窄物理界）
  - 整改 2 反例：2 腿移仓（-$50k 纯平 + +$50k 纯开，净 Delta = $0）逐腿计算 vs 整票比例错误公式；缺失腿 Greeks 绝不回退
  - 整改 3 反例：2 腿价差部分重复成交逐腿去重并重算 Greeks vs 成交金额占比折算错误公式；无法逐腿重算时置 None
  - 整改 4 反例：全候选明细缺失（observed < expected / 候选 Greeks 为 None / Reasonable_Candidate_Count == 0）绝不输出虚假完整包络
  - 整改 5 反例：聚合窗口存在缺失敞口票据时，分别输出已覆盖样本部分合计与完整总量 UNKNOWN_INCOMPLETE_COVERAGE / None
  - 整改 6 反例：非交易日校验、逐腿报价覆盖率门控、跨日时间戳隔离、Print ID (date, contract, print_id) 作用域、100ms 因果拆单聚类
  - 整改 7 真实集成：直接调用已封存 O02 V2.3.1 (option_combo_v2_3.py) 与已封存 O04 V1.1 (o04_oi_behavior.py) 真实函数端到端接入 O03
"""

from __future__ import annotations

import os
import sys
import unittest

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_THIS_DIR)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from research import o03_option_flow as o03
from research import o04_oi_behavior as o04
from research import option_combo_v2_3 as v231


def _make_o04_pure_open_leg(
    contract: str,
    strike: float,
    qty: int,
    expiry: str = "2027-01-15",
    right: str = "C",
) -> o04.ComboLegSpec:
    return o04.ComboLegSpec(
        contract=contract,
        expiry=expiry,
        strike=strike,
        right=right,
        ticket_qty=qty,
        volume=qty,
        oi_prev=0,
        oi_curr=qty,
        quote_time="2026-12-28T14:30:00Z",
        quote_delay_ms=120.0,
        oi_date_prev="2026-12-24",
        oi_date_curr="2026-12-28",
        trade_date="2026-12-28",
    )


def _make_o04_pure_close_leg(
    contract: str,
    strike: float,
    qty: int,
    expiry: str = "2027-01-15",
    right: str = "C",
) -> o04.ComboLegSpec:
    return o04.ComboLegSpec(
        contract=contract,
        expiry=expiry,
        strike=strike,
        right=right,
        ticket_qty=qty,
        volume=qty,
        oi_prev=qty,
        oi_curr=0,
        quote_time="2026-12-28T14:30:00Z",
        quote_delay_ms=120.0,
        oi_date_prev="2026-12-24",
        oi_date_curr="2026-12-28",
        trade_date="2026-12-28",
    )


def _make_o04_ticket_input(
    ticket_id: str,
    symbol: str,
    legs: tuple[o04.ComboLegSpec, ...],
    *,
    date: str = "2026-12-28",
    time: str = "10:30:00.000",
    tier: str = "UNIQUE",
    structure: str = "CALENDAR_ROLL",
    regime: str = "INTERVAL_BUY",
    cand_count: int = 1,
) -> o04.O04TicketInput:
    return o04.O04TicketInput(
        ticket_id=ticket_id,
        symbol=symbol,
        date=date,
        time=time,
        v23_structure_match_tier=tier,
        v23_structure=structure,
        v23_candidate_structures=(structure,),
        v23_direction_regime=regime,
        candidate_regime_consensus=regime,
        reasonable_candidate_count=cand_count,
        legs=legs,
        greeks_iv=o04.GreeksIVInput(),
    )


class TestGovernanceAndCoreInvariants(unittest.TestCase):
    def test_01_governance_constants_and_weight_zero(self) -> None:
        self.assertEqual(o03.MODULE_ID, "SQRC-OIE-O03")
        self.assertEqual(o03.MODULE_VERSION, "1.1.0-research")
        self.assertTrue(o03.RESEARCH_MODE)
        self.assertEqual(o03.PRODUCTION_WEIGHT, 0.0)
        self.assertEqual(o03.CALIBRATION_STATUS, "UNCALIBRATED")
        self.assertEqual(o03.ENTITY_IDENTITY_STATUS, "HYPOTHETICAL_UNVERIFIED_AGGREGATE_FLOW")

    def test_02_interval_arithmetic_and_reversal_symmetry(self) -> None:
        a = o03.Interval(1000.0, 2000.0)
        self.assertEqual(o03.interval_neg(a), o03.Interval(-2000.0, -1000.0))
        self.assertEqual(o03.interval_add(a, o03.Interval(-500.0, 300.0)), o03.Interval(500.0, 2300.0))

        leg = o03.FlowLegSpec(
            contract="TSLA270115C00300000",
            qty=10,
            price=10.0,
            unit_dollar_delta=15000.0,
            q_open_min=10,
            q_open_max=10,
            q_close_min=0,
            q_close_max=0,
        )
        t_buy = o03.O03TicketInput(
            ticket_id="SYM_BUY",
            symbol="TSLA",
            trade_date="2026-12-28",
            timestamp_ms=36_000_000.0,
            legs=(leg,),
            v23_structure_match_tier="UNIQUE",
            reasonable_candidate_count=1,
            candidate_exposures=(
                o03.CandidateExposureSpec(
                    name="LONG_CALL",
                    fwd_dollar_delta=150_000.0,
                    buy_score_point=0.82,
                    buy_score_low=0.70,
                    buy_score_high=0.90,
                    direction_regime="INTERVAL_BUY",
                    leg_signs=(1,),
                ),
            ),
            quote_time="2026-12-28T14:30:00Z",
            quote_delay_ms=100.0,
        )
        t_sell = o03.O03TicketInput(
            ticket_id="SYM_SELL",
            symbol="TSLA",
            trade_date="2026-12-28",
            timestamp_ms=36_000_000.0,
            legs=(leg,),
            v23_structure_match_tier="UNIQUE",
            reasonable_candidate_count=1,
            candidate_exposures=(
                o03.CandidateExposureSpec(
                    name="LONG_CALL",
                    fwd_dollar_delta=150_000.0,
                    buy_score_point=0.18,
                    buy_score_low=0.10,
                    buy_score_high=0.30,
                    direction_regime="INTERVAL_SELL",
                    leg_signs=(1,),
                ),
            ),
            quote_time="2026-12-28T14:30:00Z",
            quote_delay_ms=100.0,
        )
        out_b = o03.evaluate_o03_ticket(t_buy)
        out_s = o03.evaluate_o03_ticket(t_sell)
        self.assertEqual(out_b.true_flow.directional_delta_flow_interval, (150_000.0, 150_000.0))
        self.assertEqual(out_s.true_flow.directional_delta_flow_interval, (-150_000.0, -150_000.0))
        self.assertEqual(out_b.physical_exposure.allcand_physical_dollar_delta_interval, (-150_000.0, 150_000.0))
        self.assertEqual(out_s.physical_exposure.allcand_physical_dollar_delta_interval, (-150_000.0, 150_000.0))

    def test_03_multi_candidate_disagreement_forces_full_physical_bounds(self) -> None:
        """多候选方向分歧（一个 INTERVAL_BUY、一个 INTERVAL_SELL）必须回退完整双向物理包络。"""
        t = o03.O03TicketInput(
            ticket_id="MULTI_DISAGREE",
            symbol="SPY",
            trade_date="2026-12-28",
            timestamp_ms=36_000_000.0,
            v23_structure_match_tier="MULTI_CANDIDATE",
            reasonable_candidate_count=2,
            candidate_exposures=(
                o03.CandidateExposureSpec(name="C1", fwd_dollar_delta=30_000.0, direction_regime="INTERVAL_BUY"),
                o03.CandidateExposureSpec(name="C2", fwd_dollar_delta=50_000.0, direction_regime="INTERVAL_SELL"),
            ),
            quote_time="2026-12-28T14:30:00Z",
            quote_delay_ms=100.0,
        )
        out = o03.evaluate_o03_ticket(t)
        self.assertEqual(out.physical_exposure.allcand_physical_dollar_delta_interval, (-50_000.0, 50_000.0))
        self.assertEqual(out.true_flow.directional_delta_flow_interval, (-50_000.0, 50_000.0))
        self.assertEqual(out.true_flow.direction_regime, o03.FlowDirectionRegime.AMBIGUOUS_CROSS_ZERO)
        self.assertIn(o03.O03ReasonCode.MULTI_CANDIDATE_DISAGREEMENT, out.all_reason_codes)


class TestV11Counterexamples(unittest.TestCase):
    """针对 V1.1 全部 7 项数学整改的专项反例与回归测试。"""

    def test_04_ce1_uncalibrated_score_delta_strictly_separated(self) -> None:
        """整改 1 反例：未校准评分加权 Delta 绝不混入物理可行敞口或真实资金流。"""
        leg = o03.FlowLegSpec(
            contract="SPY270115C00600000",
            qty=100,
            price=5.0,
            unit_dollar_delta=3000.0,
            q_open_min=100,
            q_open_max=100,
            q_close_min=0,
            q_close_max=0,
        )
        t_int = o03.O03TicketInput(
            ticket_id="CE1_INT",
            symbol="SPY",
            trade_date="2026-12-28",
            timestamp_ms=36_000_000.0,
            legs=(leg,),
            v23_structure_match_tier="UNIQUE",
            reasonable_candidate_count=1,
            candidate_exposures=(
                o03.CandidateExposureSpec(
                    name="SINGLE_CALL",
                    fwd_dollar_delta=300_000.0,
                    buy_score_point=0.65,
                    buy_score_low=0.55,
                    buy_score_high=0.75,
                    direction_regime="INTERVAL_BUY",
                    leg_signs=(1,),
                ),
            ),
            quote_time="2026-12-28T14:30:00Z",
            quote_delay_ms=100.0,
        )
        out_int = o03.evaluate_o03_ticket(t_int)
        self.assertEqual(out_int.physical_exposure.allcand_physical_dollar_delta_interval, (-300_000.0, 300_000.0))
        self.assertEqual(out_int.true_flow.directional_delta_flow_interval, (300_000.0, 300_000.0))
        self.assertIsNotNone(out_int.uncalibrated_score_delta.expected_dollar_delta_interval)
        self.assertAlmostEqual(out_int.uncalibrated_score_delta.expected_dollar_delta_interval[0], 90_000.0, places=4)
        self.assertAlmostEqual(out_int.uncalibrated_score_delta.expected_dollar_delta_interval[1], 90_000.0, places=4)
        self.assertIsNotNone(out_int.uncalibrated_score_delta.score_interval_dollar_delta)
        self.assertAlmostEqual(out_int.uncalibrated_score_delta.score_interval_dollar_delta[0], 30_000.0, places=4)
        self.assertAlmostEqual(out_int.uncalibrated_score_delta.score_interval_dollar_delta[1], 150_000.0, places=4)
        self.assertFalse(out_int.uncalibrated_score_delta.is_true_flow)
        self.assertFalse(out_int.uncalibrated_score_delta.is_physical_bound)
        self.assertEqual(out_int.uncalibrated_score_delta.calibration_status, "UNCALIBRATED")

        # SCORE_LEAN_BUY（弱倾向）绝不收窄物理双向界 [-300k, +300k]
        t_lean = o03.O03TicketInput(
            ticket_id="CE1_LEAN",
            symbol="SPY",
            trade_date="2026-12-28",
            timestamp_ms=36_000_000.0,
            legs=(leg,),
            v23_structure_match_tier="UNIQUE",
            reasonable_candidate_count=1,
            candidate_exposures=(
                o03.CandidateExposureSpec(
                    name="SINGLE_CALL",
                    fwd_dollar_delta=300_000.0,
                    buy_score_point=0.62,
                    buy_score_low=0.45,
                    buy_score_high=0.78,
                    direction_regime="SCORE_LEAN_BUY",
                    leg_signs=(1,),
                ),
            ),
            quote_time="2026-12-28T14:30:00Z",
            quote_delay_ms=100.0,
        )
        out_lean = o03.evaluate_o03_ticket(t_lean)
        self.assertEqual(out_lean.true_flow.directional_delta_flow_interval, (-300_000.0, 300_000.0))
        self.assertEqual(out_lean.true_flow.direction_regime, o03.FlowDirectionRegime.AMBIGUOUS_CROSS_ZERO)
        self.assertIn(o03.O03ReasonCode.SCORE_LEAN_NOT_CONFIRMED_DIRECTION, out_lean.all_reason_codes)

    def test_05_ce2_leg_by_leg_open_close_vs_wrong_ticket_ratio(self) -> None:
        """整改 2 反例：2 腿移仓（净 Delta=0），逐腿计算得精确新开 +$50k、平仓 -$50k；缺失腿 Greeks 绝不回退。"""
        leg1_o04 = _make_o04_pure_close_leg("TSLA270115C00300000", 300.0, 100, expiry="2027-01-15")
        leg2_o04 = _make_o04_pure_open_leg("TSLA270219C00300000", 300.0, 100, expiry="2027-02-19")
        o04_out = o04.run_o04_ticket_analysis(
            _make_o04_ticket_input("CE2_ROLL", "TSLA", (leg1_o04, leg2_o04))
        )

        fleg1 = o03.FlowLegSpec(contract="TSLA270115C00300000", qty=100, price=10.0, unit_dollar_delta=500.0)
        fleg2 = o03.FlowLegSpec(contract="TSLA270219C00300000", qty=100, price=14.0, unit_dollar_delta=500.0)
        ticket = o03.O03TicketInput(
            ticket_id="CE2_ROLL",
            symbol="TSLA",
            trade_date="2026-12-28",
            timestamp_ms=36_000_000.0,
            legs=(fleg1, fleg2),
            v23_structure_match_tier="UNIQUE",
            reasonable_candidate_count=1,
            candidate_exposures=(
                o03.CandidateExposureSpec(
                    name="CALENDAR_ROLL",
                    fwd_dollar_delta=0.0,
                    buy_score_point=0.90,
                    buy_score_low=0.80,
                    buy_score_high=0.95,
                    direction_regime="INTERVAL_BUY",
                    leg_signs=(-1, 1),
                ),
            ),
            quote_time="2026-12-28T14:30:00Z",
            quote_delay_ms=100.0,
            o04_output=o04_out,
        )
        out = o03.evaluate_o03_ticket(ticket)
        self.assertEqual(out.true_flow.directional_delta_flow_interval, (0.0, 0.0))
        self.assertEqual(out.true_flow.new_risk_flow_interval, (50_000.0, 50_000.0))
        self.assertEqual(out.true_flow.unwind_flow_interval, (-50_000.0, -50_000.0))

        # 缺失单腿 unit_dollar_delta 时：绝不回退到 ticket_open_ratio * net_delta，必须返回 None + 原因码
        fleg2_missing = o03.FlowLegSpec(contract="TSLA270219C00300000", qty=100, price=14.0, unit_dollar_delta=None)
        ticket_missing = o03.O03TicketInput(
            ticket_id="CE2_MISSING_LEG_GREEKS",
            symbol="TSLA",
            trade_date="2026-12-28",
            timestamp_ms=36_000_000.0,
            legs=(fleg1, fleg2_missing),
            v23_structure_match_tier="UNIQUE",
            reasonable_candidate_count=1,
            candidate_exposures=ticket.candidate_exposures,
            quote_time="2026-12-28T14:30:00Z",
            quote_delay_ms=100.0,
            o04_output=o04_out,
        )
        out_m = o03.evaluate_o03_ticket(ticket_missing)
        self.assertIsNone(out_m.true_flow.new_risk_flow_interval)
        self.assertIsNone(out_m.true_flow.unwind_flow_interval)
        self.assertIn(
            o03.O03ReasonCode.LEG_GREEKS_OR_BOUNDS_MISSING_NO_TICKET_RATIO_FALLBACK,
            out_m.all_reason_codes,
        )

    def test_06_ce3_partial_dedup_leg_recompute_vs_wrong_notional_scaling(self) -> None:
        """整改 3 反例：2 腿价差第 1 腿重复时，逐腿去重并重算 Greeks 得 -$20k，而非错误的金额折算 +$5,454.55。"""
        t1 = o03.O03TicketInput(
            ticket_id="CE3_T1",
            symbol="NVDA",
            trade_date="2026-12-28",
            timestamp_ms=36_000_000.0,
            legs=(
                o03.FlowLegSpec(
                    contract="NVDA270115C00100000", qty=10, price=20.0, unit_dollar_delta=8_000.0,
                    print_id="P1", q_open_min=10, q_open_max=10, q_close_min=0, q_close_max=0,
                ),
            ),
            v23_structure_match_tier="UNIQUE",
            reasonable_candidate_count=1,
            candidate_exposures=(
                o03.CandidateExposureSpec(
                    name="SINGLE_ITM", fwd_dollar_delta=80_000.0, direction_regime="INTERVAL_BUY", leg_signs=(1,)
                ),
            ),
            quote_time="2026-12-28T14:30:00Z",
            quote_delay_ms=100.0,
        )
        t2 = o03.O03TicketInput(
            ticket_id="CE3_T2_PARTIAL_DUP",
            symbol="NVDA",
            trade_date="2026-12-28",
            timestamp_ms=36_000_020.0,
            legs=(
                o03.FlowLegSpec(
                    contract="NVDA270115C00100000", qty=10, price=20.0, unit_dollar_delta=8_000.0,
                    print_id="P1", q_open_min=10, q_open_max=10, q_close_min=0, q_close_max=0,
                ),
                o03.FlowLegSpec(
                    contract="NVDA270115C00130000", qty=10, price=2.0, unit_dollar_delta=2_000.0,
                    print_id="P2", q_open_min=10, q_open_max=10, q_close_min=0, q_close_max=0,
                ),
            ),
            v23_structure_match_tier="UNIQUE",
            reasonable_candidate_count=1,
            candidate_exposures=(
                o03.CandidateExposureSpec(
                    name="BULL_CALL_SPREAD", fwd_dollar_delta=60_000.0, direction_regime="INTERVAL_BUY", leg_signs=(1, -1)
                ),
            ),
            quote_time="2026-12-28T14:30:00Z",
            quote_delay_ms=100.0,
        )
        pipe = o03.run_o03_flow_pipeline([t1, t2])
        _, o2 = pipe.ticket_outputs
        self.assertTrue(o2.causal_cluster.is_partial_duplicate)
        self.assertEqual(o2.notional.dedup_leg_quantities, (0, 10))
        self.assertAlmostEqual(o2.notional.dedup_gross_leg_notional, 2_000.0, places=4)
        self.assertEqual(o2.physical_exposure.source, "LEG_RECOMPUTED_DEDUP")
        self.assertEqual(o2.physical_exposure.allcand_physical_dollar_delta_interval, (-20_000.0, 20_000.0))
        self.assertEqual(o2.true_flow.directional_delta_flow_interval, (-20_000.0, -20_000.0))
        self.assertEqual(o2.true_flow.new_risk_flow_interval, (-20_000.0, -20_000.0))
        self.assertEqual(pipe.overall.complete_total_directional_flow_interval, (60_000.0, 60_000.0))
        self.assertAlmostEqual(pipe.overall.dedup_gross_notional_sum, 22_000.0, places=4)

        # 若部分重复时缺少单腿 unit_dollar_delta：严禁按成交金额折算，必须置 None + 原因码
        t2_no_greeks = o03.O03TicketInput(
            ticket_id="CE3_T2_NO_LEG_GREEKS",
            symbol="NVDA",
            trade_date="2026-12-28",
            timestamp_ms=36_000_020.0,
            legs=(
                o03.FlowLegSpec(contract="NVDA270115C00100000", qty=10, price=20.0, print_id="P1"),
                o03.FlowLegSpec(contract="NVDA270115C00130000", qty=10, price=2.0, print_id="P2"),
            ),
            v23_structure_match_tier="UNIQUE",
            reasonable_candidate_count=1,
            candidate_exposures=t2.candidate_exposures,
            quote_time="2026-12-28T14:30:00Z",
            quote_delay_ms=100.0,
        )
        pipe_ng = o03.run_o03_flow_pipeline([t1, t2_no_greeks])
        o2_ng = pipe_ng.ticket_outputs[1]
        self.assertIsNone(o2_ng.physical_exposure.allcand_physical_dollar_delta_interval)
        self.assertIsNone(o2_ng.true_flow.directional_delta_flow_interval)
        self.assertIn(o03.O03ReasonCode.PARTIAL_DEDUP_LEG_RECOMPUTE_UNAVAILABLE, o2_ng.all_reason_codes)

    def test_07_ce4_incomplete_candidate_details_forbids_fake_envelope(self) -> None:
        """整改 4 反例：全候选明细残缺（observed < expected 或含 None 或 count=0）绝不输出虚假完整包络。"""
        t_partial = o03.O03TicketInput(
            ticket_id="CE4_PARTIAL_CAND",
            symbol="TSLA",
            trade_date="2026-12-28",
            timestamp_ms=36_000_000.0,
            v23_structure_match_tier="MULTI_CANDIDATE",
            reasonable_candidate_count=3,
            candidate_exposures=(
                o03.CandidateExposureSpec(name="C1", fwd_dollar_delta=10_000.0, direction_regime="INTERVAL_BUY"),
                o03.CandidateExposureSpec(name="C2", fwd_dollar_delta=25_000.0, direction_regime="INTERVAL_BUY"),
            ),
            quote_time="2026-12-28T14:30:00Z",
            quote_delay_ms=100.0,
        )
        out = o03.evaluate_o03_ticket(t_partial)
        self.assertEqual(out.physical_exposure.completeness_status, o03.CompletenessStatus.INCOMPLETE)
        self.assertEqual(out.physical_exposure.expected_candidate_count, 3)
        self.assertEqual(out.physical_exposure.observed_candidate_count, 2)
        self.assertFalse(out.physical_exposure.is_delta_bounded)
        self.assertIsNone(out.physical_exposure.allcand_physical_dollar_delta_interval)
        self.assertIsNone(out.true_flow.directional_delta_flow_interval)
        self.assertEqual(out.physical_exposure.partial_observed_candidate_subset_delta_interval, (-25_000.0, 25_000.0))
        self.assertIn(o03.O03ReasonCode.INCOMPLETE_CANDIDATE_ENVELOPE, out.all_reason_codes)

        # Reasonable_Candidate_Count == 0（未识别结构）也必须保持 INCOMPLETE，不可被截断为 1
        t_zero = o03.adapt_o02_o04_to_o03(
            {
                "Ticket_ID": "CE4_ZERO",
                "Symbol": "TSLA",
                "Date": "2026-12-28",
                "V23_Structure_Match_Tier": "UNMATCHED",
                "Reasonable_Candidate_Count": 0,
                "Fwd_Dollar_Delta": 50_000.0,
            },
            quote_time="2026-12-28T14:30:00Z",
            quote_delay_ms=100.0,
        )
        self.assertEqual(t_zero.reasonable_candidate_count, 0)
        out_z = o03.evaluate_o03_ticket(t_zero)
        self.assertIsNone(out_z.physical_exposure.allcand_physical_dollar_delta_interval)
        self.assertIn(o03.O03ReasonCode.INCOMPLETE_CANDIDATE_ENVELOPE, out_z.all_reason_codes)

    def test_08_ce5_aggregate_separates_partial_sum_and_unknown_complete_total(self) -> None:
        """整改 5 反例：存在 1 张缺失敞口票据时，分别输出已覆盖样本部分合计及完整总量未知状态。"""
        leg_ok = o03.FlowLegSpec(
            contract="SPY270115C00600000", qty=10, price=5.0, unit_dollar_delta=2_000.0,
            q_open_min=10, q_open_max=10, q_close_min=0, q_close_max=0,
        )
        t_ok1 = o03.O03TicketInput(
            ticket_id="CE5_OK1",
            symbol="SPY",
            trade_date="2026-12-28",
            timestamp_ms=36_000_000.0,
            legs=(leg_ok,),
            v23_structure_match_tier="UNIQUE",
            reasonable_candidate_count=1,
            candidate_exposures=(
                o03.CandidateExposureSpec(
                    name="C1", fwd_dollar_delta=20_000.0, direction_regime="INTERVAL_BUY", leg_signs=(1,)
                ),
            ),
            quote_time="2026-12-28T14:30:00Z",
            quote_delay_ms=100.0,
        )
        t_missing = o03.O03TicketInput(
            ticket_id="CE5_MISS",
            symbol="SPY",
            trade_date="2026-12-28",
            timestamp_ms=36_001_000.0,
            v23_structure_match_tier="MULTI_CANDIDATE",
            reasonable_candidate_count=2,
            ref_fwd_dollar_delta=99_000.0,
            quote_time="2026-12-28T14:30:01Z",
            quote_delay_ms=100.0,
        )
        pipe = o03.run_o03_flow_pipeline([t_ok1, t_missing])
        agg = pipe.overall
        self.assertEqual(agg.covered_ticket_count, 1)
        self.assertEqual(agg.missing_exposure_count, 1)
        self.assertEqual(agg.covered_sample_partial_physical_exposure_sum, (-20_000.0, 20_000.0))
        self.assertEqual(agg.covered_sample_partial_directional_flow_sum, (20_000.0, 20_000.0))
        self.assertEqual(agg.covered_sample_partial_new_risk_flow_sum, (20_000.0, 20_000.0))
        self.assertEqual(agg.complete_total_status, o03.CompletenessStatus.UNKNOWN_INCOMPLETE_COVERAGE)
        self.assertIsNone(agg.complete_total_physical_exposure_interval)
        self.assertIsNone(agg.complete_total_directional_flow_interval)
        self.assertIsNone(agg.complete_total_new_risk_flow_interval)
        self.assertIn(o03.O03ReasonCode.COMPLETE_TOTAL_UNKNOWN_DUE_TO_MISSING, agg.reason_codes)

        pipe_full = o03.run_o03_flow_pipeline([t_ok1])
        self.assertEqual(pipe_full.overall.complete_total_status, o03.CompletenessStatus.COMPLETE)
        self.assertEqual(pipe_full.overall.complete_total_directional_flow_interval, (20_000.0, 20_000.0))

    def test_09_ce6_calendar_quote_coverage_cross_day_print_scope_and_causal_cluster(self) -> None:
        """整改 6 反例：交易日、逐腿报价覆盖率、跨日时间戳隔离、Print ID 作用域、100ms 因果聚类。"""
        t_holiday = o03.O03TicketInput(
            ticket_id="CE6_HOLIDAY",
            symbol="SPY",
            trade_date="2026-12-25",
            timestamp_ms=36_000_000.0,
            v23_structure_match_tier="UNIQUE",
            reasonable_candidate_count=1,
            ref_fwd_dollar_delta=10_000.0,
            quote_time="2026-12-25T14:30:00Z",
            quote_delay_ms=100.0,
        )
        out_h = o03.evaluate_o03_ticket(t_holiday)
        self.assertFalse(out_h.is_valid_trading_day)
        self.assertIn(o03.O03ReasonCode.NON_TRADING_DAY_OBSERVATION, out_h.all_reason_codes)

        # 逐腿报价覆盖率：2 腿仅 1 腿有报价（50% 覆盖）-> 强制门控阻断方向
        t_part_q = o03.O03TicketInput(
            ticket_id="CE6_PART_QUOTE",
            symbol="SPY",
            trade_date="2026-12-28",
            timestamp_ms=36_000_000.0,
            legs=(
                o03.FlowLegSpec(
                    contract="SPY270115C00600000", qty=10, price=5.0, unit_dollar_delta=2000.0,
                    quote_time="2026-12-28T14:30:00Z", quote_delay_ms=100.0,
                ),
                o03.FlowLegSpec(
                    contract="SPY270115C00610000", qty=10, price=2.0, unit_dollar_delta=1000.0,
                    quote_time=None, quote_delay_ms=None,
                ),
            ),
            v23_structure_match_tier="UNIQUE",
            reasonable_candidate_count=1,
            candidate_exposures=(
                o03.CandidateExposureSpec(
                    name="VS", fwd_dollar_delta=10_000.0, direction_regime="INTERVAL_BUY", leg_signs=(1, -1)
                ),
            ),
        )
        out_pq = o03.evaluate_o03_ticket(t_part_q)
        self.assertAlmostEqual(out_pq.quote_coverage.quote_coverage_ratio, 0.5, places=6)
        self.assertFalse(out_pq.quote_coverage.is_fully_covered_and_valid)
        self.assertEqual(out_pq.true_flow.direction_regime, o03.FlowDirectionRegime.UNCERTAIN_QUOTE_GATED)
        self.assertEqual(out_pq.true_flow.directional_delta_flow_interval, (-10_000.0, 10_000.0))
        self.assertIn(o03.O03ReasonCode.QUOTE_COVERAGE_INCOMPLETE, out_pq.all_reason_codes)

        def _mk_tick(tid: str, dt: str, ts: float, contract: str, pid: str) -> o03.O03TicketInput:
            return o03.O03TicketInput(
                ticket_id=tid,
                symbol="SPY",
                trade_date=dt,
                timestamp_ms=ts,
                legs=(
                    o03.FlowLegSpec(
                        contract=contract, qty=10, price=5.0, unit_dollar_delta=2000.0, print_id=pid
                    ),
                ),
                v23_structure_match_tier="UNIQUE",
                reasonable_candidate_count=1,
                candidate_exposures=(
                    o03.CandidateExposureSpec(
                        name="SC", fwd_dollar_delta=20_000.0, direction_regime="INTERVAL_BUY", leg_signs=(1,)
                    ),
                ),
                quote_time=f"{dt}T14:30:00Z",
                quote_delay_ms=100.0,
            )

        t_d1 = _mk_tick("D1_A", "2026-12-28", 34_200_000.0, "SPY270115C00600000", "P100")
        t_d1_other_c = _mk_tick("D1_B", "2026-12-28", 34_200_030.0, "SPY270115C00610000", "P100")
        t_d1_cluster = _mk_tick("D1_C", "2026-12-28", 34_200_080.0, "SPY270115C00600000", "P101")
        t_d1_split = _mk_tick("D1_D", "2026-12-28", 34_200_181.0, "SPY270115C00600000", "P102")
        t_d2_same_pid = _mk_tick("D2_A", "2026-12-29", 34_200_050.0, "SPY270115C00600000", "P100")

        pipe = o03.run_o03_flow_pipeline([t_d1, t_d1_other_c, t_d1_cluster, t_d1_split, t_d2_same_pid])
        o_d1, o_d1_oc, o_d1_cl, o_d1_sp, o_d2 = pipe.ticket_outputs
        self.assertFalse(o_d1_oc.causal_cluster.is_duplicate_excluded)
        self.assertFalse(o_d2.causal_cluster.is_duplicate_excluded)
        self.assertNotEqual(o_d2.causal_cluster.cluster_id, o_d1.causal_cluster.cluster_id)
        self.assertEqual(o_d2.causal_cluster.cluster_member_index, 1)
        self.assertEqual(o_d1_cl.causal_cluster.cluster_id, o_d1.causal_cluster.cluster_id)
        self.assertEqual(o_d1_cl.causal_cluster.cluster_member_index, 2)
        # 101ms 后开启新簇
        self.assertNotEqual(o_d1_sp.causal_cluster.cluster_id, o_d1.causal_cluster.cluster_id)
        self.assertEqual(o_d1_sp.causal_cluster.cluster_member_index, 1)

        # 严格因果不变性：追加未来成交不影响任何历史输出
        t_future = _mk_tick("D1_FUT", "2026-12-28", 34_200_220.0, "SPY270115C00600000", "P103")
        pipe_fut = o03.run_o03_flow_pipeline([t_d1, t_d1_other_c, t_d1_cluster, t_d1_split, t_d2_same_pid, t_future])
        for i in range(5):
            self.assertEqual(pipe_fut.ticket_outputs[i], pipe.ticket_outputs[i])

    def test_10_ce6_multiday_persistence_calendar_holiday_and_gap_reset(self) -> None:
        """多日持续性：12/24->12/28 相邻交易日续接；非交易日与缺失交易日强制断链；不宣称确认机构身份。"""
        obs = [
            o03.DailyFlowObservation("2026-12-24", (100_000.0, 120_000.0), quote_valid_ratio=1.0),
            o03.DailyFlowObservation("2026-12-28", (80_000.0, 90_000.0), quote_valid_ratio=1.0),
            o03.DailyFlowObservation("2026-12-30", (50_000.0, 60_000.0), quote_valid_ratio=1.0),
        ]
        res = o03.track_multiday_flow_persistence("TSLA", obs)
        self.assertFalse(res.institutional_identity_confirmed)
        self.assertEqual(res.states[0].signed_persistence_streak, 1)
        self.assertEqual(res.states[1].trading_day_gap_from_prev, 1)
        self.assertFalse(res.states[1].gap_reset)
        self.assertEqual(res.states[1].signed_persistence_streak, 2)
        self.assertEqual(res.states[2].trading_day_gap_from_prev, 2)
        self.assertTrue(res.states[2].gap_reset)
        self.assertEqual(res.states[2].signed_persistence_streak, 1)
        self.assertIn(o03.O03ReasonCode.TRADING_DAY_GAP, res.states[2].reason_codes)

        # 非交易日（12/25 圣诞）观测强制断链
        obs_hol = [
            o03.DailyFlowObservation("2026-12-24", (100_000.0, 120_000.0), quote_valid_ratio=1.0),
            o03.DailyFlowObservation("2026-12-25", (90_000.0, 100_000.0), quote_valid_ratio=1.0),
        ]
        res_hol = o03.track_multiday_flow_persistence("TSLA", obs_hol)
        self.assertFalse(res_hol.states[1].is_valid_trading_day)
        self.assertEqual(res_hol.states[1].signed_persistence_streak, 0)
        self.assertIn(o03.O03ReasonCode.NON_TRADING_DAY_OBSERVATION, res_hol.states[1].reason_codes)

    def test_11_ce7_real_end_to_end_o02_and_o04_integration(self) -> None:
        """整改 7 真实端到端集成：直接调用已封存 O02 V2.3.1 与已封存 O04 V1.1（含 adapt_v231_record）接入 O03。"""
        spot = 100.0
        spread_legs = [
            {
                "symbol": "XYZ270115C00100000", "right": "C", "strike": 100.0, "exp": "2027-01-15",
                "size": 10, "price": 5.10, "bid": 4.80, "ask": 5.20, "codes": {"I"}, "hows": {"ELECTRONIC"},
            },
            {
                "symbol": "XYZ270115C00110000", "right": "C", "strike": 110.0, "exp": "2027-01-15",
                "size": 10, "price": 2.00, "bid": 1.90, "ask": 2.20, "codes": {"I"}, "hows": {"ELECTRONIC"},
            },
        ]
        greeks_cache: dict = {}
        cand_a = v231.evaluate_candidate_direction_and_exposure(
            legs=spread_legs, signed_qtys=[10, -10], sym="XYZ", spot=spot,
            dt_str="2026-12-28", tm="10:30:00.000", quote_blocked=False,
            q_flags=[], match_tier="MULTI_CANDIDATE", all_codes={"I"}, all_hows={"ELECTRONIC"},
            cluster_size=1, cluster_mean_at=None, iv_change=0.01, greeks_cache=greeks_cache,
        )
        cand_b = v231.evaluate_candidate_direction_and_exposure(
            legs=spread_legs, signed_qtys=[10, 10], sym="XYZ", spot=spot,
            dt_str="2026-12-28", tm="10:30:00.000", quote_blocked=False,
            q_flags=[], match_tier="MULTI_CANDIDATE", all_codes={"I"}, all_hows={"ELECTRONIC"},
            cluster_size=1, cluster_mean_at=None, iv_change=0.01, greeks_cache=greeks_cache,
        )
        cand_results = {"BULL_CALL_SPREAD": cand_a, "LONG_CALL_PAIR": cand_b}
        consensus = v231.consensus_candidate_regime([c["direction_regime"] for c in cand_results.values()])
        allcand_env = v231.all_candidate_exposure_envelope(list(cand_results.values()))
        self.assertIsNotNone(allcand_env)
        self.assertIn(cand_a["direction_regime"], o03.O02_DIRECTION_REGIMES)
        self.assertIn(cand_b["direction_regime"], o03.O02_DIRECTION_REGIMES)
        self.assertIn(consensus, o03.O02_DIRECTION_REGIMES)

        v231_rec = {
            "Ticket_ID": "REAL_O02_O04_INT",
            "Date": "2026-12-28",
            "Time": "10:30:00.000",
            "Symbol": "XYZ",
            "Notional": 7100.0,
            "Spot": spot,
            "V23_Structure_Match_Tier": "MULTI_CANDIDATE",
            "V23_Structure": "CALL_SPREAD",
            "V23_Candidate_Structures": "BULL_CALL_SPREAD|LONG_CALL_PAIR",
            "V23_Direction_Regime": consensus,
            "Calibration_Status": "UNCALIBRATED",
            "Reasonable_Candidate_Count": len(cand_results),
            "Candidate_Regime_Consensus": consensus,
            "Candidate_Regimes": "|".join(c["direction_regime"] for c in cand_results.values()),
            "AllCand_Dollar_Delta_Min": allcand_env["envelope_dollar_delta_min"],
            "AllCand_Dollar_Delta_Max": allcand_env["envelope_dollar_delta_max"],
            "AllCand_Expected_Dollar_Delta_Min": allcand_env["expected_dollar_delta_min"],
            "AllCand_Expected_Dollar_Delta_Max": allcand_env["expected_dollar_delta_max"],
            "AllCand_Exposure_Candidate_Count": allcand_env["candidate_count"],
        }

        # 真实调用已封存 O04 V1.1 的 adapt_v231_record + run_o04_ticket_analysis
        trade_legs = [
            {
                "contract": "XYZ270115C00100000", "expiry": "2027-01-15", "strike": 100.0, "right": "C",
                "ticket_qty": 10, "volume": 10, "quote_time": "2026-12-28T15:30:00Z", "quote_delay_ms": 150.0,
            },
            {
                "contract": "XYZ270115C00110000", "expiry": "2027-01-15", "strike": 110.0, "right": "C",
                "ticket_qty": 10, "volume": 10, "quote_time": "2026-12-28T15:30:00Z", "quote_delay_ms": 150.0,
            },
        ]
        oi_hist = [
            {"OI日期": "2026-12-24", "合约": "XYZ270115C00100000", "OI": 0},
            {"OI日期": "2026-12-28", "合约": "XYZ270115C00100000", "OI": 10},
            {"OI日期": "2026-12-24", "合约": "XYZ270115C00110000", "OI": 0},
            {"OI日期": "2026-12-28", "合约": "XYZ270115C00110000", "OI": 10},
        ]
        o04_in = o04.adapt_v231_record(v231_rec, trade_legs, oi_history_rows=oi_hist)
        o04_out = o04.run_o04_ticket_analysis(o04_in)
        self.assertEqual(o04_out.oi_status, o04.OIStatus.OI_RECONCILED)

        g_l1 = v231.v21.compute_combo_greeks([spread_legs[0]], [1], "XYZ", spot, "2026-12-28", "10:30:00.000", {})
        g_l2 = v231.v21.compute_combo_greeks([spread_legs[1]], [1], "XYZ", spot, "2026-12-28", "10:30:00.000", {})
        self.assertIsNotNone(g_l1)
        self.assertIsNotNone(g_l2)

        flow_legs = (
            o03.FlowLegSpec(
                contract="XYZ270115C00100000", qty=10, price=5.10,
                unit_dollar_delta=float(g_l1["delta"]) * spot, print_id="R1",
            ),
            o03.FlowLegSpec(
                contract="XYZ270115C00110000", qty=10, price=2.00,
                unit_dollar_delta=float(g_l2["delta"]) * spot, print_id="R2",
            ),
        )
        t_in = o03.adapt_o02_o04_to_o03(
            v231_rec,
            o04_out,
            timestamp_ms=37_800_000.0,
            legs=flow_legs,
            o02_candidate_results=cand_results,
            quote_time="2026-12-28T15:30:00Z",
            quote_delay_ms=150.0,
        )
        pipe = o03.run_o03_flow_pipeline([t_in])
        out = pipe.ticket_outputs[0]

        self.assertEqual(out.production_weight, 0.0)
        self.assertEqual(out.physical_exposure.completeness_status, o03.CompletenessStatus.COMPLETE)
        self.assertEqual(out.physical_exposure.expected_candidate_count, 2)
        self.assertEqual(out.physical_exposure.observed_candidate_count, 2)
        self.assertIsNotNone(out.physical_exposure.allcand_physical_dollar_delta_interval)
        self.assertIsNotNone(out.uncalibrated_score_delta.expected_dollar_delta_interval)
        self.assertIsNotNone(out.true_flow.directional_delta_flow_interval)
        self.assertIsNotNone(out.true_flow.new_risk_flow_interval)
        self.assertEqual(out.true_flow.unwind_flow_interval, (0.0, 0.0))
        self.assertEqual(pipe.overall.complete_total_status, o03.CompletenessStatus.COMPLETE)

    def test_12_full_duplicate_exclusion_and_notional_conservation(self) -> None:
        """完整重复成交被因果排除，严格满足 dedup_gross_notional_sum <= raw_gross_notional_sum。"""
        leg = o03.FlowLegSpec(
            contract="TSLA270115C00300000", qty=10, price=10.0, unit_dollar_delta=5000.0, print_id="DUP1",
            q_open_min=10, q_open_max=10, q_close_min=0, q_close_max=0,
        )
        t1 = o03.O03TicketInput(
            ticket_id="D_1", symbol="TSLA", trade_date="2026-12-28", timestamp_ms=36_000_000.0,
            legs=(leg,), v23_structure_match_tier="UNIQUE", reasonable_candidate_count=1,
            candidate_exposures=(
                o03.CandidateExposureSpec(name="C1", fwd_dollar_delta=50_000.0, direction_regime="INTERVAL_BUY", leg_signs=(1,)),
            ),
            quote_time="2026-12-28T14:30:00Z", quote_delay_ms=100.0,
        )
        t2 = o03.O03TicketInput(
            ticket_id="D_2", symbol="TSLA", trade_date="2026-12-28", timestamp_ms=36_000_010.0,
            legs=(leg,), v23_structure_match_tier="UNIQUE", reasonable_candidate_count=1,
            candidate_exposures=(
                o03.CandidateExposureSpec(name="C1", fwd_dollar_delta=50_000.0, direction_regime="INTERVAL_BUY", leg_signs=(1,)),
            ),
            quote_time="2026-12-28T14:30:00Z", quote_delay_ms=100.0,
        )
        pipe = o03.run_o03_flow_pipeline([t1, t2])
        self.assertEqual(pipe.overall.duplicate_excluded_count, 1)
        self.assertAlmostEqual(pipe.overall.raw_gross_notional_sum, 20_000.0, places=4)
        self.assertAlmostEqual(pipe.overall.dedup_gross_notional_sum, 10_000.0, places=4)
        self.assertEqual(pipe.overall.complete_total_directional_flow_interval, (50_000.0, 50_000.0))


if __name__ == "__main__":
    unittest.main()
