"""SQRC-OIE O03 期权资金流数学模块合成测试与反例证明（纯标准库 unittest）。"""
from __future__ import annotations

import unittest

from research.o03_option_flow import (
    CALIBRATION_STATUS,
    ENTITY_IDENTITY_STATUS,
    PRODUCTION_WEIGHT,
    CandidateExposureSpec,
    DailyFlowObservation,
    FlowDirectionRegime,
    FlowIdentifiabilityTier,
    FlowLegSpec,
    Interval,
    O03ReasonCode,
    O03TicketInput,
    OpenCloseFlowCategory,
    adapt_o02_o04_to_o03,
    aggregate_o03_flow,
    evaluate_o03_ticket,
    interval_add,
    interval_hull,
    interval_mul,
    interval_neg,
    interval_scale,
    run_o03_flow_pipeline,
    track_multiday_flow_persistence,
)
from research.o04_oi_behavior import (
    OIStatus,
    adapt_v231_record,
    run_o04_ticket_analysis,
)


class TestO03OptionFlowMath(unittest.TestCase):
    """覆盖四维分离、全候选包络、报价门控、反转对称性、因果不变性、去重守恒、多日持续性与 O02/O04 只读衔接。"""

    def test_01_research_discipline_constants(self) -> None:
        self.assertEqual(PRODUCTION_WEIGHT, 0.0)
        self.assertEqual(CALIBRATION_STATUS, "UNCALIBRATED")
        self.assertEqual(ENTITY_IDENTITY_STATUS, "HYPOTHETICAL_UNVERIFIED_AGGREGATE_FLOW")

    def test_02_interval_arithmetic_exactness(self) -> None:
        a = Interval(-2.0, 3.0)
        b = Interval(4.0, 5.0)
        self.assertEqual(interval_neg(a), Interval(-3.0, 2.0))
        self.assertEqual(interval_add(a, b), Interval(2.0, 8.0))
        self.assertEqual(interval_scale(a, -2.0), Interval(-6.0, 4.0))
        self.assertEqual(interval_mul(a, b), Interval(-10.0, 15.0))
        self.assertEqual(interval_hull([Interval(-5.0, -1.0), Interval(2.0, 7.0)]), Interval(-5.0, 7.0))
        with self.assertRaises(ValueError):
            Interval(5.0, 1.0)
        with self.assertRaises(ValueError):
            Interval(float("nan"), 1.0)

    def test_03_four_quantity_separation_spread_notional_vs_delta(self) -> None:
        """高毛成交金额牛市价差 vs 低净权利金 vs 有限净 Delta 敞口，严格四维分离。"""
        # 1,000 张垂直价差：买 100C @ $10（毛额 $1,000,000），卖 105C @ $8（毛额 $800,000）
        # 毛成交金额 = $1,800,000；净组合权利金 = $200,000；净 Dollar Delta 仅 +$50,000
        legs = (
            FlowLegSpec("TSLA270115C00100000", qty=1000, price=10.0, ref_sign=+1, print_id="P1"),
            FlowLegSpec("TSLA270115C00105000", qty=1000, price=8.0, ref_sign=-1, print_id="P2"),
        )
        cand = CandidateExposureSpec(
            candidate_id="BULL_CALL_SPREAD",
            fwd_dollar_delta=50_000.0,
            buy_score_low=0.80,
            buy_score_high=0.90,
            fwd_gamma=120.0,
            fwd_vega=300.0,
            leg_signs=(+1, -1),
            direction_regime="BUY_STRICT",
        )
        t = O03TicketInput(
            ticket_id="T_SPREAD",
            symbol="TSLA",
            trade_date="2026-12-24",
            timestamp_ms=1000.0,
            legs=legs,
            v23_structure_match_tier="UNIQUE",
            v23_structure="VERTICAL_SPREAD",
            reasonable_candidate_count=1,
            candidate_exposures=(cand,),
            quote_time="2026-12-24T14:30:00Z",
            quote_delay_ms=120.0,
            open_ratio_min_override=1.0,
            open_ratio_max_override=1.0,
            oi_status_override=OIStatus.OI_RECONCILED,
        )
        out = evaluate_o03_ticket(t)
        # 维度 1：毛成交金额 = $1.8M，净组合权利金 = $200k
        self.assertAlmostEqual(out.notional.raw_gross_leg_notional, 1_800_000.0)
        self.assertAlmostEqual(out.notional.net_combo_premium_ref or 0.0, 200_000.0)
        # 维度 2：全候选风险敞口包络 = [-50k, +50k]
        self.assertEqual(out.exposure.allcand_dollar_delta_interval, (-50_000.0, 50_000.0))
        # 维度 3：开平仓 = NEW_RISK_FLOW
        self.assertEqual(out.open_close.category, OpenCloseFlowCategory.NEW_RISK_FLOW)
        # 维度 4：真实资金流区间 = [2*0.8-1, 2*0.9-1] * 50,000 = [30,000, 40,000]，远小于 $1.8M 毛额
        self.assertIsNotNone(out.true_flow.directional_delta_flow_interval)
        lo, hi = out.true_flow.directional_delta_flow_interval  # type: ignore[misc]
        self.assertAlmostEqual(lo, 30_000.0)
        self.assertAlmostEqual(hi, 40_000.0)
        self.assertLess(hi, out.notional.raw_gross_leg_notional * 0.05)
        self.assertEqual(out.true_flow.direction_regime, FlowDirectionRegime.STRICT_POSITIVE_FLOW)
        self.assertEqual(out.overall_identifiability, FlowIdentifiabilityTier.IDENTIFIABLE_BOUND)

    def test_04_four_quantity_separation_open_vs_pure_close_unwind(self) -> None:
        """纯平仓单（O04 证明 open_ratio=[0,0]）不得计入新风险资金流，PENDING_OI 必须包含 0。"""
        base_kwargs = dict(
            ticket_id="T_OC",
            symbol="SPY",
            trade_date="2026-12-24",
            timestamp_ms=2000.0,
            legs=(FlowLegSpec("SPY270115C00600000", qty=500, price=5.0, ref_sign=+1),),
            v23_structure_match_tier="UNIQUE",
            reasonable_candidate_count=1,
            candidate_exposures=(
                CandidateExposureSpec(
                    candidate_id="SINGLE_CALL",
                    fwd_dollar_delta=100_000.0,
                    buy_score_low=0.80,
                    buy_score_high=0.90,
                    leg_signs=(+1,),
                ),
            ),
            quote_time="2026-12-24T14:35:00Z",
            quote_delay_ms=50.0,
        )
        # 纯平仓：新风险流必须为 (0, 0)，去风险流为 (60k, 80k)
        out_close = evaluate_o03_ticket(
            O03TicketInput(
                **base_kwargs,
                open_ratio_min_override=0.0,
                open_ratio_max_override=0.0,
                oi_status_override=OIStatus.OI_RECONCILED,
            )
        )
        self.assertEqual(out_close.open_close.category, OpenCloseFlowCategory.RISK_REDUCTION_UNWIND)
        self.assertEqual(out_close.true_flow.new_risk_flow_interval, (0.0, 0.0))
        self.assertAlmostEqual(out_close.true_flow.unwind_flow_interval[0], 60_000.0)  # type: ignore[index]
        self.assertAlmostEqual(out_close.true_flow.unwind_flow_interval[1], 80_000.0)  # type: ignore[index]
        self.assertIn(O03ReasonCode.PURE_CLOSE_UNWIND_EXCLUDED_FROM_NEW_RISK, out_close.all_reason_codes)

        # PENDING_OI（[0, 1]）：新风险流区间必须退化包含 0 -> [0, 80k]
        out_pending = evaluate_o03_ticket(
            O03TicketInput(
                **base_kwargs,
                open_ratio_min_override=0.0,
                open_ratio_max_override=1.0,
                oi_status_override=OIStatus.PENDING_OI,
            )
        )
        self.assertEqual(out_pending.open_close.category, OpenCloseFlowCategory.UNIDENTIFIED_OPEN_CLOSE_FLOW)
        self.assertAlmostEqual(out_pending.true_flow.new_risk_flow_interval[0], 0.0)  # type: ignore[index]
        self.assertAlmostEqual(out_pending.true_flow.new_risk_flow_interval[1], 80_000.0)  # type: ignore[index]
        self.assertEqual(out_pending.overall_identifiability, FlowIdentifiabilityTier.PARTIALLY_IDENTIFIABLE)

    def test_05_no_reference_greek_fallback_counterexample(self) -> None:
        """反例：多候选缺失 AllCand_Dollar_Delta_Min/Max 时，严禁用参考候选 Greeks 冒充，且聚合不视作 0。"""
        t_missing = O03TicketInput(
            ticket_id="T_MULTI_MISS",
            symbol="TSLA",
            trade_date="2026-12-24",
            timestamp_ms=3000.0,
            raw_notional_fallback=2_000_000.0,
            v23_structure_match_tier="MULTI_CANDIDATE",
            reasonable_candidate_count=3,
            allcand_dollar_delta_min=None,
            allcand_dollar_delta_max=None,
            ref_fwd_dollar_delta=500_000.0,  # 诱饵参考值：绝不可代用！
            ref_rev_dollar_delta=-500_000.0,
            ref_fwd_gamma=40.0,
            ref_fwd_vega=900.0,
            buy_score_low=0.85,
            buy_score_high=0.95,
            quote_time="2026-12-24T15:00:00Z",
            quote_delay_ms=100.0,
        )
        out = evaluate_o03_ticket(t_missing)
        self.assertFalse(out.exposure.is_delta_bounded)
        self.assertIsNone(out.exposure.allcand_dollar_delta_interval)
        self.assertIsNone(out.true_flow.directional_delta_flow_interval)
        self.assertEqual(out.true_flow.direction_regime, FlowDirectionRegime.UNCERTAIN_UNBOUNDED)
        self.assertEqual(out.overall_identifiability, FlowIdentifiabilityTier.NON_IDENTIFIABLE)
        self.assertIn(O03ReasonCode.ALL_CANDIDATE_ENVELOPE_MISSING, out.all_reason_codes)
        self.assertIn(O03ReasonCode.REFERENCE_GREEKS_NOT_SUBSTITUTED, out.all_reason_codes)

        # 与一张有界正流票据混合聚合：缺失票据必须计入 missing_exposure_count 且阻断严格正流断言
        t_good = O03TicketInput(
            ticket_id="T_GOOD",
            symbol="TSLA",
            trade_date="2026-12-24",
            timestamp_ms=3010.0,
            raw_notional_fallback=500_000.0,
            v23_structure_match_tier="UNIQUE",
            reasonable_candidate_count=1,
            allcand_dollar_delta_min=-100_000.0,
            allcand_dollar_delta_max=100_000.0,
            allcand_expected_dollar_delta_min=60_000.0,
            allcand_expected_dollar_delta_max=80_000.0,
            buy_score_low=0.80,
            buy_score_high=0.90,
            quote_time="2026-12-24T15:00:01Z",
            quote_delay_ms=80.0,
        )
        agg = aggregate_o03_flow([out, evaluate_o03_ticket(t_good)], symbol="TSLA")
        self.assertEqual(agg.bounded_exposure_count, 1)
        self.assertEqual(agg.missing_exposure_count, 1)
        self.assertTrue(agg.has_unbounded_missing_tickets)
        self.assertEqual(agg.direction_regime, FlowDirectionRegime.UNCERTAIN_UNBOUNDED)
        self.assertIn(O03ReasonCode.MISSING_EXPOSURE_EXCLUDED_FROM_SUM, agg.reason_codes)

    def test_06_unique_single_candidate_fallback_allowed(self) -> None:
        """严格 UNIQUE 且候选数为 1 时，单候选参考敞口等同于全候选敞口。"""
        t = O03TicketInput(
            ticket_id="T_UNIQ",
            symbol="SPX",
            trade_date="2026-12-24",
            timestamp_ms=4000.0,
            v23_structure_match_tier="UNIQUE",
            reasonable_candidate_count=1,
            ref_fwd_dollar_delta=200_000.0,
            buy_score_low=0.75,
            buy_score_high=0.85,
            quote_time="2026-12-24T15:10:00Z",
            quote_delay_ms=200.0,
        )
        out = evaluate_o03_ticket(t)
        self.assertTrue(out.exposure.is_delta_bounded)
        self.assertEqual(out.exposure.delta_envelope_source, "UNIQUE_SINGLE_CANDIDATE")
        self.assertEqual(out.exposure.allcand_dollar_delta_interval, (-200_000.0, 200_000.0))
        self.assertAlmostEqual(out.true_flow.directional_delta_flow_interval[0], 100_000.0)  # type: ignore[index]
        self.assertAlmostEqual(out.true_flow.directional_delta_flow_interval[1], 140_000.0)  # type: ignore[index]

    def test_07_quote_quality_gating_counterexample(self) -> None:
        """反例：报价延迟 > 1500ms 或缺失报价时间，必须强制门控方向资金流至 UNCERTAIN_QUOTE_GATED。"""
        for q_time, q_delay in [("2026-12-24T15:00:00Z", 2500.0), (None, None)]:
            t = O03TicketInput(
                ticket_id="T_STALE",
                symbol="TSLA",
                trade_date="2026-12-24",
                timestamp_ms=5000.0,
                v23_structure_match_tier="UNIQUE",
                reasonable_candidate_count=1,
                candidate_exposures=(
                    CandidateExposureSpec(
                        candidate_id="C1",
                        fwd_dollar_delta=120_000.0,
                        buy_score_low=0.90,
                        buy_score_high=0.99,
                    ),
                ),
                quote_time=q_time,
                quote_delay_ms=q_delay,
            )
            out = evaluate_o03_ticket(t)
            self.assertFalse(out.quote_quality.is_valid)
            self.assertEqual(out.true_flow.direction_regime, FlowDirectionRegime.UNCERTAIN_QUOTE_GATED)
            self.assertEqual(out.overall_identifiability, FlowIdentifiabilityTier.NON_IDENTIFIABLE)
            self.assertEqual(out.true_flow.directional_delta_flow_interval, (-120_000.0, 120_000.0))
            self.assertIn(O03ReasonCode.QUOTE_TS_STALE_OR_MISSING, out.all_reason_codes)

    def test_08_reversal_symmetry_and_relabeling_invariance(self) -> None:
        """数学对称性证明：方向反转映射 [a, b] -> [-b, -a]；候选正反重标物理资金流严格不变。"""
        legs = (
            FlowLegSpec("SPY270115C00600000", qty=100, price=12.0, ref_sign=+1),
            FlowLegSpec("SPY270115C00610000", qty=100, price=7.0, ref_sign=-1),
        )
        c_orig = CandidateExposureSpec(
            candidate_id="C",
            fwd_dollar_delta=80_000.0,
            buy_score_low=0.70,
            buy_score_high=0.85,
            leg_signs=(+1, -1),
        )
        # 1) 实际交易方向反转（固定合约朝向，买/卖互换：p -> 1-p）
        c_trade_reversed = CandidateExposureSpec(
            candidate_id="C",
            fwd_dollar_delta=80_000.0,
            buy_score_low=1.0 - 0.85,
            buy_score_high=1.0 - 0.70,
            leg_signs=(+1, -1),
        )
        # 2) 仅重标候选正反朝向（fwd -> -fwd, signs -> -signs, p -> 1-p）：物理交易不变
        c_relabeled = CandidateExposureSpec(
            candidate_id="C_REL",
            fwd_dollar_delta=-80_000.0,
            buy_score_low=1.0 - 0.85,
            buy_score_high=1.0 - 0.70,
            leg_signs=(-1, +1),
        )

        def run_one(c: CandidateExposureSpec) -> tuple[float, tuple[float, float], tuple[float, float]]:
            out = evaluate_o03_ticket(
                O03TicketInput(
                    ticket_id="T_SYM",
                    symbol="SPY",
                    trade_date="2026-12-24",
                    timestamp_ms=6000.0,
                    legs=legs,
                    v23_structure_match_tier="UNIQUE",
                    reasonable_candidate_count=1,
                    candidate_exposures=(c,),
                    quote_time="2026-12-24T15:00:00Z",
                    quote_delay_ms=10.0,
                )
            )
            return (
                out.notional.raw_gross_leg_notional,
                out.true_flow.directional_delta_flow_interval,  # type: ignore[return-value]
                out.true_flow.net_premium_cashflow_interval,  # type: ignore[return-value]
            )

        g0, f0, p0 = run_one(c_orig)
        g_rev, f_rev, p_rev = run_one(c_trade_reversed)
        g_rel, f_rel, p_rel = run_one(c_relabeled)

        # 毛成交金额在所有变换下严格不变
        self.assertAlmostEqual(g0, g_rev)
        self.assertAlmostEqual(g0, g_rel)
        # 交易方向反转：[a, b] -> [-b, -a]
        self.assertAlmostEqual(f_rev[0], -f0[1])
        self.assertAlmostEqual(f_rev[1], -f0[0])
        self.assertAlmostEqual(p_rev[0], -p0[1])
        self.assertAlmostEqual(p_rev[1], -p0[0])
        # 候选重标：物理资金流与净权利金现金流严格不变
        self.assertAlmostEqual(f_rel[0], f0[0])
        self.assertAlmostEqual(f_rel[1], f0[1])
        self.assertAlmostEqual(p_rel[0], p0[0])
        self.assertAlmostEqual(p_rel[1], p0[1])

    def test_09_multi_candidate_disagreement_crosses_zero(self) -> None:
        """多候选方向分歧时，真实资金流凸包必须跨零并标记 MULTI_CANDIDATE_DISAGREEMENT。"""
        t = O03TicketInput(
            ticket_id="T_DISAGREE",
            symbol="TSLA",
            trade_date="2026-12-24",
            timestamp_ms=7000.0,
            v23_structure_match_tier="MULTI_CANDIDATE",
            reasonable_candidate_count=2,
            candidate_exposures=(
                CandidateExposureSpec("C1", fwd_dollar_delta=100_000.0, buy_score_low=0.80, buy_score_high=0.90),
                CandidateExposureSpec("C2", fwd_dollar_delta=-90_000.0, buy_score_low=0.80, buy_score_high=0.90),
            ),
            quote_time="2026-12-24T15:00:00Z",
            quote_delay_ms=20.0,
        )
        out = evaluate_o03_ticket(t)
        lo, hi = out.true_flow.directional_delta_flow_interval  # type: ignore[misc]
        self.assertLess(lo, 0.0)
        self.assertGreater(hi, 0.0)
        self.assertEqual(out.true_flow.direction_regime, FlowDirectionRegime.AMBIGUOUS_CROSSES_ZERO)
        self.assertIn(O03ReasonCode.MULTI_CANDIDATE_DISAGREEMENT, out.all_reason_codes)

    def test_10_causal_invariance_counterexample(self) -> None:
        """反例：追加或篡改未来 t+10ms..t+90ms 成交，绝不改变任何 <= t 时刻的 O03 输出。"""
        def make_ticket(tid: str, ts: float, pid: str, delta: float) -> O03TicketInput:
            return O03TicketInput(
                ticket_id=tid,
                symbol="TSLA",
                trade_date="2026-12-24",
                timestamp_ms=ts,
                legs=(FlowLegSpec("TSLA270115C00400000", qty=100, price=10.0, print_id=pid),),
                v23_structure_match_tier="UNIQUE",
                reasonable_candidate_count=1,
                candidate_exposures=(
                    CandidateExposureSpec("C", fwd_dollar_delta=delta, buy_score_low=0.75, buy_score_high=0.85),
                ),
                quote_time="2026-12-24T15:00:00Z",
                quote_delay_ms=30.0,
            )

        past = [
            make_ticket("T1", 1000.0, "P1", 50_000.0),
            make_ticket("T2", 1040.0, "P2", 50_000.0),
        ]
        future = [
            make_ticket("T3_FUT", 1060.0, "P3", -999_000.0),
            make_ticket("T4_FUT", 1090.0, "P4", 888_000.0),
            make_ticket("T5_FUT", 1250.0, "P5", 100_000.0),
        ]
        res_past_only = run_o03_flow_pipeline(past, cluster_window_ms=100.0)
        res_with_future = run_o03_flow_pipeline(past + future, cluster_window_ms=100.0)

        self.assertEqual(res_past_only.ticket_outputs[0].to_dict(), res_with_future.ticket_outputs[0].to_dict())
        self.assertEqual(res_past_only.ticket_outputs[1].to_dict(), res_with_future.ticket_outputs[1].to_dict())

    def test_11_exact_double_counting_prevention_and_conservation(self) -> None:
        """多腿票据与其成分单腿同时出现在流中时，单腿重复成交被严格剔除，满足金额守恒。"""
        combo = O03TicketInput(
            ticket_id="COMBO_1",
            symbol="SPY",
            trade_date="2026-12-24",
            timestamp_ms=1000.0,
            legs=(
                FlowLegSpec("SPY270115C00600000", qty=100, price=10.0, ref_sign=+1, print_id="PID_A"),
                FlowLegSpec("SPY270115C00610000", qty=100, price=6.0, ref_sign=-1, print_id="PID_B"),
            ),
            v23_structure_match_tier="UNIQUE",
            reasonable_candidate_count=1,
            candidate_exposures=(CandidateExposureSpec("C", fwd_dollar_delta=40_000.0, buy_score_low=0.8, buy_score_high=0.9),),
            quote_time="2026-12-24T15:00:00Z",
            quote_delay_ms=40.0,
        )
        dup_leg = O03TicketInput(
            ticket_id="SINGLE_DUP",
            symbol="SPY",
            trade_date="2026-12-24",
            timestamp_ms=1005.0,
            legs=(FlowLegSpec("SPY270115C00600000", qty=100, price=10.0, ref_sign=+1, print_id="PID_A"),),
            v23_structure_match_tier="UNIQUE",
            reasonable_candidate_count=1,
            candidate_exposures=(CandidateExposureSpec("C", fwd_dollar_delta=90_000.0, buy_score_low=0.8, buy_score_high=0.9),),
            quote_time="2026-12-24T15:00:00Z",
            quote_delay_ms=40.0,
        )
        res = run_o03_flow_pipeline([combo, dup_leg])
        self.assertFalse(res.ticket_outputs[0].causal_cluster.is_duplicate_excluded)
        self.assertTrue(res.ticket_outputs[1].causal_cluster.is_duplicate_excluded)
        self.assertEqual(res.ticket_outputs[1].true_flow.directional_delta_flow_interval, (0.0, 0.0))
        self.assertIn(O03ReasonCode.DUPLICATE_PRINT_EXCLUDED, res.ticket_outputs[1].all_reason_codes)

        # 守恒检验：去重毛金额 = 160,000（严格小于原始 260,000）
        self.assertAlmostEqual(res.overall.raw_gross_notional_sum, 260_000.0)
        self.assertAlmostEqual(res.overall.dedup_gross_notional_sum, 160_000.0)
        self.assertLessEqual(res.overall.dedup_gross_notional_sum, res.overall.raw_gross_notional_sum)
        self.assertEqual(res.overall.duplicate_excluded_count, 1)

    def test_12_partial_leg_overlap_dedup_conservation(self) -> None:
        """部分腿重叠时按未见腿金额精确折算权重，保持总去重毛金额守恒。"""
        leg1_first = O03TicketInput(
            ticket_id="L1",
            symbol="SPY",
            trade_date="2026-12-24",
            timestamp_ms=1000.0,
            legs=(FlowLegSpec("SPY270115C00600000", qty=100, price=10.0, print_id="PID_1"),),  # $100k
            v23_structure_match_tier="UNIQUE",
            reasonable_candidate_count=1,
            candidate_exposures=(CandidateExposureSpec("C", fwd_dollar_delta=60_000.0, buy_score_low=0.8, buy_score_high=0.9),),
            quote_time="2026-12-24T15:00:00Z",
            quote_delay_ms=20.0,
        )
        combo_second = O03TicketInput(
            ticket_id="C2",
            symbol="SPY",
            trade_date="2026-12-24",
            timestamp_ms=1010.0,
            legs=(
                FlowLegSpec("SPY270115C00600000", qty=100, price=10.0, print_id="PID_1"),  # 已见 $100k
                FlowLegSpec("SPY270115C00610000", qty=100, price=5.0, print_id="PID_2"),  # 未见 $50k
            ),
            v23_structure_match_tier="UNIQUE",
            reasonable_candidate_count=1,
            candidate_exposures=(CandidateExposureSpec("C", fwd_dollar_delta=30_000.0, buy_score_low=0.8, buy_score_high=0.9),),
            quote_time="2026-12-24T15:00:00Z",
            quote_delay_ms=20.0,
        )
        res = run_o03_flow_pipeline([leg1_first, combo_second])
        self.assertAlmostEqual(res.ticket_outputs[1].causal_cluster.dedup_weight, 50_000.0 / 150_000.0)
        self.assertIn(O03ReasonCode.PARTIAL_DUPLICATE_LEGS_EXCLUDED, res.ticket_outputs[1].all_reason_codes)
        # 守恒：100k + 50k = 150k（原毛额 250k）
        self.assertAlmostEqual(res.overall.dedup_gross_notional_sum, 150_000.0)

    def test_13_causal_split_order_clustering_window(self) -> None:
        """100ms 因果拆单聚类：窗内递增计数且不重复加总组合总流，超窗自动开启新簇。"""
        def child(tid: str, ts: float, pid: str) -> O03TicketInput:
            return O03TicketInput(
                ticket_id=tid,
                symbol="TSLA",
                trade_date="2026-12-24",
                timestamp_ms=ts,
                legs=(FlowLegSpec("TSLA270115C00400000", qty=50, price=10.0, print_id=pid),),  # $50k
                v23_structure_match_tier="UNIQUE",
                reasonable_candidate_count=1,
                candidate_exposures=(CandidateExposureSpec("C", fwd_dollar_delta=20_000.0, buy_score_low=0.75, buy_score_high=0.75),),
                quote_time="2026-12-24T15:00:00Z",
                quote_delay_ms=15.0,
            )

        res = run_o03_flow_pipeline(
            [child("C1", 1000.0, "P1"), child("C2", 1040.0, "P2"), child("C3", 1090.0, "P3"), child("C4", 1300.0, "P4")],
            cluster_window_ms=100.0,
        )
        c1, c2, c3, c4 = res.ticket_outputs
        self.assertEqual(c1.causal_cluster.causal_cluster_count_so_far, 1)
        self.assertEqual(c2.causal_cluster.causal_cluster_count_so_far, 2)
        self.assertEqual(c3.causal_cluster.causal_cluster_count_so_far, 3)
        self.assertEqual(c1.causal_cluster.cluster_id, c3.causal_cluster.cluster_id)
        self.assertAlmostEqual(c3.causal_cluster.causal_cluster_cum_gross_notional, 150_000.0)
        # C4 超出 100ms 窗，开启新簇 #2
        self.assertNotEqual(c4.causal_cluster.cluster_id, c3.causal_cluster.cluster_id)
        self.assertEqual(c4.causal_cluster.causal_cluster_count_so_far, 1)
        # 组合总流 = 4 笔独立子单之和（每笔 0.5 * 20k = 10k -> 总计 40k），绝不重复加总簇累计值
        self.assertAlmostEqual(res.overall.directional_delta_flow_interval_sum[0], 40_000.0)  # type: ignore[index]
        self.assertAlmostEqual(res.overall.directional_delta_flow_interval_sum[1], 40_000.0)  # type: ignore[index]

    def test_14_multiday_persistence_adjacent_and_holiday_alignment(self) -> None:
        """2026-12-23 -> 2026-12-24 -> 2026-12-28（跨圣诞节与周末）识别为连续相邻交易日，连击递进。"""
        obs = [
            DailyFlowObservation("2026-12-23", (10_000.0, 20_000.0)),
            DailyFlowObservation("2026-12-24", (15_000.0, 25_000.0)),
            DailyFlowObservation("2026-12-28", (5_000.0, 10_000.0)),
        ]
        res = track_multiday_flow_persistence("TSLA", obs)
        self.assertEqual(res.gap_reset_count, 0)
        self.assertEqual([s.trading_day_gap_from_prev for s in res.states], [None, 1, 1])
        self.assertEqual([s.signed_persistence_streak for s in res.states], [1, 2, 3])
        self.assertEqual(res.final_persistence_streak, 3)
        self.assertEqual(res.final_cumulative_flow_interval, (30_000.0, 55_000.0))
        self.assertFalse(res.institutional_identity_confirmed)
        self.assertEqual(res.entity_identity_status, ENTITY_IDENTITY_STATUS)
        self.assertIn(O03ReasonCode.SAME_ENTITY_UNVERIFIED, res.reason_codes)

    def test_15_multiday_persistence_gap_breaks_streak_counterexample(self) -> None:
        """反例：缺失中间交易日（12/22 -> 12/24，缺 12/23）必须触发 TRADING_DAY_GAP 并重置连击。"""
        obs = [
            DailyFlowObservation("2026-12-21", (10_000.0, 20_000.0)),
            DailyFlowObservation("2026-12-22", (10_000.0, 20_000.0)),
            DailyFlowObservation("2026-12-24", (10_000.0, 20_000.0)),  # 缺失 12/23 -> gap = 2
        ]
        res = track_multiday_flow_persistence("SPY", obs)
        self.assertEqual(res.gap_reset_count, 1)
        self.assertEqual(res.states[1].signed_persistence_streak, 2)
        self.assertTrue(res.states[2].gap_reset)
        self.assertEqual(res.states[2].trading_day_gap_from_prev, 2)
        # 断链后 12/24 重新从 +1 计起，绝不延续为 +3
        self.assertEqual(res.states[2].signed_persistence_streak, 1)
        self.assertIn(O03ReasonCode.TRADING_DAY_GAP, res.states[2].reason_codes)

    def test_16_multiday_persistence_missing_exposure_breaks_streak(self) -> None:
        """反例：某日存在未界定缺失敞口票据时，必须中断连击且累计区间显式置 None。"""
        obs = [
            DailyFlowObservation("2026-12-21", (10_000.0, 20_000.0)),
            DailyFlowObservation("2026-12-22", (10_000.0, 20_000.0), missing_exposure_count=1),
        ]
        res = track_multiday_flow_persistence("SPX", obs)
        self.assertEqual(res.states[1].signed_persistence_streak, 0)
        self.assertEqual(res.states[1].daily_direction_regime, FlowDirectionRegime.UNCERTAIN_UNBOUNDED)
        self.assertIsNone(res.states[1].cumulative_flow_interval)
        self.assertIn(O03ReasonCode.UNBOUNDED_EXPOSURE_BREAKS_STREAK, res.states[1].reason_codes)

    def test_17_end_to_end_readonly_o02_o04_pending_oi(self) -> None:
        """端到端只读衔接：真实调用已封存 O04 V1.1（PENDING_OI）并接入 O03。"""
        v231_rec = {
            "Ticket_ID": "V231_PEND_1",
            "Date": "2026-12-24",
            "Time": "14:40:00",
            "Symbol": "TSLA",
            "Notional": 1_200_000.0,
            "V23_Structure_Match_Tier": "UNIQUE",
            "V23_Structure": "SINGLE_CALL",
            "V23_Candidate_Structures": "SINGLE_CALL",
            "V23_Direction_Regime": "BUY_STRICT",
            "Candidate_Regime_Consensus": "BUY_STRICT",
            "Reasonable_Candidate_Count": 1,
            "Buy_Score_Interval_Low": 0.80,
            "Buy_Score_Interval_High": 0.90,
            "AllCand_Dollar_Delta_Min": -250_000.0,
            "AllCand_Dollar_Delta_Max": 250_000.0,
            "AllCand_Expected_Dollar_Delta_Min": 150_000.0,
            "AllCand_Expected_Dollar_Delta_Max": 200_000.0,
            "Calibration_Status": "UNCALIBRATED",
            "报价时间": "2026-12-24T14:40:00Z",
            "报价延迟ms": 120.0,
        }
        o04_in = adapt_v231_record(
            v231_rec,
            [
                {
                    "contract": "TSLA270115C00420000",
                    "expiry": "2027-01-15",
                    "strike": 420.0,
                    "right": "C",
                    "ticket_qty": 500,
                    "volume": 2000,
                    "oi_prev": 5000,
                    "oi_curr": None,
                    "quote_time": "2026-12-24T14:40:00Z",
                    "quote_delay_ms": 120.0,
                }
            ],
        )
        o04_out = run_o04_ticket_analysis(o04_in)
        self.assertEqual(o04_out.oi_status, OIStatus.PENDING_OI)

        o03_in = adapt_o02_o04_to_o03(
            v231_rec,
            o04_out,
            timestamp_ms=10_000.0,
            legs=(FlowLegSpec("TSLA270115C00420000", qty=500, price=24.0, ref_sign=+1, print_id="EP1"),),
        )
        res = run_o03_flow_pipeline([o03_in])
        out = res.ticket_outputs[0]
        self.assertEqual(out.open_close.oi_status, OIStatus.PENDING_OI)
        self.assertEqual(out.open_close.category, OpenCloseFlowCategory.UNIDENTIFIED_OPEN_CLOSE_FLOW)
        self.assertEqual(out.true_flow.directional_delta_flow_interval, (150_000.0, 200_000.0))
        self.assertEqual(out.true_flow.new_risk_flow_interval, (0.0, 200_000.0))
        self.assertIn(O03ReasonCode.OI_PENDING_T1_LAG, out.all_reason_codes)

    def test_18_end_to_end_readonly_o02_o04_reconciled_oi_open_and_close(self) -> None:
        """端到端只读衔接：真实调用已封存 O04 V1.1（OI_RECONCILED 纯开饱和 vs 纯平饱和）并接入 O03。"""
        base_rec = {
            "Date": "2026-12-24",
            "Time": "14:45:00",
            "Symbol": "SPY",
            "Notional": 600_000.0,
            "V23_Structure_Match_Tier": "UNIQUE",
            "V23_Structure": "SINGLE_PUT",
            "V23_Candidate_Structures": "SINGLE_PUT",
            "V23_Direction_Regime": "BUY_STRICT",
            "Candidate_Regime_Consensus": "BUY_STRICT",
            "Reasonable_Candidate_Count": 1,
            "Buy_Score_Interval_Low": 0.80,
            "Buy_Score_Interval_High": 0.90,
            "AllCand_Dollar_Delta_Min": -200_000.0,
            "AllCand_Dollar_Delta_Max": 200_000.0,
            "AllCand_Expected_Dollar_Delta_Min": -160_000.0,
            "AllCand_Expected_Dollar_Delta_Max": -120_000.0,
            "Calibration_Status": "UNCALIBRATED",
            "报价时间": "2026-12-24T14:45:00Z",
            "报价延迟ms": 80.0,
        }
        leg_row = {
            "contract": "SPY270115P00580000",
            "expiry": "2027-01-15",
            "strike": 580.0,
            "right": "P",
            "ticket_qty": 400,
            "volume": 1000,
            "quote_time": "2026-12-24T14:45:00Z",
            "quote_delay_ms": 80.0,
        }
        # 场景 A：ΔOI = +V = +1000（纯开饱和 -> open_ratio=[1, 1]）
        rec_open = dict(base_rec, Ticket_ID="V231_OPEN")
        o04_open = run_o04_ticket_analysis(
            adapt_v231_record(
                rec_open,
                [leg_row],
                oi_history_rows=[
                    {"合约": "SPY270115P00580000", "OI日期": "2026-12-23", "OI": 2000},
                    {"合约": "SPY270115P00580000", "OI日期": "2026-12-24", "OI": 3000},
                ],
            )
        )
        # 场景 B：ΔOI = -V = -1000（纯平饱和 -> open_ratio=[0, 0]）
        rec_close = dict(base_rec, Ticket_ID="V231_CLOSE")
        o04_close = run_o04_ticket_analysis(
            adapt_v231_record(
                rec_close,
                [leg_row],
                oi_history_rows=[
                    {"合约": "SPY270115P00580000", "OI日期": "2026-12-23", "OI": 2000},
                    {"合约": "SPY270115P00580000", "OI日期": "2026-12-24", "OI": 1000},
                ],
            )
        )

        out_open = evaluate_o03_ticket(adapt_o02_o04_to_o03(rec_open, o04_open, timestamp_ms=1.0))
        out_close = evaluate_o03_ticket(adapt_o02_o04_to_o03(rec_close, o04_close, timestamp_ms=2.0))

        self.assertEqual(out_open.open_close.category, OpenCloseFlowCategory.NEW_RISK_FLOW)
        self.assertEqual(out_open.true_flow.new_risk_flow_interval, (-160_000.0, -120_000.0))
        self.assertEqual(out_open.true_flow.unwind_flow_interval, (0.0, 0.0))
        self.assertEqual(out_open.overall_identifiability, FlowIdentifiabilityTier.IDENTIFIABLE_BOUND)

        self.assertEqual(out_close.open_close.category, OpenCloseFlowCategory.RISK_REDUCTION_UNWIND)
        self.assertEqual(out_close.true_flow.new_risk_flow_interval, (0.0, 0.0))
        self.assertEqual(out_close.true_flow.unwind_flow_interval, (-160_000.0, -120_000.0))
        self.assertEqual(out_close.overall_identifiability, FlowIdentifiabilityTier.IDENTIFIABLE_BOUND)


if __name__ == "__main__":
    unittest.main()
