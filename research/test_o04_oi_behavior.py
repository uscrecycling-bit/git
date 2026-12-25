"""SQRC-OIE O04 合成单元测试（不依赖任何私有真实数据，不运行历史回测）。

同时兼容 standard-library `python3 -m unittest` 与 `pytest`。

覆盖范围：
  1. 研究纪律常量验证（PRODUCTION_WEIGHT == 0.0, UNCALIBRATED）。
  2. 支柱一：单合约 ΔOI-成交量守恒与可行多面体边界（纯开、纯平、零变化、奇偶换手、非法 OI 校验、穷举整数解验证）。
  3. 核心不可识别性证明：构造两条截然不同的合成成交历史（机构纯开 vs 机构纯平+市场对冲），
     产生完全相同的 (V_t, OI_{t-1}, OI_t)，验证 O04 绝不把 ΔOI 当成单笔真实标签，而是输出 NON_IDENTIFIABLE。
  4. 单腿定理 1（q > OI_{t-1} + V_before 强制开仓）与定理 2（ΔOI 超出其余成交量强制开/平）及非法参数检验。
  5. PR #268 报价时间戳与延迟质量门控（缺失/超窗拓宽不确定性，不当作中性）。
  6. 支柱二：多腿组合行为可行解集合（纯开垂直价差、旧腿超 OI 排除纯平、跨期/对角/垂直移仓、带股对冲、单腿无移仓）。
  7. 支柱三：连续多日持仓追踪（区间单调性与物理界截断、持续建仓/减仓确认、到期清零、移仓交接区间、PENDING_OI）。
  8. 支柱四：Greeks + 因果 ΔIV 机构意图分析（全候选包络、多候选分歧阻断、报价超窗阻断、缺失 IV 标记、纯平仓不误判新方向风险）。
  9. 支柱六：已封存 OCIM V2.3.1 完整字段适配器兼容性与 PENDING_OI / OI_RECONCILED 状态切换。
"""
from __future__ import annotations

import unittest

from research.o04_oi_behavior import (
    CALIBRATION_STATUS,
    MODULE_ID,
    OCIM_COMPAT_VERSION,
    PRODUCTION_WEIGHT,
    BehaviorClass,
    ComboLegSpec,
    GreeksIVInput,
    IdentifiabilityTier,
    IntentClass,
    MultiDayObservation,
    OIStatus,
    ReasonCode,
    adapt_v231_record,
    analyze_institutional_intent,
    analyze_multileg_behavior,
    compute_roll_handover_bounds,
    compute_ticket_leg_bounds,
    evaluate_quote_quality,
    run_o04_ticket_analysis,
    solve_daily_oi_conservation,
    track_multiday_position,
    trading_days_between,
)


class TestO04DisciplineAndConservation(unittest.TestCase):
    def test_01_research_discipline_constants(self):
        self.assertEqual(PRODUCTION_WEIGHT, 0.0)
        self.assertEqual(CALIBRATION_STATUS, "UNCALIBRATED")
        self.assertEqual(MODULE_ID, "SQRC-OIE-O04")
        self.assertIn("V2.3.1", OCIM_COMPAT_VERSION)

    def test_02_conservation_pure_open_and_pure_close(self):
        c_open = solve_daily_oi_conservation("TSLA260116C00400000", volume=1000, oi_prev=500, oi_curr=1500)
        self.assertTrue(c_open.is_consistent)
        self.assertEqual(c_open.oi_status, OIStatus.OI_RECONCILED)
        self.assertEqual((c_open.v_oo_min, c_open.v_oo_max), (1000, 1000))
        self.assertEqual((c_open.v_cc_min, c_open.v_cc_max), (0, 0))
        self.assertEqual((c_open.transfer_min, c_open.transfer_max), (0, 0))
        self.assertEqual(c_open.identifiability_tier, IdentifiabilityTier.IDENTIFIABLE_BOUND)
        self.assertIn(ReasonCode.PURE_OPEN_VOLUME_SATURATION, c_open.reason_codes)

        c_close = solve_daily_oi_conservation("TSLA260116C00400000", volume=800, oi_prev=1000, oi_curr=200)
        self.assertTrue(c_close.is_consistent)
        self.assertEqual((c_close.v_oo_min, c_close.v_oo_max), (0, 0))
        self.assertEqual((c_close.v_cc_min, c_close.v_cc_max), (800, 800))
        self.assertEqual((c_close.transfer_min, c_close.transfer_max), (0, 0))
        self.assertEqual(c_close.identifiability_tier, IdentifiabilityTier.IDENTIFIABLE_BOUND)
        self.assertIn(ReasonCode.PURE_CLOSE_VOLUME_SATURATION, c_close.reason_codes)

    def test_03_conservation_zero_delta_oi_and_parity(self):
        c_even = solve_daily_oi_conservation("SPY260116P00580000", volume=100, oi_prev=500, oi_curr=500)
        self.assertTrue(c_even.is_consistent)
        self.assertEqual((c_even.v_oo_min, c_even.v_oo_max), (0, 50))
        self.assertEqual((c_even.v_cc_min, c_even.v_cc_max), (0, 50))
        self.assertEqual((c_even.transfer_min, c_even.transfer_max), (0, 100))
        self.assertEqual(c_even.identifiability_tier, IdentifiabilityTier.NON_IDENTIFIABLE)

        c_odd = solve_daily_oi_conservation("SPY260116P00580000", volume=101, oi_prev=500, oi_curr=500)
        self.assertEqual((c_odd.v_oo_min, c_odd.v_oo_max), (0, 50))
        self.assertEqual((c_odd.transfer_min, c_odd.transfer_max), (1, 101))

    def test_04_exhaustive_small_integer_polytope_exactness(self):
        """对所有 V in [0..12] 与所有合法 ΔOI 穷举非负整数解 (V_OO, V_CC, T)，验证闭式公式精确无误。"""
        oi_prev = 20
        for v in range(0, 13):
            for d_oi in range(-v, v + 1):
                solutions = []
                for v_oo in range(0, v + 1):
                    v_cc = v_oo - d_oi
                    t = v - v_oo - v_cc
                    if v_cc >= 0 and t >= 0:
                        solutions.append((v_oo, v_cc, t))
                self.assertTrue(len(solutions) > 0)
                c = solve_daily_oi_conservation("SYN", volume=v, oi_prev=oi_prev, oi_curr=oi_prev + d_oi)
                self.assertTrue(c.is_consistent)
                self.assertEqual(c.v_oo_min, min(s[0] for s in solutions))
                self.assertEqual(c.v_oo_max, max(s[0] for s in solutions))
                self.assertEqual(c.v_cc_min, min(s[1] for s in solutions))
                self.assertEqual(c.v_cc_max, max(s[1] for s in solutions))
                self.assertEqual(c.transfer_min, min(s[2] for s in solutions))
                self.assertEqual(c.transfer_max, max(s[2] for s in solutions))

    def test_05_conservation_invalid_and_pending_oi(self):
        bad1 = solve_daily_oi_conservation("BAD1", volume=100, oi_prev=500, oi_curr=650)
        self.assertFalse(bad1.is_consistent)
        self.assertEqual(bad1.oi_status, OIStatus.OI_DATA_INVALID)
        self.assertIn(ReasonCode.OI_DATA_INVALID, bad1.reason_codes)

        bad2 = solve_daily_oi_conservation("BAD2", volume=100, oi_prev=50, oi_curr=-10)
        self.assertFalse(bad2.is_consistent)
        self.assertEqual(bad2.oi_status, OIStatus.OI_DATA_INVALID)

        pending = solve_daily_oi_conservation("PEND1", volume=500, oi_prev=1000, oi_curr=None)
        self.assertTrue(pending.is_consistent)
        self.assertEqual(pending.oi_status, OIStatus.PENDING_OI)
        self.assertEqual(pending.identifiability_tier, IdentifiabilityTier.NON_IDENTIFIABLE)
        self.assertIn(ReasonCode.OI_PENDING_T1_LAG, pending.reason_codes)


class TestO04TicketBoundsAndIdentifiability(unittest.TestCase):
    def test_06_non_identifiability_proof_identical_aggregate_opposite_actions(self):
        """世界 A（机构 500 张纯开 + 市场 500 张换手）与世界 B（机构 500 张纯平 + 市场 500 张纯开）
        产生完全相同的 (V=1000, OI_prev=2000, OI_curr=2500, ΔOI=+500)。
        验证 O04 绝不把 ΔOI=+500 误当成机构开仓真实标签，必须输出 NON_IDENTIFIABLE 且 [0, 500]。
        """
        self.assertEqual((500 + 500, 500 + 0), (500 + 500, 0 + 500))
        leg = ComboLegSpec(
            contract="TSLA260116C00420000",
            expiry="2026-01-16",
            strike=420.0,
            right="C",
            ticket_qty=500,
            volume=1000,
            oi_prev=2000,
            oi_curr=2500,
            quote_time="10:15:00.100",
            quote_delay_ms=120.0,
        )
        bound = compute_ticket_leg_bounds(leg)
        self.assertEqual((bound.q_open_min, bound.q_open_max), (0, 500))
        self.assertEqual((bound.q_close_min, bound.q_close_max), (0, 500))
        self.assertTrue(bound.can_be_pure_open)
        self.assertTrue(bound.can_be_pure_close)
        self.assertEqual(bound.identifiability_tier, IdentifiabilityTier.NON_IDENTIFIABLE)

        beh = analyze_multileg_behavior([leg])
        self.assertIn(BehaviorClass.OPEN, beh.feasible_behaviors)
        self.assertIn(BehaviorClass.CLOSE, beh.feasible_behaviors)

    def test_07_theorem1_prior_oi_forced_open(self):
        leg_pending = ComboLegSpec(
            contract="SPX260116C06000000",
            expiry="2026-01-16",
            strike=6000.0,
            right="C",
            ticket_qty=400,
            volume=500,
            oi_prev=100,
            oi_curr=None,
            volume_before_ticket=0,
        )
        b1 = compute_ticket_leg_bounds(leg_pending)
        self.assertEqual(b1.oi_status, OIStatus.PENDING_OI)
        self.assertEqual((b1.q_open_min, b1.q_open_max), (300, 400))
        self.assertFalse(b1.can_be_pure_close)
        self.assertEqual(b1.identifiability_tier, IdentifiabilityTier.PARTIALLY_IDENTIFIABLE)
        self.assertIn(ReasonCode.PRIOR_OI_EXCEEDED_FORCES_OPEN, b1.reason_codes)

        leg_unknown_before = ComboLegSpec(
            contract="SPX260116C06000000",
            expiry="2026-01-16",
            strike=6000.0,
            right="C",
            ticket_qty=400,
            volume=500,
            oi_prev=100,
            oi_curr=None,
            volume_before_ticket=None,
        )
        b2 = compute_ticket_leg_bounds(leg_unknown_before)
        self.assertEqual((b2.q_open_min, b2.q_close_max), (200, 200))

    def test_08_theorem2_delta_oi_exceeds_rest_volume(self):
        leg_open = ComboLegSpec("SPY260116C00600000", "2026-01-16", 600.0, "C", 500, 1000, 5000, 5700)
        b = compute_ticket_leg_bounds(leg_open)
        self.assertEqual((b.q_open_min, b.q_open_max), (200, 500))
        self.assertFalse(b.can_be_pure_close)
        self.assertEqual(b.identifiability_tier, IdentifiabilityTier.PARTIALLY_IDENTIFIABLE)

        leg_close = ComboLegSpec("SPY260116C00600000", "2026-01-16", 600.0, "C", 500, 1000, 5000, 4200)
        bc = compute_ticket_leg_bounds(leg_close)
        self.assertEqual((bc.q_close_min, bc.q_open_max), (300, 200))
        self.assertFalse(bc.can_be_pure_open)

    def test_09_invalid_ticket_inputs_rejected(self):
        # ticket_qty > volume 或 volume_before_ticket > volume - ticket_qty
        bad_qty = ComboLegSpec("BAD", "2026-01-16", 100.0, "C", 600, 500, 1000, 1200)
        self.assertEqual(compute_ticket_leg_bounds(bad_qty).oi_status, OIStatus.OI_DATA_INVALID)

        bad_before = ComboLegSpec("BAD", "2026-01-16", 100.0, "C", 400, 500, 1000, 1200, volume_before_ticket=200)
        self.assertEqual(compute_ticket_leg_bounds(bad_before).oi_status, OIStatus.OI_DATA_INVALID)

    def test_10_quote_quality_gate(self):
        self.assertTrue(evaluate_quote_quality("10:30:01.250", 350.0).is_valid)
        self.assertFalse(evaluate_quote_quality("10:30:01.250", 2500.0).is_valid)
        self.assertFalse(evaluate_quote_quality("10:30:01.250", -6000.0).is_valid)
        self.assertFalse(evaluate_quote_quality(None, None).is_valid)


class TestO04MultiLegAndMultiDay(unittest.TestCase):
    def test_11_multileg_pure_opening_vertical_spread(self):
        leg1 = ComboLegSpec("TSLA260220C00400000", "2026-02-20", 400.0, "C", 1000, 1000, 500, 1500, quote_time="10:00:00.000", quote_delay_ms=50.0)
        leg2 = ComboLegSpec("TSLA260220C00420000", "2026-02-20", 420.0, "C", 1000, 1000, 300, 1300, quote_time="10:00:00.000", quote_delay_ms=50.0)
        res = analyze_multileg_behavior([leg1, leg2], has_stock_leg=False)

        self.assertIn(BehaviorClass.OPEN, res.feasible_behaviors)
        self.assertNotIn(BehaviorClass.CLOSE, res.feasible_behaviors)
        self.assertNotIn(BehaviorClass.ROLL, res.feasible_behaviors)
        self.assertNotIn(BehaviorClass.MIXED_TRANSFER, res.feasible_behaviors)
        self.assertIn(BehaviorClass.HEDGE, res.feasible_behaviors)
        self.assertIn(ReasonCode.EQUITY_INVENTORY_UNOBSERVABLE, res.reason_codes)
        self.assertEqual(res.identifiability_tier, IdentifiabilityTier.IDENTIFIABLE_BOUND)

    def test_12_multileg_calendar_and_vertical_roll(self):
        near_leg = ComboLegSpec("SPY260116P00580000", "2026-01-16", 580.0, "P", 600, 600, 2000, 1400, quote_time="11:00:00.000", quote_delay_ms=80.0)
        far_leg = ComboLegSpec("SPY260220P00580000", "2026-02-20", 580.0, "P", 600, 600, 100, 700, quote_time="11:00:00.000", quote_delay_ms=80.0)
        res = analyze_multileg_behavior([near_leg, far_leg])

        self.assertIn(BehaviorClass.ROLL, res.feasible_behaviors)
        self.assertNotIn(BehaviorClass.OPEN, res.feasible_behaviors)
        self.assertNotIn(BehaviorClass.CLOSE, res.feasible_behaviors)
        self.assertIn(("SPY260116P00580000", "SPY260220P00580000", "CALENDAR_ROLL"), res.roll_pairs)
        self.assertEqual(compute_roll_handover_bounds(res.leg_bounds[0], res.leg_bounds[1]), (600, 600))

        # 垂直移仓（同到期同类型不同行权价）：旧行权价纯平、新行权价纯开
        v_old = ComboLegSpec("TSLA260220C00400000", "2026-02-20", 400.0, "C", 500, 500, 1000, 500)
        v_new = ComboLegSpec("TSLA260220C00450000", "2026-02-20", 450.0, "C", 500, 500, 200, 700)
        v_res = analyze_multileg_behavior([v_old, v_new])
        self.assertIn(BehaviorClass.ROLL, v_res.feasible_behaviors)
        self.assertIn(("TSLA260220C00400000", "TSLA260220C00450000", "VERTICAL_ROLL"), v_res.roll_pairs)

    def test_13_multileg_stock_tied_hedge(self):
        leg = ComboLegSpec("TSLA260116C00450000", "2026-01-16", 450.0, "C", 500, 1000, 200, 700, quote_time="14:00:00.000", quote_delay_ms=100.0)
        res = analyze_multileg_behavior([leg], has_stock_leg=True)
        self.assertIn(BehaviorClass.HEDGE, res.feasible_behaviors)
        self.assertTrue(res.has_explicit_stock_hedge)
        self.assertNotIn(ReasonCode.EQUITY_INVENTORY_UNOBSERVABLE, res.reason_codes)

    def test_14_multiday_confirmed_build_unwind_and_expiry(self):
        obs = [
            MultiDayObservation("2026-01-12", "SPY260116C00600000", volume=500, oi_prev=0, oi_curr=500, tracked_ticket_qty=500),
            MultiDayObservation("2026-01-13", "SPY260116C00600000", volume=300, oi_prev=500, oi_curr=800, tracked_ticket_qty=300),
            MultiDayObservation("2026-01-14", "SPY260116C00600000", volume=1000, oi_prev=800, oi_curr=800, tracked_ticket_qty=200),
        ]
        tr = track_multiday_position(obs)
        self.assertEqual((tr.initial_pos_min, tr.initial_pos_max), (0, 0))
        self.assertEqual((tr.daily_states[0].pos_min, tr.daily_states[0].pos_max), (500, 500))
        self.assertEqual((tr.daily_states[1].pos_min, tr.daily_states[1].pos_max), (800, 800))
        self.assertEqual((tr.daily_states[2].pos_min, tr.daily_states[2].pos_max), (600, 800))
        self.assertEqual(tr.overall_regime, "CONFIRMED_BUILD")

        obs_exp = obs + [
            MultiDayObservation("2026-01-16", "SPY260116C00600000", volume=200, oi_prev=800, oi_curr=0, tracked_ticket_qty=0, is_expiry_day=True),
        ]
        tr_exp = track_multiday_position(obs_exp)
        self.assertEqual((tr_exp.final_pos_min, tr_exp.final_pos_max), (0, 0))
        self.assertEqual(tr_exp.overall_regime, "EXPIRED_ZERO")

    def test_15_multiday_pending_oi_and_confirmed_unwind(self):
        tr_p = track_multiday_position([
            MultiDayObservation("2026-01-15", "TSLA260220C00400000", volume=400, oi_prev=1000, oi_curr=None, tracked_ticket_qty=300),
        ])
        self.assertEqual(tr_p.daily_states[0].oi_status, OIStatus.PENDING_OI)
        self.assertEqual((tr_p.final_pos_min, tr_p.final_pos_max), (0, 1300))

        # 显式给定初始持仓 [800, 1000]，次日纯平 600 张 => 降至 [200, 400] => CONFIRMED_UNWIND
        tr_u = track_multiday_position(
            [MultiDayObservation("2026-01-15", "TSLA260220C00400000", volume=600, oi_prev=1000, oi_curr=400, tracked_ticket_qty=600)],
            initial_pos_bounds=(800, 1000),
        )
        self.assertEqual((tr_u.final_pos_min, tr_u.final_pos_max), (200, 400))
        self.assertEqual(tr_u.overall_regime, "CONFIRMED_UNWIND")


class TestO04IntentAndV231Adapter(unittest.TestCase):
    def test_16_intent_clear_vs_disagreement_vs_stale_quote(self):
        leg_ok = ComboLegSpec("TSLA260220C00400000", "2026-02-20", 400.0, "C", 1000, 1000, 200, 1200, quote_time="10:10:00.000", quote_delay_ms=40.0)
        beh_ok = analyze_multileg_behavior([leg_ok])

        g_clear = GreeksIVInput(
            allcand_dollar_delta_min=1_200_000.0,
            allcand_dollar_delta_max=1_500_000.0,
            gamma_min=250.0,
            gamma_max=300.0,
            vega_min=80_000.0,
            vega_max=95_000.0,
            causal_delta_iv=0.015,
            candidate_regime_consensus="UNANIMOUS",
            reasonable_candidate_count=1,
            buy_score_low=0.72,
            buy_score_high=0.88,
        )
        ic = analyze_institutional_intent(beh_ok, g_clear)
        self.assertIn(IntentClass.DIRECTIONAL_BULLISH_RISK, ic.feasible_intents)
        self.assertIn(IntentClass.VOLATILITY_LONG, ic.feasible_intents)
        self.assertIn(IntentClass.CONVEXITY_LONG_GAMMA, ic.feasible_intents)
        self.assertIn(ReasonCode.UNCALIBRATED_DIRECTION_SCORE, ic.reason_codes)
        self.assertEqual(ic.production_weight, 0.0)

        # 多候选分歧阻断方向判断
        g_dis = GreeksIVInput(
            allcand_dollar_delta_min=1_200_000.0,
            allcand_dollar_delta_max=1_500_000.0,
            vega_min=80_000.0,
            vega_max=95_000.0,
            causal_delta_iv=None,
            candidate_regime_consensus="DISAGREE",
            reasonable_candidate_count=3,
        )
        id_res = analyze_institutional_intent(beh_ok, g_dis)
        self.assertNotIn(IntentClass.DIRECTIONAL_BULLISH_RISK, id_res.feasible_intents)
        self.assertIn(IntentClass.UNIDENTIFIED_INTENT, id_res.feasible_intents)
        self.assertIn(ReasonCode.MULTI_CANDIDATE_DISAGREEMENT, id_res.reason_codes)
        self.assertIn(ReasonCode.IV_UNOBSERVED, id_res.reason_codes)

        # 报价超窗（PR #268 质量门控）阻断方向收缩
        leg_stale = ComboLegSpec("TSLA260220C00400000", "2026-02-20", 400.0, "C", 1000, 1000, 200, 1200, quote_time="10:10:03.000", quote_delay_ms=3000.0)
        beh_stale = analyze_multileg_behavior([leg_stale])
        is_res = analyze_institutional_intent(beh_stale, g_clear)
        self.assertNotIn(IntentClass.DIRECTIONAL_BULLISH_RISK, is_res.feasible_intents)
        self.assertIn(ReasonCode.QUOTE_TS_STALE_OR_MISSING, is_res.reason_codes)

    def test_17_intent_pure_close_not_misclassified_as_new_directional_risk(self):
        leg = ComboLegSpec("SPY260116P00580000", "2026-01-16", 580.0, "P", 500, 500, 1000, 500, quote_time="15:00:00.000", quote_delay_ms=50.0)
        beh = analyze_multileg_behavior([leg])
        g = GreeksIVInput(allcand_dollar_delta_min=500_000.0, allcand_dollar_delta_max=600_000.0, causal_delta_iv=-0.01)
        intent = analyze_institutional_intent(beh, g)
        self.assertIn(IntentClass.RISK_REDUCTION_UNWIND, intent.feasible_intents)
        self.assertNotIn(IntentClass.DIRECTIONAL_BULLISH_RISK, intent.feasible_intents)

    def test_18_v231_adapter_reconciled_and_pending_oi(self):
        v231_row = {
            "Ticket_ID": "SYN_TSLA_001",
            "Date": "2026-12-28",
            "Time": "10:15:30.120",
            "Symbol": "TSLA",
            "V23_Structure_Match_Tier": "Tier1_Exact",
            "V23_Structure": "Bull Call Spread",
            "V23_Candidate_Structures": "Bull Call Spread",
            "Buy_Score_Interval_Low": "0.68",
            "Buy_Score_Interval_High": "0.84",
            "V23_Direction_Regime": "BUY_STRICT",
            "Calibration_Status": "UNCALIBRATED",
            "Candidate_Regime_Consensus": "UNANIMOUS",
            "Reasonable_Candidate_Count": "1",
            "AllCand_Dollar_Delta_Min": "850000.0",
            "AllCand_Dollar_Delta_Max": "980000.0",
            "Fwd_Gamma": "120.0",
            "Fwd_Vega": "45000.0",
            "Missing_Evidence_Fields": "",
        }
        trade_legs = [
            {
                "合约": "TSLA270115C00420000",
                "到期": "2027-01-15",
                "类型": "看涨",
                "行权价": "420",
                "张数": "800",
                "当日总量": "800",
                "报价时间": "10:15:30.200",
                "报价延迟ms": "80",
            },
            {
                "合约": "TSLA270115C00450000",
                "到期": "2027-01-15",
                "类型": "看涨",
                "行权价": "450",
                "张数": "800",
                "当日总量": "800",
                "报价时间": "10:15:30.210",
                "报价延迟ms": "90",
            },
        ]

        oi_pending = [
            {"合约": "TSLA270115C00420000", "OI日期": "2026-12-24", "OI": "2000"},
            {"合约": "TSLA270115C00450000", "OI日期": "2026-12-24", "OI": "1500"},
        ]
        out_pending = run_o04_ticket_analysis(
            adapt_v231_record(v231_row, trade_legs, oi_history_rows=oi_pending, causal_delta_iv=0.01)
        )
        self.assertEqual(out_pending.oi_status, OIStatus.PENDING_OI)
        self.assertEqual(out_pending.production_weight, 0.0)
        self.assertIn(ReasonCode.OI_PENDING_T1_LAG, out_pending.all_reason_codes)
        self.assertIn(BehaviorClass.OPEN, out_pending.behavior.feasible_behaviors)
        self.assertIn(BehaviorClass.CLOSE, out_pending.behavior.feasible_behaviors)

        oi_reconciled = oi_pending + [
            {"合约": "TSLA270115C00420000", "OI日期": "2026-12-28", "OI": "2800"},
            {"合约": "TSLA270115C00450000", "OI日期": "2026-12-28", "OI": "2300"},
        ]
        out_rec = run_o04_ticket_analysis(
            adapt_v231_record(v231_row, trade_legs, oi_history_rows=oi_reconciled, causal_delta_iv=0.01)
        )
        self.assertEqual(out_rec.oi_status, OIStatus.OI_RECONCILED)
        self.assertIn(BehaviorClass.OPEN, out_rec.behavior.feasible_behaviors)
        self.assertNotIn(BehaviorClass.CLOSE, out_rec.behavior.feasible_behaviors)
        self.assertIn(IntentClass.DIRECTIONAL_BULLISH_RISK, out_rec.intent.feasible_intents)
        self.assertEqual(out_rec.overall_identifiability, IdentifiabilityTier.IDENTIFIABLE_BOUND)
        self.assertEqual(out_rec.to_dict()["production_weight"], 0.0)



class TestO04V11Counterexamples(unittest.TestCase):
    """V1.1 针对七项数学整改的反例与整数多面体证明。"""

    def test_19_multiday_oi_gap_forbids_single_day_delta(self):
        # 2026-12-22 周二 -> 2026-12-24 周四，中间缺 2026-12-23 周三。
        self.assertEqual(trading_days_between("2026-12-22", "2026-12-24"), 2)
        gapped = solve_daily_oi_conservation(
            "TSLA",
            volume=100,
            oi_prev=500,
            oi_curr=560,
            oi_date_prev="2026-12-22",
            oi_date_next="2026-12-24",
        )
        self.assertEqual(gapped.oi_status, OIStatus.OI_GAP_MULTI_DAY)
        self.assertIsNone(gapped.delta_oi)
        self.assertEqual(gapped.delta_oi_observed, 60)
        self.assertEqual(gapped.trading_day_gap, 2)
        self.assertIn(ReasonCode.OI_GAP_MULTI_DAY, gapped.reason_codes)
        self.assertEqual(gapped.identifiability_tier, IdentifiabilityTier.NON_IDENTIFIABLE)
        # 不得给出单日守恒收紧区间
        self.assertEqual((gapped.v_oo_min, gapped.v_oo_max), (0, 100))
        self.assertEqual((gapped.v_cc_min, gapped.v_cc_max), (0, 100))

        reversed_dates = solve_daily_oi_conservation(
            "TSLA", volume=100, oi_prev=500, oi_curr=560,
            oi_date_prev="2026-12-24", oi_date_next="2026-12-22",
        )
        self.assertIn(ReasonCode.INVALID_OI_DATE_ORDER, reversed_dates.reason_codes)
        self.assertIsNone(reversed_dates.delta_oi)

        # 圣诞休市：2026-12-24 周四与 2026-12-28 周一是相邻交易日
        adjacent = solve_daily_oi_conservation(
            "TSLA", volume=100, oi_prev=500, oi_curr=560,
            oi_date_prev="2026-12-24", oi_date_next="2026-12-28",
        )
        self.assertEqual(adjacent.oi_status, OIStatus.OI_RECONCILED)
        self.assertEqual(adjacent.delta_oi, 60)
        self.assertEqual(adjacent.trading_day_gap, 1)

        leg = ComboLegSpec(
            "TSLA260116C00400000", "2026-01-16", 400.0, "C",
            ticket_qty=80, volume=100, oi_prev=500, oi_curr=900,
            oi_date_prev="2026-12-22", oi_date_curr="2026-12-24", trade_date="2026-12-24",
        )
        bound = compute_ticket_leg_bounds(leg)
        self.assertEqual(bound.oi_status, OIStatus.OI_GAP_MULTI_DAY)
        self.assertIsNone(bound.delta_oi)
        self.assertIn(ReasonCode.OI_GAP_MULTI_DAY, bound.reason_codes)
        # 跨日差 +400 若被误当成单日 ΔOI，会强制开仓；缺口下不得如此收紧。
        self.assertEqual((bound.q_open_min, bound.q_open_max), (0, 80))

    def test_20_exercise_or_expiration_explains_abs_delta_oi_gt_volume(self):
        # |ΔOI| = 800 > V = 100。V1.0 在 N=0 下判非法；到期/行权 N_t < 0 可以解释。
        naive = solve_daily_oi_conservation("ITM", volume=100, oi_prev=1000, oi_curr=200)
        self.assertFalse(naive.is_consistent)
        self.assertEqual(naive.oi_status, OIStatus.OI_DATA_INVALID)

        known = solve_daily_oi_conservation(
            "ITM", volume=100, oi_prev=1000, oi_curr=200,
            nontrading_n=-700, expiration_removal_possible=True,
        )
        self.assertTrue(known.is_consistent)
        self.assertEqual(known.oi_status, OIStatus.OI_RECONCILED)
        # 交易性净变化 = -800 - (-700) = -100，纯平仓饱和，而不是把 -800 误算成交易平仓。
        self.assertEqual(known.trading_delta_oi_min, -100)
        self.assertEqual((known.v_cc_min, known.v_cc_max), (100, 100))
        self.assertEqual((known.v_oo_min, known.v_oo_max), (0, 0))
        self.assertIn(ReasonCode.NON_TRADING_OI_ADJUSTMENT_APPLIED, known.reason_codes)
        self.assertIn(ReasonCode.EXPIRATION_REMOVAL_APPLIED, known.reason_codes)

        bounded = solve_daily_oi_conservation(
            "ITM", volume=100, oi_prev=1000, oi_curr=200,
            exercise_assignment_possible=True,
        )
        self.assertTrue(bounded.is_consistent)
        self.assertIn(ReasonCode.NON_TRADING_OI_ADJUSTMENT_UNOBSERVED, bounded.reason_codes)
        self.assertIn(ReasonCode.EXERCISE_ASSIGNMENT_POSSIBLE, bounded.reason_codes)
        # N 未观测时 V_CC 不得被过度收紧到把非交易下降全部算成平仓。
        self.assertEqual(bounded.v_cc_min, 0)
        self.assertGreaterEqual(bounded.v_cc_max, bounded.v_cc_min)
        self.assertLessEqual(bounded.nontrading_n_max, 0)

    def test_21_multiday_unverified_entity_unobserved_volume_and_gap_reset(self):
        obs = [
            MultiDayObservation("2026-01-12", "SPY260116C00600000", volume=500, oi_prev=0, oi_curr=500, tracked_ticket_qty=500),
            MultiDayObservation("2026-01-13", "SPY260116C00600000", volume=300, oi_prev=500, oi_curr=800, tracked_ticket_qty=300),
            MultiDayObservation("2026-01-14", "SPY260116C00600000", volume=1000, oi_prev=800, oi_curr=800, tracked_ticket_qty=200),
        ]
        base = track_multiday_position(obs)
        self.assertEqual(base.entity_identity_status, "HYPOTHETICAL_UNVERIFIED_SINGLE_ENTITY")
        self.assertTrue(base.same_entity_assumption_required)
        self.assertFalse(base.institutional_identity_confirmed)
        self.assertIn("CONDITIONAL_UNVERIFIED", base.unobserved_activity_assumption)
        self.assertEqual(base.unobserved_volume_total, 800)

        wide = track_multiday_position(obs, account_for_unobserved_volume=True)
        self.assertEqual(wide.entity_identity_status, "HYPOTHETICAL_UNVERIFIED_SINGLE_ENTITY")
        self.assertFalse(wide.institutional_identity_confirmed)
        self.assertEqual(wide.daily_states[2].unobserved_volume, 800)
        self.assertLess(wide.daily_states[2].pos_min, base.daily_states[2].pos_min)
        self.assertEqual((wide.daily_states[2].pos_min, wide.daily_states[2].pos_max), (0, 800))
        self.assertIn(ReasonCode.UNOBSERVED_VOLUME_WIDENS_ENVELOPE, wide.reason_codes)
        self.assertIn(ReasonCode.SAME_ENTITY_UNVERIFIED, wide.reason_codes)

        gapped = track_multiday_position(
            obs + [MultiDayObservation("2026-01-16", "SPY260116C00600000", volume=100, oi_prev=800, oi_curr=850, tracked_ticket_qty=50)],
            account_for_unobserved_volume=True,
        )
        last = gapped.daily_states[-1]
        self.assertEqual(last.regime, "GAP_RESET")
        self.assertEqual((last.pos_min, last.pos_max), (0, 850))
        self.assertIn(ReasonCode.OI_GAP_MULTI_DAY, last.reason_codes)
        self.assertEqual(last.entity_identity_status, "HYPOTHETICAL_UNVERIFIED_SINGLE_ENTITY")

    def test_22_multicandidate_reference_greeks_never_fill_allcand_envelope(self):
        row = {
            "Ticket_ID": "MULTI",
            "Date": "2026-12-28",
            "Symbol": "TSLA",
            "V23_Structure_Match_Tier": "MULTI_CANDIDATE",
            "Reasonable_Candidate_Count": "3",
            "Candidate_Regime_Consensus": "DISAGREE",
            "V23_Direction_Regime": "BUY_STRICT",
            "Fwd_Gamma": "120.0",
            "Fwd_Vega": "45000.0",
            "Fwd_Dollar_Delta": "900000.0",
            "Dollar_Delta_Min": "800000.0",
            "Dollar_Delta_Max": "950000.0",
            "Calibration_Status": "UNCALIBRATED",
        }
        ticket = adapt_v231_record(row, [])
        g = ticket.greeks_iv
        self.assertIsNone(g.allcand_dollar_delta_min)
        self.assertIsNone(g.allcand_dollar_delta_max)
        self.assertIsNone(g.gamma_min)
        self.assertIsNone(g.gamma_max)
        self.assertIsNone(g.vega_min)
        self.assertIsNone(g.vega_max)
        self.assertIn(ReasonCode.ALL_CANDIDATE_DELTA_ENVELOPE_MISSING, g.envelope_reason_codes)
        self.assertIn(ReasonCode.ALL_CANDIDATE_GAMMA_ENVELOPE_MISSING, g.envelope_reason_codes)
        self.assertIn(ReasonCode.ALL_CANDIDATE_VEGA_ENVELOPE_MISSING, g.envelope_reason_codes)
        self.assertEqual(g.gamma_envelope_source, "MISSING")

        leg = ComboLegSpec("TSLA260220C00400000", "2026-02-20", 400.0, "C", 1000, 1000, 200, 1200, quote_time="10:10:00.000", quote_delay_ms=40.0)
        intent = analyze_institutional_intent(analyze_multileg_behavior([leg]), g)
        self.assertNotIn(IntentClass.DIRECTIONAL_BULLISH_RISK, intent.feasible_intents)
        self.assertNotIn(IntentClass.CONVEXITY_LONG_GAMMA, intent.feasible_intents)
        self.assertNotIn(IntentClass.VOLATILITY_LONG, intent.feasible_intents)

        unique = dict(row)
        unique["V23_Structure_Match_Tier"] = "UNIQUE"
        unique["Reasonable_Candidate_Count"] = "1"
        unique["Candidate_Regime_Consensus"] = "UNANIMOUS"
        ug = adapt_v231_record(unique, []).greeks_iv
        self.assertEqual(ug.delta_envelope_source, "UNIQUE_CANDIDATE")
        self.assertEqual((ug.gamma_min, ug.gamma_max), (120.0, 120.0))
        self.assertEqual(ug.gamma_envelope_source, "UNIQUE_CANDIDATE")

    def test_23_roll_requires_type_close_open_and_stays_candidate_only(self):
        call_leg = ComboLegSpec("SPY260116C00580000", "2026-01-16", 580.0, "C", 600, 600, 2000, 1400)
        put_leg = ComboLegSpec("SPY260220P00580000", "2026-02-20", 580.0, "P", 600, 600, 100, 700)
        mismatch = analyze_multileg_behavior([call_leg, put_leg])
        self.assertNotIn(BehaviorClass.ROLL, mismatch.feasible_behaviors)
        self.assertEqual(mismatch.roll_pairs, ())
        self.assertIn(ReasonCode.ROLL_OPTION_TYPE_MISMATCH, mismatch.reason_codes)

        pure_open_old = ComboLegSpec("SPY260116C00580000", "2026-01-16", 580.0, "C", 600, 600, 100, 700)
        new_leg = ComboLegSpec("SPY260220C00600000", "2026-02-20", 600.0, "C", 600, 600, 100, 700)
        zero_close = analyze_multileg_behavior([pure_open_old, new_leg])
        self.assertEqual(compute_ticket_leg_bounds(pure_open_old).q_close_max, 0)
        self.assertNotIn(BehaviorClass.ROLL, zero_close.feasible_behaviors)

        old = ComboLegSpec("TSLA260116C00400000", "2026-01-16", 400.0, "C", 500, 500, 1000, 500)
        up_out = ComboLegSpec("TSLA260220C00450000", "2026-02-20", 450.0, "C", 500, 500, 200, 700)
        rolled = analyze_multileg_behavior([old, up_out])
        self.assertIn(BehaviorClass.ROLL, rolled.feasible_behaviors)
        self.assertEqual(rolled.roll_confirmation_status, "CANDIDATE_FEASIBLE_ONLY")
        self.assertEqual(len(rolled.roll_candidates), 1)
        cand = rolled.roll_candidates[0]
        self.assertEqual(cand.direction, "ROLL_UP_AND_OUT")
        self.assertEqual(cand.ratio_class, "STANDARD_1_TO_1")
        self.assertEqual(cand.roll_ratio, 1.0)
        self.assertEqual(cand.status, "CANDIDATE_FEASIBLE_ONLY")
        self.assertIn(ReasonCode.SIMULTANEOUS_CLOSE_OPEN_NOT_CONFIRMED_ROLL, cand.reason_codes)
        self.assertIn(ReasonCode.SAME_ENTITY_UNVERIFIED, rolled.reason_codes)

        ratio_leg = ComboLegSpec("TSLA260220C00450000", "2026-02-20", 450.0, "C", 1000, 1000, 200, 1200)
        ratio = analyze_multileg_behavior([old, ratio_leg])
        self.assertEqual(ratio.roll_candidates[0].ratio_class, "RATIO_ROLL")
        self.assertEqual(ratio.roll_candidates[0].roll_ratio, 2.0)
        self.assertEqual(ratio.roll_candidates[0].status, "CANDIDATE_FEASIBLE_ONLY")

    def test_24_stale_quote_gates_delta_gamma_and_vega(self):
        leg = ComboLegSpec(
            "TSLA260220C00400000", "2026-02-20", 400.0, "C", 1000, 1000, 200, 1200,
            quote_time="10:10:03.000", quote_delay_ms=3000.0,
        )
        beh = analyze_multileg_behavior([leg])
        g = GreeksIVInput(
            allcand_dollar_delta_min=1_200_000.0,
            allcand_dollar_delta_max=1_500_000.0,
            gamma_min=250.0,
            gamma_max=300.0,
            vega_min=80_000.0,
            vega_max=95_000.0,
            causal_delta_iv=0.015,
            candidate_regime_consensus="UNANIMOUS",
            reasonable_candidate_count=1,
        )
        intent = analyze_institutional_intent(beh, g)
        self.assertNotIn(IntentClass.DIRECTIONAL_BULLISH_RISK, intent.feasible_intents)
        self.assertNotIn(IntentClass.DIRECTIONAL_BEARISH_RISK, intent.feasible_intents)
        self.assertNotIn(IntentClass.VOLATILITY_LONG, intent.feasible_intents)
        self.assertNotIn(IntentClass.VOLATILITY_SHORT, intent.feasible_intents)
        self.assertNotIn(IntentClass.CONVEXITY_LONG_GAMMA, intent.feasible_intents)
        self.assertNotIn(IntentClass.CONVEXITY_SHORT_GAMMA, intent.feasible_intents)
        self.assertEqual(intent.quote_gate_status, "UNCERTAIN_QUOTE_GATED")
        self.assertEqual(intent.delta_intent_status, "UNCERTAIN_QUOTE_GATED")
        self.assertEqual(intent.gamma_intent_status, "UNCERTAIN_QUOTE_GATED")
        self.assertEqual(intent.vega_intent_status, "UNCERTAIN_QUOTE_GATED")
        self.assertIn(ReasonCode.QUOTE_TS_STALE_OR_MISSING, intent.reason_codes)
        self.assertIn(IntentClass.UNIDENTIFIED_INTENT, intent.feasible_intents)

        missing = ComboLegSpec("TSLA260220C00400000", "2026-02-20", 400.0, "C", 1000, 1000, 200, 1200)
        intent_m = analyze_institutional_intent(analyze_multileg_behavior([missing]), g)
        self.assertEqual(intent_m.gamma_intent_status, "UNCERTAIN_QUOTE_GATED")
        self.assertNotIn(IntentClass.CONVEXITY_LONG_GAMMA, intent_m.feasible_intents)
        self.assertNotIn(IntentClass.VOLATILITY_LONG, intent_m.feasible_intents)

    def test_25_exact_integer_polytope_under_nonzero_n(self):
        """对非零 N_t 穷举 V_OO - V_CC = ΔOI - N，验证并集区间与闭式公式一致。"""
        oi_prev = 30
        for volume in range(0, 9):
            for delta in range(-volume - 4, volume + 5):
                oi_curr = oi_prev + delta
                if oi_curr < 0:
                    continue
                for n in range(-4, 5):
                    d_trade = delta - n
                    solutions = []
                    for v_oo in range(0, volume + 1):
                        v_cc = v_oo - d_trade
                        t = volume - v_oo - v_cc
                        if v_cc >= 0 and t >= 0:
                            solutions.append((v_oo, v_cc, t))
                    got = solve_daily_oi_conservation(
                        "SYN", volume=volume, oi_prev=oi_prev, oi_curr=oi_curr, nontrading_n=n,
                    )
                    if not solutions:
                        self.assertFalse(got.is_consistent)
                        continue
                    self.assertTrue(got.is_consistent)
                    self.assertEqual(got.v_oo_min, min(x[0] for x in solutions))
                    self.assertEqual(got.v_oo_max, max(x[0] for x in solutions))
                    self.assertEqual(got.v_cc_min, min(x[1] for x in solutions))
                    self.assertEqual(got.v_cc_max, max(x[1] for x in solutions))
                    self.assertEqual(got.transfer_min, min(x[2] for x in solutions))
                    self.assertEqual(got.transfer_max, max(x[2] for x in solutions))
                    if n == 0 and abs(delta) <= volume:
                        base = solve_daily_oi_conservation("SYN", volume=volume, oi_prev=oi_prev, oi_curr=oi_curr)
                        self.assertEqual(
                            (got.v_oo_min, got.v_oo_max, got.v_cc_min, got.v_cc_max),
                            (base.v_oo_min, base.v_oo_max, base.v_cc_min, base.v_cc_max),
                        )



if __name__ == "__main__":
    unittest.main()
