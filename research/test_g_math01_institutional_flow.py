"""SQRC V3.1 G-MATH01 V0.2 机构资金数学单元测试与静态复审整改反例验证。

测试结构：
  - 保留全部 12 项 V0.1 原有测试（仅将涉及已整改 V0.1 缺陷的字段/语义更新为 V0.2 规范并逐项注明）。
  - 新增 10 项针对 Issue #283 ChatGPT 静态复审 8 条意见的专项边界与反例测试（共 22 项）。
"""

from __future__ import annotations

import itertools
import math
import unittest

import numpy as np

import research.g_math01_institutional_flow as gmath01
from research.g_math01_institutional_flow import (
    BivariateHawkesParams,
    BurstSegmentationConfig,
    CALIBRATION_STATUS,
    GMath01ReasonCode,
    HawkesRegime,
    HeuristicStateFilterConfig,
    InstitutionalState,
    MODEL_TYPE,
    MarkSpec,
    OrderFlowEvent,
    POSTERIOR_TAG,
    PRODUCTION_WEIGHT,
    RESEARCH_ONLY,
    UNCERTAINTY_BAND_WARNING,
    UnivariateHawkesParams,
    analyze_institutional_flow,
    evaluate_bivariate_hawkes,
    evaluate_univariate_hawkes,
    filter_events_pit,
    naive_fixed_window_cluster,
    run_sequential_heuristic_state_filter,
    segment_bursts_online_hawkes,
    simulate_bivariate_hawkes,
    simulate_univariate_hawkes,
)


def _brute_force_univariate_lambda_pre(
    timestamps: list[float], sizes: list[float], params: UnivariateHawkesParams
) -> list[float]:
    out = []
    for i, ti in enumerate(timestamps):
        acc = 0.0
        for j in range(i):
            gj = params.mark_spec.evaluate(sizes[j])
            acc += params.alpha * gj * math.exp(-params.beta * (ti - timestamps[j]))
        out.append(params.mu + acc)
    return out


def _brute_force_bivariate_lambda_pre(
    events: list[OrderFlowEvent], params: BivariateHawkesParams
) -> list[tuple[float, float]]:
    out = []
    for i, ev_i in enumerate(events):
        l0 = params.mu[0]
        l1 = params.mu[1]
        for j in range(i):
            ev_j = events[j]
            d = ev_j.dim
            if d is None:
                continue
            dt = ev_i.timestamp - ev_j.timestamp
            gj = params.mark_spec.evaluate(ev_j.size)
            l0 += params.alpha[0][d] * gj * math.exp(-params.beta[0][d] * dt)
            l1 += params.alpha[1][d] * gj * math.exp(-params.beta[1][d] * dt)
        out.append((l0, l1))
    return out


# ===========================================================================
# 一、保留 V0.1 全部 12 项核心测试（按 V0.2 整改字段同步更新）
# ===========================================================================
class TestGMath01Governance(unittest.TestCase):
    def test_governance_constants(self) -> None:
        """[V0.1-preserved #1] 模块治理常量冻结为 RESEARCH_ONLY / PRODUCTION_WEIGHT = 0.0。"""
        self.assertEqual(PRODUCTION_WEIGHT, 0.0)
        self.assertEqual(CALIBRATION_STATUS, "UNCALIBRATED")
        self.assertTrue(RESEARCH_ONLY)
        self.assertEqual(MODEL_TYPE, "HEURISTIC_STATE_FILTER_PSEUDO_POSTERIOR")
        self.assertEqual(POSTERIOR_TAG, "UNCALIBRATED_HEURISTIC_PSEUDO_POSTERIOR")
        self.assertEqual(UNCERTAINTY_BAND_WARNING, "NOT_A_PROBABILITY_CREDIBLE_INTERVAL")


class TestHawkesExactnessAndStationarity(unittest.TestCase):
    def test_univariate_recursive_matches_brute_force(self) -> None:
        """[V0.1-preserved #2] 单变量 O(N) 递归强度与 O(N^2) 暴力公式精确一致（ordered 序列模式）。"""
        mark_spec = MarkSpec(mode="log", scale=50.0, kappa=0.6)
        ts = [0.0, 0.12, 0.12, 0.35, 1.20, 1.25, 3.80]
        sz = [100.0, 250.0, 50.0, 800.0, 20.0, 400.0, 150.0]
        params = UnivariateHawkesParams(
            mu=0.5,
            alpha=0.8,
            beta=2.5,
            mark_spec=mark_spec,
            expected_mark=mark_spec.empirical_expected_mark(sz),
        )

        # V0.2: 显式指定 simultaneous_mode="ordered" 对应按输入顺序逐笔暴力公式
        rep = evaluate_univariate_hawkes(ts, sz, params, t_start=0.0, t_end=4.0, simultaneous_mode="ordered")
        bf = _brute_force_univariate_lambda_pre(ts, sz, params)
        for step, expected in zip(rep.steps, bf):
            self.assertAlmostEqual(step.lambda_pre, expected, places=11)

    def test_bivariate_recursive_matches_brute_force_and_spectral_radius(self) -> None:
        """[V0.1-preserved #3] 双变量 O(N) 递归强度与暴力公式、谱半径特征值精确一致。"""
        mark_spec = MarkSpec(mode="log", scale=100.0, kappa=0.4)
        events = [
            OrderFlowEvent(0.0, 1, 100.0),
            OrderFlowEvent(0.08, 1, 300.0),
            OrderFlowEvent(0.08, -1, 150.0),  # simultaneous dt == 0
            OrderFlowEvent(0.22, -1, 500.0),
            OrderFlowEvent(0.95, 1, 80.0),
            OrderFlowEvent(1.02, 1, 220.0),
        ]
        em_buy = mark_spec.empirical_expected_mark([e.size for e in events if e.side == 1])
        em_sell = mark_spec.empirical_expected_mark([e.size for e in events if e.side == -1])
        params = BivariateHawkesParams(
            mu=(0.4, 0.35),
            alpha=((0.7, 0.25), (0.3, 0.65)),
            beta=((2.0, 1.8), (1.9, 2.1)),
            mark_spec=mark_spec,
            expected_marks=(em_buy, em_sell),
        )
        eig_max = float(np.max(np.abs(np.linalg.eigvals(params.branching_matrix))))
        self.assertAlmostEqual(params.spectral_radius, eig_max, places=12)
        self.assertTrue(params.is_stationary)

        rep = evaluate_bivariate_hawkes(
            events, params, t_start=0.0, t_end=1.5, simultaneous_mode="ordered"
        )
        bf = _brute_force_bivariate_lambda_pre(events, params)
        for step, (exp0, exp1) in zip(rep.steps, bf):
            self.assertAlmostEqual(step.lambda_buy_pre, exp0, places=11)
            self.assertAlmostEqual(step.lambda_sell_pre, exp1, places=11)

    def test_stationarity_boundaries_and_supercritical_rejection(self) -> None:
        """[V0.1-preserved #4] Poisson / 亚临界 / 临界 / 超临界边界判定与超临界仿真拒绝。"""
        p_pois = UnivariateHawkesParams(mu=1.0, alpha=0.0, beta=2.0, mark_spec=MarkSpec(mode="unit"))
        self.assertEqual(p_pois.branching_ratio, 0.0)
        self.assertEqual(p_pois.regime, HawkesRegime.POISSON)
        self.assertTrue(p_pois.is_stationary)

        p_sub = UnivariateHawkesParams(mu=1.0, alpha=1.2, beta=2.0, mark_spec=MarkSpec(mode="unit"))
        self.assertAlmostEqual(p_sub.branching_ratio, 0.6)
        self.assertEqual(p_sub.regime, HawkesRegime.SUBCRITICAL_STATIONARY)
        self.assertTrue(p_sub.is_stationary)

        for alpha in (2.0, 2.5):
            p_sup = UnivariateHawkesParams(
                mu=1.0, alpha=alpha, beta=2.0, mark_spec=MarkSpec(mode="unit")
            )
            self.assertFalse(p_sup.is_stationary)
            self.assertEqual(p_sup.regime, HawkesRegime.CRITICAL_OR_SUPERCRITICAL)
            rep = evaluate_univariate_hawkes([0.1, 0.2], [1.0, 1.0], p_sup)
            self.assertIn(GMath01ReasonCode.SUPERCRITICAL_HAWKES_WARNING, rep.reason_codes)
            self.assertIsNone(rep.endogenous_fraction_theoretical)
            with self.assertRaises(ValueError):
                simulate_univariate_hawkes(p_sup, horizon=10.0, seed=1)

        b_sup = BivariateHawkesParams(
            mu=(0.5, 0.5),
            alpha=((1.5, 1.0), (1.0, 1.5)),
            beta=((2.0, 2.0), (2.0, 2.0)),
            mark_spec=MarkSpec(mode="unit"),
        )
        self.assertGreaterEqual(b_sup.spectral_radius, 1.0)
        self.assertFalse(b_sup.is_stationary)
        self.assertIsNone(b_sup.stationary_intensity)
        self.assertIsNone(b_sup.endogenous_fraction_total)
        with self.assertRaises(ValueError):
            simulate_bivariate_hawkes(b_sup, horizon=10.0, seed=1)


class TestCausalPrefixInvariance(unittest.TestCase):
    def test_strict_anti_lookahead_across_entire_pipeline(self) -> None:
        """[V0.1-preserved #5] 全流水线严格因果前缀不变性（误差 < 1e-15）。"""
        mark_spec = MarkSpec(mode="log", scale=100.0, kappa=0.5)
        params = BivariateHawkesParams(
            mu=(0.5, 0.5),
            alpha=((0.9, 0.2), (0.2, 0.85)),
            beta=((2.2, 2.0), (2.0, 2.2)),
            mark_spec=mark_spec,
            expected_marks=(1.65, 1.65),
        )
        events = [
            OrderFlowEvent(0.0, 1, 100.0, aggressor_score=0.8, oi_open_min_frac=0.6, oi_open_max_frac=0.9, oi_available_at=0.0),
            OrderFlowEvent(0.09, 1, 300.0, aggressor_score=0.9),
            OrderFlowEvent(0.18, 1, 450.0, aggressor_score=0.75),
            OrderFlowEvent(0.26, -1, 120.0, aggressor_score=-0.3, is_multi_leg_candidate=True),
            OrderFlowEvent(2.50, -1, 80.0, aggressor_score=-0.6, quote_valid=False),
            OrderFlowEvent(2.58, -1, 600.0, aggressor_score=-0.95, oi_open_min_frac=0.7, oi_open_max_frac=1.0, oi_available_at=2.58),
            OrderFlowEvent(2.65, -1, 500.0, aggressor_score=-0.85),
            OrderFlowEvent(6.00, 1, 10.0, aggressor_score=0.1),
        ]
        full = analyze_institutional_flow(events, params)
        for k in range(1, len(events)):
            pref = analyze_institutional_flow(events[:k], params)
            for i in range(k):
                self.assertAlmostEqual(
                    pref.bivariate_hawkes.steps[i].lambda_buy_pre,
                    full.bivariate_hawkes.steps[i].lambda_buy_pre,
                    places=15,
                )
                self.assertAlmostEqual(
                    pref.bivariate_hawkes.steps[i].lambda_sell_pre,
                    full.bivariate_hawkes.steps[i].lambda_sell_pre,
                    places=15,
                )
                self.assertEqual(
                    pref.burst_assignments[i].burst_id,
                    full.burst_assignments[i].burst_id,
                )
                self.assertEqual(
                    pref.burst_assignments[i].in_burst,
                    full.burst_assignments[i].in_burst,
                )
                for st in InstitutionalState:
                    self.assertAlmostEqual(
                        pref.heuristic_pseudo_posteriors[i].pseudo_posterior[st],
                        full.heuristic_pseudo_posteriors[i].pseudo_posterior[st],
                        places=15,
                    )


class TestHawkesVsPoissonAndBurstSegmentation(unittest.TestCase):
    def test_marked_hawkes_vs_poisson_endogenous_separation_and_ks_gof(self) -> None:
        """[V0.1-preserved #6] 标记 Hawkes vs Poisson 似然增益与时间重标度 Exp(1) KS 检验。"""
        mark_spec = MarkSpec(mode="unit")
        true_params = UnivariateHawkesParams(mu=0.6, alpha=1.2, beta=2.0, mark_spec=mark_spec)
        ts, sz = simulate_univariate_hawkes(true_params, horizon=250.0, seed=123, size_sampler="unit")
        self.assertGreater(len(ts), 150)

        rep_true = evaluate_univariate_hawkes(ts, sz, true_params, t_start=0.0, t_end=250.0)
        emp_rate = len(ts) / 250.0
        pois_params = UnivariateHawkesParams(mu=emp_rate, alpha=0.0, beta=2.0, mark_spec=mark_spec)
        rep_pois = evaluate_univariate_hawkes(ts, sz, pois_params, t_start=0.0, t_end=250.0)

        assert rep_true.log_likelihood is not None and rep_pois.log_likelihood is not None
        self.assertGreater(rep_true.log_likelihood - rep_pois.log_likelihood, 50.0)
        assert rep_true.time_rescaling.ks_p_value_approx is not None
        assert rep_pois.time_rescaling.ks_p_value_approx is not None
        self.assertGreater(rep_true.time_rescaling.ks_p_value_approx, 0.05)
        self.assertLess(rep_pois.time_rescaling.ks_p_value_approx, 0.01)

        # Bivariate time-rescaling KS test
        biv_params = BivariateHawkesParams(
            mu=(0.4, 0.4),
            alpha=((0.7, 0.25), (0.25, 0.7)),
            beta=((2.0, 2.0), (2.0, 2.0)),
            mark_spec=MarkSpec(mode="unit"),
        )
        biv_events = simulate_bivariate_hawkes(biv_params, horizon=220.0, seed=77)
        rep_biv = evaluate_bivariate_hawkes(biv_events, biv_params, t_start=0.0, t_end=220.0)
        assert rep_biv.time_rescaling_buy.ks_p_value_approx is not None
        assert rep_biv.time_rescaling_sell.ks_p_value_approx is not None
        self.assertGreater(rep_biv.time_rescaling_buy.ks_p_value_approx, 0.05)
        self.assertGreater(rep_biv.time_rescaling_sell.ks_p_value_approx, 0.05)

    def test_online_hawkes_burst_fixes_naive_100ms_boundary_splitting(self) -> None:
        """[V0.1-preserved #7] 115ms 机构拆单反例：100ms 硬窗口碎成 6 簇，Hawkes 在线聚类合并为 1 簇。"""
        ts = [0.0, 0.115, 0.230, 0.345, 0.460, 0.575]
        naive_ids = naive_fixed_window_cluster(ts, window_sec=0.100)
        self.assertEqual(len(set(naive_ids)), 6)

        mark_spec = MarkSpec(mode="log", scale=100.0, kappa=0.5)
        events = [OrderFlowEvent(t, 1, 300.0, aggressor_score=0.9) for t in ts]
        em = mark_spec.empirical_expected_mark([e.size for e in events])
        params = BivariateHawkesParams(
            mu=(0.4, 0.4),
            alpha=((1.0, 0.15), (0.15, 1.0)),
            beta=((2.5, 2.5), (2.5, 2.5)),
            mark_spec=mark_spec,
            expected_marks=(em, em),
        )
        rep = evaluate_bivariate_hawkes(events, params)
        bursts = segment_bursts_online_hawkes(rep, BurstSegmentationConfig())
        burst_ids = {b.burst_id for b in bursts if b.burst_id is not None}
        self.assertEqual(len(burst_ids), 1)
        self.assertTrue(all(b.in_burst for b in bursts))


class TestEdgeCasesAndNumericalSafety(unittest.TestCase):
    def test_empty_single_simultaneous_and_non_monotonic(self) -> None:
        """[V0.1-preserved #8] 空流、单事件、同时戳与非单调时间戳异常拦截。"""
        up = UnivariateHawkesParams(mu=0.5, alpha=0.4, beta=2.0, mark_spec=MarkSpec(mode="unit"))
        rep_empty = evaluate_univariate_hawkes([], None, up)
        self.assertEqual(len(rep_empty.steps), 0)
        self.assertIsNone(rep_empty.log_likelihood)
        self.assertIn(GMath01ReasonCode.EMPTY_EVENT_STREAM, rep_empty.reason_codes)

        rep_single = evaluate_univariate_hawkes([1.0], [10.0], up, t_start=0.0, t_end=2.0)
        self.assertEqual(len(rep_single.steps), 1)
        self.assertAlmostEqual(rep_single.steps[0].lambda_pre, 0.5, places=12)

        rep_sim = evaluate_univariate_hawkes([1.0, 1.0, 1.0], [10.0, 20.0, 30.0], up)
        self.assertEqual(len(rep_sim.steps), 3)
        self.assertEqual(rep_sim.simultaneous_event_count, 2)

        with self.assertRaises(ValueError):
            evaluate_univariate_hawkes([1.0, 0.5], [10.0, 10.0], up)

        bp = BivariateHawkesParams(
            mu=(0.5, 0.5),
            alpha=((0.4, 0.1), (0.1, 0.4)),
            beta=((2.0, 2.0), (2.0, 2.0)),
            mark_spec=MarkSpec(mode="unit"),
        )
        res_empty = analyze_institutional_flow([], bp)
        self.assertEqual(res_empty.burst_count, 0)
        self.assertEqual(len(res_empty.heuristic_pseudo_posteriors), 0)

    def test_extreme_marks_and_huge_time_gaps_no_overflow(self) -> None:
        """[V0.1-preserved #9] 极端成交量标记与超大时间跨度（1e8 秒）无溢出/NaN。"""
        mark_spec = MarkSpec(mode="power", scale=10.0, gamma=2.0, max_mark=50.0)
        up = UnivariateHawkesParams(
            mu=0.5, alpha=0.01, beta=2.0, mark_spec=mark_spec, expected_mark=5.0
        )
        ts = [0.0, 1e-9, 1e8, 1e8 + 0.01]
        sz = [1e-6, 1e12, 1e9, 1e-3]
        rep = evaluate_univariate_hawkes(ts, sz, up)
        assert rep.log_likelihood is not None and math.isfinite(rep.log_likelihood)
        for s in rep.steps:
            self.assertTrue(math.isfinite(s.lambda_pre))
            self.assertTrue(math.isfinite(s.lambda_post))
            self.assertLessEqual(s.mark, 50.0)


class TestHeuristicPseudoPosteriorProperties(unittest.TestCase):
    def setUp(self) -> None:
        self.mark_spec = MarkSpec(mode="log", scale=100.0, kappa=0.5)
        self.params = BivariateHawkesParams(
            mu=(0.5, 0.5),
            alpha=((0.8, 0.15), (0.15, 0.8)),
            beta=((2.0, 2.0), (2.0, 2.0)),
            mark_spec=self.mark_spec,
            expected_marks=(1.6, 1.6),
        )

    def test_simplex_band_entropy_and_tags(self) -> None:
        """[V0.1-preserved #10，按 V0.2 整改更新] 单纯形归一、非可信区间包络、香农熵与治理标签。"""
        events = [
            OrderFlowEvent(0.0, 1, 500.0, aggressor_score=0.95, oi_open_min_frac=0.7, oi_open_max_frac=1.0, oi_available_at=0.0),
            OrderFlowEvent(0.05, 1, 600.0, aggressor_score=0.90),
            OrderFlowEvent(0.10, 1, 700.0, aggressor_score=0.95),
        ]
        res = analyze_institutional_flow(events, self.params)
        for post in res.heuristic_pseudo_posteriors:
            self.assertEqual(post.model_type, MODEL_TYPE)
            self.assertEqual(post.posterior_tag, POSTERIOR_TAG)
            self.assertEqual(post.uncertainty_band_warning, UNCERTAINTY_BAND_WARNING)
            self.assertEqual(post.calibration_status, CALIBRATION_STATUS)
            self.assertEqual(post.production_weight, 0.0)
            self.assertIn(GMath01ReasonCode.UNCALIBRATED_HEURISTIC_PSEUDO_POSTERIOR, post.reason_codes)
            self.assertIn(GMath01ReasonCode.NOT_A_PROBABILITY_CREDIBLE_INTERVAL, post.reason_codes)
            self.assertIn(GMath01ReasonCode.COUNTERPARTY_IDENTITY_UNOBSERVABLE, post.reason_codes)

            total = sum(post.pseudo_posterior.values())
            self.assertAlmostEqual(total, 1.0, places=12)
            for st in InstitutionalState:
                val = post.pseudo_posterior[st]
                lo, hi = post.uncalibrated_heuristic_band[st]
                self.assertLessEqual(lo, val + 1e-12)
                self.assertGreaterEqual(hi, val - 1e-12)
                self.assertGreaterEqual(lo, 0.0)
                self.assertLessEqual(hi, 1.0)
            self.assertGreaterEqual(post.shannon_entropy_bits, 0.0)
            self.assertLessEqual(post.shannon_entropy_bits, 2.0 + 1e-12)

        last = res.heuristic_pseudo_posteriors[-1]
        self.assertGreater(
            last.pseudo_posterior[InstitutionalState.ACCUMULATION_BUY],
            last.pseudo_posterior[InstitutionalState.DISTRIBUTION_SELL],
        )
        self.assertGreater(last.pseudo_odds_ratio_vs_baseline_buy_vs_sell, 5.0)
        self.assertGreater(last.pseudo_odds_ratio_vs_baseline_inst_vs_noise, 2.0)

    def test_uninformative_score_invariance_quote_and_oi(self) -> None:
        """[V0.1-preserved #11，按 V0.2 整改更新] 缺失主动性与宽泛 OI 区间均严格零信息注入。"""
        # 1. quote_valid=True 且 aggressor_score=None 与 quote_valid=False 均触发无报价主动性门控；
        #    注意 V0.2 中 quote_valid=False 还会将 side 降级为 UNKNOWN，因此此处对比同为 UNKNOWN 方向的两条记录：
        ev_unknown_missing = [OrderFlowEvent(0.0, 0, 200.0, aggressor_score=None, quote_valid=True)]
        ev_invalid_quote = [OrderFlowEvent(0.0, 1, 200.0, aggressor_score=1.0, quote_valid=False)]
        r1 = analyze_institutional_flow(ev_unknown_missing, self.params).heuristic_pseudo_posteriors[0]
        r2 = analyze_institutional_flow(ev_invalid_quote, self.params).heuristic_pseudo_posteriors[0]
        self.assertIn(GMath01ReasonCode.QUOTE_GATED_UNINFORMATIVE, r2.reason_codes)
        self.assertIn(GMath01ReasonCode.UNKNOWN_SIDE_EXCLUDED_FROM_DIRECTIONAL_HAWKES, r2.reason_codes)
        for st in InstitutionalState:
            self.assertAlmostEqual(r1.pseudo_posterior[st], r2.pseudo_posterior[st], places=15)

        # 2. 宽泛 OI 区间 [0, 1]（即使 oi_available_at 满足 PIT）仍保持零信息注入
        ev_no_oi = [OrderFlowEvent(0.0, 1, 200.0, oi_open_min_frac=None, oi_open_max_frac=None)]
        ev_ambig_oi = [
            OrderFlowEvent(0.0, 1, 200.0, oi_open_min_frac=0.0, oi_open_max_frac=1.0, oi_available_at=0.0)
        ]
        o1 = analyze_institutional_flow(ev_no_oi, self.params).heuristic_pseudo_posteriors[0]
        o2 = analyze_institutional_flow(ev_ambig_oi, self.params).heuristic_pseudo_posteriors[0]
        self.assertIn(GMath01ReasonCode.OI_INTERVAL_AMBIGUOUS_UNINFORMATIVE, o2.reason_codes)
        for st in InstitutionalState:
            self.assertAlmostEqual(o1.pseudo_posterior[st], o2.pseudo_posterior[st], places=15)

    def test_prior_sensitivity_and_multileg_hedge_separation(self) -> None:
        """[V0.1-preserved #12] 基准先验敏感性与双边多腿组合 HEDGE_OR_SPREAD 分离。"""
        ev = [OrderFlowEvent(0.0, 1, 150.0, aggressor_score=0.2)]
        cfg_low = HeuristicStateFilterConfig(baseline_prior=(0.05, 0.15, 0.20, 0.60))
        cfg_high = HeuristicStateFilterConfig(baseline_prior=(0.45, 0.15, 0.15, 0.25))
        p_low = analyze_institutional_flow(ev, self.params, filter_config=cfg_low).heuristic_pseudo_posteriors[0]
        p_high = analyze_institutional_flow(ev, self.params, filter_config=cfg_high).heuristic_pseudo_posteriors[0]
        self.assertGreater(
            p_high.pseudo_posterior[InstitutionalState.ACCUMULATION_BUY],
            p_low.pseudo_posterior[InstitutionalState.ACCUMULATION_BUY],
        )

        hedge_events = [
            OrderFlowEvent(0.0, 1, 300.0, aggressor_score=0.05, is_multi_leg_candidate=True),
            OrderFlowEvent(0.02, -1, 300.0, aggressor_score=-0.05, is_multi_leg_candidate=True),
            OrderFlowEvent(0.04, 1, 300.0, aggressor_score=0.0, is_multi_leg_candidate=True),
            OrderFlowEvent(0.06, -1, 300.0, aggressor_score=0.0, is_multi_leg_candidate=True),
        ]
        res_h = analyze_institutional_flow(hedge_events, self.params).heuristic_pseudo_posteriors[-1]
        self.assertEqual(
            max(res_h.pseudo_posterior, key=lambda k: res_h.pseudo_posterior[k]),
            InstitutionalState.HEDGE_OR_SPREAD,
        )


# ===========================================================================
# 二、V0.2 新增 10 项静态复审整改专项测试（覆盖 ChatGPT 全部 8 条意见）
# ===========================================================================
class TestV02ReviewFixes(unittest.TestCase):
    def test_non_finite_and_invalid_parameters_rejected(self) -> None:
        """[V0.2-new #13 | 对应复审#8] NaN / ±inf / 负参数 / 非法窗口均被硬拦截。"""
        unit = MarkSpec(mode="unit")
        for bad in (float("nan"), float("inf"), float("-inf"), -1.0, 0.0):
            with self.assertRaises(ValueError):
                UnivariateHawkesParams(mu=bad, alpha=0.5, beta=2.0, mark_spec=unit)
            with self.assertRaises(ValueError):
                UnivariateHawkesParams(mu=1.0, alpha=0.5, beta=bad, mark_spec=unit)
        for bad_alpha in (float("nan"), float("inf"), float("-inf"), -0.1):
            with self.assertRaises(ValueError):
                UnivariateHawkesParams(mu=1.0, alpha=bad_alpha, beta=2.0, mark_spec=unit)

        valid_u = UnivariateHawkesParams(mu=1.0, alpha=0.5, beta=2.0, mark_spec=unit)
        with self.assertRaises(ValueError):
            evaluate_univariate_hawkes([float("nan")], [1.0], valid_u)
        with self.assertRaises(ValueError):
            evaluate_univariate_hawkes([0.0], [float("inf")], valid_u)
        with self.assertRaises(ValueError):
            evaluate_univariate_hawkes([], None, valid_u, t_start=5.0, t_end=2.0)
        with self.assertRaises(ValueError):
            evaluate_univariate_hawkes([], None, valid_u, t_start=0.0, t_end=float("inf"))
        with self.assertRaises(ValueError):
            evaluate_univariate_hawkes([], None, valid_u, simultaneous_mode="invalid")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            OrderFlowEvent(timestamp=10.0, side=1, size=100.0, event_time=10.0, available_at=9.0)

    def test_empty_window_exact_log_likelihood_univariate_and_bivariate(self) -> None:
        """[V0.2-new #14 | 对应复审#8] 空窗口 [0, T] 精确闭式对数似然 ll = -mu * T。"""
        up = UnivariateHawkesParams(mu=0.75, alpha=0.4, beta=2.0, mark_spec=MarkSpec(mode="unit"))
        rep_u = evaluate_univariate_hawkes([], None, up, t_start=0.0, t_end=10.0)
        self.assertIsNotNone(rep_u.log_likelihood)
        assert rep_u.log_likelihood is not None
        self.assertAlmostEqual(rep_u.log_likelihood, -7.5, places=12)

        bp = BivariateHawkesParams(
            mu=(0.4, 0.6),
            alpha=((0.3, 0.1), (0.1, 0.3)),
            beta=((2.0, 2.0), (2.0, 2.0)),
            mark_spec=MarkSpec(mode="unit"),
        )
        rep_b = evaluate_bivariate_hawkes([], bp, t_start=2.0, t_end=12.0)
        self.assertIsNotNone(rep_b.log_likelihood)
        assert rep_b.log_likelihood is not None
        self.assertAlmostEqual(rep_b.log_likelihood, -10.0, places=12)

    def test_oi_pit_available_at_blocks_eod_intraday_leakage(self) -> None:
        """[V0.2-new #15 | 对应复审#4] 日终 OI（oi_available_at > event_time）及缺失 available_at 严格阻断。"""
        bp = BivariateHawkesParams(
            mu=(0.5, 0.5),
            alpha=((0.6, 0.1), (0.1, 0.6)),
            beta=((2.0, 2.0), (2.0, 2.0)),
            mark_spec=MarkSpec(mode="unit"),
        )
        ev_no_oi = [OrderFlowEvent(3600.0, 1, 500.0, aggressor_score=0.7)]
        # 日终 OI 在盘后 t=86400 才可观测，绝不能泄漏到盘中 t=3600
        ev_eod_leak = [
            OrderFlowEvent(
                3600.0, 1, 500.0, aggressor_score=0.7,
                oi_open_min_frac=0.85, oi_open_max_frac=1.0,
                event_time=3600.0, available_at=3600.0, oi_available_at=86400.0,
            )
        ]
        # 缺失 oi_available_at 亦默认 fail-closed 阻断
        ev_missing_avail = [
            OrderFlowEvent(
                3600.0, 1, 500.0, aggressor_score=0.7,
                oi_open_min_frac=0.85, oi_open_max_frac=1.0,
                oi_available_at=None,
            )
        ]
        # 若 oi_available_at <= event_time，则合规生效并推高建仓伪后验
        ev_pit_valid = [
            OrderFlowEvent(
                3600.0, 1, 500.0, aggressor_score=0.7,
                oi_open_min_frac=0.85, oi_open_max_frac=1.0,
                oi_available_at=3600.0,
            )
        ]

        p_base = analyze_institutional_flow(ev_no_oi, bp).heuristic_pseudo_posteriors[0]
        p_leak = analyze_institutional_flow(ev_eod_leak, bp).heuristic_pseudo_posteriors[0]
        p_miss = analyze_institutional_flow(ev_missing_avail, bp).heuristic_pseudo_posteriors[0]
        p_valid = analyze_institutional_flow(ev_pit_valid, bp).heuristic_pseudo_posteriors[0]

        self.assertIn(GMath01ReasonCode.OI_PIT_FUTURE_LEAK_BLOCKED, p_leak.reason_codes)
        self.assertEqual(p_leak.observation_summary["oi_pit_status"], "BLOCKED_FUTURE_AVAILABLE_AT")
        self.assertIn(GMath01ReasonCode.OI_MISSING_AVAILABLE_AT_BLOCKED, p_miss.reason_codes)
        self.assertIn(GMath01ReasonCode.OI_INTERVAL_APPLIED, p_valid.reason_codes)

        for st in InstitutionalState:
            self.assertAlmostEqual(p_base.pseudo_posterior[st], p_leak.pseudo_posterior[st], places=15)
            self.assertAlmostEqual(p_base.pseudo_posterior[st], p_miss.pseudo_posterior[st], places=15)
        self.assertGreater(
            p_valid.pseudo_posterior[InstitutionalState.ACCUMULATION_BUY],
            p_base.pseudo_posterior[InstitutionalState.ACCUMULATION_BUY],
        )

    def test_filter_events_pit_blocks_future_available_at_records(self) -> None:
        """[V0.2-new #16 | 对应复审#4/#8] as_of PIT 过滤严格排除 available_at > as_of 的延迟回报。"""
        bp = BivariateHawkesParams(
            mu=(0.5, 0.5),
            alpha=((0.6, 0.1), (0.1, 0.6)),
            beta=((2.0, 2.0), (2.0, 2.0)),
            mark_spec=MarkSpec(mode="unit"),
        )
        events = [
            OrderFlowEvent(1.0, 1, 100.0, event_time=1.0, available_at=1.0),
            OrderFlowEvent(2.0, 1, 500.0, event_time=2.0, available_at=10.0),  # 延迟暗池回报
            OrderFlowEvent(3.0, -1, 100.0, event_time=3.0, available_at=3.0),
        ]
        filtered = filter_events_pit(events, as_of=5.0)
        self.assertEqual(len(filtered), 2)
        self.assertEqual([e.timestamp for e in filtered], [1.0, 3.0])

        res_asof = analyze_institutional_flow(events, bp, as_of=5.0)
        self.assertEqual(len(res_asof.bivariate_hawkes.steps), 2)

    def test_quote_invalid_unknown_side_excluded_from_directional_hawkes(self) -> None:
        """[V0.2-new #17 | 对应复审#4] quote_valid=False 不得用虚假 ±1 驱动买卖方向 Hawkes 激励。"""
        bp = BivariateHawkesParams(
            mu=(0.5, 0.5),
            alpha=((1.0, 0.1), (0.1, 1.0)),
            beta=((2.0, 2.0), (2.0, 2.0)),
            mark_spec=MarkSpec(mode="unit"),
        )
        evs_plus = [
            OrderFlowEvent(0.0, 1, 300.0, aggressor_score=0.95, quote_valid=False),
            OrderFlowEvent(0.1, 1, 400.0, aggressor_score=0.90, quote_valid=False),
        ]
        evs_minus = [
            OrderFlowEvent(0.0, -1, 300.0, aggressor_score=-0.95, quote_valid=False),
            OrderFlowEvent(0.1, -1, 400.0, aggressor_score=-0.90, quote_valid=False),
        ]
        evs_zero = [
            OrderFlowEvent(0.0, 0, 300.0, aggressor_score=None, quote_valid=False),
            OrderFlowEvent(0.1, None, 400.0, aggressor_score=None, quote_valid=False),
        ]

        r_plus = analyze_institutional_flow(evs_plus, bp)
        r_minus = analyze_institutional_flow(evs_minus, bp)
        r_zero = analyze_institutional_flow(evs_zero, bp)

        for r in (r_plus, r_minus, r_zero):
            self.assertEqual(r.bivariate_hawkes.unknown_side_count, 2)
            self.assertAlmostEqual(r.bivariate_hawkes.side_uncertainty_ratio, 1.0, places=12)
            self.assertIn(
                GMath01ReasonCode.UNKNOWN_SIDE_EXCLUDED_FROM_DIRECTIONAL_HAWKES,
                r.bivariate_hawkes.reason_codes,
            )
            for s in r.bivariate_hawkes.steps:
                self.assertEqual(s.side_effective, 0)
                # 无虚假方向激励：强度严格保持在基线 mu
                self.assertAlmostEqual(s.lambda_buy_pre, 0.5, places=12)
                self.assertAlmostEqual(s.lambda_sell_pre, 0.5, places=12)
                self.assertAlmostEqual(s.lambda_buy_post, 0.5, places=12)
                self.assertAlmostEqual(s.lambda_sell_post, 0.5, places=12)

        # +1 / -1 / 0 三组 quote_valid=False 输入产生完全相同的伪后验
        for st in InstitutionalState:
            self.assertAlmostEqual(
                r_plus.heuristic_pseudo_posteriors[-1].pseudo_posterior[st],
                r_minus.heuristic_pseudo_posteriors[-1].pseudo_posterior[st],
                places=15,
            )
            self.assertAlmostEqual(
                r_plus.heuristic_pseudo_posteriors[-1].pseudo_posterior[st],
                r_zero.heuristic_pseudo_posteriors[-1].pseudo_posterior[st],
                places=15,
            )

    def test_bivariate_stationary_endogenous_ratio_vs_spectral_radius_counterexample(self) -> None:
        """[V0.2-new #18 | 对应复审#5] 非对称双变量反例：eta_total = 1 - sum(mu)/sum((I-Gamma)^-1 mu) != rho(Gamma)。"""
        # Gamma = [[0.2, 0.05], [0.05, 0.8]], mu = (1.0, 0.1)
        bp = BivariateHawkesParams(
            mu=(1.0, 0.1),
            alpha=((0.4, 0.1), (0.1, 1.6)),
            beta=((2.0, 2.0), (2.0, 2.0)),
            mark_spec=MarkSpec(mode="unit"),
        )
        rho = bp.spectral_radius
        lam_bar = bp.stationary_intensity
        eta_ch = bp.endogenous_fraction_per_channel
        eta_tot = bp.endogenous_fraction_total
        assert lam_bar is not None and eta_ch is not None and eta_tot is not None

        # 解析验证：(I - Gamma) bar_lambda = mu
        lhs = (np.eye(2) - bp.branching_matrix) @ np.array(lam_bar)
        self.assertAlmostEqual(float(lhs[0]), 1.0, places=12)
        self.assertAlmostEqual(float(lhs[1]), 0.1, places=12)

        # 关键反例：rho(Gamma) ≈ 0.8041，而真实稳态总内生比例 eta_total ≈ 0.4787，两者相差 > 0.30！
        self.assertGreater(rho, 0.80)
        self.assertLess(eta_tot, 0.50)
        self.assertGreater(abs(rho - eta_tot), 0.30)
        self.assertLess(eta_ch[0], eta_ch[1])

        # Ogata 蒙特卡洛仿真独立验证：经验总到达率接近 sum(bar_lambda)，经验内生占比接近 eta_total 而非 rho
        sim_events = simulate_bivariate_hawkes(bp, horizon=12000.0, seed=2026)
        emp_total_rate = len(sim_events) / 12000.0
        theo_total_rate = lam_bar[0] + lam_bar[1]
        self.assertAlmostEqual(emp_total_rate, theo_total_rate, delta=0.15)
        emp_endo_frac = 1.0 - (bp.mu[0] + bp.mu[1]) / emp_total_rate
        self.assertLess(abs(emp_endo_frac - eta_tot), 0.05)
        self.assertGreater(abs(emp_endo_frac - rho), 0.25)

    def test_expected_mark_consistency_and_mismatch_diagnostics(self) -> None:
        """[V0.2-new #19 | 对应复审#6] 禁止 log 标记静默默认 expected_mark=1.0，验证 Gauss-Hermite 与失配告警。"""
        log_spec = MarkSpec(mode="log", scale=100.0, kappa=0.5)
        # 1. 缺省或 <= 1.0 均抛出 ValueError
        with self.assertRaises(ValueError):
            UnivariateHawkesParams(mu=1.0, alpha=0.5, beta=2.0, mark_spec=log_spec)
        with self.assertRaises(ValueError):
            UnivariateHawkesParams(mu=1.0, alpha=0.5, beta=2.0, mark_spec=log_spec, expected_mark=1.0)
        with self.assertRaises(ValueError):
            BivariateHawkesParams(
                mu=(0.5, 0.5),
                alpha=((0.4, 0.1), (0.1, 0.4)),
                beta=((2.0, 2.0), (2.0, 2.0)),
                mark_spec=log_spec,
            )

        # 2. Gauss-Hermite 数值期望与蒙特卡洛样本均值一致
        gh_mean = log_spec.expected_mark_lognormal(lognormal_mu=4.6, lognormal_sigma=0.6)
        rng = np.random.default_rng(99)
        mc_sizes = rng.lognormal(mean=4.6, sigma=0.6, size=20000)
        mc_mean = log_spec.empirical_expected_mark(mc_sizes.tolist())
        self.assertAlmostEqual(gh_mean, mc_mean, delta=0.01)

        # 3. 当配置 expected_mark 与实际观测标记均值偏差 > 25% 且 N >= 20 时触发告警
        up_bad = UnivariateHawkesParams(
            mu=1.0, alpha=0.2, beta=2.0, mark_spec=log_spec, expected_mark=1.05
        )
        ts = [float(i) * 0.5 for i in range(30)]
        sz = [10000.0] * 30  # g(10000) ≈ 3.308 >> 1.05
        rep = evaluate_univariate_hawkes(ts, sz, up_bad)
        self.assertIn(GMath01ReasonCode.MARK_EXPECTATION_MISMATCH_WARNING, rep.reason_codes)
        assert rep.expected_mark_relative_mismatch is not None
        self.assertGreater(rep.expected_mark_relative_mismatch, 0.25)

    def test_simultaneous_timestamps_batch_permutation_invariance(self) -> None:
        """[V0.2-new #20 | 对应复审#7] simultaneous_mode='batch' 对同时戳事件输入排列严格置换不变。"""
        mark_spec = MarkSpec(mode="log", scale=100.0, kappa=0.5)
        bp = BivariateHawkesParams(
            mu=(0.4, 0.4),
            alpha=((0.8, 0.2), (0.25, 0.75)),
            beta=((2.0, 1.8), (1.9, 2.1)),
            mark_spec=mark_spec,
            expected_marks=(1.6, 1.6),
        )
        e0 = OrderFlowEvent(0.0, 1, 100.0, aggressor_score=0.5)
        batch_t1 = [
            OrderFlowEvent(0.08, 1, 300.0, aggressor_score=0.8),
            OrderFlowEvent(0.08, -1, 150.0, aggressor_score=-0.4),
            OrderFlowEvent(0.08, 1, 500.0, aggressor_score=0.9),
        ]
        e_last = OrderFlowEvent(0.25, -1, 200.0, aggressor_score=-0.6)

        ref_res = analyze_institutional_flow(
            [e0, *batch_t1, e_last], bp, t_start=0.0, t_end=1.0, simultaneous_mode="batch"
        )
        self.assertIn(GMath01ReasonCode.SIMULTANEOUS_TIMESTAMPS_BATCHED, ref_res.bivariate_hawkes.reason_codes)
        self.assertEqual(ref_res.bivariate_hawkes.simultaneous_event_count, 2)

        for perm in itertools.permutations(batch_t1):
            cur = analyze_institutional_flow(
                [e0, *perm, e_last], bp, t_start=0.0, t_end=1.0, simultaneous_mode="batch"
            )
            assert ref_res.bivariate_hawkes.log_likelihood is not None
            assert cur.bivariate_hawkes.log_likelihood is not None
            self.assertAlmostEqual(
                cur.bivariate_hawkes.log_likelihood,
                ref_res.bivariate_hawkes.log_likelihood,
                places=12,
            )
            # 后续事件（t=0.25）的强度、爆发分配与伪后验严格一致
            self.assertAlmostEqual(
                cur.bivariate_hawkes.steps[-1].lambda_buy_pre,
                ref_res.bivariate_hawkes.steps[-1].lambda_buy_pre,
                places=12,
            )
            self.assertAlmostEqual(
                cur.bivariate_hawkes.steps[-1].lambda_sell_pre,
                ref_res.bivariate_hawkes.steps[-1].lambda_sell_pre,
                places=12,
            )
            self.assertEqual(
                cur.burst_assignments[-1].burst_id,
                ref_res.burst_assignments[-1].burst_id,
            )
            for st in InstitutionalState:
                self.assertAlmostEqual(
                    cur.heuristic_pseudo_posteriors[-1].pseudo_posterior[st],
                    ref_res.heuristic_pseudo_posteriors[-1].pseudo_posterior[st],
                    places=12,
                )

    def test_heuristic_pseudo_posterior_negative_counterexamples(self) -> None:
        """[V0.2-new #21 | 对应复审#1/#2/#3/#8] 负例测试：确认已删除 _beta_normal_ci95 / CI95 / Bayes factor 声称。"""
        self.assertFalse(hasattr(gmath01, "_beta_normal_ci95"))

        bp = BivariateHawkesParams(
            mu=(0.5, 0.5),
            alpha=((0.6, 0.1), (0.1, 0.6)),
            beta=((2.0, 2.0), (2.0, 2.0)),
            mark_spec=MarkSpec(mode="unit"),
        )
        res = analyze_institutional_flow([OrderFlowEvent(0.0, 1, 200.0, aggressor_score=0.5)], bp)
        post = res.heuristic_pseudo_posteriors[0]
        self.assertFalse(hasattr(post, "credible_intervals_95"))
        self.assertFalse(hasattr(post, "bayes_factor_institutional_vs_noise"))
        self.assertFalse(hasattr(post, "bayes_factor_buy_vs_sell"))
        self.assertFalse(hasattr(res.bivariate_hawkes, "endogenous_fraction_spectral"))

        self.assertEqual(post.model_type, "HEURISTIC_STATE_FILTER_PSEUDO_POSTERIOR")
        self.assertEqual(post.uncertainty_band_warning, "NOT_A_PROBABILITY_CREDIBLE_INTERVAL")
        self.assertIn(GMath01ReasonCode.NOT_A_PROBABILITY_CREDIBLE_INTERVAL, post.reason_codes)

    def test_dynamic_prior_reversion_breaks_bayes_factor_telescoping(self) -> None:
        """[V0.2-new #22 | 对应复审#3] 反例验证：动态先验回归导致相对基准赔率比严格不等于累积单步得分比。"""
        bp = BivariateHawkesParams(
            mu=(0.5, 0.5),
            alpha=((0.4, 0.1), (0.1, 0.4)),
            beta=((2.0, 2.0), (2.0, 2.0)),
            mark_spec=MarkSpec(mode="unit"),
        )
        events = [
            OrderFlowEvent(0.0, 1, 200.0, aggressor_score=0.8),
            OrderFlowEvent(100.0, 1, 200.0, aggressor_score=0.8),  # 长静默期触发向基准回归
        ]
        cfg_rev = HeuristicStateFilterConfig(prior_reversion_rate=0.1)
        posts = analyze_institutional_flow(events, bp, filter_config=cfg_rev).heuristic_pseudo_posteriors

        # 若是静态先验标准贝叶斯更新，两步后赔率比应等于两步单步得分比之积；
        # 在动态先验回归下，长静默期稀释了第一步证据，导致最终相对基准赔率比显著小于单步得分比之积。
        prod_step_ratios = posts[0].step_score_ratio_buy_vs_sell * posts[1].step_score_ratio_buy_vs_sell
        final_por = posts[1].pseudo_odds_ratio_vs_baseline_buy_vs_sell
        self.assertLess(final_por, prod_step_ratios * 0.5)


if __name__ == "__main__":
    unittest.main()
