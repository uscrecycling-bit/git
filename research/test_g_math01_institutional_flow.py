"""SQRC V3.1 G-MATH01 机构资金数学单元测试与数学边界反例验证。"""

from __future__ import annotations

import math
import unittest

import numpy as np

from research.g_math01_institutional_flow import (
    BayesianFilterConfig,
    BivariateHawkesParams,
    BurstSegmentationConfig,
    CALIBRATION_STATUS,
    GMath01ReasonCode,
    HawkesRegime,
    InstitutionalState,
    MarkSpec,
    OrderFlowEvent,
    POSTERIOR_TAG,
    PRODUCTION_WEIGHT,
    UnivariateHawkesParams,
    analyze_institutional_flow,
    evaluate_bivariate_hawkes,
    evaluate_univariate_hawkes,
    naive_fixed_window_cluster,
    run_sequential_bayesian_inference,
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
            dt = ev_i.timestamp - ev_j.timestamp
            gj = params.mark_spec.evaluate(ev_j.size)
            d = ev_j.dim
            l0 += params.alpha[0][d] * gj * math.exp(-params.beta[0][d] * dt)
            l1 += params.alpha[1][d] * gj * math.exp(-params.beta[1][d] * dt)
        out.append((l0, l1))
    return out


class TestGMath01Governance(unittest.TestCase):
    def test_governance_constants(self) -> None:
        self.assertEqual(PRODUCTION_WEIGHT, 0.0)
        self.assertEqual(CALIBRATION_STATUS, "UNCALIBRATED")
        self.assertEqual(POSTERIOR_TAG, "UNCALIBRATED_MODEL_POSTERIOR")


class TestHawkesExactnessAndStationarity(unittest.TestCase):
    def test_univariate_recursive_matches_brute_force(self) -> None:
        params = UnivariateHawkesParams(
            mu=0.5,
            alpha=0.8,
            beta=2.5,
            mark_spec=MarkSpec(mode="log", scale=50.0, kappa=0.6),
            expected_mark=1.3,
        )
        ts = [0.0, 0.12, 0.12, 0.35, 1.20, 1.25, 3.80]
        sz = [100.0, 250.0, 50.0, 800.0, 20.0, 400.0, 150.0]

        rep = evaluate_univariate_hawkes(ts, sz, params, t_start=0.0, t_end=4.0)
        bf = _brute_force_univariate_lambda_pre(ts, sz, params)
        for step, expected in zip(rep.steps, bf):
            self.assertAlmostEqual(step.lambda_pre, expected, places=11)

    def test_bivariate_recursive_matches_brute_force_and_spectral_radius(self) -> None:
        params = BivariateHawkesParams(
            mu=(0.4, 0.35),
            alpha=((0.7, 0.25), (0.3, 0.65)),
            beta=((2.0, 1.8), (1.9, 2.1)),
            mark_spec=MarkSpec(mode="log", scale=100.0, kappa=0.4),
            expected_marks=(1.2, 1.15),
        )
        eig_max = float(np.max(np.abs(np.linalg.eigvals(params.branching_matrix))))
        self.assertAlmostEqual(params.spectral_radius, eig_max, places=12)
        self.assertTrue(params.is_stationary)

        events = [
            OrderFlowEvent(0.0, 1, 100.0),
            OrderFlowEvent(0.08, 1, 300.0),
            OrderFlowEvent(0.08, -1, 150.0),  # simultaneous dt == 0
            OrderFlowEvent(0.22, -1, 500.0),
            OrderFlowEvent(0.95, 1, 80.0),
            OrderFlowEvent(1.02, 1, 220.0),
        ]
        rep = evaluate_bivariate_hawkes(events, params, t_start=0.0, t_end=1.5)
        bf = _brute_force_bivariate_lambda_pre(events, params)
        for step, (exp0, exp1) in zip(rep.steps, bf):
            self.assertAlmostEqual(step.lambda_buy_pre, exp0, places=11)
            self.assertAlmostEqual(step.lambda_sell_pre, exp1, places=11)

    def test_stationarity_boundaries_and_supercritical_rejection(self) -> None:
        # Pure Poisson: rho == 0
        p_pois = UnivariateHawkesParams(mu=1.0, alpha=0.0, beta=2.0, mark_spec=MarkSpec(mode="unit"))
        self.assertEqual(p_pois.branching_ratio, 0.0)
        self.assertEqual(p_pois.regime, HawkesRegime.POISSON)
        self.assertTrue(p_pois.is_stationary)

        # Stationary subcritical: 0 < rho < 1
        p_sub = UnivariateHawkesParams(mu=1.0, alpha=1.2, beta=2.0, mark_spec=MarkSpec(mode="unit"))
        self.assertAlmostEqual(p_sub.branching_ratio, 0.6)
        self.assertEqual(p_sub.regime, HawkesRegime.SUBCRITICAL_STATIONARY)
        self.assertTrue(p_sub.is_stationary)

        # Critical rho == 1 and Supercritical rho > 1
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

        # Bivariate supercritical
        b_sup = BivariateHawkesParams(
            mu=(0.5, 0.5),
            alpha=((1.5, 1.0), (1.0, 1.5)),
            beta=((2.0, 2.0), (2.0, 2.0)),
            mark_spec=MarkSpec(mode="unit"),
        )
        self.assertGreaterEqual(b_sup.spectral_radius, 1.0)
        self.assertFalse(b_sup.is_stationary)
        with self.assertRaises(ValueError):
            simulate_bivariate_hawkes(b_sup, horizon=10.0, seed=1)


class TestCausalPrefixInvariance(unittest.TestCase):
    def test_strict_anti_lookahead_across_entire_pipeline(self) -> None:
        params = BivariateHawkesParams(
            mu=(0.5, 0.5),
            alpha=((0.9, 0.2), (0.2, 0.85)),
            beta=((2.2, 2.0), (2.0, 2.2)),
            mark_spec=MarkSpec(mode="log", scale=100.0, kappa=0.5),
            expected_marks=(1.25, 1.25),
        )
        events = [
            OrderFlowEvent(0.0, 1, 100.0, aggressor_score=0.8, oi_open_min_frac=0.6, oi_open_max_frac=0.9),
            OrderFlowEvent(0.09, 1, 300.0, aggressor_score=0.9),
            OrderFlowEvent(0.18, 1, 450.0, aggressor_score=0.75),
            OrderFlowEvent(0.26, -1, 120.0, aggressor_score=-0.3, is_multi_leg_candidate=True),
            OrderFlowEvent(2.50, -1, 80.0, aggressor_score=-0.6, quote_valid=False),
            OrderFlowEvent(2.58, -1, 600.0, aggressor_score=-0.95, oi_open_min_frac=0.7, oi_open_max_frac=1.0),
            OrderFlowEvent(2.65, -1, 500.0, aggressor_score=-0.85),
            OrderFlowEvent(6.00, 1, 10.0, aggressor_score=0.1),
        ]
        full = analyze_institutional_flow(events, params)
        for k in range(1, len(events)):
            pref = analyze_institutional_flow(events[:k], params)
            for i in range(k):
                # Hawkes recursive intensity prefix invariance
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
                # Online burst segmentation prefix invariance
                self.assertEqual(pref.burst_assignments[i].in_burst, full.burst_assignments[i].in_burst)
                self.assertEqual(pref.burst_assignments[i].burst_id, full.burst_assignments[i].burst_id)
                # Sequential Bayesian posterior prefix invariance
                for st in InstitutionalState:
                    self.assertAlmostEqual(
                        pref.bayesian_posteriors[i].posterior[st],
                        full.bayesian_posteriors[i].posterior[st],
                        places=15,
                    )


class TestHawkesVsPoissonAndBurstSegmentation(unittest.TestCase):
    def test_marked_hawkes_vs_poisson_endogenous_separation_and_ks_gof(self) -> None:
        # True stationary Hawkes with rho = 0.65
        h_params = UnivariateHawkesParams(
            mu=0.7,
            alpha=1.3,
            beta=2.0,
            mark_spec=MarkSpec(mode="unit"),
            expected_mark=1.0,
        )
        # Homogeneous Poisson with matched steady-state mean rate mu / (1 - rho) = 2.0
        p_params = UnivariateHawkesParams(
            mu=2.0,
            alpha=0.0,
            beta=2.0,
            mark_spec=MarkSpec(mode="unit"),
            expected_mark=1.0,
        )
        ts_h, sz_h = simulate_univariate_hawkes(h_params, horizon=250.0, seed=2026)
        ts_p, sz_p = simulate_univariate_hawkes(p_params, horizon=250.0, seed=2027)

        self.assertGreater(len(ts_h), 200)
        self.assertGreater(len(ts_p), 200)

        rep_h_true = evaluate_univariate_hawkes(ts_h, sz_h, h_params, t_start=0.0, t_end=250.0)
        rep_h_as_pois = evaluate_univariate_hawkes(ts_h, sz_h, p_params, t_start=0.0, t_end=250.0)
        rep_p_as_h = evaluate_univariate_hawkes(ts_p, sz_p, h_params, t_start=0.0, t_end=250.0)

        # 1. Time-rescaling diagnostic: true Hawkes residuals pass Exp(1) KS test
        self.assertIsNotNone(rep_h_true.time_rescaling.mean_tau)
        self.assertAlmostEqual(rep_h_true.time_rescaling.mean_tau, 1.0, delta=0.15)
        self.assertGreater(rep_h_true.time_rescaling.ks_p_value_approx or 0.0, 0.05)

        # 2. Misspecified Poisson on Hawkes sample fails KS test & has much lower log-likelihood
        self.assertLess(rep_h_as_pois.time_rescaling.ks_p_value_approx or 1.0, 0.01)
        self.assertGreater(
            (rep_h_true.log_likelihood or -1e9),
            (rep_h_as_pois.log_likelihood or -1e9) + 50.0,
        )

        # 3. Empirical endogenous probability is substantially higher on clustered Hawkes sample
        self.assertGreater(
            (rep_h_true.mean_empirical_endogenous_prob or 0.0),
            0.45,
        )
        self.assertGreater(
            (rep_h_true.mean_empirical_endogenous_prob or 0.0),
            (rep_p_as_h.mean_empirical_endogenous_prob or 0.0),
        )

    def test_online_hawkes_burst_fixes_naive_100ms_boundary_splitting(self) -> None:
        # Institutional split-order prints arriving every 115ms (just outside 100ms hard window!)
        ts = [0.0, 0.115, 0.230, 0.345, 0.460, 0.575]
        naive_ids = naive_fixed_window_cluster(ts, window_sec=0.100)
        # Naive 100ms window fractures all 6 child orders into 6 disconnected singleton clusters!
        self.assertEqual(len(set(naive_ids)), 6)

        params = BivariateHawkesParams(
            mu=(0.3, 0.3),
            alpha=((1.0, 0.1), (0.1, 1.0)),
            beta=((2.0, 2.0), (2.0, 2.0)),
            mark_spec=MarkSpec(mode="log", scale=100.0, kappa=0.5),
            expected_marks=(1.2, 1.2),
        )
        events = [OrderFlowEvent(t, 1, 250.0, aggressor_score=0.9) for t in ts]
        biv = evaluate_bivariate_hawkes(events, params, t_start=0.0, t_end=1.0)
        bursts = segment_bursts_online_hawkes(
            biv, BurstSegmentationConfig(enter_multiplier=2.0, exit_multiplier=1.25)
        )
        burst_ids = {b.burst_id for b in bursts if b.burst_id is not None}
        # Online Hawkes intensity keeps the entire split-order sequence unified in 1 burst!
        self.assertEqual(len(burst_ids), 1)
        self.assertTrue(all(b.in_burst for b in bursts))


class TestEdgeCasesAndNumericalSafety(unittest.TestCase):
    def test_empty_single_simultaneous_and_non_monotonic(self) -> None:
        u_params = UnivariateHawkesParams(mu=0.5, alpha=0.5, beta=2.0)
        b_params = BivariateHawkesParams(
            mu=(0.5, 0.5), alpha=((0.5, 0.1), (0.1, 0.5)), beta=((2.0, 2.0), (2.0, 2.0))
        )

        # Empty stream
        rep_empty_u = evaluate_univariate_hawkes([], [], u_params)
        self.assertEqual(len(rep_empty_u.steps), 0)
        self.assertIn(GMath01ReasonCode.EMPTY_EVENT_STREAM, rep_empty_u.reason_codes)

        res_empty_b = analyze_institutional_flow([], b_params)
        self.assertEqual(res_empty_b.burst_count, 0)
        self.assertEqual(len(res_empty_b.bayesian_posteriors), 0)

        # Single event
        single = [OrderFlowEvent(1.5, 1, 100.0)]
        res_single = analyze_institutional_flow(single, b_params)
        self.assertEqual(len(res_single.bayesian_posteriors), 1)
        self.assertAlmostEqual(sum(res_single.bayesian_posteriors[0].posterior.values()), 1.0, places=12)

        # Simultaneous timestamps (dt == 0)
        sim_events = [
            OrderFlowEvent(1.0, 1, 200.0),
            OrderFlowEvent(1.0, 1, 300.0),
            OrderFlowEvent(1.0, -1, 150.0),
        ]
        res_sim = analyze_institutional_flow(sim_events, b_params)
        self.assertEqual(len(res_sim.bivariate_hawkes.steps), 3)
        self.assertTrue(math.isfinite(res_sim.bivariate_hawkes.log_likelihood or 0.0))

        # Non-monotonic timestamps rejected
        with self.assertRaises(ValueError):
            evaluate_univariate_hawkes([1.0, 0.99], [10.0, 10.0], u_params)
        with self.assertRaises(ValueError):
            evaluate_bivariate_hawkes(
                [OrderFlowEvent(2.0, 1, 10.0), OrderFlowEvent(1.5, -1, 10.0)], b_params
            )

    def test_extreme_marks_and_huge_time_gaps_no_overflow(self) -> None:
        b_params = BivariateHawkesParams(
            mu=(0.5, 0.5),
            alpha=((0.4, 0.1), (0.1, 0.4)),
            beta=((2.0, 2.0), (2.0, 2.0)),
            mark_spec=MarkSpec(mode="power", scale=10.0, gamma=2.0, max_mark=50.0),
        )
        events = [
            OrderFlowEvent(0.0, 1, 1e-9),
            OrderFlowEvent(0.001, 1, 1e12),
            OrderFlowEvent(1e9, -1, 1e12),
        ]
        res = analyze_institutional_flow(events, b_params)
        self.assertTrue(math.isfinite(res.bivariate_hawkes.log_likelihood or 0.0))
        for p in res.bayesian_posteriors:
            self.assertAlmostEqual(sum(p.posterior.values()), 1.0, places=12)
            self.assertTrue(math.isfinite(p.shannon_entropy_bits))
            self.assertTrue(math.isfinite(p.bayes_factor_institutional_vs_noise))


class TestBayesianPosteriorProperties(unittest.TestCase):
    def setUp(self) -> None:
        self.params = BivariateHawkesParams(
            mu=(0.4, 0.4),
            alpha=((0.8, 0.15), (0.15, 0.8)),
            beta=((2.0, 2.0), (2.0, 2.0)),
            mark_spec=MarkSpec(mode="log", scale=100.0, kappa=0.5),
            expected_marks=(1.2, 1.2),
        )

    def test_simplex_ci_entropy_and_tags(self) -> None:
        events = [
            OrderFlowEvent(0.0, 1, 500.0, aggressor_score=0.9, oi_open_min_frac=0.7, oi_open_max_frac=0.95),
            OrderFlowEvent(0.05, 1, 600.0, aggressor_score=0.95),
            OrderFlowEvent(0.10, 1, 700.0, aggressor_score=0.85),
        ]
        res = analyze_institutional_flow(events, self.params)
        for post in res.bayesian_posteriors:
            self.assertEqual(post.production_weight, 0.0)
            self.assertEqual(post.calibration_status, "UNCALIBRATED")
            self.assertEqual(post.posterior_tag, "UNCALIBRATED_MODEL_POSTERIOR")
            self.assertIn(GMath01ReasonCode.UNCALIBRATED_MODEL_POSTERIOR, post.reason_codes)
            self.assertIn(GMath01ReasonCode.COUNTERPARTY_IDENTITY_UNOBSERVABLE, post.reason_codes)
            probs = list(post.posterior.values())
            self.assertAlmostEqual(sum(probs), 1.0, places=12)
            for st, val in post.posterior.items():
                self.assertGreaterEqual(val, 0.0)
                self.assertLessEqual(val, 1.0)
                lo, hi = post.credible_intervals_95[st]
                self.assertLessEqual(lo, val + 1e-12)
                self.assertGreaterEqual(hi, val - 1e-12)
                self.assertGreaterEqual(lo, 0.0)
                self.assertLessEqual(hi, 1.0)
            self.assertGreaterEqual(post.shannon_entropy_bits, 0.0)
            self.assertLessEqual(post.shannon_entropy_bits, 2.0 + 1e-12)

        # Final posterior after 3 aggressive buy blocks favors ACCUMULATION_BUY
        last = res.bayesian_posteriors[-1]
        self.assertGreater(
            last.posterior[InstitutionalState.ACCUMULATION_BUY],
            last.posterior[InstitutionalState.DISTRIBUTION_SELL],
        )
        self.assertGreater(last.bayes_factor_buy_vs_sell, 5.0)
        self.assertGreater(last.bayes_factor_institutional_vs_noise, 2.0)

    def test_uninformative_likelihood_invariance_quote_and_oi(self) -> None:
        ev_missing_quote = [OrderFlowEvent(0.0, 1, 200.0, aggressor_score=None, quote_valid=True)]
        ev_invalid_quote = [OrderFlowEvent(0.0, 1, 200.0, aggressor_score=1.0, quote_valid=False)]

        r1 = analyze_institutional_flow(ev_missing_quote, self.params).bayesian_posteriors[0]
        r2 = analyze_institutional_flow(ev_invalid_quote, self.params).bayesian_posteriors[0]
        self.assertIn(GMath01ReasonCode.QUOTE_GATED_UNINFORMATIVE, r2.reason_codes)
        for st in InstitutionalState:
            self.assertAlmostEqual(r1.posterior[st], r2.posterior[st], places=15)

        ev_no_oi = [OrderFlowEvent(0.0, 1, 200.0, oi_open_min_frac=None, oi_open_max_frac=None)]
        ev_ambig_oi = [OrderFlowEvent(0.0, 1, 200.0, oi_open_min_frac=0.0, oi_open_max_frac=1.0)]
        o1 = analyze_institutional_flow(ev_no_oi, self.params).bayesian_posteriors[0]
        o2 = analyze_institutional_flow(ev_ambig_oi, self.params).bayesian_posteriors[0]
        self.assertIn(GMath01ReasonCode.OI_INTERVAL_AMBIGUOUS_UNINFORMATIVE, o2.reason_codes)
        for st in InstitutionalState:
            self.assertAlmostEqual(o1.posterior[st], o2.posterior[st], places=15)

    def test_prior_sensitivity_and_multileg_hedge_separation(self) -> None:
        ev = [OrderFlowEvent(0.0, 1, 150.0, aggressor_score=0.2)]
        cfg_low = BayesianFilterConfig(prior=(0.05, 0.15, 0.20, 0.60))
        cfg_high = BayesianFilterConfig(prior=(0.45, 0.15, 0.15, 0.25))
        p_low = analyze_institutional_flow(ev, self.params, bayes_config=cfg_low).bayesian_posteriors[0]
        p_high = analyze_institutional_flow(ev, self.params, bayes_config=cfg_high).bayesian_posteriors[0]
        self.assertGreater(
            p_high.posterior[InstitutionalState.ACCUMULATION_BUY],
            p_low.posterior[InstitutionalState.ACCUMULATION_BUY],
        )

        # Balanced two-sided multi-leg burst favors HEDGE_OR_SPREAD
        hedge_events = [
            OrderFlowEvent(0.0, 1, 300.0, aggressor_score=0.05, is_multi_leg_candidate=True),
            OrderFlowEvent(0.02, -1, 300.0, aggressor_score=-0.05, is_multi_leg_candidate=True),
            OrderFlowEvent(0.04, 1, 300.0, aggressor_score=0.0, is_multi_leg_candidate=True),
            OrderFlowEvent(0.06, -1, 300.0, aggressor_score=0.0, is_multi_leg_candidate=True),
        ]
        res_h = analyze_institutional_flow(hedge_events, self.params).bayesian_posteriors[-1]
        self.assertEqual(
            max(res_h.posterior, key=lambda k: res_h.posterior[k]),
            InstitutionalState.HEDGE_OR_SPREAD,
        )


if __name__ == "__main__":
    unittest.main()
