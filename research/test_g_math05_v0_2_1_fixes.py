"""
SQRC V3.1 Stage 2 — G-MATH05 V0.2.1 Dedicated Counterexample & Hardening Tests
Directly verifies EVERY item in ChatGPT Issue #283 static review (comment 8069921293):
1. Zero lookahead leakage in ot_infotheory_nonredundant_alpha (bit-exact future-label perturbation
   prefix invariance + NaN warmup).
2. Full-3D Frenzel-Pompe KSG CMI + circular block-permutation + pure nonlinear signal acceptance.
3. EVT rigor: <15 exceedance hard refusal, <30 warning, unclipped xi, infinite_variance_risk &
   GPD_TRUNCATED_GRID_APPROX labeling.
4. Sinkhorn Altschuler (2017) feasible polytope rounding, strict feasible primal-dual gap, 1 <= p <= 2.
5. Point-by-point PIT reconstruction counterexample (event_time=20, available_at=55 invisible for t<55).
6. Bayes caveat metadata, Hawkes deterministic simultaneous-timestamp batching & event vs time avg,
   single-endpoint pre-registration.
"""

import math
import unittest
import numpy as np

from research.g_math05_optimal_transport import (
    MODULE_VERSION,
    PITRecord,
    PITSeries,
    PRE_REGISTERED_HYPOTHESIS,
    PRODUCTION_WEIGHT,
    detect_market_structure_shifts_pit,
    pairwise_cost_matrix,
    round_to_transport_polytope,
    sinkhorn_log_domain,
)
from research.g_math05_cross_domain import (
    evaluate_ofsa_incremental_info,
    ot_bayesian_regime_filter,
    ot_evt_tail_structure_shift,
    ot_hawkes_flow_migration,
    ot_infotheory_nonredundant_alpha,
)


class TestV021ZeroLookaheadAndNonlinearCMI(unittest.TestCase):
    def test_1_bit_exact_future_label_perturbation_prefix_invariance(self):
        rng = np.random.default_rng(202612)
        n = 95
        M = rng.normal(0.0, 1.0, size=(n, 3))
        z = rng.normal(0.0, 1.0, size=n)
        ofsa = 0.3 * M[:, 0] + 0.9 * z
        y = 0.2 * M[:, 0] + 0.85 * z + rng.normal(0.0, 0.2, size=n)

        t0 = 65
        y_perturbed = y.copy()
        # Massively perturb ALL future labels strictly after t0 - label_horizon
        # With label_horizon=2, at t <= t0 only s <= t0 - 2 are revealed; perturb s >= t0 - 1!
        y_perturbed[t0 - 1 :] += 1e6 * np.where(np.arange(n - (t0 - 1)) % 2 == 0, 1.0, -1.0)

        r1 = ot_infotheory_nonredundant_alpha(
            ofsa, y, M, label_horizon=2, warmup_min=30, eval_stride=5, n_permutations=40, seed=99
        )
        r2 = ot_infotheory_nonredundant_alpha(
            ofsa, y_perturbed, M, label_horizon=2, warmup_min=30, eval_stride=5, n_permutations=40, seed=99
        )

        # Warmup outputs MUST be NaN + WARMUP_INSUFFICIENT_HISTORY
        for t in range(30):
            self.assertTrue(math.isnan(r1.final_alpha[t]))
            self.assertEqual(r1.status_series[t], "WARMUP_INSUFFICIENT_HISTORY")

        # BIT-EXACT prefix invariance for EVERY t <= t0!
        for t in range(t0 + 1):
            self.assertEqual(r1.gate_passed_series[t], r2.gate_passed_series[t])
            self.assertEqual(r1.status_series[t], r2.status_series[t])
            if math.isnan(r1.final_alpha[t]):
                self.assertTrue(math.isnan(r2.final_alpha[t]))
            else:
                self.assertEqual(r1.final_alpha[t], r2.final_alpha[t])
            if math.isnan(r1.orth_raw_series[t]):
                self.assertTrue(math.isnan(r2.orth_raw_series[t]))
            else:
                self.assertEqual(r1.orth_raw_series[t], r2.orth_raw_series[t])

    def test_2_pure_nonlinear_incremental_signal_passes_3d_ksg_cmi_gate(self):
        # Construct PURE quadratic relationship Y = ofsa^2 - 1 (linear Spearman partial IC ~ 0!)
        rng = np.random.default_rng(777)
        n = 180
        M = rng.normal(0.0, 1.0, size=(n, 3))
        ofsa = rng.normal(0.0, 1.0, size=n)
        y = (ofsa ** 2 - 1.0) + rng.normal(0.0, 0.15, size=n)

        inc = evaluate_ofsa_incremental_info(ofsa, y, M, k_neighbors=5, n_permutations=80, seed=123)
        self.assertEqual(inc.conditioning_dim, 3)
        self.assertEqual(inc.estimator, "FRENZEL_POMPE_KSG_RANK_COPULA")
        self.assertEqual(inc.permutation_method, "CIRCULAR_BLOCK_PERMUTATION")
        # Linear partial rank IC is near 0, yet nonlinear CMI gate MUST PASS!
        self.assertLess(abs(inc.partial_rank_ic), 0.15)
        self.assertGreater(inc.cmi_nats, 0.15)
        self.assertLess(inc.cmi_perm_pvalue, 0.05)
        self.assertTrue(inc.has_incremental_info)


class TestV021EVTSinkhornAndPointByPointPIT(unittest.TestCase):
    def test_3_evt_exceedance_guard_unclipped_xi_and_infinite_variance_risk(self):
        rng = np.random.default_rng(33)
        # Case A: < 15 exceedances -> INSUFFICIENT_EXCEEDANCES
        small = rng.exponential(1.0, size=40)
        res_small = ot_evt_tail_structure_shift(small, small, threshold_quantile=0.85, min_exceedances=15)
        self.assertEqual(res_small.status, "INSUFFICIENT_EXCEEDANCES")
        self.assertTrue(math.isnan(res_small.gpd_tail_w1))
        self.assertTrue(math.isnan(res_small.gpd_tail_w2))

        # Case B: 15 <= n_exc < 30 -> warning LOW_EXCEEDANCE_SAMPLE_SIZE_LT_30
        med = rng.exponential(1.0, size=120)
        res_med = ot_evt_tail_structure_shift(med, med * 1.2, threshold_quantile=0.82, min_exceedances=15)
        self.assertEqual(res_med.warning, "LOW_EXCEEDANCE_SAMPLE_SIZE_LT_30")
        self.assertEqual(res_med.gpd_wasserstein_method, "GPD_TRUNCATED_GRID_APPROX")

        # Case C: Extreme heavy-tail (Pareto xi = 0.70 -> infinite variance!) MUST NOT silently clip xi <= 0.49
        base = rng.exponential(1.0, size=500)
        u = rng.uniform(0.01, 0.999, size=500)
        ultra_heavy = (np.power(1.0 - u, -0.70) - 1.0) / 0.70
        res_inf = ot_evt_tail_structure_shift(base, ultra_heavy, threshold_quantile=0.80, min_exceedances=15)
        self.assertGreaterEqual(res_inf.xi_nu, 0.50)
        self.assertTrue(res_inf.infinite_variance_risk)
        self.assertEqual(res_inf.status, "INFINITE_MOMENT_RISK")
        self.assertTrue(math.isnan(res_inf.gpd_tail_w2))

    def test_4_sinkhorn_altschuler_feasible_gap_and_cost_p_bounds(self):
        rng = np.random.default_rng(44)
        a = np.array([0.2, 0.5, 0.3])
        b = np.array([0.4, 0.6])
        raw_p = np.array([[0.15, 0.02], [0.20, 0.28], [0.08, 0.25]])
        feas_p = round_to_transport_polytope(raw_p, a, b)
        self.assertLess(float(np.sum(np.abs(np.sum(feas_p, axis=1) - a))), 1e-14)
        self.assertLess(float(np.sum(np.abs(np.sum(feas_p, axis=0) - b))), 1e-14)

        x = rng.normal(0.0, 1.0, size=(12, 2))
        y = rng.normal(0.8, 1.1, size=(12, 2))
        res = sinkhorn_log_domain(x, y, eps=0.25, tol_marginal=1e-7, tol_gap=1e-6)
        self.assertTrue(res.converged)
        self.assertGreaterEqual(res.primal_dual_gap, 0.0)
        self.assertLessEqual(res.primal_dual_gap, 1e-6)
        self.assertLessEqual(res.marginal_error, 1e-7)

        # cost_p restricted strictly to [1.0, 2.0]
        with self.assertRaises(ValueError):
            pairwise_cost_matrix(x, y, p=0.8)
        with self.assertRaises(ValueError):
            pairwise_cost_matrix(x, y, p=2.5)

    def test_5_point_by_point_pit_reconstruction_counterexample(self):
        rng = np.random.default_rng(555)
        base_recs = [
            PITRecord(event_time=float(i), available_at=float(i), value=float(rng.normal(0.0, 1.0)))
            for i in range(70)
        ]
        # Delayed record: event_time=20, available_at=55, massive outlier +1e5!
        delayed = PITRecord(event_time=20.0, available_at=55.0, value=1e5)

        r_clean = detect_market_structure_shifts_pit(
            PITSeries(base_recs), as_of=65.0, baseline_window=30, recent_window=15, z_history=5
        )
        r_delayed = detect_market_structure_shifts_pit(
            PITSeries(base_recs + [delayed]), as_of=65.0, baseline_window=30, recent_window=15, z_history=5
        )

        # For EVERY evaluation timestamp t < 55.0, the delayed record MUST be 100% invisible!
        map_clean = {p.available_at: p for p in r_clean.points}
        map_del = {p.available_at: p for p in r_delayed.points}
        checked_before = 0
        for t_av, p_c in map_clean.items():
            if t_av < 55.0:
                p_d = map_del[t_av]
                self.assertAlmostEqual(p_c.w1, p_d.w1, places=14)
                self.assertAlmostEqual(p_c.w2, p_d.w2, places=14)
                self.assertEqual(p_c.shift_zscore, p_d.shift_zscore)
                checked_before += 1
        self.assertGreater(checked_before, 8)

        # At t == 55.0, the delayed record enters cleanly and shifts W1/W2!
        self.assertGreater(map_del[55.0].w1, map_clean[55.0].w1 + 100.0)


class TestV021BayesHawkesAndPreRegistration(unittest.TestCase):
    def test_6_bayes_caveats_hawkes_batching_and_single_endpoint_prereg(self):
        rng = np.random.default_rng(66)
        bf = ot_bayesian_regime_filter(rng.normal(0.0, 1.0, size=60), baseline_window=25, recent_window=10)
        self.assertEqual(bf.likelihood_params, "FIXED_UNCALIBRATED_GAUSSIAN_PROTOTYPE")
        self.assertTrue(bf.overlapping_window_autocorrelation_caveat)

        # Hawkes simultaneous timestamps: deterministic batch invariance to order within batch
        t_sim = np.array([0.0, 1.0, 1.0, 1.0, 2.0, 3.0, 4.0, 4.0, 5.0, 6.0, 7.0, 8.0])
        m_a = np.array([0.1, 1.0, -0.5, 2.0, 0.2, 0.3, 1.5, 2.5, 1.8, 2.1, 1.9, 2.0])
        # Permute marks ONLY within simultaneous timestamp batch at t=1.0 (indices 1,2,3)
        m_b = m_a.copy()
        m_b[1:4] = m_a[[3, 1, 2]]

        hk_a = ot_hawkes_flow_migration(t_sim, m_a, split_index=6)
        hk_b = ot_hawkes_flow_migration(t_sim, m_b, split_index=6)
        self.assertEqual(hk_a.simultaneous_batches_merged, 2)
        self.assertEqual(hk_a.simultaneous_timestamp_policy, "DETERMINISTIC_BATCH")
        self.assertAlmostEqual(hk_a.mark_w2, hk_b.mark_w2, places=12)
        self.assertGreater(hk_a.event_avg_intensity_base, 0.0)
        self.assertGreater(hk_a.time_avg_intensity_base, 0.0)

        # Pre-registration single endpoint & explicit multiple-testing family count
        self.assertEqual(MODULE_VERSION, "0.2.1")
        self.assertEqual(PRODUCTION_WEIGHT, 0.0)
        self.assertEqual(PRE_REGISTERED_HYPOTHESIS["primary_metric"], "forward_spearman_rank_ic_1d_net_of_costs")
        self.assertIsInstance(PRE_REGISTERED_HYPOTHESIS["multiple_testing_family"]["multiple_testing_family_count"], int)


if __name__ == "__main__":
    unittest.main()
