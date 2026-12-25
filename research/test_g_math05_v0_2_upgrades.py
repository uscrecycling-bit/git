"""
Comprehensive V0.2 Counterexample & Upgrade Tests for SQRC G-MATH05 V0.2
Covers ALL 12 P0/P1/P2 requirements + ChatGPT Issue #283 static review items:
- P0.1: Sinkhorn realized L1 marginal + primal-dual gap convergence gating, unconverged hard gate,
        symmetric_self identical-distribution check, cost_p >= 1.0 restriction, all-(-inf) logsumexp.
- P0.2: Zero-variance z-score returns None + ZERO_VARIANCE_UNDEFINED (no fabricated +/-10!).
- P0.3: Extreme value / overflow / invalid parameter / non-finite / missing-data guards.
- P0.4: PITRecord / PITSeries strict available_at <= as_of anti-leakage counterexample
        (delayed reporting: event_time <= as_of < available_at MUST NOT leak).
- P1.5: Signed 1D W1 == mean difference identity proof + quantile-localized transport (lower/core/upper)
        + asymmetric mass migration (W1+, W1-) + tail transport asymmetry.
- P1.6: Equal-weight empirical entropy is trivially constant (1.0), whereas V0.2 transport-plan
        coupling entropy + JSD information gate yields distinct non-constant weights.
- P1.7: Mean-preserving (and variance-preserving!) asymmetric shape shift produces strictly
        NON-ZERO, correctly signed OFSA V0.2 signal, while pure symmetric broadening stays ~0.
- P1.8: Incremental information validation (partial Spearman rank IC + within-stratum CMI permutation
        test) vs [delta_mean, delta_vol, delta_skew] on controlled synthetic data.
- P2.9:  OT + Hawkes process institutional capital-flow structure migration.
- P2.10: OT + EVT (POT/GPD) tail-risk structure shift.
- P2.11: OT + Information Theory non-redundant orthogonalized Alpha candidate.
- P2.12: OT + Bayesian Inference strictly causal regime filter (zero lookahead).
"""

import math
import unittest
import numpy as np

from research.g_math05_optimal_transport import (
    CALIBRATION_STATUS,
    MODULE_VERSION,
    PITRecord,
    PITSeries,
    PRE_REGISTERED_HYPOTHESIS,
    PRODUCTION_WEIGHT,
    RESEARCH_STATUS,
    _logsumexp,
    compute_ofsa_snapshot,
    compute_ot_information_gate,
    detect_market_structure_shifts,
    detect_market_structure_shifts_pit,
    pairwise_cost_matrix,
    quantile_localized_transport,
    sinkhorn_divergence,
    sinkhorn_log_domain,
    wasserstein_1d_exact,
)
from research.g_math05_cross_domain import (
    HISTORICAL_BACKTEST_PERFORMED,
    VALIDATION_SCOPE,
    evaluate_ofsa_incremental_info,
    ot_bayesian_regime_filter,
    ot_evt_tail_structure_shift,
    ot_hawkes_flow_migration,
    ot_infotheory_nonredundant_alpha,
)


class TestP0SinkhornGatingAndChatGPTReview(unittest.TestCase):
    def test_p0_1_sinkhorn_converged_has_low_marginal_and_primal_dual_gap(self):
        rng = np.random.default_rng(101)
        x = rng.normal(0.0, 1.0, size=(15, 2))
        y = rng.normal(0.7, 1.2, size=(14, 2))
        res = sinkhorn_log_domain(x, y, eps=0.2, max_iter=1000, tol_marginal=1e-7, tol_gap=1e-6)
        self.assertTrue(res.converged)
        self.assertEqual(res.status, "CONVERGED")
        self.assertLessEqual(res.marginal_error, 1e-7)
        self.assertLessEqual(res.primal_dual_gap, 1e-5)

    def test_p0_1_unconverged_sinkhorn_hard_gated_in_divergence_detector_and_ofsa(self):
        rng = np.random.default_rng(202)
        x = rng.normal(0.0, 1.0, size=(16, 2))
        y = rng.normal(2.5, 1.0, size=(16, 2))
        # Force non-convergence via max_iter=1 and tiny eps
        div = sinkhorn_divergence(x, y, eps=1e-3, max_iter=1, tol_marginal=1e-10, tol_gap=1e-10)
        self.assertFalse(div.converged)
        self.assertEqual(div.status, "UNCONVERGED_SINKHORN")
        self.assertTrue(math.isnan(div.divergence))

        # Detector MUST refuse unconverged Sinkhorn output
        n = 60
        s = rng.normal(0.0, 1.0, size=n)
        f = rng.normal(0.0, 2.0, size=(n, 2))
        det = detect_market_structure_shifts(
            s, joint_features=f, baseline_window=20, recent_window=10, z_history=5,
            sinkhorn_eps=1e-4, sinkhorn_max_iter=1, sinkhorn_tol=1e-12
        )
        self.assertTrue(any(p.status == "UNCONVERGED_SINKHORN" for p in det.points))
        for p in det.points:
            if p.status == "UNCONVERGED_SINKHORN":
                self.assertIsNone(p.sinkhorn_div)
                self.assertIsNone(p.shift_zscore)
                self.assertFalse(p.is_structural_shift)

        # OFSA MUST refuse unconverged Sinkhorn gate
        snap = compute_ofsa_snapshot(
            x[:, 0], y[:, 0], sinkhorn_eps=1e-4, sinkhorn_max_iter=1, sinkhorn_tol=1e-12
        )
        self.assertEqual(snap.status, "UNCONVERGED_SINKHORN")
        self.assertIsNone(snap.ofsa_signal)

    def test_chatgpt_review_symmetric_self_rejects_distinct_distributions(self):
        x = np.array([[0.0], [1.0], [2.0]])
        y = np.array([[0.0], [1.0], [3.0]])
        with self.assertRaises(ValueError):
            sinkhorn_log_domain(x, y, eps=0.2, symmetric_self=True)
        with self.assertRaises(ValueError):
            sinkhorn_log_domain(x, x, eps=0.2, a=[0.2, 0.3, 0.5], b=[0.5, 0.3, 0.2], symmetric_self=True)

    def test_chatgpt_review_cost_p_restricted_and_all_neginf_logsumexp(self):
        x = np.array([[0.0], [1.0]])
        with self.assertRaises(ValueError):
            pairwise_cost_matrix(x, x, p=0.5)
        with self.assertRaises(ValueError):
            pairwise_cost_matrix(x, x, p=float("inf"))

        # All -inf row in _logsumexp must return -inf cleanly without NaN
        arr = np.array([[-np.inf, -np.inf], [-1.0, -2.0]])
        out = _logsumexp(arr, axis=1)
        self.assertTrue(np.isneginf(out[0]))
        self.assertFalse(np.isnan(out[0]))
        self.assertTrue(math.isfinite(out[1]))


class TestP0ZeroVarianceGuardsAndPIT(unittest.TestCase):
    def test_p0_2_zero_variance_zscore_returns_none_no_plus_minus_10(self):
        # Constant series -> W2 == 0 for every window -> past_std == 0
        s = np.ones(65, dtype=np.float64) * 3.14
        # Add a jump at the very last point so curr_score != past_mean while past_std == 0
        s[-1] = 10.0
        res = detect_market_structure_shifts(s, baseline_window=20, recent_window=10, z_history=5)
        last = res.points[-1]
        self.assertEqual(last.status, "ZERO_VARIANCE_UNDEFINED")
        self.assertIsNone(last.shift_zscore)
        self.assertFalse(last.is_structural_shift)
        # Ensure NO point anywhere ever produces fabricated +/-10
        for p in res.points:
            if p.shift_zscore is not None:
                self.assertNotEqual(abs(p.shift_zscore), 10.0)

    def test_p0_3_extreme_values_and_invalid_parameters_rejected(self):
        with self.assertRaises(ValueError):
            wasserstein_1d_exact([1e200, 2e200], [1.0, 2.0])
        with self.assertRaises(ValueError):
            quantile_localized_transport([1.0, 2.0], [1.0, 2.0], q_low=0.8, q_high=0.2)
        with self.assertRaises(ValueError):
            quantile_localized_transport([1.0, 2.0], [1.0, 2.0], q_low=0.0, q_high=0.8)
        with self.assertRaises(ValueError):
            sinkhorn_log_domain([[0.0], [1.0]], [[0.0], [1.0]], eps=0.1, max_iter=0)
        with self.assertRaises(ValueError):
            PITRecord(event_time=10.0, available_at=9.0, value=1.0)  # available_at < event_time

    def test_p0_4_pit_delayed_reporting_counterexample_no_leakage(self):
        rng = np.random.default_rng(77)
        base_records = [
            PITRecord(event_time=float(i), available_at=float(i), value=float(rng.normal(0.0, 1.0)))
            for i in range(60)
        ]
        # Delayed record: event_time=55 <= as_of=59, BUT available_at=62 > as_of=59!
        delayed_poison = PITRecord(event_time=55.0, available_at=62.0, value=1e6)
        future_poison = PITRecord(event_time=65.0, available_at=65.0, value=-1e6)

        pit_clean = PITSeries(base_records)
        pit_with_delayed = PITSeries(base_records + [delayed_poison, future_poison])

        r_clean = detect_market_structure_shifts_pit(
            pit_clean, as_of=59.0, baseline_window=20, recent_window=10, z_history=5
        )
        r_delayed = detect_market_structure_shifts_pit(
            pit_with_delayed, as_of=59.0, baseline_window=20, recent_window=10, z_history=5
        )

        self.assertEqual(r_delayed.excluded_future_records, 2)
        self.assertEqual(len(r_clean.points), len(r_delayed.points))
        for p1, p2 in zip(r_clean.points, r_delayed.points):
            self.assertAlmostEqual(p1.w1, p2.w1, places=14)
            self.assertAlmostEqual(p1.w2, p2.w2, places=14)
            self.assertEqual(p1.shift_zscore, p2.shift_zscore)


class TestP1OFSAUpgrades(unittest.TestCase):
    def test_p1_5_signed_w1_equals_mean_diff_and_quantile_localized_decomposition(self):
        rng = np.random.default_rng(55)
        mu = rng.normal(0.0, 1.0, size=200)
        nu = rng.normal(0.5, 1.4, size=200)
        w = wasserstein_1d_exact(mu, nu, tail_alpha=0.15)
        qt = w.quantile_transport
        self.assertIsNotNone(qt)

        # Proof: signed 1D W1 == mean_nu - mean_mu
        self.assertAlmostEqual(w.signed_w1, w.mean_nu - w.mean_mu, places=12)
        # Identities: W1+ + W1- == W1, W1+ - W1- == signed_w1
        self.assertAlmostEqual(qt.w1_positive + qt.w1_negative, w.w1, places=12)
        self.assertAlmostEqual(qt.w1_positive - qt.w1_negative, w.signed_w1, places=12)
        # Regional unsigned W1 sums exactly to total W1
        self.assertAlmostEqual(
            qt.lower_tail_w1 + qt.core_w1 + qt.upper_tail_w1, w.w1, places=12
        )

    def test_p1_6_non_degenerate_entropy_gate_on_equal_weight_samples(self):
        # Equal-weight samples: legacy marginal entropy is trivially 1.0 for ALL distinct clouds,
        # whereas V0.2 coupling entropy + JSD gate produces distinct non-constant values!
        n = 30
        base = np.linspace(-1.5, 1.5, n)
        shifted_clean = base + 1.2  # clean Monge translation
        shifted_noisy = np.linspace(-0.3, 0.3, n) + 0.1

        g1 = compute_ot_information_gate(base, shifted_clean, sinkhorn_eps=0.25)
        g2 = compute_ot_information_gate(base, shifted_noisy, sinkhorn_eps=0.25)

        self.assertTrue(g1.sinkhorn_converged and g2.sinkhorn_converged)
        self.assertAlmostEqual(g1.marginal_entropy_norm, 1.0, places=10)
        self.assertAlmostEqual(g2.marginal_entropy_norm, 1.0, places=10)
        # Coupling entropy and combined gate MUST differ across transport structures
        self.assertGreater(abs(g1.coupling_entropy_norm - g2.coupling_entropy_norm), 1e-3)
        self.assertGreater(abs(g1.gate_value - g2.gate_value), 1e-3)

    def test_p1_7_mean_preserving_asymmetric_shape_shift_produces_nonzero_ofsa(self):
        # Construct baseline symmetric N(0,1)-like vs right-skewed & left-skewed distributions
        # with IDENTICAL mean == 0 AND IDENTICAL std == 1!
        n = 120
        u = (np.arange(n) + 0.5) / n
        # Symmetric uniform-like baseline (mean 0, std 1)
        sym = u - 0.5
        sym = (sym - sym.mean()) / sym.std()

        # Right-skewed exponential (mean 0, std 1) -> positive tail asymmetry
        right_skew = -np.log(1.0 - u)
        right_skew = (right_skew - right_skew.mean()) / right_skew.std()

        # Left-skewed mirror (mean 0, std 1) -> negative tail asymmetry
        left_skew = -right_skew

        r_pos = compute_ofsa_snapshot(sym, right_skew)
        r_neg = compute_ofsa_snapshot(sym, left_skew)

        self.assertEqual(r_pos.status, "OK")
        self.assertAlmostEqual(r_pos.directional_displacement, 0.0, places=10)
        self.assertAlmostEqual(r_pos.dispersion_broadening, 0.0, places=10)
        # MUST be strictly non-zero and correctly signed!
        self.assertGreater(r_pos.ofsa_signal, 0.02)
        self.assertLess(r_neg.ofsa_signal, -0.02)
        self.assertAlmostEqual(r_pos.ofsa_signal, -r_neg.ofsa_signal, places=6)

        # Pure symmetric dispersion broadening MUST remain 0.0!
        sym_wide = 2.5 * sym
        r_wide = compute_ofsa_snapshot(sym, sym_wide)
        self.assertEqual(r_wide.status, "OK")
        self.assertAlmostEqual(r_wide.ofsa_signal, 0.0, places=10)

    def test_p1_8_incremental_info_beyond_traditional_moments(self):
        # Controlled synthetic experiment (SYNTHETIC_VALIDATION_ONLY, NO_HISTORICAL_BACKTEST):
        # Y depends on asymmetric tail transport that is orthogonal to [delta_mean, delta_vol, delta_skew].
        rng = np.random.default_rng(2026)
        n = 160
        delta_mean = rng.normal(0.0, 1.0, size=n)
        delta_vol = rng.normal(0.0, 1.0, size=n)
        delta_skew = rng.normal(0.0, 1.0, size=n)
        hidden_tail_transport = rng.normal(0.0, 1.0, size=n)

        ofsa = 0.3 * delta_mean + 0.2 * delta_skew + 0.85 * hidden_tail_transport + rng.normal(0.0, 0.15, size=n)
        y = 0.2 * delta_mean + 0.80 * hidden_tail_transport + rng.normal(0.0, 0.25, size=n)
        M = np.column_stack([delta_mean, delta_vol, delta_skew])

        inc = evaluate_ofsa_incremental_info(ofsa, y, M, n_permutations=150, seed=42)
        self.assertEqual(inc.validation_scope, "SYNTHETIC_VALIDATION_ONLY")
        self.assertFalse(inc.historical_backtest)
        self.assertEqual(inc.production_weight, 0.0)
        self.assertGreater(inc.partial_rank_ic, 0.55)
        self.assertGreater(inc.cmi_nats, 0.10)
        self.assertLess(inc.cmi_perm_pvalue, 0.02)
        self.assertTrue(inc.has_incremental_info)


class TestP2CrossDomainOriginalMathFusion(unittest.TestCase):
    def test_p2_9_ot_hawkes_flow_migration(self):
        rng = np.random.default_rng(9)
        # Baseline: slow Poisson-like arrivals with balanced zero-mean marks
        dt_base = rng.exponential(scale=1.0, size=40)
        m_base = rng.normal(0.0, 1.0, size=40)
        # Recent: clustered rapid arrivals (institutional burst) with positive buy-order marks
        dt_rec = rng.exponential(scale=0.15, size=40)
        m_rec = rng.normal(2.2, 1.0, size=40)

        times = np.cumsum(np.concatenate([dt_base, dt_rec]))
        marks = np.concatenate([m_base, m_rec])

        res = ot_hawkes_flow_migration(times, marks, split_index=40, mu0=0.4, alpha=0.6, beta=1.5)
        self.assertEqual(res.production_weight, 0.0)
        self.assertGreater(res.intensity_ratio, 1.5)
        self.assertGreater(res.mark_w2, 1.5)
        self.assertGreater(res.interarrival_w1, 0.4)
        self.assertGreater(res.migration_score, 1.5)

        # Reject non-stationary branching ratio >= 1
        with self.assertRaises(ValueError):
            ot_hawkes_flow_migration(times, marks, split_index=40, mu0=0.5, alpha=2.0, beta=1.5)

    def test_p2_10_ot_evt_tail_structure_shift(self):
        rng = np.random.default_rng(10)
        # Baseline: light-tailed exponential losses; Recent: heavy-tailed Pareto losses
        base_losses = rng.exponential(scale=1.0, size=400)
        # Pareto(shape=0.35): Z = (U^(-xi) - 1)/xi
        u = rng.uniform(0.01, 0.999, size=400)
        heavy_losses = (np.power(1.0 - u, -0.35) - 1.0) / 0.35

        res = ot_evt_tail_structure_shift(base_losses, heavy_losses, threshold_quantile=0.80)
        self.assertEqual(res.production_weight, 0.0)
        self.assertGreater(res.delta_xi, 0.10)
        self.assertGreater(res.empirical_tail_w1, 0.5)
        self.assertGreater(res.gpd_tail_w1, 0.5)

    def test_p2_11_ot_infotheory_nonredundant_alpha_passes_and_suppresses_redundant(self):
        rng = np.random.default_rng(11)
        n = 150
        M = rng.normal(0.0, 1.0, size=(n, 3))
        z_true = rng.normal(0.0, 1.0, size=n)

        # Case A: genuine incremental signal -> PASS_INCREMENTAL_GATE
        ofsa_good = 0.4 * M[:, 0] + 0.9 * z_true
        y_good = 0.3 * M[:, 0] + 0.85 * z_true + rng.normal(0.0, 0.2, size=n)
        res_good = ot_infotheory_nonredundant_alpha(ofsa_good, y_good, M, n_permutations=100, seed=7)
        self.assertEqual(res_good.status, "PASS_INCREMENTAL_GATE")
        self.assertTrue(res_good.gate_passed)
        self.assertGreater(float(np.std(res_good.orthogonal_alpha)), 0.3)

        # Case B: purely redundant copy of delta_mean -> REDUNDANT_SUPPRESSED
        ofsa_red = 1.5 * M[:, 0] + rng.normal(0.0, 0.05, size=n)
        y_indep = 0.8 * M[:, 0] + rng.normal(0.0, 1.0, size=n)
        res_red = ot_infotheory_nonredundant_alpha(ofsa_red, y_indep, M, n_permutations=100, seed=7)
        self.assertEqual(res_red.status, "REDUNDANT_SUPPRESSED")
        self.assertFalse(res_red.gate_passed)
        self.assertEqual(float(np.max(np.abs(res_red.orthogonal_alpha))), 0.0)

    def test_p2_12_ot_bayesian_regime_filter_causal_and_detects_regimes(self):
        rng = np.random.default_rng(12)
        s_calm = rng.normal(0.0, 1.0, size=60)
        s_dir = rng.normal(3.5, 1.0, size=25)
        series = np.concatenate([s_calm, s_dir])

        # Prefix invariance (zero lookahead smoothing!)
        t_cut = 68
        series_mut = series.copy()
        series_mut[t_cut + 1 :] = -1e5

        r1 = ot_bayesian_regime_filter(series, baseline_window=30, recent_window=15)
        r2 = ot_bayesian_regime_filter(series_mut, baseline_window=30, recent_window=15)

        self.assertEqual(r1.production_weight, 0.0)
        for st1, st2 in zip(r1.steps, r2.steps):
            self.assertAlmostEqual(sum(st1.posterior.values()), 1.0, places=10)
            if st1.index <= t_cut:
                self.assertEqual(st1.map_state, st2.map_state)
                for k in st1.posterior:
                    self.assertAlmostEqual(st1.posterior[k], st2.posterior[k], places=12)

        # Calm segment should favor CALM; strong directional shift segment should favor DIRECTIONAL_SHIFT
        self.assertEqual(r1.steps[5].map_state, "CALM")
        self.assertEqual(r1.steps[-1].map_state, "DIRECTIONAL_SHIFT")


class TestV02PreRegistrationCompleteness(unittest.TestCase):
    def test_preregistration_fields_present(self):
        self.assertIn(MODULE_VERSION, ("0.2.0", "0.2.1"))
        self.assertEqual(PRODUCTION_WEIGHT, 0.0)
        self.assertEqual(CALIBRATION_STATUS, "UNCALIBRATED")
        self.assertEqual(RESEARCH_STATUS, "RESEARCH_CANDIDATE_ONLY")
        for key in (
            "primary_metric",
            "expected_direction",
            "parameter_ranges",
            "transaction_cost_assumption",
            "independent_oos_windows",
            "multiple_testing_family",
            "same_risk_spy_drawdown_gate",
        ):
            self.assertIn(key, PRE_REGISTERED_HYPOTHESIS)


if __name__ == "__main__":
    unittest.main()
