"""Unit & counterexample tests for SQRC V3.1 G-MATH04 Information Theory module."""

import math
import unittest
import numpy as np

from research.g_math04_information_theory import (
    CALIBRATION_STATUS,
    MODULE_VERSION,
    PRODUCTION_WEIGHT,
    RESEARCH_ONLY,
    PITLeakageError,
    benjamini_yekutieli_fdr,
    check_permutation_resolution,
    circular_block_permutation_test,
    cmi_binned,
    cmi_ksg,
    cmi_ksg_multi_k,
    cmi_ksg_pit,
    conditional_permutation_test,
    differential_entropy_kl,
    evaluate_factor_family_validity,
    evaluate_option_factor_incremental_info,
    holm_bonferroni_fwer,
    interaction_information,
    js_divergence,
    kl_divergence,
    run_nonlinear_regime_suite,
    select_factors_cmi_mrmr,
    shannon_entropy_discrete,
    _build_z_neighbors,
    _chebyshev_dist_matrix,
    _circular_block_indices,
    interaction_information_permutation_test,
    validate_pit_alignment,
)


class TestGMATH04InformationTheory(unittest.TestCase):
    def test_governance_constants(self) -> None:
        self.assertEqual(PRODUCTION_WEIGHT, 0.0)
        self.assertEqual(CALIBRATION_STATUS, "UNCALIBRATED")

    def test_discrete_entropy_miller_madow_and_divergences(self) -> None:
        rng = np.random.default_rng(101)
        # Uniform over 16 symbols: true entropy = ln(16) = 2.7726 nats
        true_h = math.log(16.0)
        samples = rng.integers(0, 16, size=80)
        res_mle = shannon_entropy_discrete(samples, miller_madow=False)
        res_mm = shannon_entropy_discrete(samples, miller_madow=True)
        self.assertEqual(res_mm.status, "OK")
        self.assertGreater(res_mm.bias_correction, 0.0)
        self.assertLess(abs(res_mm.entropy - true_h), abs(res_mle.entropy - true_h))

        # KL divergence support mismatch guard
        p = [0.5, 0.5, 0.0]
        q = [0.5, 0.0, 0.5]
        kl_inf = kl_divergence(p, q, smoothing=0.0)
        self.assertTrue(math.isinf(kl_inf.divergence))
        self.assertTrue(kl_inf.support_mismatch)
        self.assertEqual(kl_inf.status, "SUPPORT_MISMATCH_INFINITE")

        kl_sm = kl_divergence(p, q, smoothing=1e-6)
        self.assertTrue(math.isfinite(kl_sm.divergence))
        self.assertTrue(kl_sm.smoothed)
        self.assertIn("SUPPORT_MISMATCH_SMOOTHED", kl_sm.warnings)

        # Jensen-Shannon divergence: symmetric and bounded in [0, ln 2]
        js_pq = js_divergence(p, q)
        js_qp = js_divergence(q, p)
        self.assertAlmostEqual(js_pq.divergence, js_qp.divergence, places=12)
        self.assertGreaterEqual(js_pq.divergence, 0.0)
        self.assertLessEqual(js_pq.divergence, math.log(2.0) + 1e-12)
        js_disjoint = js_divergence([1.0, 0.0], [0.0, 1.0])
        self.assertAlmostEqual(js_disjoint.divergence, math.log(2.0), places=12)

    def test_differential_entropy_kl_gaussian_recovery(self) -> None:
        rng = np.random.default_rng(202)
        sigma = 2.5
        x = rng.normal(0.0, sigma, size=1200)
        true_h = 0.5 * math.log(2.0 * math.pi * math.e * (sigma ** 2))
        res_l2 = differential_entropy_kl(x, k=5, metric="euclidean")
        res_linf = differential_entropy_kl(x, k=5, metric="chebyshev")
        self.assertEqual(res_l2.status, "OK")
        self.assertLess(abs(res_l2.entropy - true_h), 0.08)
        self.assertLess(abs(res_linf.entropy - true_h), 0.08)

    def test_exact_analytical_gaussian_mi_and_cmi(self) -> None:
        rng = np.random.default_rng(303)
        n = 900
        # Bivariate Gaussian with rho = 0.75
        rho = 0.75
        cov2 = np.array([[1.0, rho], [rho, 1.0]])
        xy = rng.multivariate_normal([0.0, 0.0], cov2, size=n)
        true_mi = -0.5 * math.log(1.0 - rho * rho)
        mi_est = cmi_ksg(xy[:, 0], xy[:, 1], None, k=7, transform="gaussian_copula", seed=42)
        self.assertEqual(mi_est.status, "OK")
        self.assertLess(abs(mi_est.cmi - true_mi), 0.08)

        # Trivariate Gaussian (X, Y, Z)
        r_xy, r_xz, r_yz = 0.70, 0.50, 0.40
        cov3 = np.array([
            [1.0, r_xy, r_xz],
            [r_xy, 1.0, r_yz],
            [r_xz, r_yz, 1.0],
        ])
        xyz = rng.multivariate_normal([0.0, 0.0, 0.0], cov3, size=n)
        rho_xy_z = (r_xy - r_xz * r_yz) / math.sqrt((1.0 - r_xz ** 2) * (1.0 - r_yz ** 2))
        true_cmi = -0.5 * math.log(1.0 - rho_xy_z ** 2)
        cmi_est = cmi_ksg(xyz[:, 0], xyz[:, 1], xyz[:, 2], k=7, transform="gaussian_copula", seed=42)
        self.assertEqual(cmi_est.status, "OK")
        self.assertLess(abs(cmi_est.cmi - true_cmi), 0.08)

    def test_nonlinear_quadratic_counterexample_beats_linear_ic(self) -> None:
        rng = np.random.default_rng(404)
        n = 350
        x = rng.normal(0.0, 1.0, size=n)
        z = rng.normal(0.0, 1.0, size=n)
        # Pure quadratic option factor (e.g., symmetric extreme IV skew): linear partial IC ~ 0
        y = (x ** 2 - 1.0) + 0.35 * z + rng.normal(0.0, 0.25, size=n)

        report = evaluate_option_factor_incremental_info(
            x, y, z, k=5, k_perm=5, n_permutations=150, alpha=0.05, seed=42
        )
        self.assertIsNotNone(report.partial_rank_ic)
        assert report.partial_rank_ic is not None
        self.assertLess(abs(report.partial_rank_ic), 0.12)
        self.assertGreater(report.cmi_conditional, 0.30)
        self.assertLess(report.p_value, 0.02)
        self.assertEqual(report.verdict, "NONLINEAR_INCREMENTAL_DETECTED")

    def test_pure_redundancy_markov_chain_counterexample(self) -> None:
        rng = np.random.default_rng(505)
        n = 350
        # Z -> X and Z -> Y  (X _|_ Y | Z)
        z = rng.normal(0.0, 1.0, size=n)
        x = 0.85 * z + rng.normal(0.0, 0.45, size=n)
        y = 0.85 * z + rng.normal(0.0, 0.45, size=n)

        report = evaluate_option_factor_incremental_info(
            x, y, z, k=5, k_perm=5, n_permutations=150, alpha=0.05, seed=42
        )
        self.assertGreater(report.mi_unconditional, 0.20)
        self.assertLess(report.cmi_conditional, 0.08)
        self.assertGreater(report.p_value, 0.10)
        self.assertLess(report.interaction_info, -0.15)
        self.assertEqual(report.interaction_regime, "REDUNDANCY")
        self.assertEqual(report.verdict, "REDUNDANT_EXPLAINED_BY_BASELINE")

    def test_synergy_multiplicative_and_xor_counterexamples(self) -> None:
        rng = np.random.default_rng(606)
        n = 400
        # Case A: Multiplicative interaction Y = X * Z + eps (option flow x IV regime)
        # Note: X carries marginal variance info about Y, but conditioning on Z unlocks directional sign!
        x = rng.normal(0.0, 1.0, size=n)
        z = rng.normal(0.0, 1.0, size=n)
        y = x * z + rng.normal(0.0, 0.25, size=n)

        ii_mult = interaction_information(x, y, z, k=5, seed=42)
        self.assertGreater(ii_mult.cmi_xy_given_z, ii_mult.mi_xy + 0.30)
        self.assertGreater(ii_mult.interaction_info, 0.30)
        self.assertEqual(ii_mult.regime, "SYNERGY")

        report_mult = evaluate_option_factor_incremental_info(
            x, y, z, k=5, k_perm=5, n_permutations=150, alpha=0.05, seed=42
        )
        assert report_mult.partial_rank_ic is not None
        self.assertLess(abs(report_mult.partial_rank_ic), 0.12)
        self.assertLess(report_mult.p_value, 0.02)
        self.assertEqual(report_mult.verdict, "NONLINEAR_INCREMENTAL_DETECTED")

        # Case B: Strict zero-marginal-MI continuous circular XOR: Y = (X + Z) mod 1 + eps
        # Marginally I(X; Y) = 0 exactly, yet conditionally I(X; Y | Z) >> 0!
        u_x = rng.uniform(0.0, 1.0, size=n)
        u_z = rng.uniform(0.0, 1.0, size=n)
        u_y = ((u_x + u_z) % 1.0) + rng.normal(0.0, 0.03, size=n)
        ii_xor = interaction_information(u_x, u_y, u_z, k=5, seed=42)
        self.assertLess(ii_xor.mi_xy, 0.06)
        self.assertGreater(ii_xor.cmi_xy_given_z, 0.50)
        self.assertGreater(ii_xor.interaction_info, 0.45)
        self.assertEqual(ii_xor.regime, "SYNERGY")

    def test_monotone_transformation_invariance(self) -> None:
        rng = np.random.default_rng(707)
        n = 250
        z = rng.normal(0.0, 1.0, size=n)
        x = 0.5 * z + rng.normal(0.0, 1.0, size=n)
        y = 0.6 * x - 0.3 * z + rng.normal(0.0, 0.5, size=n)

        res_orig = cmi_ksg(x, y, z, k=5, transform="gaussian_copula", jitter=0.0, seed=42)
        res_exp = cmi_ksg(np.exp(x), y, z, k=5, transform="gaussian_copula", jitter=0.0, seed=42)
        res_cube = cmi_ksg(x ** 3, y, z, k=5, transform="gaussian_copula", jitter=0.0, seed=42)

        self.assertAlmostEqual(res_orig.cmi_raw, res_exp.cmi_raw, places=12)
        self.assertAlmostEqual(res_orig.cmi_raw, res_cube.cmi_raw, places=12)

    def test_curse_of_dimensionality_guardrail(self) -> None:
        rng = np.random.default_rng(808)
        n = 60
        x = rng.normal(size=n)
        y = rng.normal(size=n)
        z_high = rng.normal(size=(n, 6))

        ksg_res = cmi_ksg(x, y, z_high, k=5, seed=42)
        self.assertTrue(ksg_res.high_dim_z_warning)
        self.assertIn("HIGH_DIM_Z_WARNING", ksg_res.warnings)

        bin_res = cmi_binned(x, y, z_high, n_bins=3)
        self.assertTrue(bin_res.high_dim_z_warning)
        self.assertIn("HIGH_DIM_Z_WARNING", bin_res.warnings)

    def test_constant_heavy_ties_and_nan_handling(self) -> None:
        rng = np.random.default_rng(909)
        n = 120
        x_const = np.ones(n)
        y = rng.normal(size=n)
        z = rng.normal(size=n)

        c_res = cmi_ksg(x_const, y, z)
        self.assertEqual(c_res.status, "CONSTANT_INPUT")
        self.assertEqual(c_res.cmi, 0.0)

        p_res = conditional_permutation_test(x_const, y, z, n_permutations=30)
        self.assertEqual(p_res.status, "CONSTANT_INPUT")
        self.assertEqual(p_res.p_value, 1.0)

        # Heavy ties (binary discrete values => tie_fraction > 0.9)
        x_ties = rng.choice([0.0, 1.0], size=n)
        t_res = cmi_ksg(x_ties, y, z, k=5, seed=42)
        self.assertGreater(t_res.tie_fraction, 0.20)
        self.assertIn("HEAVY_TIES_WARNING", t_res.warnings)

        # NaN / Inf complete-case handling
        x_nan = rng.normal(size=n)
        y_nan = 0.8 * x_nan + rng.normal(0.0, 0.3, size=n)
        x_nan[:20] = np.nan
        y_nan[20:30] = np.inf
        nan_res = cmi_ksg(x_nan, y_nan, None, k=5, seed=42)
        self.assertEqual(nan_res.n_total, n)
        self.assertEqual(nan_res.n_samples, n - 30)
        self.assertAlmostEqual(nan_res.coverage, (n - 30) / float(n), places=12)
        self.assertGreater(nan_res.cmi, 0.30)

    def test_cmi_mrmr_jmi_factor_selector_and_by_fdr(self) -> None:
        rej, qvals = benjamini_yekutieli_fdr([0.001, 0.004, 0.50, 0.80], alpha=0.05)
        self.assertTrue(bool(rej[0]))
        self.assertTrue(bool(rej[1]))
        self.assertFalse(bool(rej[2]))
        self.assertFalse(bool(rej[3]))
        self.assertTrue(np.all(qvals >= 0.0) and np.all(qvals <= 1.0))

        rng = np.random.default_rng(1010)
        n = 300
        f_base = rng.normal(size=n)
        f_redundant = 0.95 * f_base + rng.normal(0.0, 0.10, size=n)
        f_opt_nl = rng.normal(size=n)
        f_noise = rng.normal(size=n)
        y = 0.8 * f_base + 0.7 * (f_opt_nl ** 2 - 1.0) + rng.normal(0.0, 0.25, size=n)

        factors = {
            "price_mom": f_base,
            "price_mom_copy": f_redundant,
            "opt_iv_skew_nl": f_opt_nl,
            "pure_noise": f_noise,
        }

        # Verify low-resolution permutation warning guardrail
        sel_low_b = select_factors_cmi_mrmr(
            factors, y, method="cmi", max_factors=4, alpha=0.05, n_permutations=50, seed=42
        )
        self.assertIn("PERMUTATION_RESOLUTION_TOO_LOW_FOR_BY_FDR", sel_low_b.warnings)

        # Proper permutation resolution (B=200 => min BY q-value for m=4 is 8.33/201 = 0.041 < 0.05)
        for method in ("cmi", "jmi", "mrmr"):
            sel = select_factors_cmi_mrmr(
                factors,
                y,
                method=method,
                max_factors=4,
                alpha=0.05,
                min_cmi=0.02,
                k=5,
                k_perm=5,
                n_permutations=200,
                seed=42,
            )
            self.assertEqual(sel.production_weight, 0.0)
            self.assertEqual(sel.calibration_status, "UNCALIBRATED")
            self.assertIn("opt_iv_skew_nl", sel.selected_factors)
            self.assertNotIn("pure_noise", sel.selected_factors)
            self.assertEqual(len(sel.selected_factors), 2)



    # -----------------------------------------------------------------------
    # SQRC V3.1 Stage 2 — G-MATH04 V0.2 Tests
    # -----------------------------------------------------------------------
    def test_v02_governance_multi_k_stability_and_negative_cmi_flag(self) -> None:
        self.assertEqual(MODULE_VERSION, "0.2.1")
        self.assertTrue(RESEARCH_ONLY)
        self.assertEqual(PRODUCTION_WEIGHT, 0.0)
        self.assertEqual(CALIBRATION_STATUS, "UNCALIBRATED")

        rng = np.random.default_rng(2026)
        n = 500
        z = rng.normal(size=n)
        x = 0.4 * z + rng.normal(size=n)
        y = 0.75 * x + 0.3 * z + rng.normal(0.0, 0.35, size=n)

        mk1 = cmi_ksg_multi_k(x, y, z, k_grid=(3, 5, 7, 10), seed=42)
        mk2 = cmi_ksg_multi_k(x, y, z, k_grid=(3, 5, 7, 10), seed=42)
        self.assertEqual(mk1.status, "OK")
        self.assertEqual(mk1.k_grid, (3, 5, 7, 10))
        self.assertEqual(mk1.cmi_by_k, mk2.cmi_by_k)  # deterministic seeded micro-jitter
        self.assertGreater(mk1.cmi_mean, 0.35)
        self.assertFalse(mk1.k_sensitivity_warning)

        # Verify raw signed negative CMI is never hidden when finite-sample estimate < 0
        found_neg = False
        for s in range(30):
            r_ind = np.random.default_rng(3000 + s)
            res = cmi_ksg(r_ind.normal(size=80), r_ind.normal(size=80), r_ind.normal(size=80), k=5, seed=s)
            if res.cmi_raw < 0.0:
                self.assertTrue(res.negative_cmi_flag)
                self.assertEqual(res.cmi, 0.0)
                found_neg = True
                break
        self.assertTrue(found_neg)

    def test_v02_pit_causality_enforcement_and_leakage_block(self) -> None:
        rng = np.random.default_rng(2027)
        n = 120
        x = rng.normal(size=n)
        y = 0.8 * x + rng.normal(0.0, 0.3, size=n)
        ev = np.arange(n, dtype=float)
        av = ev + 0.5
        as_of = ev + 1.0

        # Strictly causal passes
        pit_ok = validate_pit_alignment(ev, av, as_of, strict=True)
        self.assertFalse(pit_ok.leakage_detected)
        self.assertEqual(pit_ok.n_valid, n)
        res_ok = cmi_ksg_pit(x, y, event_time=ev, available_at=av, as_of=as_of, pit_policy="reject")
        self.assertEqual(res_ok.status, "OK")
        self.assertGreater(res_ok.cmi, 0.35)

        # Inject lookahead leakage (available_at > as_of) and backward event_time > available_at
        av_bad = av.copy()
        av_bad[10] = as_of[10] + 2.0  # future-available factor!
        av_bad[20] = ev[20] - 0.5     # available before event occurred!

        res_rej = cmi_ksg_pit(x, y, event_time=ev, available_at=av_bad, as_of=as_of, pit_policy="reject")
        self.assertEqual(res_rej.status, "PIT_LEAKAGE_DETECTED")
        self.assertEqual(res_rej.cmi, 0.0)
        self.assertIn("PIT_LEAKAGE_DETECTED", res_rej.warnings)

        with self.assertRaises(PITLeakageError):
            cmi_ksg_pit(x, y, event_time=ev, available_at=av_bad, as_of=as_of, pit_policy="raise")

        res_filt = cmi_ksg_pit(x, y, event_time=ev, available_at=av_bad, as_of=as_of, pit_policy="filter")
        self.assertEqual(res_filt.status, "OK")
        self.assertEqual(res_filt.n_samples, n - 2)
        self.assertIn("PIT_LEAKED_ROWS_FILTERED", res_filt.warnings)

        # ISO-8601 string timestamps work too
        ev_iso = [f"2026-01-{d:02d}" for d in range(1, 21)]
        av_iso = [f"2026-01-{d:02d}" for d in range(1, 21)]
        as_iso = [f"2026-01-{d:02d}" for d in range(1, 21)]
        av_iso[5] = "2026-01-25"  # future leakage
        pit_iso = validate_pit_alignment(ev_iso, av_iso, as_iso, strict=False)
        self.assertTrue(pit_iso.leakage_detected)
        self.assertEqual(pit_iso.leaked_indices, (5,))

    def test_v02_four_canonical_nonlinear_regimes_vs_linear_ic(self) -> None:
        reports = run_nonlinear_regime_suite(n=350, k=5, k_perm=5, n_permutations=150, alpha=0.05, seed=42)
        self.assertEqual(
            set(reports.keys()),
            {"quadratic", "multiplicative", "threshold_tail", "regime_sign_flip"},
        )
        for regime_name, rep in reports.items():
            assert rep.partial_rank_ic is not None
            self.assertLess(abs(rep.partial_rank_ic), 0.14, msg=f"{regime_name} linear IC too high")
            self.assertLess(rep.p_value, 0.02, msg=f"{regime_name} CMI p-value failed")
            self.assertEqual(
                rep.verdict,
                "NONLINEAR_INCREMENTAL_DETECTED",
                msg=f"{regime_name} unexpected verdict {rep.verdict}",
            )

    def test_v02_ar1_spurious_correlation_block_vs_iid_permutation(self) -> None:
        # Independent persistent AR(1) processes: zero true causal link!
        # Naive i.i.d. permutation severely inflates false positives; circular block permutation controls Type-I error.
        n_trials = 25
        n = 180
        phi = 0.88
        alpha = 0.05
        fp_iid = 0
        fp_block = 0

        for t in range(n_trials):
            rng = np.random.default_rng(7000 + t)
            x = np.zeros(n)
            y = np.zeros(n)
            u = rng.normal(size=n)
            v = rng.normal(size=n)
            for i in range(1, n):
                x[i] = phi * x[i - 1] + u[i]
                y[i] = phi * y[i - 1] + v[i]

            p_iid = conditional_permutation_test(x, y, None, k=5, n_permutations=60, seed=100 + t).p_value
            p_blk = circular_block_permutation_test(
                x, y, None, block_length=25, k=5, n_permutations=60, mode="circular_shift", seed=100 + t
            ).p_value
            if p_iid <= alpha:
                fp_iid += 1
            if p_blk <= alpha:
                fp_block += 1

        fpr_iid = fp_iid / float(n_trials)
        fpr_block = fp_block / float(n_trials)
        self.assertGreaterEqual(fpr_iid, 0.35, msg=f"Expected inflated i.i.d. FPR, got {fpr_iid:.2f}")
        self.assertLess(fpr_block, fpr_iid, msg="Block permutation must reduce FPR vs i.i.d.")
        self.assertLessEqual(fpr_block, 0.16, msg=f"Block permutation FPR too high: {fpr_block:.2f}")

    def test_v02_holm_bonferroni_by_fdr_and_resolution_check(self) -> None:
        pvals = [0.004, 0.015, 0.040, 0.300]
        rej_h, adj_h = holm_bonferroni_fwer(pvals, alpha=0.05)
        # Holm: 0.004*4=0.016 (rej), 0.015*3=0.045 (rej), 0.040*2=0.080 (not), 0.300*1=0.300 (not)
        self.assertEqual(list(rej_h), [True, True, False, False])
        self.assertAlmostEqual(float(adj_h[0]), 0.016, places=12)
        self.assertAlmostEqual(float(adj_h[1]), 0.045, places=12)
        self.assertAlmostEqual(float(adj_h[2]), 0.080, places=12)

        # Resolution feasibility check
        low = check_permutation_resolution(n_tests=6, n_permutations=50, alpha=0.05)
        self.assertFalse(low.holm_feasible)
        self.assertFalse(low.by_fdr_feasible)
        self.assertIn("PERMUTATION_RESOLUTION_TOO_LOW_FOR_HOLM", low.warnings)
        self.assertIn("PERMUTATION_RESOLUTION_TOO_LOW_FOR_BY_FDR", low.warnings)

        ok = check_permutation_resolution(n_tests=6, n_permutations=400, alpha=0.05)
        self.assertTrue(ok.holm_feasible)
        self.assertTrue(ok.by_fdr_feasible)
        self.assertEqual(ok.warnings, ())

    def test_v02_unified_factor_family_validity_evaluation(self) -> None:
        rng = np.random.default_rng(8080)
        n = 360
        z = rng.normal(0.0, 1.0, size=n)
        f_lin = rng.normal(0.0, 1.0, size=n)
        f_quad = rng.normal(0.0, 1.0, size=n)
        f_syn = rng.normal(0.0, 1.0, size=n)
        f_red = 0.88 * z + rng.normal(0.0, 0.35, size=n)
        f_noise = rng.normal(0.0, 1.0, size=n)
        f_leaked = rng.normal(0.0, 1.0, size=n)

        # Target combines baseline Z, linear factor, quadratic factor, and multiplicative synergy with Z
        y = (
            0.9 * z
            + 1.0 * f_lin
            + 0.9 * (f_quad ** 2 - 1.0)
            + 1.1 * (f_syn * np.where(z >= 0.0, 1.0, -1.0))
            + rng.normal(0.0, 0.25, size=n)
        )

        candidates = {
            "f_lin": f_lin,
            "f_quad": f_quad,
            "f_syn": f_syn,
            "f_red": f_red,
            "f_noise": f_noise,
            "f_leaked": f_leaked,
        }
        ev = np.arange(n, dtype=float)
        as_of = ev + 1.0
        avail_map = {nm: ev + 0.5 for nm in candidates}
        avail_map["f_leaked"] = av_bad = (ev + 0.5).copy()
        av_bad[0] = as_of[0] + 5.0  # PIT leakage!

        fam = evaluate_factor_family_validity(
            candidates,
            z,
            y,
            event_time=ev,
            available_at=avail_map,
            as_of=as_of,
            pit_policy="reject",
            k=5,
            k_grid=(3, 5, 7, 10),
            block_length=1,  # i.i.d. synthetic cross-section
            n_permutations=350,
            alpha=0.05,
            seed=42,
        )
        self.assertEqual(fam.production_weight, 0.0)
        self.assertEqual(fam.calibration_status, "UNCALIBRATED")
        self.assertTrue(fam.research_only)
        self.assertTrue(fam.resolution_report.by_fdr_feasible)
        self.assertTrue(fam.resolution_report.holm_feasible)

        self.assertEqual(fam.entries["f_lin"].verdict, "VALID_LINEAR_INCREMENTAL")
        self.assertEqual(fam.entries["f_quad"].verdict, "VALID_NONLINEAR_INCREMENTAL")
        self.assertEqual(fam.entries["f_syn"].verdict, "VALID_SYNERGISTIC")
        self.assertEqual(fam.entries["f_red"].verdict, "REDUNDANT_EXPLAINED_BY_BASELINE")
        self.assertEqual(fam.entries["f_noise"].verdict, "INSUFFICIENT_EVIDENCE")
        self.assertEqual(fam.entries["f_leaked"].verdict, "PIT_LEAKAGE_REJECTED")

        # High-dim Z guardrail verdict check
        fam_hd = evaluate_factor_family_validity(
            {"f_hd": rng.normal(size=60)},
            rng.normal(size=(60, 6)),
            rng.normal(size=60),
            n_permutations=50,
            seed=42,
        )
        self.assertEqual(fam_hd.entries["f_hd"].verdict, "INSUFFICIENT_SAMPLE_OR_HIGH_DIM")



    # -----------------------------------------------------------------------
    # SQRC V3.1 Stage 2 — G-MATH04 V0.2.1 P0 Regression Tests
    # -----------------------------------------------------------------------
    def test_v021_p0_1_int64_ns_precision_and_nat_rejection(self) -> None:
        # 1. Explicit NaT rejection (must NEVER become finite -9223372036854775808 sentinel)
        ev = np.array(["2026-12-25T10:00:00.000000000", "2026-12-25T10:00:01.000000000"], dtype="datetime64[ns]")
        av = np.array(["2026-12-25T10:00:00.000000001", "NaT"], dtype="datetime64[ns]")
        as_of = np.array(["2026-12-25T10:00:00.000000002", "2026-12-25T10:00:02.000000000"], dtype="datetime64[ns]")

        pit_nat = validate_pit_alignment(ev, av, as_of, strict=False)
        self.assertTrue(pit_nat.leakage_detected)
        self.assertEqual(pit_nat.leaked_indices, (1,))
        self.assertIn("PIT_NAT_OR_NONFINITE_TIMESTAMP", pit_nat.warnings)

        with self.assertRaises(PITLeakageError):
            validate_pit_alignment(ev, av, as_of, strict=True)

        # 2. Exact 1-nanosecond precision distinction (impossible in float64!)
        ev_ns = np.array(["2026-12-25T10:00:00.000000001"], dtype="datetime64[ns]")
        av_ok = np.array(["2026-12-25T10:00:00.000000001"], dtype="datetime64[ns]")
        av_1ns_late = np.array(["2026-12-25T10:00:00.000000002"], dtype="datetime64[ns]")
        as_ns = np.array(["2026-12-25T10:00:00.000000001"], dtype="datetime64[ns]")

        res_exact_ok = validate_pit_alignment(ev_ns, av_ok, as_ns, strict=True)
        self.assertFalse(res_exact_ok.leakage_detected)

        res_1ns_leak = validate_pit_alignment(ev_ns, av_1ns_late, as_ns, strict=False)
        self.assertTrue(res_1ns_leak.leakage_detected)
        self.assertEqual(res_1ns_leak.leaked_indices, (0,))

    def test_v021_p0_2_pit_fail_closed_and_per_component_availability(self) -> None:
        rng = np.random.default_rng(9100)
        n = 80
        x = rng.normal(size=n)
        z = rng.normal(size=n)
        y = 0.7 * x + 0.5 * z + rng.normal(0.0, 0.3, size=n)
        ev = np.arange(n, dtype=np.int64) * 10
        av_x = ev + 1
        av_z = ev + 2
        lab_av = ev + 3
        cutoff = ev + 4
        as_of = ev + 5

        # Invalid pit_policy raises ValueError (fail-closed)
        with self.assertRaises(ValueError):
            evaluate_factor_family_validity({"x": x}, z, y, pit_policy="silent_skip")

        # Partial PIT arguments raise ValueError (zero silent bypass!)
        with self.assertRaises(ValueError):
            evaluate_factor_family_validity({"x": x}, z, y, as_of=as_of)
        with self.assertRaises(ValueError):
            evaluate_factor_family_validity({"x": x}, z, y, event_time=ev, available_at_x=av_x)
        with self.assertRaises(ValueError):
            evaluate_factor_family_validity({"x": x}, z, y, train_cutoff=cutoff)

        # All components causal passes
        pit_ok = validate_pit_alignment(
            ev, av_x, as_of, available_at_z=av_z, label_available_at=lab_av, train_cutoff=cutoff, strict=True
        )
        self.assertFalse(pit_ok.leakage_detected)

        # Violate available_at_z > train_cutoff -> rejected!
        av_z_bad = av_z.copy()
        av_z_bad[3] = cutoff[3] + 1
        fam_z_bad = evaluate_factor_family_validity(
            {"x": x},
            z,
            y,
            event_time=ev,
            available_at_x=av_x,
            available_at_z=av_z_bad,
            label_available_at=lab_av,
            train_cutoff=cutoff,
            as_of=as_of,
            pit_policy="reject",
            n_permutations=50,
            seed=42,
        )
        self.assertEqual(fam_z_bad.entries["x"].verdict, "PIT_LEAKAGE_REJECTED")

        # Violate label_available_at > train_cutoff -> rejected!
        lab_bad = lab_av.copy()
        lab_bad[7] = cutoff[7] + 1
        pit_lab_bad = validate_pit_alignment(
            ev, av_x, as_of, available_at_z=av_z, label_available_at=lab_bad, train_cutoff=cutoff, strict=False
        )
        self.assertTrue(pit_lab_bad.leakage_detected)
        self.assertEqual(pit_lab_bad.leaked_indices, (7,))

    def test_v021_p0_3_circular_block_indices_strict_bijection(self) -> None:
        rng = np.random.default_rng(9200)
        # ChatGPT exact counterexample (n=10, b=4) + other non-divisible (n, b) pairs
        for n, b in [(10, 4), (13, 5), (17, 6), (25, 7), (100, 9)]:
            expected = np.arange(n, dtype=np.int64)
            n_full = n // b
            z_means = rng.normal(size=(n_full, 2))
            dz_b = _chebyshev_dist_matrix(z_means)
            nbrs = _build_z_neighbors(dz_b, k_perm=min(3, n_full))

            for _ in range(50):
                idx_uncond = _circular_block_indices(n, b, rng)
                self.assertEqual(len(idx_uncond), n)
                self.assertTrue(np.array_equal(np.sort(idx_uncond), expected))

                idx_cond = _circular_block_indices(n, b, rng, block_nbrs=nbrs, dz_blocks=dz_b)
                self.assertEqual(len(idx_cond), n)
                self.assertTrue(np.array_equal(np.sort(idx_cond), expected))

    def test_v021_p0_4_exchangeability_caveat_missing_rows_and_shift_fallback(self) -> None:
        rng = np.random.default_rng(9300)
        n = 120
        x = rng.normal(size=n)
        y = rng.normal(size=n)
        z = rng.normal(size=n)
        x[10] = np.nan
        y[25] = np.inf

        res = circular_block_permutation_test(
            x, y, z, block_length=5, k=5, n_permutations=40, mode="circular_shift", seed=42
        )
        self.assertEqual(res.missing_rows_dropped, 2)
        self.assertIn("BROKEN_TIME_SPACING_FROM_DROPPED_MISSING_ROWS", res.warnings)
        self.assertEqual(res.effective_method, "conditional_block_fallback")
        self.assertIn("CIRCULAR_SHIFT_WITH_Z_FALLBACK_TO_CONDITIONAL_BLOCK", res.warnings)
        self.assertIn("Z_BLOCK_MEAN_CONDITIONAL_EXCHANGEABILITY_CAVEAT", res.warnings)

    def test_v021_p0_5_dual_gates_by_resolution_and_synergy_perm_semantics(self) -> None:
        # 1. Exact BY rank-1 vs rank-m resolution math: m=6, alpha=0.05, H_6 = 2.45
        #    Holm rank-1: ceil(6/0.05) - 1 = 119
        #    BY rank-1:   ceil(6 * 2.45 / 0.05) - 1 = 293
        #    BY rank-m:   ceil(2.45 / 0.05) - 1 = 48
        rep = check_permutation_resolution(n_tests=6, n_permutations=150, alpha=0.05)
        self.assertEqual(rep.min_permutations_holm, 119)
        self.assertEqual(rep.min_permutations_by_fdr_rank1, 293)
        self.assertEqual(rep.min_permutations_by_fdr_rank_m, 48)
        self.assertTrue(rep.holm_feasible)
        self.assertFalse(rep.by_fdr_rank1_feasible)
        self.assertTrue(rep.by_fdr_rank_m_feasible)

        # 2. Independent synergy permutation test + dual BY(0.05) vs Holm(0.01) gates
        rng = np.random.default_rng(9400)
        n = 360
        z = rng.normal(size=n)
        f_syn = rng.normal(size=n)
        f_null = rng.normal(size=n)
        y = 0.8 * z + 1.2 * (f_syn * np.where(z >= 0.0, 1.0, -1.0)) + rng.normal(0.0, 0.25, size=n)

        p_syn = interaction_information_permutation_test(f_syn, y, z, block_length=1, n_permutations=150, seed=42)
        self.assertLess(p_syn, 0.02)

        fam = evaluate_factor_family_validity(
            {"f_syn": f_syn, "f_null": f_null},
            z,
            y,
            block_length=1,
            n_permutations=250,
            alpha=0.05,
            formal_holm_alpha=0.01,
            seed=42,
        )
        e_syn = fam.entries["f_syn"]
        e_null = fam.entries["f_null"]
        self.assertEqual(e_syn.verdict, "VALID_SYNERGISTIC")
        self.assertTrue(e_syn.exploratory_by_passed)
        self.assertTrue(e_syn.formal_holm_001_passed)
        self.assertIsNotNone(e_syn.synergy_p_value)
        assert e_syn.synergy_p_value is not None
        self.assertLess(e_syn.synergy_p_value, 0.05)
        self.assertIn("f_syn", fam.formal_holm_001_valid_factors)

        self.assertEqual(e_null.verdict, "INSUFFICIENT_EVIDENCE")
        self.assertFalse(e_null.exploratory_by_passed)
        self.assertFalse(e_null.formal_holm_001_passed)


if __name__ == "__main__":
    unittest.main()
