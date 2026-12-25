"""Unit & counterexample tests for SQRC V3.1 G-MATH04 Information Theory module."""

import math
import unittest
import numpy as np

from research.g_math04_information_theory import (
    CALIBRATION_STATUS,
    PRODUCTION_WEIGHT,
    benjamini_yekutieli_fdr,
    cmi_binned,
    cmi_ksg,
    conditional_permutation_test,
    differential_entropy_kl,
    evaluate_option_factor_incremental_info,
    interaction_information,
    js_divergence,
    kl_divergence,
    select_factors_cmi_mrmr,
    shannon_entropy_discrete,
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


if __name__ == "__main__":
    unittest.main()
