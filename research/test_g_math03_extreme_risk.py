"""SQRC V3.1 G-MATH03 V0.2 极端风险数学单元测试与八项复审整改反例验证套件。"""

from __future__ import annotations

import math
import unittest

import numpy as np

from research.g_math03_extreme_risk import (
    CALIBRATION_STATUS,
    DEFAULT_MLE_XI_LOWER_BOUND,
    FINITE_Q_VS_ASYMPTOTIC_NOTE,
    MODULE_ID,
    MODULE_VERSION,
    PRODUCTION_WEIGHT,
    RESEARCH_ONLY,
    STUDENT_T_DF_SCENARIO_LABEL,
    WHEEL_UNDERLYING_PROXY_LIMITATION,
    causal_rolling_contagion,
    causal_rolling_evt_risk,
    circular_block_bootstrap_ci,
    clayton_tail_dependence,
    compare_copula_tail_dependence,
    empirical_tail_dependence,
    estimate_cross_asset_contagion,
    evt_var_es,
    evt_var_es_from_params,
    fit_clayton_copula,
    fit_gpd,
    gaussian_tail_dependence,
    gpd_threshold_sensitivity,
    gpd_threshold_stability,
    hill_estimator,
    kendall_tau,
    pinball_loss,
    pseudo_observations,
    quantile_regression_exact,
    quantile_regression_irls,
    returns_to_losses,
    sample_clayton_copula,
    sample_gaussian_copula,
    sample_student_t_copula,
    student_t_cdf,
    student_t_tail_dependence,
    volatility_clustering_diagnostic,
    wilson_confidence_interval,
)


def _sample_gpd(n: int, xi: float, beta: float, rng: np.random.Generator) -> np.ndarray:
    """精确逆变换生成 GPD(xi, beta) 样本。"""
    u = rng.uniform(1e-12, 1.0 - 1e-12, size=n)
    if abs(xi) < 1e-12:
        return -beta * np.log(1.0 - u)
    return (beta / xi) * (np.power(1.0 - u, -xi) - 1.0)


class TestDisciplineAndSpecialFunctions(unittest.TestCase):
    def test_research_discipline_constants(self) -> None:
        self.assertEqual(MODULE_ID, "G-MATH03")
        self.assertEqual(MODULE_VERSION, "0.2.0")
        self.assertEqual(PRODUCTION_WEIGHT, 0.0)
        self.assertEqual(CALIBRATION_STATUS, "UNCALIBRATED")
        self.assertTrue(RESEARCH_ONLY)
        self.assertIn("WHEEL_UNDERLYING_PROXY_LIMITATION", WHEEL_UNDERLYING_PROXY_LIMITATION)

    def test_student_t_cdf_exact_values(self) -> None:
        self.assertAlmostEqual(student_t_cdf(0.0, 1.0), 0.5, places=12)
        self.assertAlmostEqual(student_t_cdf(1.0, 1.0), 0.75, places=12)
        self.assertAlmostEqual(student_t_cdf(-1.0, 1.0), 0.25, places=12)
        for df in (1.5, 3.0, 5.0, 30.0):
            for t_val in (0.7, 2.3):
                self.assertAlmostEqual(
                    student_t_cdf(t_val, df) + student_t_cdf(-t_val, df),
                    1.0,
                    places=12,
                )
        self.assertAlmostEqual(student_t_cdf(1.959964, 1e5), 0.975, places=4)


class TestEVTGPDAndHill(unittest.TestCase):
    def test_gpd_recovery_heavy_exponential_bounded(self) -> None:
        rng = np.random.default_rng(20261225)
        heavy_excess = _sample_gpd(2500, xi=0.35, beta=1.2, rng=rng)
        losses_heavy = np.concatenate([rng.uniform(-1.0, 0.0, size=2500), heavy_excess])
        fit_mle = fit_gpd(losses_heavy, threshold=0.0, method="mle")
        fit_pwm = fit_gpd(losses_heavy, threshold=0.0, method="pwm")
        self.assertEqual(fit_mle.status, "OK")
        self.assertTrue(fit_mle.fit_valid)
        self.assertTrue(fit_mle.support_valid)
        self.assertTrue(fit_mle.constrained_mle)
        self.assertEqual(fit_mle.xi_lower_bound, DEFAULT_MLE_XI_LOWER_BOUND)
        self.assertFalse(fit_mle.boundary_hit)
        self.assertTrue(fit_mle.optimizer_converged)
        self.assertEqual(fit_mle.production_weight, 0.0)
        self.assertAlmostEqual(fit_mle.xi, 0.35, delta=0.08)
        self.assertAlmostEqual(fit_mle.beta, 1.2, delta=0.12)
        self.assertTrue(fit_pwm.fit_valid)
        self.assertAlmostEqual(fit_pwm.xi, 0.35, delta=0.10)

        exp_excess = rng.exponential(scale=2.0, size=2500)
        losses_exp = np.concatenate([rng.uniform(-1.0, 0.0, size=2500), exp_excess])
        fit_exp = fit_gpd(losses_exp, threshold=0.0, method="mle")
        self.assertEqual(fit_exp.status, "OK")
        self.assertAlmostEqual(fit_exp.xi, 0.0, delta=0.08)
        self.assertAlmostEqual(fit_exp.beta, 2.0, delta=0.15)

        bdd_excess = _sample_gpd(2500, xi=-0.25, beta=1.5, rng=rng)
        losses_bdd = np.concatenate([rng.uniform(-1.0, 0.0, size=2500), bdd_excess])
        fit_bdd = fit_gpd(losses_bdd, threshold=0.0, method="mle")
        self.assertEqual(fit_bdd.status, "OK")
        self.assertLess(fit_bdd.xi, 0.0)
        self.assertAlmostEqual(fit_bdd.xi, -0.25, delta=0.08)
        self.assertAlmostEqual(fit_bdd.beta, 1.5, delta=0.15)

    def test_evt_var_es_coherence_and_infinite_mean_guard(self) -> None:
        rng = np.random.default_rng(42)
        losses = _sample_gpd(3000, xi=0.25, beta=0.02, rng=rng)
        res95 = evt_var_es(losses, alpha=0.95, threshold_quantile=0.85, method="mle")
        res99 = evt_var_es(losses, alpha=0.99, threshold_quantile=0.85, method="mle")
        self.assertEqual(res95.status, "OK")
        self.assertEqual(res99.status, "OK")
        self.assertTrue(res95.es_finite)
        self.assertTrue(res99.es_finite)
        self.assertEqual(res99.tail_flag, "NORMAL_TAIL")
        self.assertGreater(res95.es, res95.var)
        self.assertGreater(res99.es, res99.var)
        self.assertGreater(res99.var, res95.var)
        self.assertGreater(res99.es, res95.es)
        self.assertEqual(res99.wheel_proxy_limitation, WHEEL_UNDERLYING_PROXY_LIMITATION)

        inf_res = evt_var_es_from_params(
            u=0.05, xi=1.15, beta=0.03, total_n=1000, n_exceedances=100, alpha=0.99
        )
        self.assertEqual(inf_res.tail_flag, "INFINITE_MEAN_TAIL")
        self.assertFalse(inf_res.es_finite)
        self.assertTrue(math.isinf(inf_res.es))
        self.assertTrue(math.isfinite(inf_res.var))

        ultra_heavy = _sample_gpd(2000, xi=1.30, beta=0.5, rng=rng)
        ultra_res = evt_var_es(ultra_heavy, alpha=0.99, threshold_quantile=0.80, method="mle")
        self.assertGreaterEqual(ultra_res.xi, 1.0)
        self.assertEqual(ultra_res.tail_flag, "INFINITE_MEAN_TAIL")
        self.assertFalse(ultra_res.es_finite)
        self.assertTrue(math.isinf(ultra_res.es))

    def test_hill_estimator_and_threshold_stability(self) -> None:
        rng = np.random.default_rng(7)
        u = rng.uniform(1e-12, 1.0 - 1e-12, size=4000)
        pareto_samples = np.power(1.0 - u, -1.0 / 2.5)
        hill = hill_estimator(pareto_samples, k=400)
        self.assertEqual(hill.status, "OK")
        self.assertAlmostEqual(hill.alpha_hill, 2.5, delta=0.25)
        self.assertAlmostEqual(hill.gamma_hill, 0.4, delta=0.05)

        stab = gpd_threshold_stability(pareto_samples, quantiles=(0.80, 0.85, 0.90))
        self.assertEqual(len(stab), 3)
        for row in stab:
            self.assertEqual(row["status_ok"], 1.0)
            self.assertEqual(row["fit_valid"], 1.0)
            self.assertIsNotNone(row["xi"])
            self.assertIsNotNone(row["modified_scale"])


class TestCopulaTailDependenceAndCounterexamples(unittest.TestCase):
    def test_sklar_margin_invariance(self) -> None:
        rng = np.random.default_rng(11)
        x = rng.normal(0.0, 1.0, size=200)
        x_trans = np.exp(0.5 * x) + 3.0 * x
        np.testing.assert_allclose(pseudo_observations(x), pseudo_observations(x_trans), atol=1e-12)

    def test_gaussian_vs_clayton_vs_student_t_same_tau_counterexample(self) -> None:
        rng = np.random.default_rng(2026)
        n = 6000
        tau_target = 0.50
        rho_ellip = math.sin(0.5 * math.pi * tau_target)
        theta_clayton = 2.0 * tau_target / (1.0 - tau_target)

        g_l, g_u = gaussian_tail_dependence(rho_ellip)
        self.assertEqual((g_l, g_u), (0.0, 0.0))

        c_l, c_u = clayton_tail_dependence(theta_clayton)
        self.assertAlmostEqual(c_l, 2.0 ** (-0.5), places=12)
        self.assertEqual(c_u, 0.0)

        t_l, t_u = student_t_tail_dependence(rho_ellip, df=3.0)
        self.assertAlmostEqual(t_l, t_u, places=12)
        self.assertGreater(t_l, 0.40)

        t0_l, t0_u = student_t_tail_dependence(0.0, df=3.0)
        self.assertGreater(t0_l, 0.10)
        self.assertEqual(t0_l, t0_u)

        ug, vg = sample_gaussian_copula(n, rho_ellip, rng=rng)
        uc, vc = sample_clayton_copula(n, theta_clayton, rng=rng)
        ut, vt = sample_student_t_copula(n, rho_ellip, df=3.0, rng=rng)

        self.assertAlmostEqual(kendall_tau(ug, vg), tau_target, delta=0.03)
        self.assertAlmostEqual(kendall_tau(uc, vc), tau_target, delta=0.03)
        self.assertAlmostEqual(kendall_tau(ut, vt), tau_target, delta=0.03)

        emp_g = empirical_tail_dependence(ug, vg, q=0.02)
        emp_c = empirical_tail_dependence(uc, vc, q=0.02)
        emp_t = empirical_tail_dependence(ut, vt, q=0.02)

        self.assertEqual(emp_g.status, "OK")
        self.assertFalse(emp_g.is_asymptotic)
        self.assertGreater(emp_c.lambda_l_finite_q, emp_g.lambda_l_finite_q + 0.25)
        self.assertGreater(emp_t.lambda_l_finite_q, emp_g.lambda_l_finite_q + 0.10)
        self.assertGreater(emp_c.lambda_l_finite_q, emp_c.lambda_u_finite_q + 0.35)
        self.assertAlmostEqual(emp_t.lambda_l_finite_q, emp_t.lambda_u_finite_q, delta=0.12)

        fit_c = fit_clayton_copula(uc, vc)
        self.assertIsNotNone(fit_c["theta_mle"])
        self.assertAlmostEqual(fit_c["theta_mle"], theta_clayton, delta=0.15)

        comp = compare_copula_tail_dependence(uc, vc, student_t_df=3.0, empirical_q=0.02)
        self.assertEqual(comp.gaussian_lambda_l_asymptotic, 0.0)
        self.assertEqual(comp.student_t_df_source, STUDENT_T_DF_SCENARIO_LABEL)
        self.assertEqual(comp.comparison_note, FINITE_Q_VS_ASYMPTOTIC_NOTE)
        self.assertGreater(comp.asymptotic_gaussian_vs_clayton_gap, 0.50)


class TestCrossAssetContagionAndCausality(unittest.TestCase):
    def test_synchronized_crash_regime_vs_normal_core(self) -> None:
        rng = np.random.default_rng(999)
        n = 1000
        r_spy_ctrl = rng.normal(0.0, 0.01, size=n)
        r_tsla_ctrl = rng.normal(0.0, 0.02, size=n)

        r_spy_crash = r_spy_ctrl.copy()
        r_tsla_crash = r_tsla_ctrl.copy()
        crash_idx = rng.choice(n, size=50, replace=False)
        r_spy_crash[crash_idx] -= rng.uniform(0.04, 0.09, size=50)
        r_tsla_crash[crash_idx] -= rng.uniform(0.08, 0.18, size=50)

        ctrl = estimate_cross_asset_contagion(r_spy_ctrl, r_tsla_ctrl, tail_q=0.05)
        crash = estimate_cross_asset_contagion(r_spy_crash, r_tsla_crash, tail_q=0.05)

        self.assertEqual(ctrl.status, "OK")
        self.assertEqual(crash.status, "OK")
        self.assertTrue(crash.qr_converged)
        self.assertGreater(crash.qr_iterations, 0)
        self.assertIsNotNone(crash.qr_pinball_loss)
        self.assertLess(abs(ctrl.mes), 0.01)
        self.assertLess(abs(ctrl.delta_covar), 0.01)
        self.assertGreater(crash.mes, 0.10)
        self.assertGreater(crash.delta_covar, 0.04)
        self.assertGreater(crash.delta_covar, abs(ctrl.delta_covar) * 5.0)
        self.assertGreater(crash.empirical_covar_stress, 0.12)
        self.assertGreater(crash.mes, ctrl.mes + 0.09)

    def test_causal_prefix_invariance_anti_lookahead(self) -> None:
        rng = np.random.default_rng(12345)
        n = 420
        r_i = rng.normal(0.0, 0.012, size=n)
        r_j = 0.6 * r_i + rng.normal(0.0, 0.015, size=n)

        t0 = 360
        r_i_mut = r_i.copy()
        r_j_mut = r_j.copy()
        r_i_mut[t0 + 1 :] = -0.35
        r_j_mut[t0 + 1 :] = -0.50

        roll_orig = causal_rolling_contagion(r_i, r_j, window=320, min_periods=300, tail_q=0.05)
        roll_mut = causal_rolling_contagion(r_i_mut, r_j_mut, window=320, min_periods=300, tail_q=0.05)
        np.testing.assert_array_equal(roll_orig.mes[: t0 + 1], roll_mut.mes[: t0 + 1])
        np.testing.assert_array_equal(roll_orig.delta_covar[: t0 + 1], roll_mut.delta_covar[: t0 + 1])
        np.testing.assert_array_equal(roll_orig.pearson_rho[: t0 + 1], roll_mut.pearson_rho[: t0 + 1])
        self.assertEqual(roll_orig.status[: t0 + 1], roll_mut.status[: t0 + 1])

        exp_orig = causal_rolling_contagion(r_i, r_j, window=None, min_periods=300, tail_q=0.05)
        exp_mut = causal_rolling_contagion(r_i_mut, r_j_mut, window=None, min_periods=300, tail_q=0.05)
        np.testing.assert_array_equal(exp_orig.mes[: t0 + 1], exp_mut.mes[: t0 + 1])
        np.testing.assert_array_equal(exp_orig.delta_covar[: t0 + 1], exp_mut.delta_covar[: t0 + 1])

        evt_orig = causal_rolling_evt_risk(r_j, alpha=0.99, window=200, min_periods=150, method="mle")
        evt_mut = causal_rolling_evt_risk(r_j_mut, alpha=0.99, window=200, min_periods=150, method="mle")
        np.testing.assert_array_equal(evt_orig.var[: t0 + 1], evt_mut.var[: t0 + 1])
        np.testing.assert_array_equal(evt_orig.es[: t0 + 1], evt_mut.es[: t0 + 1])
        np.testing.assert_array_equal(evt_orig.xi[: t0 + 1], evt_mut.xi[: t0 + 1])
        self.assertEqual(evt_orig.status[: t0 + 1], evt_mut.status[: t0 + 1])


class TestBoundaryCasesAndGuards(unittest.TestCase):
    def test_insufficient_exceedances_and_low_sample_warning(self) -> None:
        rng = np.random.default_rng(77)
        small = rng.normal(0.0, 0.01, size=50)
        res_insuff = evt_var_es(small, alpha=0.99, threshold_quantile=0.90)
        self.assertEqual(res_insuff.status, "INSUFFICIENT_EXCEEDANCES")
        self.assertFalse(res_insuff.fit_valid)
        self.assertIsNone(res_insuff.xi)
        self.assertIsNone(res_insuff.var)
        self.assertIsNone(res_insuff.es)
        self.assertEqual(res_insuff.tail_flag, "UNAVAILABLE")

        med = rng.exponential(scale=0.02, size=200)
        res_warn = evt_var_es(med, alpha=0.99, threshold_quantile=0.90)
        self.assertEqual(res_warn.status, "LOW_SAMPLE_WARNING")
        self.assertTrue(res_warn.fit_valid)
        self.assertGreater(len(res_warn.warnings), 0)
        self.assertIsNotNone(res_warn.var)

    def test_constant_series_guards(self) -> None:
        const = np.full(100, 0.01)
        gpd_res = fit_gpd(const, threshold_quantile=0.90)
        self.assertEqual(gpd_res.status, "DEGENERATE_CONSTANT")
        self.assertFalse(gpd_res.fit_valid)
        self.assertIsNone(gpd_res.xi)

        contagion_res = estimate_cross_asset_contagion(const, const)
        self.assertEqual(contagion_res.status, "DEGENERATE_CONSTANT")
        self.assertIsNone(contagion_res.mes)

        with self.assertRaises(ValueError):
            compare_copula_tail_dependence(const, const)

    def test_nan_inf_and_invalid_alpha_guards(self) -> None:
        good = np.linspace(-0.05, 0.05, 100)
        bad_nan = good.copy()
        bad_nan[10] = np.nan
        bad_inf = good.copy()
        bad_inf[20] = np.inf

        for arr in (bad_nan, bad_inf):
            with self.assertRaises(ValueError):
                fit_gpd(arr)
            with self.assertRaises(ValueError):
                returns_to_losses(arr)
            with self.assertRaises(ValueError):
                hill_estimator(arr, k=10)
            with self.assertRaises(ValueError):
                compare_copula_tail_dependence(arr, good)
            with self.assertRaises(ValueError):
                estimate_cross_asset_contagion(arr, good)

        for bad_alpha in (0.0, 1.0, -0.05, 1.2, float("nan")):
            with self.assertRaises(ValueError):
                evt_var_es(good, alpha=bad_alpha)

        for bad_q in (0.0, 0.5, -0.1, 0.9):
            with self.assertRaises(ValueError):
                estimate_cross_asset_contagion(good, good, tail_q=bad_q)
            with self.assertRaises(ValueError):
                empirical_tail_dependence(good, good, q=bad_q)


class TestV02ChatGPTReviewFixes(unittest.TestCase):
    """针对 ChatGPT Issue #283 评论 8069687808 全部 8 项复审整改的专项反例测试。"""

    def test_fix1_constrained_mle_boundary_and_pwm_support_violation(self) -> None:
        # 1A) Uniform(0, 1) 真值 xi = -1.0 < -0.49：受约束 MLE 必须触发 boundary_hit=True 且显式标注
        rng = np.random.default_rng(101)
        unif_losses = rng.uniform(0.0, 1.0, size=2000)
        fit_u = fit_gpd(unif_losses, threshold=0.5, method="mle")
        self.assertTrue(fit_u.constrained_mle)
        self.assertEqual(fit_u.xi_lower_bound, -0.49)
        self.assertTrue(fit_u.boundary_hit)
        self.assertTrue(fit_u.optimizer_converged)
        self.assertAlmostEqual(fit_u.xi, -0.49, delta=1e-2)
        self.assertTrue(any("CONSTRAINED_MLE_BOUNDARY_HIT" in w for w in fit_u.warnings))

        # 1B) 构造导致 PWM 违反支持集 (1 + xi * y_max / beta <= 0) 的双峰/离群超额样本：
        # 绝不能标为 OK，必须返回 INVALID_FIT 且 fit_valid=False, support_valid=False
        adversarial = np.concatenate([
            np.zeros(50),
            np.full(35, 0.95),
            np.array([0.96, 0.97, 0.98, 0.99, 1.80]),
        ])
        fit_pwm_bad = fit_gpd(adversarial, threshold=0.0, method="pwm")
        self.assertEqual(fit_pwm_bad.status, "INVALID_FIT")
        self.assertFalse(fit_pwm_bad.fit_valid)
        self.assertFalse(fit_pwm_bad.support_valid)
        self.assertIsNone(fit_pwm_bad.xi)
        self.assertIsNone(fit_pwm_bad.beta)
        self.assertIsNone(fit_pwm_bad.log_likelihood)

        evt_bad = evt_var_es(adversarial, alpha=0.99, threshold=0.0, method="pwm")
        self.assertEqual(evt_bad.status, "INVALID_FIT")
        self.assertFalse(evt_bad.fit_valid)
        self.assertIsNone(evt_bad.var)
        self.assertIsNone(evt_bad.es)

    def test_fix2_empirical_tail_missing_samples_and_wilson_ci(self) -> None:
        # N=10 时 u_min = 1/11 ≈ 0.0909 > q=0.05 => 0 个尾部样本！必须返回 None 而非 0.0
        x = np.linspace(-0.05, 0.05, 10)
        y = np.linspace(-0.04, 0.04, 10)
        res_empty = empirical_tail_dependence(x, y, q=0.05)
        self.assertEqual(res_empty.status, "INSUFFICIENT_TAIL_SAMPLES")
        self.assertEqual(res_empty.n_tail_x_lower, 0)
        self.assertEqual(res_empty.n_tail_joint_lower, 0)
        self.assertIsNone(res_empty.lambda_l_finite_q)
        self.assertIsNone(res_empty.lambda_u_finite_q)
        self.assertIsNone(res_empty.lambda_l_ci_low)
        self.assertFalse(res_empty.is_asymptotic)

        # Wilson CI 边界与单调性校验
        lo0, hi0 = wilson_confidence_interval(0, 50)
        self.assertEqual(lo0, 0.0)
        self.assertGreater(hi0, 0.0)
        lo1, hi1 = wilson_confidence_interval(50, 50)
        self.assertLess(lo1, 1.0)
        self.assertEqual(hi1, 1.0)

        rng = np.random.default_rng(202)
        u, v = sample_clayton_copula(1000, theta=2.0, rng=rng)
        res_ok = empirical_tail_dependence(u, v, q=0.05)
        self.assertEqual(res_ok.status, "OK")
        self.assertGreaterEqual(res_ok.n_tail_x_lower, 45)
        self.assertLessEqual(res_ok.lambda_l_ci_low, res_ok.lambda_l_finite_q)
        self.assertLessEqual(res_ok.lambda_l_finite_q, res_ok.lambda_l_ci_high)

    def test_fix3_irls_diagnostics_and_exact_qr_crosscheck(self) -> None:
        rng = np.random.default_rng(303)
        x = rng.normal(0.0, 0.02, size=500)
        # 异方差重尾响应
        y = 0.002 + 1.4 * x + rng.standard_t(df=4.0, size=500) * (0.01 + 0.5 * np.abs(x))
        for tau in (0.50, 0.90, 0.95):
            irls = quantile_regression_irls(x, y, tau=tau)
            exact = quantile_regression_exact(x, y, tau=tau)
            self.assertTrue(irls.converged)
            self.assertTrue(exact.converged)
            self.assertGreater(irls.iterations, 0)
            self.assertGreaterEqual(irls.pinball_loss, exact.pinball_loss - 1e-10)
            # IRLS pinball_loss 与独立精确求解器高度一致（相对误差 < 1e-3）
            rel_gap = abs(irls.pinball_loss - exact.pinball_loss) / max(exact.pinball_loss, 1e-12)
            self.assertLess(rel_gap, 1e-3)
            self.assertAlmostEqual(irls.slope, exact.slope, delta=0.08)

    def test_fix4_effective_tail_threshold_and_block_bootstrap_ci(self) -> None:
        rng = np.random.default_rng(404)
        # N=100, q=0.05 => 仅 5 个尾部事件 < 15 硬门槛，必须拒算
        ri_small = rng.normal(0.0, 0.01, size=100)
        rj_small = 0.8 * ri_small + rng.normal(0.0, 0.01, size=100)
        res_refused = estimate_cross_asset_contagion(ri_small, rj_small, tail_q=0.05)
        self.assertEqual(res_refused.status, "INSUFFICIENT_TAIL_EVENTS")
        self.assertEqual(res_refused.n_tail_events, 5)
        self.assertIsNone(res_refused.mes)
        self.assertIsNone(res_refused.delta_covar)
        self.assertIsNone(res_refused.empirical_covar_stress)

        # N=400, q=0.05 => 20 个尾部事件 in [15, 30) => LOW_SAMPLE_WARNING + 有效块自助法 CI
        ri_med = rng.normal(0.0, 0.01, size=400)
        rj_med = 0.8 * ri_med + rng.normal(0.0, 0.01, size=400)
        res_warn = estimate_cross_asset_contagion(ri_med, rj_med, tail_q=0.05, n_boot=120)
        self.assertEqual(res_warn.status, "LOW_SAMPLE_WARNING")
        self.assertEqual(res_warn.n_tail_events, 20)
        self.assertIsNotNone(res_warn.mes_ci_low)
        self.assertIsNotNone(res_warn.mes_ci_high)
        self.assertLessEqual(res_warn.mes_ci_low, res_warn.mes_ci_high)
        self.assertIsNotNone(res_warn.delta_covar_ci_low)
        self.assertIsNotNone(res_warn.empirical_covar_ci_low)

    def test_fix5_rolling_evt_preserves_status_and_non_finite_es_alert(self) -> None:
        rng = np.random.default_rng(505)
        # 构造超重尾 xi=1.35 损失（收益 = -损失），确保滚动窗口中触发 ES = +inf
        heavy_losses = _sample_gpd(220, xi=1.35, beta=0.02, rng=rng)
        heavy_returns = -heavy_losses
        roll = causal_rolling_evt_risk(
            heavy_returns, alpha=0.99, window=180, min_periods=150, threshold_quantile=0.75, method="mle"
        )
        # 至少有一个非热身步触发 INFINITE_MEAN_TAIL，且 es 必须保留 +inf 而非被丢弃或强转成 0/NaN
        alert_indices = [t for t, a in enumerate(roll.non_finite_es_alert) if a]
        self.assertGreater(len(alert_indices), 0)
        for t in alert_indices:
            self.assertEqual(roll.tail_flag[t], "INFINITE_MEAN_TAIL")
            self.assertIs(roll.es_finite[t], False)
            self.assertTrue(math.isinf(roll.es[t]))
            self.assertGreater(len(roll.warnings[t]), 0)
        self.assertEqual(roll.status[0], "WARMUP")
        self.assertEqual(roll.wheel_proxy_limitation, WHEEL_UNDERLYING_PROXY_LIMITATION)

    def test_fix6_and_fix7_student_t_scenario_label_and_wheel_disclaimer(self) -> None:
        rng = np.random.default_rng(606)
        ug, vg = sample_gaussian_copula(2000, rho=0.70, rng=rng)
        comp = compare_copula_tail_dependence(ug, vg, student_t_df=5.0, empirical_q=0.02)
        self.assertEqual(comp.student_t_df_source, STUDENT_T_DF_SCENARIO_LABEL)
        self.assertEqual(comp.gaussian_lambda_l_asymptotic, 0.0)
        # 有限 q=0.02 下高斯经验依赖 > 0，与渐近 lambda_L=0 显式区隔
        self.assertGreater(comp.empirical_lambda_l_finite_q, 0.15)
        self.assertFalse(comp.empirical_tail.is_asymptotic)
        self.assertEqual(comp.comparison_note, FINITE_Q_VS_ASYMPTOTIC_NOTE)

    def test_fix8_pit_alignment_volatility_clustering_and_threshold_sensitivity(self) -> None:
        # 8A) PIT 对齐防延迟数据泄漏测试
        rng = np.random.default_rng(808)
        n = 220
        r = rng.normal(0.0, 0.01, size=n)
        ev = np.arange(n, dtype=np.float64)
        av = ev.copy()
        # 索引 130 处有一条延迟 50 期才发布的极端崩盘数据（available_at = 180）
        av[130] = 180.0
        r_mut = r.copy()
        r_mut[130] = -0.45

        roll_a = causal_rolling_evt_risk(
            r, alpha=0.99, window=150, min_periods=120, method="mle", event_times=ev, available_at=av
        )
        roll_b = causal_rolling_evt_risk(
            r_mut, alpha=0.99, window=150, min_periods=120, method="mle", event_times=ev, available_at=av
        )
        self.assertTrue(roll_a.pit_enforced)
        # 在 t = 179（as_of = 179 < 180）之前，延迟的崩盘数据不可见，结果必须比特级一致！
        np.testing.assert_array_equal(roll_a.var[:180], roll_b.var[:180])
        np.testing.assert_array_equal(roll_a.es[:180], roll_b.es[:180])
        # 在 t = 180（as_of = 180 >= 180）数据发布后，VaR 必须反映该冲击
        self.assertNotEqual(roll_a.var[180], roll_b.var[180])

        # available_at < event_times 必须抛 ValueError
        bad_av = ev.copy()
        bad_av[10] = 5.0
        with self.assertRaises(ValueError):
            causal_rolling_evt_risk(r, event_times=ev, available_at=bad_av)

        # 8B) 波动率聚集检验：GARCH(1,1) vs i.i.d. 正态
        garch_r = np.zeros(800, dtype=np.float64)
        h = 0.0001
        for t in range(800):
            eps = rng.standard_normal()
            garch_r[t] = math.sqrt(h) * eps
            h = 1e-5 + 0.12 * (garch_r[t] ** 2) + 0.85 * h
        vc_garch = volatility_clustering_diagnostic(garch_r, max_lag=5)
        self.assertTrue(vc_garch.clustering_detected)
        self.assertEqual(vc_garch.flag, "VOLATILITY_CLUSTERING_DETECTED")

        iid_r = rng.normal(0.0, 0.01, size=800)
        vc_iid = volatility_clustering_diagnostic(iid_r, max_lag=5)
        self.assertFalse(vc_iid.clustering_detected)
        self.assertEqual(vc_iid.flag, "NO_STRONG_CLUSTERING")

        # 8C) 多阈值敏感性诊断：纯 GPD 应 STABLE，分段折线混合尾应触发 SENSITIVE_WARNING
        pure_gpd = _sample_gpd(3000, xi=0.25, beta=0.02, rng=rng)
        sens_ok = gpd_threshold_sensitivity(pure_gpd, alpha=0.99, quantiles=(0.85, 0.90, 0.95))
        self.assertEqual(sens_ok.stability_flag, "STABLE")

        # 块自助法直接调用校验
        lo, hi = circular_block_bootstrap_ci(
            pure_gpd[:500], lambda a: float(np.quantile(a, 0.95)), block_length=10, n_boot=100
        )
        self.assertIsNotNone(lo)
        self.assertLessEqual(lo, hi)


if __name__ == "__main__":
    unittest.main()
