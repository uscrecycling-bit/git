"""SQRC V3.1 G-MATH03 V0.2.1 全量单元测试套件（19项V0.2基线 + 7项P0复审整改 + 期权组合压力测试）。"""

from __future__ import annotations

import math
import unittest

import numpy as np

from research.g_math03_extreme_risk import (
    CALIBRATION_STATUS,
    DEFAULT_MLE_XI_LOWER_BOUND,
    EXPLORATORY_MIN_TAIL_EVENTS,
    EXPLORATORY_TAIL_THRESHOLD_LABEL,
    FINITE_Q_VS_ASYMPTOTIC_NOTE,
    MODULE_ID,
    MODULE_VERSION,
    PRODUCTION_WEIGHT,
    RESEARCH_ONLY,
    STUDENT_T_DF_SCENARIO_LABEL,
    WHEEL_UNDERLYING_PROXY_LIMITATION,
    WILSON_CI_ASSUMPTION_LABEL,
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
    verify_qr_kkt,
    volatility_clustering_diagnostic,
    wilson_confidence_interval,
)
from research.g_math03_option_stress import (
    STYLIZED_REG_T_MARGIN_NOT_BROKER_EXACT,
    PortfolioLeg,
    StressScenario,
    bsm_price_and_greeks,
    build_evt_copula_stress_scenarios,
    option_portfolio_stress_test,
)


def _sample_gpd(n: int, xi: float, beta: float, rng: np.random.Generator) -> np.ndarray:
    u = rng.uniform(1e-12, 1.0 - 1e-12, size=n)
    if abs(xi) < 1e-12:
        return -beta * np.log(1.0 - u)
    return (beta / xi) * (np.power(1.0 - u, -xi) - 1.0)


class TestDisciplineAndSpecialFunctions(unittest.TestCase):
    def test_research_discipline_constants(self) -> None:
        self.assertEqual(MODULE_ID, "G-MATH03")
        self.assertEqual(MODULE_VERSION, "0.2.1")
        self.assertEqual(PRODUCTION_WEIGHT, 0.0)
        self.assertEqual(CALIBRATION_STATUS, "UNCALIBRATED")
        self.assertTrue(RESEARCH_ONLY)
        self.assertEqual(EXPLORATORY_MIN_TAIL_EVENTS, 15)
        self.assertIn("WHEEL_UNDERLYING_PROXY_LIMITATION", WHEEL_UNDERLYING_PROXY_LIMITATION)

    def test_student_t_cdf_exact_values(self) -> None:
        self.assertAlmostEqual(student_t_cdf(0.0, 1.0), 0.5, places=12)
        self.assertAlmostEqual(student_t_cdf(1.0, 1.0), 0.75, places=12)
        self.assertAlmostEqual(student_t_cdf(-1.0, 1.0), 0.25, places=12)
        for df in (1.5, 3.0, 5.0, 30.0):
            for t_val in (0.7, 2.3):
                self.assertAlmostEqual(
                    student_t_cdf(t_val, df) + student_t_cdf(-t_val, df), 1.0, places=12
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
        self.assertTrue(fit_mle.fit_valid and fit_mle.support_valid and fit_mle.constrained_mle)
        self.assertEqual(fit_mle.xi_lower_bound, DEFAULT_MLE_XI_LOWER_BOUND)
        self.assertFalse(fit_mle.boundary_hit)
        self.assertTrue(fit_mle.optimizer_converged)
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
        self.assertTrue(res95.es_finite and res99.es_finite)
        self.assertGreater(res95.es, res95.var)
        self.assertGreater(res99.es, res99.var)
        self.assertGreater(res99.var, res95.var)

        inf_res = evt_var_es_from_params(
            u=0.05, xi=1.15, beta=0.03, total_n=1000, n_exceedances=100, alpha=0.99
        )
        self.assertEqual(inf_res.tail_flag, "INFINITE_MEAN_TAIL")
        self.assertFalse(inf_res.es_finite)
        self.assertTrue(math.isinf(inf_res.es))

        ultra_heavy = _sample_gpd(2000, xi=1.30, beta=0.5, rng=rng)
        ultra_res = evt_var_es(ultra_heavy, alpha=0.99, threshold_quantile=0.80, method="mle")
        self.assertGreaterEqual(ultra_res.xi, 1.0)
        self.assertEqual(ultra_res.tail_flag, "INFINITE_MEAN_TAIL")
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

        self.assertEqual(gaussian_tail_dependence(rho_ellip), (0.0, 0.0))
        c_l, c_u = clayton_tail_dependence(theta_clayton)
        self.assertAlmostEqual(c_l, 2.0 ** (-0.5), places=12)
        self.assertEqual(c_u, 0.0)
        t_l, t_u = student_t_tail_dependence(rho_ellip, df=3.0)
        self.assertAlmostEqual(t_l, t_u, places=12)
        self.assertGreater(t_l, 0.40)
        self.assertGreater(student_t_tail_dependence(0.0, df=3.0)[0], 0.10)

        ug, vg = sample_gaussian_copula(n, rho_ellip, rng=rng)
        uc, vc = sample_clayton_copula(n, theta_clayton, rng=rng)
        ut, vt = sample_student_t_copula(n, rho_ellip, df=3.0, rng=rng)

        self.assertAlmostEqual(kendall_tau(ug, vg), tau_target, delta=0.03)
        self.assertAlmostEqual(kendall_tau(uc, vc), tau_target, delta=0.03)
        self.assertAlmostEqual(kendall_tau(ut, vt), tau_target, delta=0.03)

        emp_g = empirical_tail_dependence(ug, vg, q=0.02, compute_block_ci=False)
        emp_c = empirical_tail_dependence(uc, vc, q=0.02, compute_block_ci=False)
        emp_t = empirical_tail_dependence(ut, vt, q=0.02, compute_block_ci=False)

        self.assertGreater(emp_c.lambda_l_finite_q, emp_g.lambda_l_finite_q + 0.25)
        self.assertGreater(emp_t.lambda_l_finite_q, emp_g.lambda_l_finite_q + 0.10)
        self.assertGreater(emp_c.lambda_l_finite_q, emp_c.lambda_u_finite_q + 0.35)
        self.assertAlmostEqual(emp_t.lambda_l_finite_q, emp_t.lambda_u_finite_q, delta=0.12)

        fit_c = fit_clayton_copula(uc, vc)
        self.assertAlmostEqual(fit_c["theta_mle"], theta_clayton, delta=0.15)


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

        ctrl = estimate_cross_asset_contagion(r_spy_ctrl, r_tsla_ctrl, tail_q=0.05, n_boot=80)
        crash = estimate_cross_asset_contagion(r_spy_crash, r_tsla_crash, tail_q=0.05, n_boot=80)

        self.assertEqual(ctrl.status, "OK")
        self.assertEqual(crash.status, "OK")
        self.assertTrue(crash.qr_converged)
        self.assertLess(abs(ctrl.mes), 0.01)
        self.assertGreater(crash.mes, 0.10)
        self.assertGreater(crash.delta_covar, 0.04)
        self.assertGreater(crash.empirical_covar_stress, 0.12)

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

        evt_orig = causal_rolling_evt_risk(r_j, alpha=0.99, window=200, min_periods=150, method="mle")
        evt_mut = causal_rolling_evt_risk(r_j_mut, alpha=0.99, window=200, min_periods=150, method="mle")
        np.testing.assert_array_equal(evt_orig.var[: t0 + 1], evt_mut.var[: t0 + 1])
        np.testing.assert_array_equal(evt_orig.es[: t0 + 1], evt_mut.es[: t0 + 1])


class TestBoundaryCasesAndGuards(unittest.TestCase):
    def test_insufficient_exceedances_and_low_sample_warning(self) -> None:
        rng = np.random.default_rng(77)
        small = rng.normal(0.0, 0.01, size=50)
        res_insuff = evt_var_es(small, alpha=0.99, threshold_quantile=0.90)
        self.assertEqual(res_insuff.status, "INSUFFICIENT_EXCEEDANCES")
        self.assertFalse(res_insuff.fit_valid)

        med = rng.exponential(scale=0.02, size=200)
        res_warn = evt_var_es(med, alpha=0.99, threshold_quantile=0.90)
        self.assertEqual(res_warn.status, "LOW_SAMPLE_WARNING")
        self.assertTrue(res_warn.fit_valid)

    def test_constant_series_guards(self) -> None:
        const = np.full(100, 0.01)
        self.assertEqual(fit_gpd(const, threshold_quantile=0.90).status, "DEGENERATE_CONSTANT")
        self.assertEqual(estimate_cross_asset_contagion(const, const).status, "DEGENERATE_CONSTANT")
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


class TestV02AndV021P0ReviewFixes(unittest.TestCase):
    """覆盖 V0.2 八项复审 + V0.2.1 ChatGPT 评论 8069974001 全部 P0 整改的专项反例测试。"""

    def test_fix1_constrained_mle_boundary_and_pwm_support_violation(self) -> None:
        rng = np.random.default_rng(101)
        unif_losses = rng.uniform(0.0, 1.0, size=2000)
        fit_u = fit_gpd(unif_losses, threshold=0.5, method="mle")
        self.assertTrue(fit_u.constrained_mle and fit_u.boundary_hit and fit_u.optimizer_converged)
        self.assertAlmostEqual(fit_u.xi, -0.49, delta=1e-2)

        adversarial = np.concatenate([
            np.zeros(50),
            np.full(35, 0.95),
            np.array([0.96, 0.97, 0.98, 0.99, 1.80]),
        ])
        fit_pwm_bad = fit_gpd(adversarial, threshold=0.0, method="pwm")
        self.assertEqual(fit_pwm_bad.status, "INVALID_FIT")
        self.assertFalse(fit_pwm_bad.fit_valid or fit_pwm_bad.support_valid)
        self.assertIsNone(fit_pwm_bad.xi)

    def test_fix2_and_p0_3_empirical_tail_missing_wilson_and_block_bootstrap(self) -> None:
        x = np.linspace(-0.05, 0.05, 10)
        y = np.linspace(-0.04, 0.04, 10)
        res_empty = empirical_tail_dependence(x, y, q=0.05)
        self.assertEqual(res_empty.status, "INSUFFICIENT_TAIL_SAMPLES")
        self.assertIsNone(res_empty.lambda_l_finite_q)
        self.assertEqual(res_empty.wilson_ci_assumption, WILSON_CI_ASSUMPTION_LABEL)

        rng = np.random.default_rng(202)
        u, v = sample_clayton_copula(1000, theta=2.0, rng=rng)
        res_ok = empirical_tail_dependence(u, v, q=0.05, compute_block_ci=True, n_boot=80)
        self.assertEqual(res_ok.status, "OK")
        self.assertEqual(res_ok.wilson_ci_assumption, WILSON_CI_ASSUMPTION_LABEL)
        self.assertIsNotNone(res_ok.lambda_l_block_ci_low)
        self.assertLessEqual(res_ok.lambda_l_block_ci_low, res_ok.lambda_l_block_ci_high)

    def test_fix3_and_p0_4_exact_kkt_qr_simplex_and_irls_crosscheck(self) -> None:
        rng = np.random.default_rng(303)
        x = rng.normal(0.0, 0.02, size=500)
        y = 0.002 + 1.4 * x + rng.standard_t(df=4.0, size=500) * (0.01 + 0.5 * np.abs(x))
        for tau in (0.50, 0.90, 0.95):
            exact = quantile_regression_exact(x, y, tau=tau)
            irls = quantile_regression_irls(x, y, tau=tau)
            self.assertEqual(exact.method, "exact_kkt_simplex")
            self.assertTrue(exact.converged)
            self.assertTrue(exact.kkt_verified)
            self.assertLessEqual(exact.kkt_residual, 1e-7)
            # 验证全局最优性：任何局部微扰均不能降低 pinball_loss
            for da, db in ((1e-4, 0.0), (-1e-4, 0.0), (0.0, 1e-3), (0.0, -1e-3)):
                pert_loss = pinball_loss(y, (exact.intercept + da) + (exact.slope + db) * x, tau)
                self.assertGreaterEqual(pert_loss, exact.pinball_loss - 1e-12)
            # IRLS 与精确解一致
            self.assertTrue(irls.converged)
            rel_gap = abs(irls.pinball_loss - exact.pinball_loss) / max(exact.pinball_loss, 1e-12)
            self.assertLess(rel_gap, 1e-3)

    def test_p0_1_p0_2_p0_6_unconverged_qr_refusal_and_bootstrap_diagnostics(self) -> None:
        rng = np.random.default_rng(404)
        ri = rng.normal(0.0, 0.01, size=600)
        rj = 0.8 * ri + rng.normal(0.0, 0.01, size=600)

        # 强制 IRLS 仅 1 次迭代且禁用回退 -> 必须拒标 OK，返回 QR_NOT_CONVERGED 且 delta_covar=None
        res_noconv = estimate_cross_asset_contagion(
            ri, rj, tail_q=0.05, compute_ci=False, irls_max_iter=1, fallback_to_exact_qr=False
        )
        self.assertEqual(res_noconv.status, "QR_NOT_CONVERGED")
        self.assertFalse(res_noconv.qr_converged)
        self.assertIsNone(res_noconv.delta_covar)

        # 允许回退 -> 自动切换至 exact_kkt_simplex 并通过 KKT 验证
        res_fb = estimate_cross_asset_contagion(
            ri, rj, tail_q=0.05, compute_ci=True, n_boot=80, irls_max_iter=1, fallback_to_exact_qr=True
        )
        self.assertEqual(res_fb.status, "OK")
        self.assertEqual(res_fb.qr_method, "exact_kkt_simplex")
        self.assertTrue(res_fb.qr_kkt_verified)
        self.assertEqual(res_fb.tail_threshold_label, EXPLORATORY_TAIL_THRESHOLD_LABEL)
        self.assertIsNotNone(res_fb.effective_bootstrap_rate)
        self.assertGreater(res_fb.effective_bootstrap_rate, 0.5)
        self.assertIsInstance(res_fb.bootstrap_failure_reasons, dict)

        # N=100, q=0.05 => 5 个事件 < EXPLORATORY_MIN_TAIL_EVENTS (15) -> 拒算
        res_small = estimate_cross_asset_contagion(ri[:100], rj[:100], tail_q=0.05)
        self.assertEqual(res_small.status, "INSUFFICIENT_TAIL_EVENTS")
        self.assertIsNone(res_small.mes)

    def test_fix5_rolling_evt_preserves_status_and_non_finite_es_alert(self) -> None:
        rng = np.random.default_rng(505)
        heavy_returns = -_sample_gpd(220, xi=1.35, beta=0.02, rng=rng)
        roll = causal_rolling_evt_risk(
            heavy_returns, alpha=0.99, window=180, min_periods=150, threshold_quantile=0.75, method="mle"
        )
        alert_indices = [t for t, a in enumerate(roll.non_finite_es_alert) if a]
        self.assertGreater(len(alert_indices), 0)
        for t in alert_indices:
            self.assertEqual(roll.tail_flag[t], "INFINITE_MEAN_TAIL")
            self.assertIs(roll.es_finite[t], False)
            self.assertTrue(math.isinf(roll.es[t]))

    def test_fix6_student_t_scenario_label_and_finite_q_distinction(self) -> None:
        rng = np.random.default_rng(606)
        ug, vg = sample_gaussian_copula(2000, rho=0.70, rng=rng)
        comp = compare_copula_tail_dependence(ug, vg, student_t_df=5.0, empirical_q=0.02)
        self.assertEqual(comp.student_t_df_source, STUDENT_T_DF_SCENARIO_LABEL)
        self.assertEqual(comp.gaussian_lambda_l_asymptotic, 0.0)
        self.assertGreater(comp.empirical_lambda_l_finite_q, 0.15)
        self.assertEqual(comp.comparison_note, FINITE_Q_VS_ASYMPTOTIC_NOTE)

    def test_p0_5_upgraded_pit_ordering_duplicates_and_dual_asset_available_at(self) -> None:
        rng = np.random.default_rng(808)
        n = 360
        rx = rng.normal(0.0, 0.01, size=n)
        ry = 0.7 * rx + rng.normal(0.0, 0.01, size=n)
        ev = np.arange(n, dtype=np.float64)

        # 1) 乱序时间戳必须抛 ValueError
        bad_ev = ev.copy()
        bad_ev[10] = 5.0
        with self.assertRaises(ValueError):
            causal_rolling_evt_risk(rx, event_times=bad_ev)

        # 2) 重复时间戳在 reject 策略下抛 ValueError，在 keep_latest_available 下合法去重
        dup_ev = ev.copy()
        dup_ev[50] = dup_ev[49]
        av_dup = dup_ev.copy()
        av_dup[50] = dup_ev[49] + 2.0  # 修订版在 2 期后才发布
        with self.assertRaises(ValueError):
            causal_rolling_evt_risk(rx, event_times=dup_ev, available_at=av_dup, duplicate_policy="reject")
        ok_dup = causal_rolling_evt_risk(
            rx, window=150, min_periods=120, event_times=dup_ev, available_at=av_dup, duplicate_policy="keep_latest_available"
        )
        self.assertTrue(ok_dup.pit_enforced)
        self.assertIn("TRAILING_150_VISIBLE_PIT_OBSERVATIONS", ok_dup.window_definition)

        # 3) 双资产独立 available_at_x / available_at_y：资产 y 在索引 310 延迟 30 期发布
        av_x = ev.copy()
        av_y = ev.copy()
        av_y[310] = 340.0
        rx[310] = -0.08  # 确保索引 310 处于触发资产左尾
        ry_mut = ry.copy()
        ry_mut[310] = -0.50
        c1 = causal_rolling_contagion(
            rx, ry, window=320, min_periods=300, event_times=ev, available_at_x=av_x, available_at_y=av_y
        )
        c2 = causal_rolling_contagion(
            rx, ry_mut, window=320, min_periods=300, event_times=ev, available_at_x=av_x, available_at_y=av_y
        )
        # 在 t <= 339（as_of < 340）前，资产 y 延迟崩盘不可见，结果比特级一致！
        np.testing.assert_array_equal(c1.mes[:340], c2.mes[:340])
        np.testing.assert_array_equal(c1.delta_covar[:340], c2.delta_covar[:340])
        self.assertNotEqual(c1.mes[340], c2.mes[340])

    def test_volatility_clustering_and_threshold_sensitivity(self) -> None:
        rng = np.random.default_rng(809)
        garch_r = np.zeros(800, dtype=np.float64)
        h = 0.0001
        for t in range(800):
            garch_r[t] = math.sqrt(h) * rng.standard_normal()
            h = 1e-5 + 0.12 * (garch_r[t] ** 2) + 0.85 * h
        self.assertTrue(volatility_clustering_diagnostic(garch_r, max_lag=5).clustering_detected)
        self.assertFalse(volatility_clustering_diagnostic(rng.normal(0.0, 0.01, size=800), max_lag=5).clustering_detected)
        pure_gpd = _sample_gpd(3000, xi=0.25, beta=0.02, rng=rng)
        self.assertEqual(gpd_threshold_sensitivity(pure_gpd, alpha=0.99).stability_flag, "STABLE")


class TestOptionPortfolioStressTesting(unittest.TestCase):
    """第二阶段 G-MATH03 V0.2.1 期权组合压力测试数学模型与反例测试。"""

    def test_bsm_put_call_parity_and_finite_difference_greeks(self) -> None:
        spot, strike, t, vol, r, q = 250.0, 240.0, 45.0 / 365.0, 0.45, 0.045, 0.005
        gc = bsm_price_and_greeks("call", spot, strike, t, vol, r, q)
        gp = bsm_price_and_greeks("put", spot, strike, t, vol, r, q)

        # Put-Call Parity: C - P = S*e^{-qT} - K*e^{-rT}
        lhs = gc.price - gp.price
        rhs = spot * math.exp(-q * t) - strike * math.exp(-r * t)
        self.assertAlmostEqual(lhs, rhs, places=11)

        # 中心差分校验解析 Greeks（Delta, Gamma, Vega, Vanna, Volga, Theta）
        ds = 1e-3
        dv = 1e-4
        dt = 1e-5
        p_up = bsm_price_and_greeks("put", spot + ds, strike, t, vol, r, q)
        p_dn = bsm_price_and_greeks("put", spot - ds, strike, t, vol, r, q)
        v_up = bsm_price_and_greeks("put", spot, strike, t, vol + dv, r, q)
        v_dn = bsm_price_and_greeks("put", spot, strike, t, vol - dv, r, q)
        t_up = bsm_price_and_greeks("put", spot, strike, t + dt, vol, r, q)
        t_dn = bsm_price_and_greeks("put", spot, strike, t - dt, vol, r, q)

        self.assertAlmostEqual(gp.delta, (p_up.price - p_dn.price) / (2.0 * ds), places=5)
        self.assertAlmostEqual(gp.gamma, (p_up.price - 2.0 * gp.price + p_dn.price) / (ds * ds), places=5)
        self.assertAlmostEqual(gp.vega, (v_up.price - v_dn.price) / (2.0 * dv), places=4)
        self.assertAlmostEqual(gp.vanna, (v_up.delta - v_dn.delta) / (2.0 * dv), places=4)
        self.assertAlmostEqual(gp.volga, (v_up.vega - v_dn.vega) / (2.0 * dv), places=3)
        self.assertAlmostEqual(gp.theta, (t_dn.price - t_up.price) / (2.0 * dt), places=5)

    def test_wheel_short_put_crash_taylor_breakdown_margin_and_liquidity(self) -> None:
        """核心反例：Wheel 卖 10 张 10% OTM Put（如 TSLA $250 现货、卖 $225 Put、30 DTE、IV=50%）。
        验证在 -25% 暴跌 + +25 vol pt IV 跳升 + 流动性价差 4x 放大下：
          1) 精确 BSM 重定价亏损远超一阶 Delta 线性代理（证伪仅用标的线性收益替代 Wheel 风险）；
          2) 二阶泰勒近似在极端冲击下产生显著误差，而在小冲击 (-0.5%, +0.5v) 下高度精确；
          3) 触发风格化 Reg-T 追保穿仓（liquidation_breach=True），且流动性平仓成本进一步扩大亏损。
        """
        spot = 250.0
        wheel_legs = [
            PortfolioLeg(
                leg_type="put",
                quantity=-10.0,
                strike=225.0,
                expiry_years=30.0 / 365.0,
                implied_vol=0.50,
                multiplier=100.0,
                bid_ask_half_spread_pct=0.02,
                label="TSLA_Short_225P",
            )
        ]
        scenarios = [
            StressScenario(
                name="Small_Shock",
                spot_shock_pct=-0.005,
                iv_parallel_shift=0.005,
                dt_years=0.0,
                spread_widening_multiplier=1.0,
            ),
            StressScenario(
                name="Extreme_Crash_25pct_IV+25v",
                spot_shock_pct=-0.25,
                iv_parallel_shift=0.25,
                dt_years=1.0 / 252.0,
                skew_shift_per_10pct_otm=0.05,
                spread_widening_multiplier=4.0,
            ),
        ]
        report = option_portfolio_stress_test(
            legs=wheel_legs,
            spot_initial=spot,
            scenarios=scenarios,
            initial_equity=60000.0,
            risk_free_rate=0.045,
        )
        self.assertEqual(report.production_weight, 0.0)
        self.assertEqual(report.margin_disclaimer, STYLIZED_REG_T_MARGIN_NOT_BROKER_EXACT)

        small_res, crash_res = report.scenarios
        # 小冲击下二阶泰勒高度精确（相对误差 < 2%）
        self.assertLess(small_res.relative_taylor_error, 0.02)

        # 极端冲击下：精确 BSM 亏损远超 Delta-only 线性代理（至少 2.5 倍以上！）
        self.assertLess(crash_res.exact_pnl, crash_res.delta_only_pnl * 2.5)
        # 极端冲击下二阶泰勒显著偏离精确 BSM 重定价（存在不可忽视的三阶/高阶截断误差）
        self.assertGreater(abs(crash_res.taylor_vs_exact_error), 1000.0)
        # 风格化 Reg-T 保证金激增并触发追保强平
        self.assertGreater(crash_res.stressed_margin, crash_res.initial_margin * 1.5)
        self.assertTrue(crash_res.liquidation_breach)
        self.assertGreater(crash_res.margin_call_shortfall, 0.0)
        # 流动性买卖价差滑点显著扩大净亏损
        self.assertGreater(crash_res.liquidity_exit_cost, 1000.0)
        self.assertLess(crash_res.net_pnl_after_liquidity, crash_res.exact_pnl)
        self.assertTrue(crash_res.liquidation_breach_after_liquidity)

    def test_evt_copula_stress_grid_end_to_end_and_invalid_inputs(self) -> None:
        rng = np.random.default_rng(707)
        hist_losses = _sample_gpd(2000, xi=0.25, beta=0.015, rng=rng)
        grid = build_evt_copula_stress_scenarios(
            historical_losses=hist_losses,
            alphas=(0.95, 0.99, 0.995),
            iv_shifts=(0.05, 0.15, 0.30),
            copula_lambda_l=0.65,
        )
        self.assertGreaterEqual(len(grid), 6)
        legs = [
            PortfolioLeg(leg_type="stock", quantity=200.0, label="SPY_Long"),
            PortfolioLeg(
                leg_type="put",
                quantity=-2.0,
                strike=480.0,
                expiry_years=30.0 / 365.0,
                implied_vol=0.22,
                label="SPY_Short_Put",
            ),
        ]
        rep = option_portfolio_stress_test(
            legs=legs, spot_initial=500.0, scenarios=grid, initial_equity=80000.0
        )
        self.assertEqual(len(rep.scenarios), len(grid))
        self.assertLess(rep.worst_net_pnl_after_liquidity, rep.worst_exact_pnl)

        # 非法参数拒绝校验
        with self.assertRaises(ValueError):
            option_portfolio_stress_test(legs=legs, spot_initial=-10.0, scenarios=grid, initial_equity=10000.0)
        with self.assertRaises(ValueError):
            option_portfolio_stress_test(
                legs=legs,
                spot_initial=500.0,
                scenarios=[StressScenario(name="bad", spot_shock_pct=-1.0)],
                initial_equity=10000.0,
            )
        with self.assertRaises(ValueError):
            option_portfolio_stress_test(
                legs=legs,
                spot_initial=500.0,
                scenarios=[StressScenario(name="bad_vol", spot_shock_pct=-0.1, iv_parallel_shift=-0.50)],
                initial_equity=10000.0,
            )
        with self.assertRaises(ValueError):
            bsm_price_and_greeks("call", float("nan"), 100.0, 0.5, 0.2)


if __name__ == "__main__":
    unittest.main()
