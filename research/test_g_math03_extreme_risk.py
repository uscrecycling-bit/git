"""SQRC V3.1 G-MATH03 极端风险数学单元测试与数学边界/反例验证套件。"""

from __future__ import annotations

import math
import unittest

import numpy as np

from research.g_math03_extreme_risk import (
    CALIBRATION_STATUS,
    MODULE_ID,
    PRODUCTION_WEIGHT,
    RESEARCH_ONLY,
    causal_rolling_contagion,
    causal_rolling_evt_risk,
    clayton_tail_dependence,
    compare_copula_tail_dependence,
    empirical_tail_dependence,
    estimate_cross_asset_contagion,
    evt_var_es,
    evt_var_es_from_params,
    fit_clayton_copula,
    fit_gpd,
    gaussian_tail_dependence,
    gpd_threshold_stability,
    hill_estimator,
    kendall_tau,
    pseudo_observations,
    returns_to_losses,
    sample_clayton_copula,
    sample_gaussian_copula,
    sample_student_t_copula,
    student_t_cdf,
    student_t_tail_dependence,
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
        self.assertEqual(PRODUCTION_WEIGHT, 0.0)
        self.assertEqual(CALIBRATION_STATUS, "UNCALIBRATED")
        self.assertTrue(RESEARCH_ONLY)

    def test_student_t_cdf_exact_values(self) -> None:
        # df=1 为标准柯西分布：F(0)=0.5, F(1)=0.75, F(-1)=0.25
        self.assertAlmostEqual(student_t_cdf(0.0, 1.0), 0.5, places=12)
        self.assertAlmostEqual(student_t_cdf(1.0, 1.0), 0.75, places=12)
        self.assertAlmostEqual(student_t_cdf(-1.0, 1.0), 0.25, places=12)
        # 对称性：F(t) + F(-t) = 1
        for df in (1.5, 3.0, 5.0, 30.0):
            for t_val in (0.7, 2.3):
                self.assertAlmostEqual(
                    student_t_cdf(t_val, df) + student_t_cdf(-t_val, df),
                    1.0,
                    places=12,
                )
        # 大自由度收敛到标准正态：Phi(1.9599639845) ≈ 0.975
        self.assertAlmostEqual(student_t_cdf(1.959964, 1e5), 0.975, places=4)


class TestEVTGPDAndHill(unittest.TestCase):
    def test_gpd_recovery_heavy_exponential_bounded(self) -> None:
        rng = np.random.default_rng(20261225)
        # 1) 重尾 GPD (xi = 0.35, beta = 1.2)
        heavy_excess = _sample_gpd(2500, xi=0.35, beta=1.2, rng=rng)
        losses_heavy = np.concatenate([rng.uniform(-1.0, 0.0, size=2500), heavy_excess])
        fit_mle = fit_gpd(losses_heavy, threshold=0.0, method="mle")
        fit_pwm = fit_gpd(losses_heavy, threshold=0.0, method="pwm")
        self.assertEqual(fit_mle.status, "OK")
        self.assertEqual(fit_mle.production_weight, 0.0)
        self.assertIsNotNone(fit_mle.xi)
        self.assertIsNotNone(fit_mle.beta)
        self.assertAlmostEqual(fit_mle.xi, 0.35, delta=0.08)
        self.assertAlmostEqual(fit_mle.beta, 1.2, delta=0.12)
        self.assertAlmostEqual(fit_pwm.xi, 0.35, delta=0.10)

        # 2) 指数分布 (xi = 0.0, beta = 2.0)
        exp_excess = rng.exponential(scale=2.0, size=2500)
        losses_exp = np.concatenate([rng.uniform(-1.0, 0.0, size=2500), exp_excess])
        fit_exp = fit_gpd(losses_exp, threshold=0.0, method="mle")
        self.assertEqual(fit_exp.status, "OK")
        self.assertAlmostEqual(fit_exp.xi, 0.0, delta=0.08)
        self.assertAlmostEqual(fit_exp.beta, 2.0, delta=0.15)

        # 3) 有界分布 (xi = -0.25, beta = 1.5)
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
        # 一致性：ES >= VaR 且 VaR_0.99 > VaR_0.95
        self.assertGreater(res95.es, res95.var)
        self.assertGreater(res99.es, res99.var)
        self.assertGreater(res99.var, res95.var)
        self.assertGreater(res99.es, res95.es)

        # 显式 xi >= 1 无穷均值尾门控测试（参数接口 + 合成超重尾样本）
        inf_res = evt_var_es_from_params(
            u=0.05, xi=1.15, beta=0.03, total_n=1000, n_exceedances=100, alpha=0.99
        )
        self.assertEqual(inf_res.tail_flag, "INFINITE_MEAN_TAIL")
        self.assertFalse(inf_res.es_finite)
        self.assertTrue(math.isinf(inf_res.es))
        self.assertTrue(math.isfinite(inf_res.var))

        # 合成 Pareto(alpha=0.75 => xi=1.333) 触发 INFINITE_MEAN_TAIL
        ultra_heavy = _sample_gpd(2000, xi=1.30, beta=0.5, rng=rng)
        ultra_res = evt_var_es(ultra_heavy, alpha=0.99, threshold_quantile=0.80, method="mle")
        self.assertGreaterEqual(ultra_res.xi, 1.0)
        self.assertEqual(ultra_res.tail_flag, "INFINITE_MEAN_TAIL")
        self.assertFalse(ultra_res.es_finite)
        self.assertTrue(math.isinf(ultra_res.es))

    def test_hill_estimator_and_threshold_stability(self) -> None:
        rng = np.random.default_rng(7)
        # 严格 Pareto(alpha = 2.5 => gamma = 0.4)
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
            self.assertIsNotNone(row["xi"])
            self.assertIsNotNone(row["modified_scale"])


class TestCopulaTailDependenceAndCounterexamples(unittest.TestCase):
    def test_sklar_margin_invariance(self) -> None:
        rng = np.random.default_rng(11)
        x = rng.normal(0.0, 1.0, size=200)
        # 严格单调非线性变换不改变伪观测与 Kendall tau
        x_trans = np.exp(0.5 * x) + 3.0 * x
        u1 = pseudo_observations(x)
        u2 = pseudo_observations(x_trans)
        np.testing.assert_allclose(u1, u2, atol=1e-12)

    def test_gaussian_vs_clayton_vs_student_t_same_tau_counterexample(self) -> None:
        """核心反例：相同 Kendall tau = 0.50 下，Gaussian 渐近尾部独立 (lambda_L=0)，
        而 Clayton (lambda_L ≈ 0.707) 与 Student-t (df=3, lambda_L > 0.44) 具有显著左尾同步崩盘风险。
        """
        rng = np.random.default_rng(2026)
        n = 6000
        tau_target = 0.50
        rho_ellip = math.sin(0.5 * math.pi * tau_target)  # sqrt(2)/2 ≈ 0.7071
        theta_clayton = 2.0 * tau_target / (1.0 - tau_target)  # 2.0

        # 解析值验证
        g_l, g_u = gaussian_tail_dependence(rho_ellip)
        self.assertEqual(g_l, 0.0)
        self.assertEqual(g_u, 0.0)

        c_l, c_u = clayton_tail_dependence(theta_clayton)
        self.assertAlmostEqual(c_l, 2.0 ** (-0.5), places=12)
        self.assertEqual(c_u, 0.0)

        t_l, t_u = student_t_tail_dependence(rho_ellip, df=3.0)
        self.assertAlmostEqual(t_l, t_u, places=12)
        self.assertGreater(t_l, 0.40)

        # 著名反例：Student-t 在 rho = 0（零线性相关）时仍有严格正尾部相依
        t0_l, t0_u = student_t_tail_dependence(0.0, df=3.0)
        self.assertGreater(t0_l, 0.10)
        self.assertEqual(t0_l, t0_u)

        # 蒙特卡洛样本对比（q = 0.02 极端左尾）
        ug, vg = sample_gaussian_copula(n, rho_ellip, rng=rng)
        uc, vc = sample_clayton_copula(n, theta_clayton, rng=rng)
        ut, vt = sample_student_t_copula(n, rho_ellip, df=3.0, rng=rng)

        # 验证三者 Kendall tau 均接近 0.50
        self.assertAlmostEqual(kendall_tau(ug, vg), tau_target, delta=0.03)
        self.assertAlmostEqual(kendall_tau(uc, vc), tau_target, delta=0.03)
        self.assertAlmostEqual(kendall_tau(ut, vt), tau_target, delta=0.03)

        emp_g_l, _ = empirical_tail_dependence(ug, vg, q=0.02)
        emp_c_l, emp_c_u = empirical_tail_dependence(uc, vc, q=0.02)
        emp_t_l, emp_t_u = empirical_tail_dependence(ut, vt, q=0.02)

        # Clayton 与 Student-t 在左尾 q=0.02 的联合暴跌概率远高于同相关度的 Gaussian！
        self.assertGreater(emp_c_l, emp_g_l + 0.25)
        self.assertGreater(emp_t_l, emp_g_l + 0.10)
        # Clayton 非对称：左下尾远大于右上尾
        self.assertGreater(emp_c_l, emp_c_u + 0.35)
        # Student-t 对称：左右尾接近
        self.assertAlmostEqual(emp_t_l, emp_t_u, delta=0.12)

        # Clayton MLE 参数精确恢复
        fit_c = fit_clayton_copula(uc, vc)
        self.assertIsNotNone(fit_c["theta_mle"])
        self.assertAlmostEqual(fit_c["theta_mle"], theta_clayton, delta=0.15)

        comp = compare_copula_tail_dependence(uc, vc, student_t_df=3.0, empirical_q=0.02)
        self.assertEqual(comp.gaussian_lambda_l, 0.0)
        self.assertIsNotNone(comp.gaussian_blind_spot_gap)
        self.assertGreater(comp.gaussian_blind_spot_gap, 0.50)


class TestCrossAssetContagionAndCausality(unittest.TestCase):
    def test_synchronized_crash_regime_vs_normal_core(self) -> None:
        """合成机制反例：95% 交易日两资产完全独立正态，仅 5% 交易日同步暴跌。
        验证 Delta-CoVaR 与 MES 灵敏捕捉跨资产尾部传染，显著高于纯独立无崩盘对照。
        """
        rng = np.random.default_rng(999)
        n = 1000
        # 独立常态核心
        r_spy_ctrl = rng.normal(0.0, 0.01, size=n)
        r_tsla_ctrl = rng.normal(0.0, 0.02, size=n)

        # 注入 5% 同步左尾崩盘（模拟系统性危机 / Wheel 短 Put 穿仓）
        r_spy_crash = r_spy_ctrl.copy()
        r_tsla_crash = r_tsla_ctrl.copy()
        crash_idx = rng.choice(n, size=50, replace=False)
        r_spy_crash[crash_idx] -= rng.uniform(0.04, 0.09, size=50)
        r_tsla_crash[crash_idx] -= rng.uniform(0.08, 0.18, size=50)

        ctrl = estimate_cross_asset_contagion(r_spy_ctrl, r_tsla_ctrl, tail_q=0.05)
        crash = estimate_cross_asset_contagion(r_spy_crash, r_tsla_crash, tail_q=0.05)

        self.assertEqual(ctrl.status, "OK")
        self.assertEqual(crash.status, "OK")
        # 对照组近零传染
        self.assertLess(abs(ctrl.mes), 0.01)
        self.assertLess(abs(ctrl.delta_covar), 0.01)
        # 崩盘组 MES 与 Delta-CoVaR 剧烈飙升
        self.assertGreater(crash.mes, 0.10)
        self.assertGreater(crash.delta_covar, 0.04)
        self.assertGreater(crash.delta_covar, abs(ctrl.delta_covar) * 5.0)
        self.assertGreater(crash.empirical_covar_stress, 0.12)
        self.assertGreater(crash.mes, ctrl.mes + 0.09)

    def test_causal_prefix_invariance_anti_lookahead(self) -> None:
        """严格因果前缀不变性测试：篡改 t0 之后的未来极端行情，t <= t0 的所有输出必须比特级一致。"""
        rng = np.random.default_rng(12345)
        n = 260
        r_i = rng.normal(0.0, 0.012, size=n)
        r_j = 0.6 * r_i + rng.normal(0.0, 0.015, size=n)

        t0 = 180
        r_i_mut = r_i.copy()
        r_j_mut = r_j.copy()
        r_i_mut[t0 + 1 :] = -0.35  # 注入极端未来崩盘
        r_j_mut[t0 + 1 :] = -0.50

        # 1) 滚动窗口传染
        roll_orig = causal_rolling_contagion(r_i, r_j, window=100, min_periods=60, tail_q=0.05)
        roll_mut = causal_rolling_contagion(r_i_mut, r_j_mut, window=100, min_periods=60, tail_q=0.05)
        np.testing.assert_array_equal(roll_orig.mes[: t0 + 1], roll_mut.mes[: t0 + 1])
        np.testing.assert_array_equal(roll_orig.delta_covar[: t0 + 1], roll_mut.delta_covar[: t0 + 1])
        np.testing.assert_array_equal(roll_orig.pearson_rho[: t0 + 1], roll_mut.pearson_rho[: t0 + 1])
        self.assertEqual(roll_orig.status[: t0 + 1], roll_mut.status[: t0 + 1])

        # 2) 扩展窗口传染
        exp_orig = causal_rolling_contagion(r_i, r_j, window=None, min_periods=60, tail_q=0.05)
        exp_mut = causal_rolling_contagion(r_i_mut, r_j_mut, window=None, min_periods=60, tail_q=0.05)
        np.testing.assert_array_equal(exp_orig.mes[: t0 + 1], exp_mut.mes[: t0 + 1])
        np.testing.assert_array_equal(exp_orig.delta_covar[: t0 + 1], exp_mut.delta_covar[: t0 + 1])

        # 3) 滚动 EVT-VaR & ES
        evt_orig = causal_rolling_evt_risk(r_j, alpha=0.99, window=150, min_periods=100, method="pwm")
        evt_mut = causal_rolling_evt_risk(r_j_mut, alpha=0.99, window=150, min_periods=100, method="pwm")
        np.testing.assert_array_equal(evt_orig["var"][: t0 + 1], evt_mut["var"][: t0 + 1])
        np.testing.assert_array_equal(evt_orig["es"][: t0 + 1], evt_mut["es"][: t0 + 1])
        np.testing.assert_array_equal(evt_orig["xi"][: t0 + 1], evt_mut["xi"][: t0 + 1])


class TestBoundaryCasesAndGuards(unittest.TestCase):
    def test_insufficient_exceedances_and_low_sample_warning(self) -> None:
        rng = np.random.default_rng(77)
        small = rng.normal(0.0, 0.01, size=50)
        # threshold_quantile=0.90 => N_u = 5 < 10 -> INSUFFICIENT_EXCEEDANCES
        res_insuff = evt_var_es(small, alpha=0.99, threshold_quantile=0.90)
        self.assertEqual(res_insuff.status, "INSUFFICIENT_EXCEEDANCES")
        self.assertIsNone(res_insuff.xi)
        self.assertIsNone(res_insuff.var)
        self.assertIsNone(res_insuff.es)
        self.assertEqual(res_insuff.tail_flag, "UNAVAILABLE")

        # N_u = 20 in [10, 30) -> LOW_SAMPLE_WARNING
        med = rng.exponential(scale=0.02, size=200)
        res_warn = evt_var_es(med, alpha=0.99, threshold_quantile=0.90)
        self.assertEqual(res_warn.status, "LOW_SAMPLE_WARNING")
        self.assertGreater(len(res_warn.warnings), 0)
        self.assertIsNotNone(res_warn.var)

    def test_constant_series_guards(self) -> None:
        const = np.full(100, 0.01)
        gpd_res = fit_gpd(const, threshold_quantile=0.90)
        self.assertEqual(gpd_res.status, "DEGENERATE_CONSTANT")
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


if __name__ == "__main__":
    unittest.main()
