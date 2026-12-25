"""
Rigorous Boundary & Counterexample Tests for SQRC V3.1 G-MATH05
(Optimal Transport, Market Structure Shifts & Original Alpha Candidate OFSA).
"""

import math
import unittest
import numpy as np

from research.g_math05_optimal_transport import (
    CALIBRATION_STATUS,
    MODULE_ID,
    PRE_REGISTERED_HYPOTHESIS,
    PRODUCTION_WEIGHT,
    RESEARCH_STATUS,
    compute_ofsa_causal_series,
    compute_ofsa_snapshot,
    detect_market_structure_shifts,
    sinkhorn_divergence,
    sinkhorn_log_domain,
    wasserstein_1d_exact,
)


def _norm_ppf_approx(u: np.ndarray) -> np.ndarray:
    """High-accuracy Acklam rational approximation to standard normal inverse CDF."""
    a = [-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
         1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00]
    b = [-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
         6.680131188771972e01, -1.328068155288572e01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
         3.754408661907416e00]
    plow = 0.02425
    phigh = 1.0 - plow
    out = np.empty_like(u, dtype=np.float64)
    for i, p in enumerate(u):
        if p < plow:
            q = math.sqrt(-2.0 * math.log(p))
            out[i] = (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)
        elif p <= phigh:
            q = p - 0.5
            r = q * q
            out[i] = (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1.0)
        else:
            q = math.sqrt(-2.0 * math.log(1.0 - p))
            out[i] = -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)
    return out


class TestGovernanceInvariants(unittest.TestCase):
    def test_governance_constants(self):
        self.assertEqual(MODULE_ID, "G-MATH05")
        self.assertEqual(PRODUCTION_WEIGHT, 0.0)
        self.assertEqual(CALIBRATION_STATUS, "UNCALIBRATED")
        self.assertEqual(RESEARCH_STATUS, "RESEARCH_CANDIDATE_ONLY")
        self.assertEqual(PRE_REGISTERED_HYPOTHESIS["production_weight"], 0.0)
        self.assertEqual(PRE_REGISTERED_HYPOTHESIS["calibration_status"], "UNCALIBRATED")
        self.assertGreaterEqual(
            PRE_REGISTERED_HYPOTHESIS["gate_rules_sqrc_v3_sec2"]["min_independent_forward_windows"],
            12,
        )


class TestWasserstein1DExact(unittest.TestCase):
    def test_metric_axioms_unweighted_and_weighted(self):
        rng = np.random.default_rng(42)
        mu = rng.normal(0.0, 1.0, size=60)
        nu = rng.normal(0.8, 1.5, size=45)
        eta = rng.exponential(scale=1.2, size=50) - 0.5
        w_mu = rng.uniform(0.1, 2.0, size=60)
        w_nu = rng.uniform(0.1, 2.0, size=45)
        w_eta = rng.uniform(0.1, 2.0, size=50)

        # Identity & non-negativity
        r_id = wasserstein_1d_exact(mu, mu, w_mu, w_mu)
        self.assertAlmostEqual(r_id.w1, 0.0, places=12)
        self.assertAlmostEqual(r_id.w2, 0.0, places=12)
        self.assertEqual(r_id.dominant_axis, "none")

        # Symmetry
        r_mn = wasserstein_1d_exact(mu, nu, w_mu, w_nu)
        r_nm = wasserstein_1d_exact(nu, mu, w_nu, w_mu)
        self.assertGreater(r_mn.w1, 0.0)
        self.assertGreater(r_mn.w2, 0.0)
        self.assertAlmostEqual(r_mn.w1, r_nm.w1, places=12)
        self.assertAlmostEqual(r_mn.w2, r_nm.w2, places=12)
        self.assertAlmostEqual(r_mn.signed_w1, -r_nm.signed_w1, places=12)

        # Triangle inequality: W(mu, eta) <= W(mu, nu) + W(nu, eta)
        r_me = wasserstein_1d_exact(mu, eta, w_mu, w_eta)
        r_ne = wasserstein_1d_exact(nu, eta, w_nu, w_eta)
        self.assertLessEqual(r_me.w1, r_mn.w1 + r_ne.w1 + 1e-12)
        self.assertLessEqual(r_me.w2, r_mn.w2 + r_ne.w2 + 1e-12)

    def test_gaussian_closed_form_w2_and_exact_decomposition(self):
        # Deterministic quantile grid of N(m1, s1^2) and N(m2, s2^2)
        n = 2000
        u = (np.arange(n) + 0.5) / n
        z = _norm_ppf_approx(u)
        # Standardize finite grid exactly to mean 0, std 1
        z = (z - np.mean(z)) / np.std(z)

        m1, s1 = -0.35, 1.25
        m2, s2 = 0.90, 2.40
        g1 = m1 + s1 * z
        g2 = m2 + s2 * z

        res = wasserstein_1d_exact(g1, g2)
        expected_w2_sq = (m1 - m2) ** 2 + (s1 - s2) ** 2

        self.assertAlmostEqual(res.w2_squared, expected_w2_sq, places=10)
        self.assertAlmostEqual(res.location_sq, (m1 - m2) ** 2, places=10)
        self.assertAlmostEqual(res.scale_sq, (s1 - s2) ** 2, places=10)
        self.assertAlmostEqual(res.shape_sq, 0.0, places=10)
        self.assertAlmostEqual(res.quantile_corr, 1.0, places=10)
        self.assertAlmostEqual(res.location_share + res.scale_share + res.shape_share, 1.0, places=10)

    def test_exact_orthogonal_decomposition_with_pure_shape_distortion(self):
        # Construct two distributions with IDENTICAL mean=0 and IDENTICAL std=1,
        # one symmetric Gaussian-like, one heavily right-skewed exponential.
        n = 1000
        u = (np.arange(n) + 0.5) / n
        z_sym = _norm_ppf_approx(u)
        z_sym = (z_sym - np.mean(z_sym)) / np.std(z_sym)

        z_exp = -np.log(1.0 - u)
        z_exp = (z_exp - np.mean(z_exp)) / np.std(z_exp)

        res = wasserstein_1d_exact(z_sym, z_exp)
        self.assertAlmostEqual(res.location_sq, 0.0, places=10)
        self.assertAlmostEqual(res.scale_sq, 0.0, places=10)
        self.assertGreater(res.shape_sq, 0.05)
        self.assertAlmostEqual(
            res.location_sq + res.scale_sq + res.shape_sq,
            res.w2_squared,
            places=10,
        )
        self.assertEqual(res.dominant_axis, "shape")
        self.assertGreater(res.shape_share, 0.99)

    def test_disjoint_support_superiority_over_kl(self):
        # Disjoint supports: KL(mu || nu) = +inf, while W1 and W2 are exact and smooth in delta.
        mu = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
        shifts = [5.0, 10.0, 20.0]
        w1s = []
        w2s = []
        for s in shifts:
            nu = mu + s
            r = wasserstein_1d_exact(mu, nu)
            self.assertTrue(math.isfinite(r.w1) and math.isfinite(r.w2))
            self.assertAlmostEqual(r.w1, s, places=12)
            self.assertAlmostEqual(r.w2, s, places=12)
            w1s.append(r.w1)
            w2s.append(r.w2)
        self.assertEqual(w1s, shifts)
        self.assertEqual(w2s, shifts)


class TestSinkhornLogDomainAndDivergence(unittest.TestCase):
    def test_debiased_identity_and_raw_entropic_bias(self):
        rng = np.random.default_rng(7)
        x = rng.normal(0.0, 1.0, size=(25, 3))
        y = rng.normal(1.2, 1.0, size=(30, 3))

        # Raw OT_eps(mu, mu) > 0 (entropic bias), whereas Sinkhorn divergence S_eps(mu, mu) == 0
        raw_xx = sinkhorn_log_domain(x, x, eps=0.5, symmetric_self=True)
        self.assertGreater(raw_xx.ot_entropic, 1e-4)

        div_xx = sinkhorn_divergence(x, x, eps=0.5)
        self.assertTrue(div_xx.converged)
        self.assertAlmostEqual(div_xx.divergence, 0.0, places=8)

        div_xy = sinkhorn_divergence(x, y, eps=0.5)
        div_yx = sinkhorn_divergence(y, x, eps=0.5)
        self.assertTrue(div_xy.converged)
        self.assertGreater(div_xy.divergence, 0.5)
        self.assertAlmostEqual(div_xy.divergence, div_yx.divergence, places=7)

    def test_marginal_conservation_and_small_eps_stability(self):
        rng = np.random.default_rng(123)
        x = rng.normal(0.0, 1.0, size=(20, 2))
        y = rng.normal(0.5, 1.3, size=(18, 2))
        a = rng.uniform(0.5, 2.0, size=20)
        b = rng.uniform(0.5, 2.0, size=18)
        a /= a.sum()
        b /= b.sum()

        # eps=1e-2 already underflows naive exp(-C/eps) in float64 (max(C)/eps > 745)
        res = sinkhorn_log_domain(x, y, eps=1e-2, a=a, b=b, max_iter=3000, tol=1e-8)
        self.assertTrue(res.converged)
        self.assertTrue(np.all(np.isfinite(res.plan)))
        self.assertTrue(math.isfinite(res.ot_entropic))
        self.assertTrue(math.isfinite(res.transport_cost))
        self.assertLess(res.marginal_err_a, 1e-7)
        self.assertLess(res.marginal_err_b, 1e-7)

        # Extreme eps=1e-3 stress test: must remain strictly finite (no NaN/Inf)
        res_tiny = sinkhorn_log_domain(x, y, eps=1e-3, a=a, b=b, max_iter=3000, tol=1e-8)
        self.assertTrue(np.all(np.isfinite(res_tiny.plan)))
        self.assertTrue(math.isfinite(res_tiny.ot_entropic))
        self.assertTrue(math.isfinite(res_tiny.transport_cost))
        self.assertLess(res_tiny.marginal_err_a, 2e-3)
        self.assertLess(res_tiny.marginal_err_b, 1e-10)

    def test_sinkhorn_disjoint_support_finite(self):
        x = np.array([[0.0, 0.0], [0.0, 1.0]])
        y = np.array([[10.0, 0.0], [10.0, 1.0]])
        div = sinkhorn_divergence(x, y, eps=0.5)
        self.assertTrue(math.isfinite(div.divergence))
        # Exact shift of 10 along dim 0 => squared Euclidean transport cost = 100
        self.assertAlmostEqual(div.divergence, 100.0, delta=0.5)


class TestCausalMarketStructureShiftDetector(unittest.TestCase):
    def test_strict_causal_prefix_invariance(self):
        rng = np.random.default_rng(2026)
        n = 110
        ret = rng.normal(0.0, 0.01, size=n)
        feats = np.column_stack([
            ret,
            np.abs(ret) + rng.uniform(0.001, 0.005, size=n),
            rng.normal(0.0, 1.0, size=n),
        ])

        t_cut = 80
        ret_mut = ret.copy()
        feats_mut = feats.copy()
        # Massively corrupt future observations strictly after t_cut
        ret_mut[t_cut + 1 :] += 1e5
        feats_mut[t_cut + 1 :, :] -= 1e5

        res_orig = detect_market_structure_shifts(
            ret, joint_features=feats, baseline_window=30, recent_window=15, z_history=10
        )
        res_mut = detect_market_structure_shifts(
            ret_mut, joint_features=feats_mut, baseline_window=30, recent_window=15, z_history=10
        )

        self.assertEqual(res_orig.production_weight, 0.0)
        for p1, p2 in zip(res_orig.points, res_mut.points):
            if p1.index <= t_cut:
                self.assertEqual(p1.index, p2.index)
                self.assertAlmostEqual(p1.w1, p2.w1, places=14)
                self.assertAlmostEqual(p1.w2, p2.w2, places=14)
                self.assertAlmostEqual(p1.sinkhorn_div, p2.sinkhorn_div, places=12)
                self.assertEqual(p1.shift_zscore, p2.shift_zscore)
                self.assertEqual(p1.dominant_axis, p2.dominant_axis)

    def test_regime_axis_identification_mean_vol_shape(self):
        rng = np.random.default_rng(99)
        base_n = 60
        rec_n = 30

        # 1) Pure mean shift
        s_mean = np.concatenate([
            rng.normal(0.0, 0.5, size=base_n),
            rng.normal(3.0, 0.5, size=rec_n),
        ])
        r_mean = detect_market_structure_shifts(s_mean, baseline_window=base_n, recent_window=rec_n, z_history=5)
        self.assertEqual(r_mean.points[-1].dominant_axis, "location")
        self.assertGreater(r_mean.points[-1].location_share, 0.85)

        # 2) Pure volatility shift (zero mean, 4x std)
        u_base = (np.arange(base_n) + 0.5) / base_n
        u_rec = (np.arange(rec_n) + 0.5) / rec_n
        z_b = _norm_ppf_approx(u_base)
        z_b = (z_b - z_b.mean()) / z_b.std()
        z_r = _norm_ppf_approx(u_rec)
        z_r = (z_r - z_r.mean()) / z_r.std()
        s_vol = np.concatenate([1.0 * z_b, 4.0 * z_r])
        r_vol = detect_market_structure_shifts(s_vol, baseline_window=base_n, recent_window=rec_n, z_history=5)
        self.assertEqual(r_vol.points[-1].dominant_axis, "scale")
        self.assertGreater(r_vol.points[-1].scale_share, 0.90)

        # 3) Pure shape/skew shift (matched mean=0, std=1)
        z_skew = -np.log(1.0 - u_rec)
        z_skew = (z_skew - z_skew.mean()) / z_skew.std()
        s_shape = np.concatenate([z_b, z_skew])
        r_shape = detect_market_structure_shifts(s_shape, baseline_window=base_n, recent_window=rec_n, z_history=5)
        self.assertEqual(r_shape.points[-1].dominant_axis, "shape")
        self.assertGreater(r_shape.points[-1].shape_share, 0.90)


class TestOFSAResearchAlphaCandidate(unittest.TestCase):
    def test_directional_asymmetry_and_symmetric_broadening_suppression(self):
        # Strike moneyness grid k in [-2, 2]
        k = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
        base_w = np.array([0.10, 0.20, 0.40, 0.20, 0.10])

        # Bullish mass transport (left-tail puts -> right-tail calls)
        bull_w = np.array([0.02, 0.08, 0.25, 0.40, 0.25])
        res_bull = compute_ofsa_snapshot(k, k, baseline_w=base_w, current_w=bull_w)
        self.assertGreater(res_bull.ofsa_signal, 0.15)
        self.assertEqual(res_bull.production_weight, 0.0)
        self.assertEqual(res_bull.calibration_status, "UNCALIBRATED")

        # Bearish mass transport (right-tail calls -> left-tail puts)
        bear_w = np.array([0.25, 0.40, 0.25, 0.08, 0.02])
        res_bear = compute_ofsa_snapshot(k, k, baseline_w=base_w, current_w=bear_w)
        self.assertLess(res_bear.ofsa_signal, -0.15)
        self.assertAlmostEqual(res_bull.ofsa_signal, -res_bear.ofsa_signal, places=10)

        # Pure symmetric dispersion broadening (wings fatter symmetrically, zero directional shift)
        wide_w = np.array([0.25, 0.20, 0.10, 0.20, 0.25])
        res_wide = compute_ofsa_snapshot(k, k, baseline_w=base_w, current_w=wide_w)
        self.assertGreater(res_wide.w1, 0.2)
        self.assertAlmostEqual(res_wide.ofsa_signal, 0.0, places=10)
        self.assertAlmostEqual(res_wide.transport_coherence, 0.0, places=10)

    def test_entropy_gating_reduces_diffuse_signal(self):
        k = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
        base_w = np.array([0.2, 0.2, 0.2, 0.2, 0.2])
        # Concentrated rightward shift vs diffuse rightward shift
        conc_w = np.array([0.0, 0.0, 0.05, 0.90, 0.05])
        diff_w = np.array([0.05, 0.10, 0.25, 0.30, 0.30])
        r_conc = compute_ofsa_snapshot(k, k, baseline_w=base_w, current_w=conc_w, entropy_gamma=0.7)
        r_diff = compute_ofsa_snapshot(k, k, baseline_w=base_w, current_w=diff_w, entropy_gamma=0.7)
        self.assertLess(r_conc.normalized_entropy, r_diff.normalized_entropy)
        self.assertGreater(r_conc.ofsa_signal, r_diff.ofsa_signal)

    def test_ofsa_causal_series_prefix_invariance(self):
        rng = np.random.default_rng(314)
        s = rng.normal(0.0, 1.0, size=80)
        t_cut = 65
        s_mut = s.copy()
        s_mut[t_cut + 1 :] = -99999.0

        out1 = compute_ofsa_causal_series(s, baseline_window=30, recent_window=15)
        out2 = compute_ofsa_causal_series(s_mut, baseline_window=30, recent_window=15)
        for (i1, r1), (i2, r2) in zip(out1, out2):
            if i1 <= t_cut:
                self.assertEqual(i1, i2)
                self.assertAlmostEqual(r1.ofsa_signal, r2.ofsa_signal, places=14)


class TestEdgeCasesAndValidation(unittest.TestCase):
    def test_constant_distributions(self):
        r = wasserstein_1d_exact([5.0, 5.0, 5.0], [5.0, 5.0])
        self.assertEqual(r.w1, 0.0)
        self.assertEqual(r.w2, 0.0)
        self.assertEqual(r.dominant_axis, "none")

        r2 = wasserstein_1d_exact([1.0, 1.0], [4.0, 4.0])
        self.assertAlmostEqual(r2.w1, 3.0, places=12)
        self.assertAlmostEqual(r2.w2, 3.0, places=12)
        self.assertEqual(r2.dominant_axis, "location")

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            wasserstein_1d_exact([], [1.0, 2.0])
        with self.assertRaises(ValueError):
            wasserstein_1d_exact([1.0, float("nan")], [1.0, 2.0])
        with self.assertRaises(ValueError):
            wasserstein_1d_exact([1.0, 2.0], [1.0, 2.0], mu_weights=[-0.5, 1.5])
        with self.assertRaises(ValueError):
            wasserstein_1d_exact([1.0, 2.0], [1.0, 2.0], tail_alpha=0.8)
        with self.assertRaises(ValueError):
            sinkhorn_log_domain([[0.0], [1.0]], [[0.0], [1.0]], eps=0.0)
        with self.assertRaises(ValueError):
            sinkhorn_log_domain([[0.0], [1.0]], [[0.0], [1.0]], eps=-0.1)
        with self.assertRaises(ValueError):
            sinkhorn_divergence([[0.0, 1.0]], [[0.0]], eps=0.1)
        with self.assertRaises(ValueError):
            detect_market_structure_shifts([1.0, 2.0, 3.0], baseline_window=10, recent_window=5)


if __name__ == "__main__":
    unittest.main()
