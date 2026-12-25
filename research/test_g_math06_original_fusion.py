"""
Comprehensive Unit, Counterexample, Invariance, PIT & Governance Tests for G-MATH06 V0.1.
20 tests covering all 4 original cross-domain mathematical fusion directions,
all 5 #283 comment 8070375502 P0 guards, and full review-proofing checklist.
"""

from __future__ import annotations

import unittest

import numpy as np

from research.g_math06_original_fusion import (
    CALIBRATION_STATUS,
    MODULE_ID,
    MODULE_VERSION,
    PRODUCTION_WEIGHT,
    RESEARCH_ONLY,
    SYNTHETIC_VALIDATION_ONLY,
    OptionLegSpec,
    _to_ns_int64,
    benjamini_yekutieli_adjust,
    bsm_price_and_greeks,
    circular_block_permutation_indices,
    cmi_ot_nonlinear_orthogonalizer,
    evt_copula_regime_break,
    extract_breeden_litzenberger_density,
    fit_pot_gpd_strict,
    hawkes_bayesian_option_flow_fusion,
    holm_bonferroni_adjust,
    validate_pit_streams,
    vol_surface_ot_coupling,
)


def _mixture_lognormal_calls(
    strikes: np.ndarray,
    spot: float,
    rate: float,
    t: float,
    weights: np.ndarray,
    vols: np.ndarray,
    fwd_shifts: np.ndarray,
) -> np.ndarray:
    """Arbitrage-free European call curve from a convex mixture of lognormal BSM components."""
    calls = np.zeros_like(strikes, dtype=np.float64)
    for w, v, sh in zip(weights, vols, fwd_shifts):
        s_eff = spot * sh
        for i, k in enumerate(strikes):
            calls[i] += w * bsm_price_and_greeks(s_eff, float(k), t, rate, float(v), "call")["price"]
    return calls


class TestGMATH06GovernanceAndUtils(unittest.TestCase):
    def test_01_governance_constants(self) -> None:
        self.assertEqual(PRODUCTION_WEIGHT, 0.0)
        self.assertEqual(CALIBRATION_STATUS, "UNCALIBRATED")
        self.assertTrue(RESEARCH_ONLY)
        self.assertTrue(SYNTHETIC_VALIDATION_ONLY)
        self.assertEqual(MODULE_VERSION, "0.1.0")
        self.assertEqual(MODULE_ID, "G-MATH06")

    def test_02_int64_nanosecond_precision_and_nat_rejection(self) -> None:
        t1 = np.datetime64("2026-12-25T10:00:00.000000001", "ns")
        t2 = np.datetime64("2026-12-25T10:00:00.000000002", "ns")
        ns = _to_ns_int64(np.array([t1, t2]), "ts")
        self.assertEqual(ns.dtype, np.int64)
        self.assertEqual(int(ns[1] - ns[0]), 1)

        with self.assertRaises(ValueError):
            _to_ns_int64(np.array([t1, np.datetime64("NaT", "ns")]), "ts_nat")
        with self.assertRaises(ValueError):
            _to_ns_int64(np.array([1.0, 2.0], dtype=np.float64), "ts_float")
        with self.assertRaises(ValueError):
            _to_ns_int64(np.array([np.nan, 2.0]), "ts_nan")

    def test_03_pit_fail_closed_invalid_policy_and_partial_args(self) -> None:
        with self.assertRaises(ValueError):
            validate_pit_streams(n_obs=5, pit_policy="RELAXED_INVALID")
        with self.assertRaises(ValueError):
            validate_pit_streams(
                n_obs=3,
                pit_policy="STRICT_PIT",
                event_time=np.array([1, 2, 3], dtype=np.int64),
                available_streams={"av": None},
                as_of=3,
            )
        with self.assertRaises(ValueError):
            validate_pit_streams(
                n_obs=3,
                pit_policy="SYNTHETIC_NO_PIT_RESEARCH",
                event_time=np.array([1, 2, 3], dtype=np.int64),
            )

    def test_04_circular_block_permutation_strict_bijection(self) -> None:
        rng = np.random.default_rng(123)
        for n, b in [(10, 4), (10, 3), (12, 4), (17, 5), (25, 7), (5, 8)]:
            expected = np.arange(n, dtype=np.int64)
            for _ in range(200):
                idx = circular_block_permutation_indices(n, b, rng)
                self.assertEqual(idx.shape[0], n)
                self.assertTrue(np.array_equal(np.sort(idx), expected))

    def test_05_multiple_testing_adjustments(self) -> None:
        p = [0.001, 0.02, 0.5]
        holm = holm_bonferroni_adjust(p)
        by = benjamini_yekutieli_adjust(p)
        self.assertAlmostEqual(float(holm[0]), 0.003, places=12)
        self.assertAlmostEqual(float(holm[1]), 0.04, places=12)
        self.assertAlmostEqual(float(by[0]), 0.001 * 3.0 * (1.0 + 0.5 + 1.0 / 3.0), places=12)


class TestDirection1HawkesBayesianOptionFlow(unittest.TestCase):
    def test_06_stealth_order_splitting_beats_naive_signed_volume(self) -> None:
        base_ns = int(np.datetime64("2026-12-25T14:30:00", "ns").view(np.int64))
        times: list[int] = []
        notional: list[float] = []
        direction: list[int] = []
        oi_delta: list[float] = []
        spot_ret: list[float] = []
        iv_chg: list[float] = []

        times.append(base_ns)
        notional.append(560_000.0)
        direction.append(-1)
        oi_delta.append(-20.0)
        spot_ret.append(-0.001)
        iv_chg.append(0.001)

        for i in range(36):
            times.append(base_ns + int((15.0 + i * 0.35) * 1e9))
            notional.append(30_000.0)
            direction.append(1)
            oi_delta.append(140.0)
            spot_ret.append(0.0005)
            iv_chg.append(-0.0002)

        times.append(base_ns + int(28.0 * 1e9))
        notional.append(560_000.0)
        direction.append(-1)
        oi_delta.append(40.0)
        spot_ret.append(0.0)
        iv_chg.append(0.0)

        ev = np.array(times, dtype=np.int64)
        av = ev + 50_000_000
        as_of = int(np.max(av)) + 1_000_000_000

        res = hawkes_bayesian_option_flow_fusion(
            ev, notional, direction, oi_delta, spot_ret, iv_chg,
            available_at_ns=av, as_of_ns=as_of, pit_policy="STRICT_PIT",
        )
        self.assertEqual(res.status, "OK")
        self.assertTrue(res.pit_result.pit_verified)
        self.assertEqual(res.likelihood_type, "EXACT_NORMALIZED_GAUSSIAN_OBSERVATION_LIKELIHOOD")
        self.assertLess(res.naive_signed_volume_ratio, 0.0)
        self.assertEqual(res.map_regime, "STEALTH_ACCUMULATION")
        self.assertGreater(res.regime_posteriors["STEALTH_ACCUMULATION"], 0.85)
        self.assertLess(res.normalized_entropy, 0.50)

    def test_07_simultaneous_timestamp_permutation_invariance_and_intensity_separation(self) -> None:
        base_ns = int(np.datetime64("2026-12-25T15:00:00", "ns").view(np.int64))
        ev = np.array(
            [
                base_ns,
                base_ns,
                base_ns,
                base_ns + 500_000_000,
                base_ns + 500_000_000,
                base_ns + 4_000_000_000,
                base_ns + 4_000_000_000,
            ],
            dtype=np.int64,
        )
        notional = np.array([40_000.0, 95_000.0, 25_000.0, 60_000.0, 80_000.0, 50_000.0, 35_000.0])
        direction = np.array([1, -1, 0, 1, 1, -1, 0], dtype=np.int64)
        oi_d = np.array([50.0, -10.0, 20.0, 100.0, 80.0, -30.0, 15.0])
        sp_r = np.array([0.001, -0.001, 0.0, 0.002, 0.001, -0.001, 0.0])
        iv_c = np.array([0.0, 0.002, 0.001, -0.001, 0.0, 0.002, 0.001])
        av = ev + 10_000_000
        as_of = int(np.max(av)) + 1_000_000

        res1 = hawkes_bayesian_option_flow_fusion(
            ev, notional, direction, oi_d, sp_r, iv_c,
            available_at_ns=av, as_of_ns=as_of, pit_policy="STRICT_PIT",
        )
        perm = np.array([2, 0, 1, 4, 3, 6, 5])
        res2 = hawkes_bayesian_option_flow_fusion(
            ev[perm], notional[perm], direction[perm], oi_d[perm], sp_r[perm], iv_c[perm],
            available_at_ns=av[perm], as_of_ns=as_of, pit_policy="STRICT_PIT",
        )

        self.assertLess(abs(res1.event_averaged_intensity_plus - res2.event_averaged_intensity_plus), 1e-12)
        self.assertLess(abs(res1.time_averaged_intensity_plus - res2.time_averaged_intensity_plus), 1e-12)
        self.assertLess(abs(res1.final_intensity_plus - res2.final_intensity_plus), 1e-12)
        for reg in res1.regime_posteriors:
            self.assertLess(abs(res1.regime_posteriors[reg] - res2.regime_posteriors[reg]), 1e-12)

        self.assertNotAlmostEqual(res1.event_averaged_intensity_plus, res1.time_averaged_intensity_plus, places=4)
        self.assertEqual(res1.n_unknown_direction, 2)
        self.assertLess(res1.lower_net_flow_usd, res1.known_net_flow_usd)
        self.assertGreater(res1.upper_net_flow_usd, res1.known_net_flow_usd)
        self.assertLess(res1.lower_hawkes_imbalance, res1.upper_hawkes_imbalance)

    def test_08_hawkes_pit_leakage_rejected(self) -> None:
        base_ns = int(np.datetime64("2026-12-25T15:00:00", "ns").view(np.int64))
        ev = base_ns + np.arange(5, dtype=np.int64) * 1_000_000_000
        av = ev + 100_000_000
        as_of = int(ev[-1])
        res = hawkes_bayesian_option_flow_fusion(
            ev, [50_000.0] * 5, [1, 1, 1, 1, 1], [10.0] * 5, [0.0] * 5, [0.0] * 5,
            available_at_ns=av, as_of_ns=as_of, pit_policy="STRICT_PIT",
        )
        self.assertEqual(res.status, "PIT_LEAKAGE_REJECTED")
        self.assertFalse(res.pit_result.pit_verified)

    def test_18_hedging_and_distribution_regimes(self) -> None:
        base_ns = int(np.datetime64("2026-12-25T15:10:00", "ns").view(np.int64))
        n = 24
        ev = base_ns + np.arange(n, dtype=np.int64) * 400_000_000
        av = ev + 5_000_000
        as_of = int(av[-1])
        # Hedging: alternating +/- flow, rising IV, falling spot, positive OI build
        dirs_h = [1 if i % 2 == 0 else -1 for i in range(n)]
        res_h = hawkes_bayesian_option_flow_fusion(
            ev, [60_000.0] * n, dirs_h, [120.0] * n, [-0.025] * n, [0.030] * n,
            available_at_ns=av, as_of_ns=as_of, pit_policy="STRICT_PIT",
        )
        self.assertEqual(res_h.map_regime, "HEDGING")

        # Distribution: persistent sell bursts, negative OI delta
        res_d = hawkes_bayesian_option_flow_fusion(
            ev, [60_000.0] * n, [-1] * n, [-140.0] * n, [-0.002] * n, [0.002] * n,
            available_at_ns=av, as_of_ns=as_of, pit_policy="STRICT_PIT",
        )
        self.assertEqual(res_d.map_regime, "DISTRIBUTION")


class TestDirection2VolSurfaceOTCoupling(unittest.TestCase):
    def test_09_mean_and_atm_preserving_skew_tail_deformation(self) -> None:
        spot = 100.0
        rate = 0.0
        t = 0.5
        strikes = np.linspace(55.0, 155.0, 201)

        c_prev = _mixture_lognormal_calls(
            strikes, spot, rate, t,
            weights=np.array([1.0]),
            vols=np.array([0.20]),
            fwd_shifts=np.array([1.0]),
        )

        w1, s1, v1 = 0.18, 0.83, 0.26
        w2 = 1.0 - w1
        s2 = (1.0 - w1 * s1) / w2
        atm_idx = int(np.argmin(np.abs(strikes - spot)))
        target_atm = float(c_prev[atm_idx])

        lo_v, hi_v = 0.05, 0.30
        for _ in range(40):
            mid_v = 0.5 * (lo_v + hi_v)
            c_mid = _mixture_lognormal_calls(
                np.array([spot]), spot, rate, t,
                weights=np.array([w1, w2]), vols=np.array([v1, mid_v]), fwd_shifts=np.array([s1, s2]),
            )[0]
            if c_mid < target_atm:
                lo_v = mid_v
            else:
                hi_v = mid_v
        v2 = 0.5 * (lo_v + hi_v)

        c_curr = _mixture_lognormal_calls(
            strikes, spot, rate, t,
            weights=np.array([w1, w2]), vols=np.array([v1, v2]), fwd_shifts=np.array([s1, s2]),
        )

        res = vol_surface_ot_coupling(strikes, c_prev, c_curr, rate, t, spot, p=2.0, tail_alpha=0.15)
        self.assertEqual(res.status, "OK")
        self.assertTrue(res.valid)
        self.assertLess(abs(res.atm_call_curr - res.atm_call_prev), 0.01)
        self.assertLess(res.lss_identity_error, 1e-10)
        self.assertGreater(res.shape_share, 0.50)
        self.assertLess(res.left_tail_signed_shift, -1.5)
        self.assertGreater(res.w2_distance, 1.0)

    def test_10_butterfly_arbitrage_refusal_and_p_bounds(self) -> None:
        strikes = np.linspace(80.0, 120.0, 41)
        c_valid = _mixture_lognormal_calls(
            strikes, 100.0, 0.02, 0.5,
            weights=np.array([1.0]), vols=np.array([0.22]), fwd_shifts=np.array([1.0]),
        )
        c_bad = c_valid.copy()
        # Small positive bump (+0.15) preserves monotonicity (C[20] < C[19]) while creating
        # pure butterfly arbitrage (negative d2C/dK2 < 0)
        c_bad[20] += 0.15

        d_bad = extract_breeden_litzenberger_density(strikes, c_bad, 0.02, 0.5)
        self.assertFalse(d_bad.valid)
        self.assertEqual(d_bad.status, "ARBITRAGE_VIOLATION")
        self.assertLess(d_bad.min_density, 0.0)

        res = vol_surface_ot_coupling(strikes, c_valid, c_bad, 0.02, 0.5, 100.0)
        self.assertFalse(res.valid)
        self.assertEqual(res.status, "ARBITRAGE_VIOLATION")

        with self.assertRaises(ValueError):
            vol_surface_ot_coupling(strikes, c_valid, c_valid, 0.02, 0.5, 100.0, p=0.5)
        with self.assertRaises(ValueError):
            vol_surface_ot_coupling(strikes, c_valid, c_valid, 0.02, 0.5, 100.0, p=2.5)


class TestDirection3CMIOTNonlinearOrthogonalizer(unittest.TestCase):
    def test_11_zero_lookahead_future_label_perturbation_bit_identical(self) -> None:
        rng = np.random.default_rng(7)
        n = 90
        base_ns = int(np.datetime64("2026-01-01", "ns").view(np.int64))
        day_ns = 86_400_000_000_000
        ev = base_ns + np.arange(n, dtype=np.int64) * day_ns
        av_x = ev + 1_000_000
        av_z = ev + 1_000_000
        lbl_av = ev + 2 * day_ns
        train_cutoff = int(ev[-1]) + 2 * day_ns
        as_of = train_cutoff

        z = rng.normal(size=(n, 3))
        x = 0.6 * z[:, 0] + 0.3 * (z[:, 1] ** 2) + rng.normal(scale=0.5, size=n)
        y1 = x ** 2 + 0.3 * z[:, 0] + rng.normal(scale=0.2, size=n)
        y2 = y1.copy()
        t0 = 60
        future_mask = lbl_av > ev[t0]
        y2[future_mask] += np.where(np.arange(n)[future_mask] % 2 == 0, 1e6, -1e6)

        res1 = cmi_ot_nonlinear_orthogonalizer(
            {"ot_shape": x}, z, y1,
            event_time_ns=ev, available_at_x_ns={"ot_shape": av_x},
            available_at_z_ns=av_z, label_available_at_ns=lbl_av,
            train_cutoff_ns=train_cutoff, as_of_ns=as_of,
            pit_policy="STRICT_PIT", min_warmup=30, n_permutations=30, seed=11,
        )
        res2 = cmi_ot_nonlinear_orthogonalizer(
            {"ot_shape": x}, z, y2,
            event_time_ns=ev, available_at_x_ns={"ot_shape": av_x},
            available_at_z_ns=av_z, label_available_at_ns=lbl_av,
            train_cutoff_ns=train_cutoff, as_of_ns=as_of,
            pit_policy="STRICT_PIT", min_warmup=30, n_permutations=30, seed=11,
        )

        self.assertTrue(np.all(np.isnan(res1.orthogonalized_series["ot_shape"][:30])))
        self.assertEqual(res1.pointwise_status["ot_shape"][0], "WARMUP_INSUFFICIENT_HISTORY")
        np.testing.assert_array_equal(
            res1.orthogonalized_series["ot_shape"][: t0 + 1],
            res2.orthogonalized_series["ot_shape"][: t0 + 1],
        )
        np.testing.assert_array_equal(
            res1.pointwise_cmi_series["ot_shape"][: t0 + 1],
            res2.pointwise_cmi_series["ot_shape"][: t0 + 1],
        )

    def test_12_pure_nonlinear_quadratic_passes_cmi_and_all_five_p0_guards(self) -> None:
        rng = np.random.default_rng(2026)
        n = 150
        base_ns = int(np.datetime64("2026-01-01", "ns").view(np.int64))
        day_ns = 86_400_000_000_000
        ev = base_ns + np.arange(n, dtype=np.int64) * day_ns
        av_z = ev.copy()
        lbl_av = ev.copy()
        tc = int(ev[-1])
        as_of = tc + day_ns

        z = rng.normal(size=(n, 3))
        x_quad = rng.normal(size=n)
        y = (x_quad ** 2) + 0.15 * rng.normal(size=n)
        x_indep = rng.normal(size=n)
        av_x_quad = ev.copy()
        av_x_indep = ev.copy()
        av_x_indep[-40:] = tc + day_ns

        # n_permutations=200 ensures BY-FDR resolution for m=4 (4*H_4/0.05 = 166.7)
        res = cmi_ot_nonlinear_orthogonalizer(
            {"ot_quad": x_quad, "indep_delayed": x_indep},
            z, y,
            event_time_ns=ev,
            available_at_x_ns={"ot_quad": av_x_quad, "indep_delayed": av_x_indep},
            available_at_z_ns=av_z,
            label_available_at_ns=lbl_av,
            train_cutoff_ns=tc,
            as_of_ns=as_of,
            pit_policy="STRICT_PIT",
            min_warmup=35,
            n_permutations=200,
            block_size=8,
            seed=99,
        )

        self.assertEqual(res.status, "OK")
        r_quad = res.candidate_reports["ot_quad"]
        r_indep = res.candidate_reports["indep_delayed"]

        self.assertLess(abs(r_quad.partial_rank_ic), 0.15)
        self.assertTrue(r_quad.exploratory_by_fdr_005_passed)
        self.assertGreater(r_quad.cmi_raw, 0.25)
        self.assertEqual(r_quad.conclusion, "NONLINEAR_INCREMENTAL")

        # P0 Guard #1: z_explains_y_mi computed strictly inside each candidate's PIT-visible slice
        self.assertEqual(r_quad.n_visible, 150)
        self.assertEqual(r_indep.n_visible, 110)
        self.assertNotAlmostEqual(r_quad.z_explains_y_mi, r_indep.z_explains_y_mi, places=6)

        # P0 Guard #3: synergy null explicitly labeled & pooled into joint MT family (2 * 2 = 4)
        self.assertEqual(r_quad.synergy_null_type, "STRONGER_INDEPENDENCE_NULL_SCREENING_TEST")
        self.assertEqual(res.multiple_testing_family_size, 4)

        # P0 Guard #4: default uncalibrated conditional block permutation BLOCKS formal promotion
        self.assertFalse(res.formal_promotion_allowed)
        self.assertEqual(res.formal_gate_status, "BLOCKED_UNCALIBRATED_CONDITIONAL_PERMUTATION")
        self.assertFalse(r_quad.formal_holm_001_passed)

        # P0 Guard #5: non-significant factor is INSUFFICIENT_EVIDENCE, NEVER aliased to noise_factors
        self.assertEqual(r_indep.conclusion, "INSUFFICIENT_EVIDENCE")
        self.assertIn("indep_delayed", res.insufficient_evidence_factors)
        self.assertNotIn("indep_delayed", res.noise_factors)

    def test_13_synthetic_no_pit_blocked_from_formal_promotion(self) -> None:
        rng = np.random.default_rng(5)
        n = 100
        z = rng.normal(size=(n, 2))
        x = rng.normal(size=n)
        y = x ** 2 + 0.1 * rng.normal(size=n)

        res = cmi_ot_nonlinear_orthogonalizer(
            {"quad": x}, z, y,
            pit_policy="SYNTHETIC_NO_PIT_RESEARCH",
            min_warmup=30, n_permutations=40,
            conditional_exchangeability_calibrated=True,
        )
        self.assertFalse(res.pit_result.pit_verified)
        self.assertFalse(res.formal_promotion_allowed)
        self.assertEqual(res.formal_gate_status, "BLOCKED_NO_STRICT_PIT")
        self.assertFalse(res.candidate_reports["quad"].formal_holm_001_passed)

    def test_19_empirical_redundancy_screen_and_disclaimer(self) -> None:
        rng = np.random.default_rng(55)
        n = 140
        z = rng.normal(size=(n, 2))
        y = 1.5 * z[:, 0] + 0.25 * rng.normal(size=n)
        x_red = z[:, 0] + 0.10 * rng.normal(size=n)  # Redundant copy of Z_0
        res = cmi_ot_nonlinear_orthogonalizer(
            {"red_copy": x_red}, z, y,
            pit_policy="SYNTHETIC_NO_PIT_RESEARCH",
            min_warmup=30, n_permutations=60, seed=55,
        )
        rep = res.candidate_reports["red_copy"]
        self.assertEqual(rep.conclusion, "EMPIRICAL_REDUNDANCY_SCREEN")
        self.assertIn("NOT a formal equivalence proof", rep.redundancy_note)
        self.assertIn("red_copy", res.empirical_redundant_factors)


class TestDirection4EVTCopulaRegimeBreak(unittest.TestCase):
    def test_14_synchronized_left_tail_crash_and_exact_bsm_option_stress(self) -> None:
        rng = np.random.default_rng(314)
        n_base = 240
        n_rec = 60
        n = n_base + n_rec

        ra_base = rng.normal(0.0005, 0.012, size=n_base)
        rm_base = rng.normal(0.0004, 0.010, size=n_base)

        # Synchronized heavy left-tail crash contagion in recent 60 days
        common_crash = -rng.pareto(a=2.2, size=n_rec) * 0.035
        ra_rec = common_crash + rng.normal(0.0, 0.004, size=n_rec)
        rm_rec = 0.90 * common_crash + rng.normal(0.0, 0.004, size=n_rec)

        ra = np.concatenate([ra_base, ra_rec])
        rm = np.concatenate([rm_base, rm_rec])

        base_ns = int(np.datetime64("2026-01-01", "ns").view(np.int64))
        day_ns = 86_400_000_000_000
        ev = base_ns + np.arange(n, dtype=np.int64) * day_ns
        av_a = ev + 1_000_000
        av_m = ev + 2_000_000
        as_of = int(np.max(av_m))

        legs = [
            OptionLegSpec(option_type="put", strike=225.0, time_to_expiry=30.0 / 365.0, vol=0.55, quantity=-10.0)
        ]

        res = evt_copula_regime_break(
            ra, rm,
            event_time_ns=ev, available_at_asset_ns=av_a, available_at_market_ns=av_m, as_of_ns=as_of,
            pit_policy="STRICT_PIT", recent_window=n_rec, n_bootstrap=150, block_size=6, seed=42,
            option_spot=250.0, option_rate=0.04, option_legs=legs,
        )

        self.assertIn(res.status, ("OK", "EXPLORATORY_MIN_TAIL_EVENTS"))
        self.assertIn(res.regime_label, ("TAIL_CONTAGION_BREAK", "INFINITE_MOMENT_CRISIS"))
        self.assertGreater(res.lower_tail_copula_lambda, 0.55)
        self.assertGreater(res.copula_block_ci_low, 0.25)
        self.assertGreater(res.copula_bootstrap_valid_rate, 0.80)
        self.assertGreater(res.causal_w2_shift, 0.015)

        self.assertIsNotNone(res.option_stress)
        assert res.option_stress is not None
        self.assertLess(res.option_stress.exact_bsm_pnl, res.option_stress.delta_linear_pnl)
        self.assertGreater(res.option_stress.convexity_underestimation_usd, 1_000.0)
        self.assertGreater(res.option_stress.liquidity_slippage_usd, 0.0)
        self.assertLess(res.option_stress.net_stressed_pnl, res.option_stress.exact_bsm_pnl)

    def test_15_pareto_infinite_moment_risk_no_silent_clipping(self) -> None:
        rng = np.random.default_rng(77)
        xi_true = 0.75
        u = rng.uniform(0.0, 1.0, size=1200)
        losses = ((1.0 - u) ** (-xi_true) - 1.0) * 0.01

        gpd = fit_pot_gpd_strict(losses, threshold_quantile=0.90)
        self.assertEqual(gpd.status, "OK")
        self.assertGreater(gpd.xi, 0.50)
        self.assertIn(gpd.moment_status, ("INFINITE_MOMENT_RISK", "INFINITE_MEAN_AND_VARIANCE_RISK"))

    def test_16_evt_hard_refusal_below_15_and_exploratory_between_15_and_29(self) -> None:
        rng = np.random.default_rng(88)
        small_losses = rng.exponential(scale=0.01, size=80)
        gpd_refuse = fit_pot_gpd_strict(small_losses, threshold_quantile=0.90)
        self.assertEqual(gpd_refuse.status, "REFUSED_INSUFFICIENT_EXCEEDANCES")
        self.assertLess(gpd_refuse.n_exceedances, 15)

        med_losses = rng.exponential(scale=0.01, size=200)
        gpd_warn = fit_pot_gpd_strict(med_losses, threshold_quantile=0.90)
        self.assertEqual(gpd_warn.status, "EXPLORATORY_MIN_TAIL_EVENTS")
        self.assertGreaterEqual(gpd_warn.n_exceedances, 15)
        self.assertLess(gpd_warn.n_exceedances, 30)

    def test_17_evt_dual_asset_independent_pit_rejection(self) -> None:
        rng = np.random.default_rng(9)
        n = 100
        ra = rng.normal(0.0, 0.01, size=n)
        rm = rng.normal(0.0, 0.01, size=n)
        base_ns = int(np.datetime64("2026-01-01", "ns").view(np.int64))
        ev = base_ns + np.arange(n, dtype=np.int64) * 1_000_000_000
        av_a = ev.copy()
        av_m = ev.copy()
        av_m[-1] = ev[-1] + 5_000_000_000
        as_of = int(ev[-1])

        res = evt_copula_regime_break(
            ra, rm,
            event_time_ns=ev, available_at_asset_ns=av_a, available_at_market_ns=av_m, as_of_ns=as_of,
            pit_policy="STRICT_PIT", recent_window=30,
        )
        self.assertEqual(res.status, "PIT_LEAKAGE_REJECTED")
        self.assertFalse(res.pit_result.pit_verified)

    def test_20_finite_and_empty_input_guards(self) -> None:
        with self.assertRaises(ValueError):
            fit_pot_gpd_strict([])
        with self.assertRaises(ValueError):
            fit_pot_gpd_strict([0.01] * 25 + [float("nan")])
        with self.assertRaises(ValueError):
            extract_breeden_litzenberger_density([90, 95, 100, 105, 110], [10, 6, float("inf"), 1, 0.2], 0.02, 0.5)
        with self.assertRaises(ValueError):
            cmi_ot_nonlinear_orthogonalizer({}, np.zeros((40, 2)), np.zeros(40), pit_policy="SYNTHETIC_NO_PIT_RESEARCH")


if __name__ == "__main__":
    unittest.main()
