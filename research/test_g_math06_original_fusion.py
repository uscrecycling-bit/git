"""
Comprehensive Unit, Counterexample, Invariance, PIT & Governance Tests for G-MATH06 V0.1.2.
42 tests: all 32 V0.1/V0.1.1 tests + 10 dedicated V0.1.2 regression tests closing Issue #283 comment 8071070795.
"""

from __future__ import annotations

import hashlib
import math
import unittest

import numpy as np

from research.g_math06_original_fusion import (
    CALIBRATION_STATUS,
    MODULE_ID,
    MODULE_VERSION,
    PRODUCTION_WEIGHT,
    RESEARCH_ONLY,
    SYNTHETIC_VALIDATION_ONLY,
    ConditionalCalibrationEvidence,
    OptionLegSpec,
    _to_ns_int64,
    benjamini_yekutieli_adjust,
    bsm_price_and_greeks,
    circular_block_permutation_indices,
    cmi_ot_nonlinear_orthogonalizer,
    evt_copula_regime_break,
    exact_1d_wasserstein_discrete,
    extract_breeden_litzenberger_density,
    fit_pot_gpd_strict,
    hawkes_bayesian_option_flow_fusion,
    holm_bonferroni_adjust,
    validate_pit_streams,
    vol_surface_ot_coupling,
)

_VALID_SHA = hashlib.sha256(b"g-math06-v0.1.2-calibration-binding").hexdigest()


def _mixture_lognormal_calls(
    strikes: np.ndarray,
    spot: float,
    rate: float,
    t: float,
    weights: np.ndarray,
    vols: np.ndarray,
    fwd_shifts: np.ndarray,
) -> np.ndarray:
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
        self.assertEqual(MODULE_VERSION, "0.1.2")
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
                n_obs=3, pit_policy="STRICT_PIT",
                event_time=np.array([1, 2, 3], dtype=np.int64),
                available_streams={"av": None}, as_of=3,
            )
        with self.assertRaises(ValueError):
            validate_pit_streams(
                n_obs=3, pit_policy="SYNTHETIC_NO_PIT_RESEARCH",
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

    def test_21_overflow_uint64_datetime64_and_scalar_mismatch_guards(self) -> None:
        u64_overflow = np.array([np.uint64(np.iinfo(np.int64).max) + np.uint64(1)], dtype=np.uint64)
        with self.assertRaises(ValueError):
            _to_ns_int64(u64_overflow, "u64_bad")
        with self.assertRaises(ValueError):
            _to_ns_int64(np.array([np.datetime64("2500-01-01", "D")]), "dt_overflow")
        with self.assertRaises(ValueError):
            _to_ns_int64(np.array([np.datetime64("1500-01-01", "D")]), "dt_underflow")
        with self.assertRaises(ValueError):
            _to_ns_int64(np.array([1, 2], dtype=np.int64), "as_of", allow_scalar=True)
        with self.assertRaises(ValueError):
            _to_ns_int64(12345, "event_time", allow_scalar=False)

    def test_22_future_label_filtering_contract_as_of_vs_train_cutoff(self) -> None:
        ev = np.array([10, 20, 30, 40], dtype=np.int64)
        av = ev.copy()
        lbl = np.array([15, 25, 35, 55], dtype=np.int64)
        res_strict = validate_pit_streams(
            n_obs=4, pit_policy="STRICT_PIT", event_time=ev,
            available_streams={"av": av}, as_of=50,
            label_available_at=lbl, train_cutoff=30, reject_labels_after_as_of=True,
        )
        self.assertFalse(res_strict.pit_verified)
        self.assertEqual(res_strict.n_labels_after_as_of, 1)
        self.assertEqual(res_strict.n_labels_after_train_cutoff, 2)

        res_ok = validate_pit_streams(
            n_obs=4, pit_policy="STRICT_PIT", event_time=ev,
            available_streams={"av": av}, as_of=60,
            label_available_at=lbl, train_cutoff=30, reject_labels_after_as_of=True,
        )
        self.assertTrue(res_ok.pit_verified)
        self.assertEqual(res_ok.n_labels_after_as_of, 0)
        self.assertEqual(res_ok.n_labels_after_train_cutoff, 2)

    def test_34_extreme_datetime_year_overflow_int64_diff_and_mixed_bool_rejection(self) -> None:
        # 1. Extreme datetime64[Y] that would overflow datetime64[s] if converted naively
        huge_dt = np.array([np.datetime64("999999999999", "Y")])
        with self.assertRaises(ValueError):
            _to_ns_int64(huge_dt, "huge_year")

        # 2. Extreme int64 pair [-2**62, +2**62]: np.diff would overflow int64 (2**63 wraps negative!),
        #    direct comparison ev[1:] < ev[:-1] handles it cleanly!
        ev_wide = np.array([-(1 << 62), (1 << 62)], dtype=np.int64)
        res_wide = validate_pit_streams(
            n_obs=2, pit_policy="STRICT_PIT", event_time=ev_wide,
            available_streams={"av": ev_wide}, as_of=int(1 << 62),
            require_monotonic_event_time=True,
        )
        self.assertTrue(res_wide.pit_verified)

        # 3. Mixed booleans inside Python lists or object arrays must be rejected everywhere
        with self.assertRaises(ValueError):
            fit_pot_gpd_strict([True, 0.01] * 15)
        with self.assertRaises(ValueError):
            _to_ns_int64(np.array([True, 2], dtype=object), "mixed_bool_obj")
        with self.assertRaises(ValueError):
            _to_ns_int64([False, 100], "mixed_bool_list")


class TestDirection1HawkesBayesianOptionFlow(unittest.TestCase):
    def test_06_stealth_order_splitting_beats_naive_signed_volume(self) -> None:
        base_ns = int(np.datetime64("2026-12-25T14:30:00", "ns").view(np.int64))
        times: list[int] = [base_ns]
        notional: list[float] = [560_000.0]
        direction: list[int] = [-1]
        oi_delta: list[float] = [-20.0]
        spot_ret: list[float] = [-0.001]
        iv_chg: list[float] = [0.001]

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
            available_at_ns=av, oi_available_at_ns=av, iv_available_at_ns=av, spot_available_at_ns=av,
            as_of_ns=as_of, pit_policy="STRICT_PIT",
        )
        self.assertEqual(res.status, "OK")
        self.assertTrue(res.pit_result.pit_verified)
        self.assertEqual(res.likelihood_type, "EXACT_NORMALIZED_GAUSSIAN_OBSERVATION_LIKELIHOOD")
        self.assertEqual(res.posterior_type, "FIXED_PARAM_HMM_UNCALIBRATED_POSTERIOR")
        self.assertLess(res.naive_signed_volume_ratio, 0.0)
        self.assertEqual(res.map_regime, "STEALTH_ACCUMULATION")
        self.assertGreater(res.regime_posteriors["STEALTH_ACCUMULATION"], 0.85)
        self.assertLess(res.normalized_entropy, 0.50)

    def test_07_simultaneous_timestamp_permutation_invariance_and_intensity_separation(self) -> None:
        base_ns = int(np.datetime64("2026-12-25T15:00:00", "ns").view(np.int64))
        ev = np.array(
            [base_ns, base_ns, base_ns, base_ns + 500_000_000, base_ns + 500_000_000, base_ns + 4_000_000_000, base_ns + 4_000_000_000],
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
            available_at_ns=av, oi_available_at_ns=av, iv_available_at_ns=av, spot_available_at_ns=av,
            as_of_ns=as_of, pit_policy="STRICT_PIT",
        )
        perm = np.array([2, 0, 1, 4, 3, 6, 5])
        res2 = hawkes_bayesian_option_flow_fusion(
            ev[perm], notional[perm], direction[perm], oi_d[perm], sp_r[perm], iv_c[perm],
            available_at_ns=av[perm], oi_available_at_ns=av[perm], iv_available_at_ns=av[perm], spot_available_at_ns=av[perm],
            as_of_ns=as_of, pit_policy="STRICT_PIT",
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
            available_at_ns=av, oi_available_at_ns=av, iv_available_at_ns=av, spot_available_at_ns=av,
            as_of_ns=as_of, pit_policy="STRICT_PIT",
        )
        self.assertEqual(res.status, "PIT_LEAKAGE_REJECTED")
        self.assertFalse(res.pit_result.pit_verified)

    def test_18_hedging_and_distribution_regimes(self) -> None:
        base_ns = int(np.datetime64("2026-12-25T15:10:00", "ns").view(np.int64))
        n = 24
        ev = base_ns + np.arange(n, dtype=np.int64) * 400_000_000
        av = ev + 5_000_000
        as_of = int(av[-1])
        dirs_h = [1 if i % 2 == 0 else -1 for i in range(n)]
        res_h = hawkes_bayesian_option_flow_fusion(
            ev, [60_000.0] * n, dirs_h, [120.0] * n, [-0.025] * n, [0.030] * n,
            available_at_ns=av, oi_available_at_ns=av, iv_available_at_ns=av, spot_available_at_ns=av,
            as_of_ns=as_of, pit_policy="STRICT_PIT",
        )
        self.assertEqual(res_h.map_regime, "HEDGING")

        res_d = hawkes_bayesian_option_flow_fusion(
            ev, [60_000.0] * n, [-1] * n, [-140.0] * n, [-0.002] * n, [0.002] * n,
            available_at_ns=av, oi_available_at_ns=av, iv_available_at_ns=av, spot_available_at_ns=av,
            as_of_ns=as_of, pit_policy="STRICT_PIT",
        )
        self.assertEqual(res_d.map_regime, "DISTRIBUTION")

    def test_23_dir1_cross_excitation_dominant_unknown_bounds_and_explosive_hawkes(self) -> None:
        base_ns = int(np.datetime64("2026-12-25T15:20:00", "ns").view(np.int64))
        ev = base_ns + np.arange(6, dtype=np.int64) * 500_000_000
        av = ev + 1_000_000
        as_of = int(av[-1])
        res_cross = hawkes_bayesian_option_flow_fusion(
            ev, [80_000.0] * 6, [1, 0, 0, -1, 0, 1], [10.0] * 6, [0.0] * 6, [0.0] * 6,
            available_at_ns=av, oi_available_at_ns=av, iv_available_at_ns=av, spot_available_at_ns=av,
            as_of_ns=as_of, pit_policy="STRICT_PIT", alpha_self=0.10, alpha_cross=0.60, beta=0.95,
        )
        self.assertLess(res_cross.lower_hawkes_imbalance, res_cross.upper_hawkes_imbalance)
        self.assertLess(res_cross.lower_time_avg_intensity_plus, res_cross.upper_time_avg_intensity_plus)
        self.assertEqual(res_cross.stationarity_status, "STATIONARY_SUBCRITICAL")
        self.assertIsNotNone(res_cross.stationary_intensity_plus)

        res_exp = hawkes_bayesian_option_flow_fusion(
            ev, [150_000.0] * 6, [1, 1, 1, 1, 1, 1], [10.0] * 6, [0.0] * 6, [0.0] * 6,
            available_at_ns=av, oi_available_at_ns=av, iv_available_at_ns=av, spot_available_at_ns=av,
            as_of_ns=as_of, pit_policy="STRICT_PIT", alpha_self=0.90, alpha_cross=0.50, beta=0.50,
        )
        self.assertGreaterEqual(res_exp.branching_spectral_radius, 1.0)
        self.assertEqual(res_exp.stationarity_status, "NON_STATIONARY_EXPLOSIVE_HAWKES_WARNING")
        self.assertIsNone(res_exp.stationary_intensity_plus)

    def test_24_dir1_separate_oi_iv_spot_pit_validation(self) -> None:
        base_ns = int(np.datetime64("2026-12-25T15:30:00", "ns").view(np.int64))
        ev = base_ns + np.arange(5, dtype=np.int64) * 1_000_000_000
        av_flow = ev + 1_000_000
        av_oi_leak = ev + 1_000_000
        av_oi_leak[-1] = ev[-1] + 5_000_000_000
        as_of = int(av_flow[-1])

        res = hawkes_bayesian_option_flow_fusion(
            ev, [50_000.0] * 5, [1, 1, 1, 1, 1], [10.0] * 5, [0.0] * 5, [0.0] * 5,
            available_at_ns=av_flow, oi_available_at_ns=av_oi_leak,
            iv_available_at_ns=av_flow, spot_available_at_ns=av_flow,
            as_of_ns=as_of, pit_policy="STRICT_PIT",
        )
        self.assertEqual(res.status, "PIT_LEAKAGE_REJECTED")
        self.assertTrue(any("oi_available_at_ns" in r for r in res.pit_result.violation_reasons))

    def test_33_dir1_strict_pit_rejects_missing_oi_iv_spot_streams(self) -> None:
        base_ns = int(np.datetime64("2026-12-25T15:35:00", "ns").view(np.int64))
        ev = base_ns + np.arange(5, dtype=np.int64) * 1_000_000_000
        av = ev + 1_000_000
        as_of = int(av[-1])
        # Missing oi/iv/spot under STRICT_PIT must raise ValueError (NO silent fallback!)
        with self.assertRaises(ValueError) as ctx:
            hawkes_bayesian_option_flow_fusion(
                ev, [50_000.0] * 5, [1, 1, 1, 1, 1], [10.0] * 5, [0.0] * 5, [0.0] * 5,
                available_at_ns=av, as_of_ns=as_of, pit_policy="STRICT_PIT",
            )
        self.assertIn("PIT_MISSING_STREAM_TIMESTAMP", str(ctx.exception))


class TestDirection2VolSurfaceOTCoupling(unittest.TestCase):
    def test_09_mean_and_atm_preserving_skew_tail_deformation(self) -> None:
        spot, rate, t = 100.0, 0.0, 0.5
        strikes = np.linspace(55.0, 155.0, 201)
        c_prev = _mixture_lognormal_calls(
            strikes, spot, rate, t, np.array([1.0]), np.array([0.20]), np.array([1.0])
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
                np.array([spot]), spot, rate, t, np.array([w1, w2]), np.array([v1, mid_v]), np.array([s1, s2])
            )[0]
            if c_mid < target_atm:
                lo_v = mid_v
            else:
                hi_v = mid_v
        c_curr = _mixture_lognormal_calls(
            strikes, spot, rate, t, np.array([w1, w2]), np.array([v1, 0.5 * (lo_v + hi_v)]), np.array([s1, s2])
        )

        res = vol_surface_ot_coupling(strikes, c_prev, c_curr, rate, t, spot, p=2.0, tail_alpha=0.15)
        self.assertEqual(res.status, "OK")
        self.assertTrue(res.valid)
        self.assertIn(res.integration_method, ("EXACT_CDF_BREAKPOINT_INTEGRATION", "EXACT_UP_TO_MACHINE_EPS"))
        self.assertLess(abs(res.atm_call_curr - res.atm_call_prev), 0.01)
        self.assertLess(res.lss_identity_error, 1e-12)
        self.assertGreater(res.shape_share, 0.50)
        self.assertLess(res.left_tail_signed_shift, -1.5)
        self.assertTrue(res.density_prev.forward_mean_gate_passed)

    def test_10_butterfly_arbitrage_refusal_and_p_bounds(self) -> None:
        strikes = np.linspace(80.0, 120.0, 41)
        c_valid = _mixture_lognormal_calls(
            strikes, 100.0, 0.02, 0.5, np.array([1.0]), np.array([0.22]), np.array([1.0])
        )
        c_bad = c_valid.copy()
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

    def test_25_dir2_call_spread_slope_arbitrage_and_martingale_check(self) -> None:
        strikes = np.array([90.0, 95.0, 100.0, 105.0, 110.0])
        c_slope_bad = np.array([10.0, 4.0, 2.0, 1.0, 0.4])
        d_slope = extract_breeden_litzenberger_density(strikes, c_slope_bad, 0.02, 0.5, spot=100.0)
        self.assertFalse(d_slope.valid)
        self.assertEqual(d_slope.status, "ARBITRAGE_VIOLATION")

    def test_26_dir2_exact_cdf_breakpoint_ot_closed_form(self) -> None:
        ot = exact_1d_wasserstein_discrete(
            np.array([0.0, 2.0]), np.array([0.5, 0.5]),
            np.array([1.0, 5.0]), np.array([0.5, 0.5]),
            p=2.0, tail_alpha=0.25,
        )
        self.assertAlmostEqual(ot["w1"], 2.0, places=14)
        self.assertAlmostEqual(ot["w2"], math.sqrt(5.0), places=14)
        self.assertLess(ot["lss_err"], 1e-14)
        self.assertEqual(ot["dropped_mass_sum"], 0.0)
        self.assertEqual(ot["exactness_label"], "EXACT_CDF_BREAKPOINT_INTEGRATION")

    def test_35_exact_ot_input_validation_and_dropped_mass_label(self) -> None:
        with self.assertRaises(ValueError):
            exact_1d_wasserstein_discrete([0.0, 1.0], [-0.1, 1.1], [0.0, 1.0], [0.5, 0.5])
        with self.assertRaises(ValueError):
            exact_1d_wasserstein_discrete([0.0, 1.0], [0.0, 0.0], [0.0, 1.0], [0.5, 0.5])
        with self.assertRaises(ValueError):
            exact_1d_wasserstein_discrete([0.0, 1.0], [0.5], [0.0, 1.0], [0.5, 0.5])
        with self.assertRaises(ValueError):
            exact_1d_wasserstein_discrete([0.0, 1.0], [0.5, 0.5], [0.0, 1.0], [0.5, 0.5], tail_alpha=0.6)

    def test_36_dir2_call_no_arb_bounds_forward_mean_gate_and_conditional_density_label(self) -> None:
        strikes = np.linspace(80.0, 120.0, 41)
        c_valid = _mixture_lognormal_calls(
            strikes, 100.0, 0.02, 0.5, np.array([1.0]), np.array([0.22]), np.array([1.0])
        )
        # 1. Call below intrinsic bound -> ARBITRAGE_VIOLATION
        c_low = c_valid.copy()
        c_low[0] = 5.0  # Intrinsic at K=80 is ~20.8!
        d_low = extract_breeden_litzenberger_density(strikes, c_low, 0.02, 0.5, spot=100.0)
        self.assertEqual(d_low.status, "ARBITRAGE_VIOLATION")
        self.assertIn("lower_bound", d_low.violation_reason or "")

        # 2. Call above spot upper bound -> ARBITRAGE_VIOLATION
        c_high = c_valid.copy()
        c_high[0] = 105.0
        d_high = extract_breeden_litzenberger_density(strikes, c_high, 0.02, 0.5, spot=100.0)
        self.assertEqual(d_high.status, "ARBITRAGE_VIOLATION")
        self.assertIn("upper_bound", d_high.violation_reason or "")

        # 3. Truncated grid carries TRUNCATED_GRID_CONDITIONAL_DENSITY label & tight forward gate fails
        d_trunc = extract_breeden_litzenberger_density(
            strikes, c_valid, 0.02, 0.5, spot=100.0, max_forward_mean_rel_error=1e-6
        )
        self.assertEqual(d_trunc.density_scope_label, "TRUNCATED_GRID_CONDITIONAL_DENSITY")
        self.assertFalse(d_trunc.forward_mean_gate_passed)
        self.assertEqual(d_trunc.status, "FORWARD_MARTINGALE_GATE_FAILED")
        self.assertFalse(d_trunc.valid)


class TestDirection3CMIOTNonlinearOrthogonalizer(unittest.TestCase):
    def test_11_zero_lookahead_future_label_perturbation_bit_identical(self) -> None:
        rng = np.random.default_rng(7)
        n = 90
        base_ns = int(np.datetime64("2026-01-01", "ns").view(np.int64))
        day_ns = 86_400_000_000_000
        ev = base_ns + np.arange(n, dtype=np.int64) * day_ns
        lbl_av = ev + 2 * day_ns
        tc = int(ev[-1]) + 2 * day_ns
        z = rng.normal(size=(n, 3))
        x = 0.6 * z[:, 0] + 0.3 * (z[:, 1] ** 2) + rng.normal(scale=0.5, size=n)
        y1 = x ** 2 + 0.3 * z[:, 0] + rng.normal(scale=0.2, size=n)
        y2 = y1.copy()
        t0 = 60
        future_mask = lbl_av > ev[t0]
        y2[future_mask] += np.where(np.arange(n)[future_mask] % 2 == 0, 1e6, -1e6)

        res1 = cmi_ot_nonlinear_orthogonalizer(
            {"ot_shape": x}, z, y1, event_time_ns=ev, available_at_x_ns={"ot_shape": ev},
            available_at_z_ns=ev, label_available_at_ns=lbl_av, train_cutoff_ns=tc, as_of_ns=tc,
            pit_policy="STRICT_PIT", min_warmup=30, n_permutations=30, seed=11,
        )
        res2 = cmi_ot_nonlinear_orthogonalizer(
            {"ot_shape": x}, z, y2, event_time_ns=ev, available_at_x_ns={"ot_shape": ev},
            available_at_z_ns=ev, label_available_at_ns=lbl_av, train_cutoff_ns=tc, as_of_ns=tc,
            pit_policy="STRICT_PIT", min_warmup=30, n_permutations=30, seed=11,
        )
        self.assertTrue(np.all(np.isnan(res1.orthogonalized_series["ot_shape"][:30])))
        np.testing.assert_array_equal(res1.orthogonalized_series["ot_shape"][: t0 + 1], res2.orthogonalized_series["ot_shape"][: t0 + 1])
        np.testing.assert_array_equal(res1.pointwise_cmi_series["ot_shape"][: t0 + 1], res2.pointwise_cmi_series["ot_shape"][: t0 + 1])

    def test_12_pure_nonlinear_quadratic_passes_cmi_and_all_five_p0_guards(self) -> None:
        rng = np.random.default_rng(2026)
        n = 150
        base_ns = int(np.datetime64("2026-01-01", "ns").view(np.int64))
        day_ns = 86_400_000_000_000
        ev = base_ns + np.arange(n, dtype=np.int64) * day_ns
        tc = int(ev[-1])
        as_of = tc + day_ns

        z = rng.normal(size=(n, 3))
        x_quad = rng.normal(size=n)
        y = (x_quad ** 2) + 0.15 * rng.normal(size=n)
        x_indep = rng.normal(size=n)
        av_x_indep = ev.copy()
        av_x_indep[-40:] = tc + day_ns

        res = cmi_ot_nonlinear_orthogonalizer(
            {"ot_quad": x_quad, "indep_delayed": x_indep}, z, y,
            event_time_ns=ev, available_at_x_ns={"ot_quad": ev, "indep_delayed": av_x_indep},
            available_at_z_ns=ev, label_available_at_ns=ev, train_cutoff_ns=tc, as_of_ns=as_of,
            pit_policy="STRICT_PIT", min_warmup=35, n_permutations=200, block_size=8, seed=99,
        )
        r_quad = res.candidate_reports["ot_quad"]
        r_indep = res.candidate_reports["indep_delayed"]
        self.assertTrue(r_quad.exploratory_by_fdr_005_passed)
        self.assertEqual(r_quad.conclusion, "NONLINEAR_INCREMENTAL")
        self.assertNotAlmostEqual(r_quad.z_explains_y_mi, r_indep.z_explains_y_mi, places=6)
        self.assertFalse(res.formal_gate_eligible)
        self.assertEqual(r_indep.conclusion, "INSUFFICIENT_EVIDENCE")
        self.assertNotIn("indep_delayed", res.noise_factors)

    def test_13_synthetic_no_pit_blocked_from_formal_promotion(self) -> None:
        rng = np.random.default_rng(5)
        n = 100
        cal = ConditionalCalibrationEvidence("EXACT_CRT_ORACLE", 0.009, 2500, True, _VALID_SHA)
        res = cmi_ot_nonlinear_orthogonalizer(
            {"quad": rng.normal(size=n)}, rng.normal(size=(n, 2)), rng.normal(size=n),
            pit_policy="SYNTHETIC_NO_PIT_RESEARCH", min_warmup=30, n_permutations=40,
            calibration_evidence=cal,
        )
        self.assertFalse(res.formal_gate_eligible)
        self.assertEqual(res.formal_gate_status, "BLOCKED_NO_STRICT_PIT")

    def test_19_empirical_redundancy_screen_and_disclaimer(self) -> None:
        rng = np.random.default_rng(55)
        n = 140
        z = rng.normal(size=(n, 2))
        y = 1.5 * z[:, 0] + 0.25 * rng.normal(size=n)
        x_red = z[:, 0] + 0.10 * rng.normal(size=n)
        res = cmi_ot_nonlinear_orthogonalizer(
            {"red_copy": x_red}, z, y, pit_policy="SYNTHETIC_NO_PIT_RESEARCH",
            min_warmup=30, n_permutations=60, seed=55,
        )
        self.assertEqual(res.candidate_reports["red_copy"].conclusion, "EMPIRICAL_REDUNDANCY_SCREEN")
        self.assertIn("NOT a formal equivalence proof", res.candidate_reports["red_copy"].redundancy_note)

    def test_27_dir3_current_timestamp_feature_not_yet_available_at_t(self) -> None:
        rng = np.random.default_rng(17)
        n = 60
        base_ns = int(np.datetime64("2026-01-01", "ns").view(np.int64))
        day_ns = 86_400_000_000_000
        ev = base_ns + np.arange(n, dtype=np.int64) * day_ns
        av_x = ev.copy()
        av_x[45] = ev[45] + 3 * day_ns
        res = cmi_ot_nonlinear_orthogonalizer(
            {"delayed": rng.normal(size=n)}, rng.normal(size=(n, 2)), rng.normal(size=n),
            event_time_ns=ev, available_at_x_ns={"delayed": av_x},
            available_at_z_ns=ev, label_available_at_ns=ev,
            train_cutoff_ns=int(ev[-1]), as_of_ns=int(ev[-1]) + 5 * day_ns,
            pit_policy="STRICT_PIT", min_warmup=25, n_permutations=25,
        )
        self.assertTrue(math.isnan(float(res.orthogonalized_series["delayed"][45])))
        self.assertEqual(res.pointwise_status["delayed"][45], "CURRENT_FEATURE_NOT_YET_AVAILABLE_AT_T")

    def test_28_dir3_same_variable_interaction_information_and_aligned_pointwise_cmi(self) -> None:
        rng = np.random.default_rng(28)
        n = 80
        z = rng.normal(size=(n, 2))
        x = rng.normal(size=n)
        y = x ** 2 + 0.2 * rng.normal(size=n)
        res = cmi_ot_nonlinear_orthogonalizer(
            {"sig": x}, z, y, pit_policy="SYNTHETIC_NO_PIT_RESEARCH",
            cmi_variable_mode="ORTHOGONALIZED_RESIDUAL", min_warmup=30, n_permutations=30, seed=28,
        )
        rep = res.candidate_reports["sig"]
        self.assertAlmostEqual(rep.interaction_info, rep.cmi_raw - rep.mi_xy_same_var, places=14)

    def test_29_dir3_real_ot_distribution_pairs_inside_orthogonalizer(self) -> None:
        rng = np.random.default_rng(29)
        n = 110
        z = rng.normal(size=(n, 2))
        true_shifts = rng.normal(size=n)
        prev_list, curr_list = [], []
        for t_i in range(n):
            base_s = np.linspace(-2.0, 2.0, 25)
            deform = base_s.copy()
            deform[:6] -= abs(true_shifts[t_i]) * 1.5
            deform[-6:] -= abs(true_shifts[t_i]) * 0.3
            prev_list.append(base_s)
            curr_list.append(deform)
        y = (true_shifts ** 2) + 0.1 * rng.normal(size=n)
        res = cmi_ot_nonlinear_orthogonalizer(
            None, z, y, ot_distribution_pairs={"live_ot_shape": (prev_list, curr_list)},
            pit_policy="SYNTHETIC_NO_PIT_RESEARCH", min_warmup=30, n_permutations=80, block_size=6, seed=29,
        )
        self.assertIn("live_ot_shape", res.ot_computed_candidates)
        self.assertTrue(res.candidate_reports["live_ot_shape"].exploratory_by_fdr_005_passed)

    def test_30_dir3_structured_calibration_evidence_and_per_candidate_formal_admission(self) -> None:
        rng = np.random.default_rng(30)
        n = 140
        base_ns = int(np.datetime64("2026-01-01", "ns").view(np.int64))
        day_ns = 86_400_000_000_000
        ev = base_ns + np.arange(n, dtype=np.int64) * day_ns
        z = rng.normal(size=(n, 2))
        x_sig = rng.normal(size=n)
        x_null = rng.normal(size=n)
        y = (x_sig ** 2) + 0.1 * rng.normal(size=n)

        cal_ok = ConditionalCalibrationEvidence("EXACT_CRT_ORACLE", 0.0095, 2500, True, _VALID_SHA)
        res = cmi_ot_nonlinear_orthogonalizer(
            {"sig": x_sig, "null": x_null}, z, y,
            event_time_ns=ev, available_at_x_ns={"sig": ev, "null": ev},
            available_at_z_ns=ev, label_available_at_ns=ev,
            train_cutoff_ns=int(ev[-1]), as_of_ns=int(ev[-1]),
            pit_policy="STRICT_PIT", min_warmup=30, n_permutations=420, block_size=6, seed=30,
            calibration_evidence=cal_ok,
        )
        self.assertTrue(res.formal_gate_eligible)
        self.assertTrue(res.candidate_reports["sig"].candidate_formal_holm_001_passed)
        self.assertFalse(res.candidate_reports["null"].candidate_formal_holm_001_passed)
        self.assertEqual(res.formal_admitted_factors, ("sig",))

    def test_37_dir3_calibration_evidence_allowlist_sha256_and_2000_trials_gate(self) -> None:
        with self.assertRaises(ValueError):
            ConditionalCalibrationEvidence("ARBITRARY_CUSTOM_METHOD", 0.009, 2500, True, _VALID_SHA)
        with self.assertRaises(ValueError):
            ConditionalCalibrationEvidence("EXACT_CRT_ORACLE", 0.009, 2500, True, "not-a-sha256")

        # 500 trials is insufficient (< 2000) -> blocks formal admission!
        cal_500 = ConditionalCalibrationEvidence("EXACT_CRT_ORACLE", 0.009, 500, True, _VALID_SHA)
        rng = np.random.default_rng(37)
        n = 60
        ev = np.arange(1, n + 1, dtype=np.int64) * 1_000_000_000
        res = cmi_ot_nonlinear_orthogonalizer(
            {"c1": rng.normal(size=n)}, rng.normal(size=(n, 2)), rng.normal(size=n),
            event_time_ns=ev, available_at_x_ns={"c1": ev}, available_at_z_ns=ev,
            label_available_at_ns=ev, train_cutoff_ns=int(ev[-1]), as_of_ns=int(ev[-1]),
            pit_policy="STRICT_PIT", min_warmup=25, n_permutations=250, calibration_evidence=cal_500,
        )
        self.assertFalse(res.formal_gate_eligible)
        self.assertEqual(res.formal_gate_status, "BLOCKED_INSUFFICIENT_CALIBRATION_TRIALS")

    def test_38_dir3_permutation_resolution_insufficient_for_holm_001_gate(self) -> None:
        cal_ok = ConditionalCalibrationEvidence("EXACT_CRT_ORACLE", 0.009, 2500, True, _VALID_SHA)
        rng = np.random.default_rng(38)
        n = 60
        ev = np.arange(1, n + 1, dtype=np.int64) * 1_000_000_000
        # 1 candidate -> M=2 -> needs n_perm >= 199 for Holm 0.01; n_permutations=100 must BLOCK!
        res = cmi_ot_nonlinear_orthogonalizer(
            {"c1": rng.normal(size=n)}, rng.normal(size=(n, 2)), rng.normal(size=n),
            event_time_ns=ev, available_at_x_ns={"c1": ev}, available_at_z_ns=ev,
            label_available_at_ns=ev, train_cutoff_ns=int(ev[-1]), as_of_ns=int(ev[-1]),
            pit_policy="STRICT_PIT", min_warmup=25, n_permutations=100, calibration_evidence=cal_ok,
        )
        self.assertEqual(res.min_permutations_for_holm_001, 199)
        self.assertFalse(res.formal_gate_eligible)
        self.assertEqual(res.formal_gate_status, "PERMUTATION_RESOLUTION_INSUFFICIENT_FOR_HOLM_001")

    def test_39_dir3_ot_distribution_pairs_requires_ot_pair_available_at_ns_under_strict_pit(self) -> None:
        rng = np.random.default_rng(39)
        n = 50
        ev = np.arange(1, n + 1, dtype=np.int64) * 1_000_000_000
        pl = [np.linspace(-1.0, 1.0, 10) for _ in range(n)]
        cl = [np.linspace(-1.2, 1.0, 10) for _ in range(n)]
        with self.assertRaises(ValueError) as ctx:
            cmi_ot_nonlinear_orthogonalizer(
                None, rng.normal(size=(n, 2)), rng.normal(size=n),
                ot_distribution_pairs={"ot1": (pl, cl)},
                event_time_ns=ev, available_at_z_ns=ev, label_available_at_ns=ev,
                train_cutoff_ns=int(ev[-1]), as_of_ns=int(ev[-1]),
                pit_policy="STRICT_PIT", min_warmup=20, n_permutations=25,
            )
        self.assertIn("ot_pair_available_at_ns", str(ctx.exception))

        res_ok = cmi_ot_nonlinear_orthogonalizer(
            None, rng.normal(size=(n, 2)), rng.normal(size=n),
            ot_distribution_pairs={"ot1": (pl, cl)},
            ot_pair_available_at_ns={"ot1": ev},
            event_time_ns=ev, available_at_z_ns=ev, label_available_at_ns=ev,
            train_cutoff_ns=int(ev[-1]), as_of_ns=int(ev[-1]),
            pit_policy="STRICT_PIT", min_warmup=20, n_permutations=25,
        )
        self.assertEqual(res_ok.status, "OK")
        self.assertTrue(res_ok.pit_result.pit_verified)


class TestDirection4EVTCopulaRegimeBreak(unittest.TestCase):
    def test_14_synchronized_left_tail_crash_and_exact_bsm_option_stress(self) -> None:
        rng = np.random.default_rng(314)
        n_base, n_rec = 240, 60
        n = n_base + n_rec
        ra_base = rng.normal(0.0005, 0.012, size=n_base)
        rm_base = rng.normal(0.0004, 0.010, size=n_base)
        common_crash = -rng.pareto(a=2.2, size=n_rec) * 0.035
        ra = np.concatenate([ra_base, common_crash + rng.normal(0.0, 0.004, size=n_rec)])
        rm = np.concatenate([rm_base, 0.90 * common_crash + rng.normal(0.0, 0.004, size=n_rec)])

        base_ns = int(np.datetime64("2026-01-01", "ns").view(np.int64))
        day_ns = 86_400_000_000_000
        ev = base_ns + np.arange(n, dtype=np.int64) * day_ns
        legs = [OptionLegSpec("put", 225.0, 30.0 / 365.0, 0.55, -10.0)]

        res = evt_copula_regime_break(
            ra, rm, event_time_ns=ev, available_at_asset_ns=ev + 1_000_000, available_at_market_ns=ev + 2_000_000,
            as_of_ns=int(ev[-1] + 2_000_000), pit_policy="STRICT_PIT",
            recent_window=n_rec, n_bootstrap=150, block_size=6, seed=42,
            option_spot=250.0, option_rate=0.04, option_legs=legs,
        )
        self.assertIn(res.status, ("OK", "EXPLORATORY_MIN_TAIL_EVENTS"))
        self.assertIn(res.regime_label, ("TAIL_CONTAGION_BREAK", "INFINITE_MOMENT_CRISIS"))
        self.assertIsNotNone(res.extreme_tail_crash_stress)
        assert res.option_stress is not None and res.extreme_tail_crash_stress is not None
        self.assertLess(res.extreme_tail_crash_stress.net_stressed_pnl, res.option_stress.net_stressed_pnl)

    def test_15_pareto_infinite_moment_risk_no_silent_clipping(self) -> None:
        rng = np.random.default_rng(77)
        u = rng.uniform(0.0, 1.0, size=1200)
        gpd = fit_pot_gpd_strict(((1.0 - u) ** (-0.75) - 1.0) * 0.01, threshold_quantile=0.90)
        self.assertEqual(gpd.status, "OK")
        self.assertTrue(gpd.optimizer_converged)
        self.assertGreater(gpd.xi, 0.50)

    def test_16_evt_hard_refusal_below_15_and_exploratory_between_15_and_29(self) -> None:
        rng = np.random.default_rng(88)
        self.assertEqual(fit_pot_gpd_strict(rng.exponential(0.01, 80), 0.90).status, "REFUSED_INSUFFICIENT_EXCEEDANCES")
        self.assertEqual(fit_pot_gpd_strict(rng.exponential(0.01, 200), 0.90).status, "EXPLORATORY_MIN_TAIL_EVENTS")

    def test_17_evt_dual_asset_independent_pit_rejection(self) -> None:
        rng = np.random.default_rng(9)
        n = 100
        ev = np.arange(1, n + 1, dtype=np.int64) * 1_000_000_000
        av_m = ev.copy()
        av_m[-1] = ev[-1] + 5_000_000_000
        res = evt_copula_regime_break(
            rng.normal(0.0, 0.01, n), rng.normal(0.0, 0.01, n),
            event_time_ns=ev, available_at_asset_ns=ev, available_at_market_ns=av_m, as_of_ns=int(ev[-1]),
            pit_policy="STRICT_PIT", recent_window=30,
        )
        self.assertEqual(res.status, "PIT_LEAKAGE_REJECTED")

    def test_20_finite_and_empty_input_guards(self) -> None:
        with self.assertRaises(ValueError):
            fit_pot_gpd_strict([])
        with self.assertRaises(ValueError):
            fit_pot_gpd_strict([0.01] * 25 + [float("nan")])
        with self.assertRaises(ValueError):
            extract_breeden_litzenberger_density([90, 95, 100, 105, 110], [10, 6, float("inf"), 1, 0.2], 0.02, 0.5)
        with self.assertRaises(ValueError):
            cmi_ot_nonlinear_orthogonalizer({}, np.zeros((40, 2)), np.zeros(40), pit_policy="SYNTHETIC_NO_PIT_RESEARCH")

    def test_31_dir4_evt_pu_below_001_invalid_var99_and_optimizer_diagnostics(self) -> None:
        rng = np.random.default_rng(31)
        gpd = fit_pot_gpd_strict(rng.exponential(0.01, 2500), threshold_quantile=0.992)
        self.assertTrue(gpd.var_99_extrapolation_invalid)
        self.assertIsNone(gpd.var_99)

    def test_32_dir4_copula_selection_bias_warning_and_extreme_50pct_stress(self) -> None:
        rng = np.random.default_rng(32)
        n = 180
        ra = rng.normal(0.0, 0.01, size=n)
        rm = rng.normal(0.0, 0.01, size=n)
        legs = [OptionLegSpec("put", 225.0, 30.0 / 365.0, 0.55, -10.0)]
        res = evt_copula_regime_break(
            ra, rm, pit_policy="SYNTHETIC_NO_PIT_RESEARCH",
            copula_tail_q=0.08, recent_window=40, n_bootstrap=120, block_size=6, seed=32,
            min_co_exceedances=0, option_spot=250.0, option_legs=legs,
        )
        self.assertGreater(res.copula_bootstrap_failure_rate, 0.0)
        self.assertIn("BOOTSTRAP_LOW_COEXCEEDANCE_SELECTION_BIAS_WARNING", res.copula_bootstrap_warning or "")
        self.assertIsNotNone(res.extreme_tail_crash_stress)

    def test_40_dir4_evt_unconverged_optimizer_hard_refusal(self) -> None:
        rng = np.random.default_rng(40)
        # max_refine_iters=0 leaves bracket width > 1e-4 -> optimizer_converged=False -> hard refusal!
        gpd = fit_pot_gpd_strict(rng.exponential(0.01, 300), threshold_quantile=0.90, max_refine_iters=0)
        self.assertFalse(gpd.optimizer_converged)
        self.assertEqual(gpd.status, "GPD_OPTIMIZER_NOT_CONVERGED")
        self.assertIsNone(gpd.var_99)
        self.assertIsNone(gpd.es_99)

    def test_41_dir4_copula_low_co_exceedance_gate_blocks_ok(self) -> None:
        rng = np.random.default_rng(41)
        # Negatively correlated assets -> 0 or 1 lower-tail co-exceedances (< min_co_exceedances=5)
        n = 200
        ra = rng.normal(0.0, 0.01, size=n)
        rm = -ra + rng.normal(0.0, 0.002, size=n)
        res = evt_copula_regime_break(
            ra, rm, pit_policy="SYNTHETIC_NO_PIT_RESEARCH",
            copula_tail_q=0.10, recent_window=50, n_bootstrap=80, min_co_exceedances=5, seed=41,
        )
        self.assertEqual(res.status, "COPULA_INSUFFICIENT_COEXCEEDANCES")
        self.assertEqual(res.regime_label, "REFUSED_COPULA_SPARSE_COEXCEEDANCES")
        self.assertTrue(math.isnan(res.joint_early_warning_score))
        self.assertTrue(math.isfinite(res.copula_unconditional_ci_low))

    def test_42_dir4_evt_xi_upper_bound_aligned_search(self) -> None:
        rng = np.random.default_rng(42)
        # Very heavy Pareto with xi=3.75 inside xi_bounds=(-0.48, 4.0): aligned coarse grid must reach > 3.5!
        u = rng.uniform(0.0, 1.0, size=1500)
        losses = ((1.0 - u) ** (-3.75) - 1.0) * 0.01
        gpd = fit_pot_gpd_strict(losses, threshold_quantile=0.90, xi_bounds=(-0.48, 4.0))
        self.assertEqual(gpd.status, "OK")
        self.assertTrue(gpd.optimizer_converged)
        self.assertGreater(gpd.xi, 3.5)
        self.assertEqual(gpd.moment_status, "INFINITE_MEAN_AND_VARIANCE_RISK")


if __name__ == "__main__":
    unittest.main()
