"""Unit, boundary, counterexample, and benchmark tests for SQRC V3.1 G-MATH02 V0.2."""

from __future__ import annotations

import math
import unittest

import numpy as np

from research import g_math02_options_math as gm


class TestGovernanceConstants(unittest.TestCase):
    def test_governance_invariants(self) -> None:
        self.assertTrue(gm.RESEARCH_MODE)
        self.assertEqual(gm.PRODUCTION_WEIGHT, 0.0)
        self.assertEqual(gm.CALIBRATION_STATUS, "UNCALIBRATED")
        self.assertEqual(gm.MODULE_ID, "SQRC-V3.1-G-MATH02")
        self.assertEqual(gm.VERSION, "V0.2")


class TestBSMGreeksAndParity(unittest.TestCase):
    def test_analytical_greeks_vs_central_finite_differences(self) -> None:
        cases = [
            (100.0, 100.0, 0.5, 0.05, 0.0, 0.25, "call"),
            (100.0, 100.0, 0.5, 0.05, 0.0, 0.25, "put"),
            (105.0, 100.0, 0.25, 0.04, 0.015, 0.30, "call"),
            (92.0, 100.0, 1.0, 0.03, 0.02, 0.20, "put"),
            (4450.0, 4440.0, 1.0 / 252.0, 0.05, 0.013, 0.16, "put"),
        ]
        for s, k, t, r, q, sig, ot in cases:
            with self.subTest(S=s, K=k, T=t, q=q, ot=ot):
                an = gm.bsm_price_and_greeks(s, k, t, r, sig, ot, q)
                fd = gm.finite_difference_greeks(s, k, t, r, sig, ot, q)
                self.assertFalse(an.boundary_clamped)
                self.assertFalse(an.singular_greek)
                for greek in ("delta", "gamma", "vega", "theta", "rho", "vanna", "charm", "volga", "speed", "zomma"):
                    val_an = getattr(an, greek)
                    val_fd = fd[greek]
                    self.assertIsNotNone(val_an)
                    tol = max(1e-4, 5e-3 * abs(val_an))
                    self.assertAlmostEqual(val_an, val_fd, delta=tol, msg=f"Mismatch for {greek}")

    def test_put_call_parity_and_greeks_parity(self) -> None:
        s, k, t, r, q, sig = 450.0, 460.0, 0.4, 0.045, 0.012, 0.22
        call = gm.bsm_price_and_greeks(s, k, t, r, sig, "call", q)
        put = gm.bsm_price_and_greeks(s, k, t, r, sig, "put", q)

        pcp = gm.check_put_call_parity(call.price, put.price, s, k, t, r, q)
        self.assertTrue(pcp.is_consistent)
        self.assertLess(abs(pcp.residual), 1e-12)

        disc_q = math.exp(-q * t)
        self.assertAlmostEqual(call.delta - put.delta, disc_q, places=12)
        self.assertAlmostEqual(call.gamma, put.gamma, places=12)  # type: ignore[arg-type]
        self.assertAlmostEqual(call.vega, put.vega, places=12)  # type: ignore[arg-type]
        self.assertAlmostEqual(call.vanna, put.vanna, places=12)  # type: ignore[arg-type]
        self.assertAlmostEqual(call.volga, put.volga, places=12)  # type: ignore[arg-type]
        self.assertAlmostEqual(call.speed, put.speed, places=12)  # type: ignore[arg-type]
        self.assertAlmostEqual(call.zomma, put.zomma, places=12)  # type: ignore[arg-type]
        self.assertAlmostEqual(call.charm - put.charm, q * disc_q, places=12)  # type: ignore[operator]

    def test_implied_vol_roundtrip(self) -> None:
        s, k, t, r, q, true_sig = 100.0, 110.0, 0.75, 0.05, 0.01, 0.33
        for ot in ("call", "put"):
            px = gm.bsm_price(s, k, t, r, true_sig, ot, q)
            res = gm.solve_implied_volatility_bsm(px, s, k, t, r, ot, q)
            self.assertEqual(res.status, "CONVERGED")
            self.assertTrue(res.converged)
            self.assertIsNotNone(res.iv)
            self.assertAlmostEqual(res.iv, true_sig, places=7)  # type: ignore[arg-type]
            self.assertLess(abs(res.residual), 1e-9)  # type: ignore[arg-type]

    def test_iv_solver_bounds_unconverged_and_invalid_inputs(self) -> None:
        # Out of arbitrage bounds: price <= intrinsic or price >= upper bound
        r_below = gm.solve_implied_volatility_bsm(5.0, 100.0, 90.0, 0.5, 0.05, "call")
        self.assertEqual(r_below.status, "OUT_OF_ARBITRAGE_BOUNDS")
        self.assertFalse(r_below.converged)
        self.assertIsNone(r_below.iv)

        r_above = gm.solve_implied_volatility_bsm(101.0, 100.0, 90.0, 0.5, 0.05, "call")
        self.assertEqual(r_above.status, "OUT_OF_ARBITRAGE_BOUNDS")
        self.assertIsNone(r_above.iv)

        # Unconverged when max_iter is artificially tiny: MUST NOT silently return guess
        px = gm.bsm_price(100.0, 100.0, 0.5, 0.05, 0.85, "call")
        r_unconv = gm.solve_implied_volatility_bsm(px, 100.0, 100.0, 0.5, 0.05, "call", max_iter=1)
        self.assertEqual(r_unconv.status, "UNCONVERGED")
        self.assertFalse(r_unconv.converged)
        self.assertIsNone(r_unconv.iv)

        # Invalid inputs (NaN / Inf / negative T)
        r_nan = gm.solve_implied_volatility_bsm(math.nan, 100.0, 100.0, 0.5, 0.05, "call")
        self.assertEqual(r_nan.status, "INVALID_INPUT")
        self.assertIsNone(r_nan.iv)

        with self.assertRaises(ValueError):
            gm.implied_volatility_bsm(5.0, 100.0, 90.0, 0.5, 0.05, "call")

    def test_zero_vol_itm_exact_analytical_limits_and_atm_singularity(self) -> None:
        # Zero-vol strictly ITM Call: non-zero Theta, Rho, Charm preserved!
        s, k, t, r, q = 110.0, 95.0, 1.0, 0.05, 0.02
        itm_c = gm.bsm_price_and_greeks(s, k, t, r, 0.0, "call", q)
        self.assertTrue(itm_c.boundary_clamped)
        self.assertFalse(itm_c.singular_greek)
        self.assertAlmostEqual(itm_c.price, s * math.exp(-q * t) - k * math.exp(-r * t), places=12)
        self.assertAlmostEqual(itm_c.delta, math.exp(-q * t), places=12)
        self.assertAlmostEqual(itm_c.rho, k * t * math.exp(-r * t), places=12)  # type: ignore[arg-type]
        self.assertAlmostEqual(itm_c.theta, q * s * math.exp(-q * t) - r * k * math.exp(-r * t), places=12)  # type: ignore[arg-type]
        self.assertAlmostEqual(itm_c.charm, q * math.exp(-q * t), places=12)  # type: ignore[arg-type]
        self.assertEqual(itm_c.gamma, 0.0)

        # Zero-vol strictly ITM Put: exact analytical limits
        itm_p = gm.bsm_price_and_greeks(85.0, 100.0, 1.0, 0.05, 0.0, "put", 0.02)
        self.assertFalse(itm_p.singular_greek)
        self.assertAlmostEqual(itm_p.rho, -100.0 * 1.0 * math.exp(-0.05), places=12)  # type: ignore[arg-type]
        self.assertAlmostEqual(itm_p.theta, 0.05 * 100.0 * math.exp(-0.05) - 0.02 * 85.0 * math.exp(-0.02), places=12)  # type: ignore[arg-type]
        self.assertAlmostEqual(itm_p.charm, -0.02 * math.exp(-0.02), places=12)  # type: ignore[arg-type]

        # Singular ATM at T -> 0: singular_greek=True and higher-order Greeks are None (NEVER 0.0)
        atm_call = gm.bsm_price_and_greeks(100.0, 100.0, 1e-12, 0.0, 0.2, "call")
        self.assertTrue(atm_call.boundary_clamped)
        self.assertTrue(atm_call.singular_greek)
        self.assertAlmostEqual(atm_call.delta, 0.5, places=12)
        for g in ("gamma", "vanna", "charm", "speed", "zomma", "vega", "theta"):
            self.assertIsNone(getattr(atm_call, g), f"Expected {g} to be None at ATM singularity")

    def test_extreme_boundaries_and_invalid_inputs(self) -> None:
        itm_call = gm.bsm_price_and_greeks(110.0, 100.0, 0.0, 0.05, 0.2, "call")
        self.assertTrue(itm_call.boundary_clamped)
        self.assertFalse(itm_call.singular_greek)
        self.assertAlmostEqual(itm_call.price, 10.0, places=12)
        self.assertAlmostEqual(itm_call.delta, 1.0, places=12)
        self.assertEqual(itm_call.gamma, 0.0)

        otm_put = gm.bsm_price_and_greeks(110.0, 100.0, 0.0, 0.05, 0.2, "put")
        self.assertTrue(otm_put.boundary_clamped)
        self.assertEqual(otm_put.price, 0.0)
        self.assertEqual(otm_put.delta, 0.0)

        deep_otm = gm.bsm_price_and_greeks(100.0, 500.0, 0.1, 0.05, 0.2, "call")
        self.assertTrue(all(math.isfinite(getattr(deep_otm, g)) for g in ("price", "delta", "gamma", "vanna", "charm")))
        self.assertAlmostEqual(deep_otm.price, 0.0, places=12)

        for bad_call in (
            lambda: gm.bsm_price_and_greeks(-100.0, 100.0, 0.5, 0.05, 0.2, "call"),
            lambda: gm.bsm_price_and_greeks(100.0, 0.0, 0.5, 0.05, 0.2, "call"),
            lambda: gm.bsm_price_and_greeks(100.0, 100.0, -0.1, 0.05, 0.2, "call"),
            lambda: gm.bsm_price_and_greeks(100.0, 100.0, 0.5, 0.05, -0.2, "call"),
            lambda: gm.bsm_price_and_greeks(math.nan, 100.0, 0.5, 0.05, 0.2, "call"),
            lambda: gm.bsm_price_and_greeks(100.0, 100.0, 0.5, 0.05, 0.2, "straddle"),  # type: ignore[arg-type]
        ):
            with self.assertRaises(ValueError):
                bad_call()


class TestHestonStochasticVolatility(unittest.TestCase):
    def test_heston_recovers_bsm_when_xi_zero(self) -> None:
        s, k, t, r, q = 100.0, 105.0, 0.5, 0.04, 0.01
        sigma = 0.25
        params = gm.HestonParams(v0=sigma * sigma, kappa=2.0, theta=sigma * sigma, xi=0.0, rho=-0.6)
        for ot in ("call", "put"):
            h_res = gm.heston_price(s, k, t, r, params, ot, q, compute_iv=True)
            b_px = gm.bsm_price(s, k, t, r, sigma, ot, q)
            self.assertAlmostEqual(h_res.price, b_px, places=8)
            self.assertIsNotNone(h_res.implied_vol)
            self.assertAlmostEqual(h_res.implied_vol, sigma, places=6)  # type: ignore[arg-type]
            self.assertTrue(h_res.feller.satisfied)

    def test_heston_near_zero_xi_and_put_call_parity(self) -> None:
        s, k, t, r, q = 100.0, 95.0, 1.0, 0.03, 0.0
        sigma = 0.20
        params = gm.HestonParams(v0=0.04, kappa=1.5, theta=0.04, xi=1e-6, rho=-0.5)
        call = gm.heston_price(s, k, t, r, params, "call", q)
        put = gm.heston_price(s, k, t, r, params, "put", q)
        bsm_c = gm.bsm_price(s, k, t, r, sigma, "call", q)
        self.assertAlmostEqual(call.price, bsm_c, places=5)
        pcp = gm.check_put_call_parity(call.price, put.price, s, k, t, r, q)
        self.assertTrue(pcp.is_consistent)

    def test_feller_condition_satisfied_and_violated(self) -> None:
        ok_params = gm.HestonParams(v0=0.04, kappa=2.0, theta=0.04, xi=0.30, rho=-0.7)
        diag_ok = gm.check_feller_condition(ok_params)
        self.assertTrue(diag_ok.satisfied)
        self.assertEqual(diag_ok.warning, "")

        bad_params = gm.HestonParams(v0=0.04, kappa=1.0, theta=0.04, xi=0.60, rho=-0.7)
        diag_bad = gm.check_feller_condition(bad_params)
        self.assertFalse(diag_bad.satisfied)
        self.assertIn("violated", diag_bad.warning)

    def test_heston_negative_rho_generates_downward_skew(self) -> None:
        s, t, r = 100.0, 0.5, 0.02
        params = gm.HestonParams(v0=0.04, kappa=2.0, theta=0.04, xi=0.35, rho=-0.75)
        iv_low_k = gm.heston_price(s, 85.0, t, r, params, "put", compute_iv=True).implied_vol
        iv_atm = gm.heston_price(s, 100.0, t, r, params, "call", compute_iv=True).implied_vol
        iv_high_k = gm.heston_price(s, 115.0, t, r, params, "call", compute_iv=True).implied_vol
        assert iv_low_k is not None and iv_atm is not None and iv_high_k is not None
        self.assertGreater(iv_low_k, iv_atm)
        self.assertGreater(iv_atm, iv_high_k)

    def test_heston_independent_quadrature_mc_and_stress_benchmarks(self) -> None:
        # 1. Dual-quadrature convergence on standard & long-maturity (T=10y Little Heston Trap stress)
        params = gm.HestonParams(v0=0.04, kappa=1.5, theta=0.04, xi=0.50, rho=-0.70)
        q_std = gm.heston_dual_quadrature_benchmark(100.0, 100.0, 1.0, 0.03, params, "call")
        self.assertTrue(q_std.converged)
        self.assertLess(q_std.abs_diff, 1e-8)

        q_long = gm.heston_dual_quadrature_benchmark(100.0, 100.0, 10.0, 0.03, params, "call")
        self.assertTrue(q_long.converged)
        self.assertTrue(math.isfinite(q_long.price_fine))

        # 2. Extreme Feller-violating stress test (2*0.5*0.04 = 0.04 << xi^2 = 1.0)
        feller_stress = gm.HestonParams(v0=0.04, kappa=0.5, theta=0.04, xi=1.0, rho=-0.8)
        q_feller = gm.heston_dual_quadrature_benchmark(100.0, 95.0, 0.5, 0.02, feller_stress, "put")
        self.assertTrue(q_feller.converged)
        self.assertGreater(q_feller.price_fine, 0.0)

        # 3. Independent Full-Truncation Antithetic Monte Carlo cross-check
        mc_bench = gm.heston_antithetic_mc_benchmark(
            100.0, 100.0, 0.5, 0.03,
            gm.HestonParams(v0=0.04, kappa=2.0, theta=0.04, xi=0.35, rho=-0.7),
            "call", n_paths=12000, n_steps=100, seed=42,
        )
        self.assertTrue(mc_bench.within_3sigma, f"MC z_score={mc_bench.z_score:.2f} > 3.0")


class TestVolatilitySurfaceSVIAndSABR(unittest.TestCase):
    def test_valid_svi_passes_butterfly_and_jw_conversion(self) -> None:
        params = gm.RawSVIParams(a=0.01, b=0.05, rho=-0.5, m=0.0, sigma=0.2)
        chk = gm.check_svi_butterfly_arbitrage(params)
        self.assertTrue(chk.is_arbitrage_free)
        self.assertTrue(chk.rogers_lee_bound_ok)
        self.assertGreaterEqual(chk.min_g, 0.0)
        self.assertGreater(chk.min_w, 0.0)

        jw = gm.svi_raw_to_jw(params, time_to_expiry=0.25)
        self.assertGreater(jw["v_t"], 0.0)
        self.assertLess(jw["psi_t"], 0.0)
        self.assertGreater(jw["p_t"], jw["c_t"])

    def test_svi_and_concave_slice_butterfly_arbitrage_detected(self) -> None:
        bad_svi = gm.RawSVIParams(a=0.001, b=1.5, rho=-0.9, m=0.0, sigma=0.01)
        chk_svi = gm.check_svi_butterfly_arbitrage(bad_svi)
        self.assertFalse(chk_svi.is_arbitrage_free)
        self.assertLess(chk_svi.min_g, 0.0)

        ks = np.linspace(-0.5, 0.5, 101)
        ws = 0.04 + 0.03 * np.exp(-((ks / 0.08) ** 2))
        chk_arb = gm.check_arbitrary_slice_butterfly(ks.tolist(), ws.tolist())
        self.assertFalse(chk_arb.is_arbitrage_free)
        self.assertLess(chk_arb.min_g, 0.0)

    def test_calendar_spread_arbitrage_pass_and_fail(self) -> None:
        p1 = gm.RawSVIParams(a=0.010, b=0.04, rho=-0.4, m=0.0, sigma=0.15)
        p2_good = gm.RawSVIParams(a=0.022, b=0.06, rho=-0.4, m=0.0, sigma=0.15)
        chk_ok = gm.check_calendar_spread_arbitrage(p1, 0.25, p2_good, 0.50)
        self.assertTrue(chk_ok.is_arbitrage_free)

        p2_bad = gm.RawSVIParams(a=0.005, b=0.04, rho=-0.4, m=0.0, sigma=0.15)
        chk_bad = gm.check_calendar_spread_arbitrage(p1, 0.25, p2_bad, 0.50)
        self.assertFalse(chk_bad.is_arbitrage_free)
        self.assertLess(chk_bad.min_diff_w2_minus_w1, 0.0)

    def test_sabr_atm_continuity_skew_and_extreme_wing_density_stress(self) -> None:
        params = gm.SABRParams(alpha=0.20, beta=0.7, rho=-0.5, nu=0.4)
        f, t = 100.0, 0.5
        iv_atm = gm.sabr_implied_vol(f, f, t, params)
        iv_near_atm = gm.sabr_implied_vol(f, f * (1.0 + 1e-6), t, params)
        self.assertAlmostEqual(iv_atm, iv_near_atm, places=5)

        iv_low = gm.sabr_implied_vol(f, 85.0, t, params)
        iv_high = gm.sabr_implied_vol(f, 115.0, t, params)
        self.assertGreater(iv_low, iv_atm)
        self.assertGreater(iv_atm, iv_high)

        lognorm = gm.SABRParams(alpha=0.22, beta=1.0, rho=0.0, nu=0.0)
        self.assertAlmostEqual(gm.sabr_implied_vol(100.0, 80.0, 1.0, lognorm), 0.22, places=12)

        # Extreme SABR stress: long T + high nu + low beta triggers Hagan negative density
        extreme_sabr = gm.SABRParams(alpha=0.40, beta=0.3, rho=-0.85, nu=1.8)
        dens_chk = gm.sabr_butterfly_density_check(1.0, 5.0, extreme_sabr, np.linspace(-2.5, 2.5, 201).tolist())
        self.assertFalse(dens_chk.is_arbitrage_free)
        self.assertLess(dens_chk.min_g, 0.0)


class TestCboeAlignedGEXVEXCharmEngineV02(unittest.TestCase):
    TS_AVAIL = "2026-12-25T14:30:00Z"
    TS_ASOF = "2026-12-25T15:00:00Z"

    def test_exact_gex_vex_charm_units_and_signs(self) -> None:
        spot, strike, t, iv = 500.0, 510.0, 30.0 / 252.0, 0.20
        c = gm.OptionContractSnapshot(
            strike=strike, expiry_years=t, option_type="call", iv=iv,
            open_interest=1000.0, expiry_label="30DTE", dealer_net_contracts=1000.0,
        )
        rep = gm.compute_dealer_exposure_report(
            underlying_symbol="SPY", spot=spot, contracts=[c],
            expiry_scope="SINGLE_EXPIRY", counterparty_mode="KNOWN_DEALER_NET",
            rate=0.04, underlying_liquidity_dollars=1e9, liquidity_window="SAME_DAY_VOLUME",
            position_source="EXCHANGE_TEST_FEED", available_at=self.TS_AVAIL, as_of=self.TS_ASOF,
        )
        self.assertEqual(rep.status, "OK")
        self.assertTrue(rep.point_estimate_valid)
        est = rep.known_dealer_estimate
        assert est is not None

        g = gm.bsm_price_and_greeks(spot, strike, t, 0.04, iv, "call")
        assert g.gamma is not None and g.vanna is not None and g.charm is not None
        self.assertAlmostEqual(est.gex_dollars, 1000.0 * 100.0 * g.gamma * spot * spot * 0.01, places=6)
        self.assertAlmostEqual(est.vex_dollars, 1000.0 * 100.0 * g.vanna * spot * 0.01, places=6)
        self.assertAlmostEqual(est.charm_dollars, 1000.0 * 100.0 * g.charm * spot * (1.0 / 252.0), places=6)
        self.assertFalse(rep.acceleration_trigger_allowed)

    def test_cboe_multi_strike_offset(self) -> None:
        spot = 4451.0
        t_0dte = gm.compute_time_to_expiry_years(60.0, clock_mode="TRADING_HOURS_252")
        contracts = [
            gm.OptionContractSnapshot(4440.0, t_0dte, "put", 0.14, 107779.0, "0DTE", dealer_net_contracts=-3337.0),
            gm.OptionContractSnapshot(4450.0, t_0dte, "put", 0.13, 80000.0, "0DTE", dealer_net_contracts=5000.0),
            gm.OptionContractSnapshot(4460.0, t_0dte, "call", 0.13, 60000.0, "0DTE", dealer_net_contracts=4000.0),
        ]
        rep = gm.compute_dealer_exposure_report(
            underlying_symbol="SPX", spot=spot, contracts=contracts,
            expiry_scope="0DTE_ONLY", counterparty_mode="KNOWN_DEALER_NET",
            underlying_liquidity_dollars=400e9, liquidity_window="SAME_DAY_ES_FUTURES_VOL",
            position_source="CBOE_20230815_SIM", available_at=self.TS_AVAIL, as_of=self.TS_ASOF,
        )
        est = rep.known_dealer_estimate
        assert est is not None
        self.assertLess(est.per_strike_gex[4440.0], 0.0)
        self.assertGreater(est.gex_dollars, 0.0)

    def test_strict_vex_charm_bounds_strictly_wider_than_5_illustrative_scenarios(self) -> None:
        """Counterexample (#283 P0): Calls straddling spot (K=480 ITM & K=520 OTM) have
        OPPOSITE-sign Vanna & Charm. All 5 heuristic scenarios understate true box bounds!"""
        spot = 500.0
        t = 30.0 / 252.0
        contracts = [
            gm.OptionContractSnapshot(480.0, t, "call", 0.22, 10000.0, "30DTE"),
            gm.OptionContractSnapshot(520.0, t, "call", 0.20, 10000.0, "30DTE"),
        ]
        rep = gm.compute_dealer_exposure_report(
            underlying_symbol="SPY", spot=spot, contracts=contracts,
            expiry_scope="SINGLE_EXPIRY", counterparty_mode="UNOBSERVED_ASSUMPTION_ENVELOPE",
            rate=0.04,
        )
        self.assertEqual(rep.status, "OK_UNKNOWN_DEPTH")
        self.assertEqual(rep.liquidity_status, "UNKNOWN_DEPTH")
        self.assertFalse(rep.point_estimate_valid)
        assert rep.vex_strict_bounds is not None and rep.charm_strict_bounds is not None
        self.assertTrue(rep.vex_strict_bounds.unit_sign_mixed)
        self.assertTrue(rep.charm_strict_bounds.unit_sign_mixed)

        # Every illustrative scenario must lie STRICTLY inside the true mathematical box bound!
        max_illus_vex = max(abs(e.vex_dollars) for e in rep.assumption_envelope.values())
        max_illus_charm = max(abs(e.charm_dollars) for e in rep.assumption_envelope.values())
        self.assertGreater(rep.vex_strict_bounds.strict_upper_bound, max_illus_vex + 1.0)
        self.assertGreater(rep.charm_strict_bounds.strict_upper_bound, max_illus_charm + 1.0)
        self.assertEqual(rep.vex_interval, (rep.vex_strict_bounds.strict_lower_bound, rep.vex_strict_bounds.strict_upper_bound))
        self.assertEqual(rep.charm_interval, (rep.charm_strict_bounds.strict_lower_bound, rep.charm_strict_bounds.strict_upper_bound))

    def test_known_dealer_net_pit_oi_scope_enum_and_singular_blocking(self) -> None:
        t_5d = 5.0 / 252.0
        c_ok = gm.OptionContractSnapshot(100.0, t_5d, "call", 0.25, 1000.0, "5DTE", dealer_net_contracts=500.0)
        c_bad_net = gm.OptionContractSnapshot(100.0, t_5d, "call", 0.25, 1000.0, "5DTE", dealer_net_contracts=1500.0)

        # |net| > OI rejected
        with self.assertRaises(ValueError):
            gm.compute_dealer_exposure_report(
                "SPY", 100.0, [c_bad_net], "SINGLE_EXPIRY", "KNOWN_DEALER_NET",
                position_source="EXCH", available_at=self.TS_AVAIL, as_of=self.TS_ASOF,
            )

        # PIT lookahead (available_at > as_of) rejected
        with self.assertRaises(ValueError):
            gm.compute_dealer_exposure_report(
                "SPY", 100.0, [c_ok], "SINGLE_EXPIRY", "KNOWN_DEALER_NET",
                position_source="EXCH", available_at="2026-12-25T16:00:00Z", as_of=self.TS_ASOF,
            )

        # 0DTE_ONLY rejects 5DTE contract
        with self.assertRaises(ValueError):
            gm.compute_dealer_exposure_report(
                "SPY", 100.0, [c_ok], "0DTE_ONLY", "UNOBSERVED_ASSUMPTION_ENVELOPE",
            )

        # Invalid enum rejected
        with self.assertRaises(ValueError):
            gm.compute_dealer_exposure_report(
                "SPY", 100.0, [c_ok], "BAD_SCOPE", "UNOBSERVED_ASSUMPTION_ENVELOPE",  # type: ignore[arg-type]
            )

        # Liquidity without liquidity_window rejected
        with self.assertRaises(ValueError):
            gm.compute_dealer_exposure_report(
                "SPY", 100.0, [c_ok], "SINGLE_EXPIRY", "UNOBSERVED_ASSUMPTION_ENVELOPE",
                underlying_liquidity_dollars=1e9,
            )

        # Singular ATM contract MUST block aggregation (status = BLOCKED_SINGULAR_GREEK)
        c_sing = gm.OptionContractSnapshot(100.0, 1e-12, "call", 0.25, 1000.0, "0DTE", dealer_net_contracts=-500.0)
        rep_block = gm.compute_dealer_exposure_report(
            "SPY", 100.0, [c_sing], "0DTE_ONLY", "KNOWN_DEALER_NET",
            position_source="EXCH", available_at=self.TS_AVAIL, as_of=self.TS_ASOF,
        )
        self.assertEqual(rep_block.status, "BLOCKED_SINGULAR_GREEK")
        self.assertEqual(rep_block.blocked_singular_contracts, (0,))
        self.assertFalse(rep_block.point_estimate_valid)
        self.assertIsNone(rep_block.known_dealer_estimate)

    def test_0dte_clock_american_warning_and_hir_thick_vs_thin(self) -> None:
        t_trade = gm.compute_time_to_expiry_years(60.0, "TRADING_HOURS_252")
        t_cal = gm.compute_time_to_expiry_years(60.0, "CALENDAR_DAYS_365")
        self.assertGreater(t_trade / t_cal, 5.0)

        c_am = gm.OptionContractSnapshot(
            100.0, 5.0 / 252.0, "call", 0.25, 50000.0, "5DTE",
            dealer_net_contracts=-50000.0, exercise_style="AMERICAN",
        )
        thick_rep = gm.compute_dealer_exposure_report(
            "TSLA", 100.0, [c_am], "SINGLE_EXPIRY", "KNOWN_DEALER_NET",
            underlying_liquidity_dollars=1e11, liquidity_window="SAME_DAY_VOL",
            position_source="EXCH", available_at=self.TS_AVAIL, as_of=self.TS_ASOF,
        )
        thin_rep = gm.compute_dealer_exposure_report(
            "THIN", 100.0, [c_am], "SINGLE_EXPIRY", "KNOWN_DEALER_NET",
            underlying_liquidity_dollars=5e7, liquidity_window="TOP5_BOOK_DEPTH",
            position_source="EXCH", available_at=self.TS_AVAIL, as_of=self.TS_ASOF,
        )
        assert thick_rep.known_dealer_estimate is not None and thin_rep.known_dealer_estimate is not None
        self.assertIn("AMERICAN", thick_rep.american_applicability_warning)
        self.assertEqual(thick_rep.hir_thresholds_calibration_status, "UNCALIBRATED")
        self.assertEqual(thick_rep.known_dealer_estimate.impact_classification, "ABSORBED_LOW_IMPACT_UNCALIBRATED")
        self.assertEqual(thin_rep.known_dealer_estimate.impact_classification, "ELEVATED_SQUEEZE_CAPABLE_IMPACT_UNCALIBRATED")


class TestVolSurfaceFlowJointSignal(unittest.TestCase):
    TS_S = "2026-12-25T14:55:00Z"
    TS_F = "2026-12-25T14:58:00Z"
    TS_ASOF = "2026-12-25T15:00:00Z"

    def test_concordance_divergence_observability_and_pit_guards(self) -> None:
        # Bullish concordance
        bull = gm.compute_vol_surface_flow_joint_signal(
            rr25_shift=+0.025, bf25_shift=0.0, term_slope_shift=0.0,
            known_buy_notional=8e6, known_sell_notional=1e6, unknown_side_notional=1e6,
            surface_available_at=self.TS_S, flow_available_at=self.TS_F, as_of=self.TS_ASOF,
        )
        self.assertEqual(bull.regime, "REGIME_BULLISH_CONCORDANCE")
        self.assertGreater(bull.joint_score, 0.5)
        self.assertEqual(bull.production_weight, 0.0)
        self.assertEqual(bull.calibration_status, "UNCALIBRATED")

        # Divergence (bullish skew shift vs net selling flow)
        div = gm.compute_vol_surface_flow_joint_signal(
            rr25_shift=+0.025, bf25_shift=0.0, term_slope_shift=0.0,
            known_buy_notional=1e6, known_sell_notional=8e6, unknown_side_notional=1e6,
            surface_available_at=self.TS_S, flow_available_at=self.TS_F, as_of=self.TS_ASOF,
        )
        self.assertEqual(div.regime, "REGIME_DIVERGENCE")
        self.assertEqual(div.joint_score, 0.0)

        # Low observability when unknown side dominates (90% unknown -> wide bounds, damped)
        low_obs = gm.compute_vol_surface_flow_joint_signal(
            rr25_shift=+0.03, bf25_shift=0.0, term_slope_shift=0.0,
            known_buy_notional=1e6, known_sell_notional=0.0, unknown_side_notional=9e6,
            surface_available_at=self.TS_S, flow_available_at=self.TS_F, as_of=self.TS_ASOF,
        )
        self.assertEqual(low_obs.regime, "REGIME_LOW_OBSERVABILITY")
        self.assertAlmostEqual(low_obs.observability_discount, 0.10, places=6)
        self.assertAlmostEqual(low_obs.flow_imbalance_bounds[0], -0.80, places=6)
        self.assertAlmostEqual(low_obs.flow_imbalance_bounds[1], +1.00, places=6)

        # PIT lookahead rejected
        with self.assertRaises(ValueError):
            gm.compute_vol_surface_flow_joint_signal(
                0.01, 0.0, 0.0, 5e6, 1e6, 0.0,
                surface_available_at="2026-12-25T15:05:00Z", flow_available_at=self.TS_F, as_of=self.TS_ASOF,
            )


if __name__ == "__main__":
    unittest.main()
