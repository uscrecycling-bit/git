"""Unit, boundary, and counterexample tests for SQRC V3.1 G-MATH02."""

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


class TestBSMGreeksAndParity(unittest.TestCase):
    def test_analytical_greeks_vs_central_finite_differences(self) -> None:
        cases = [
            # (S, K, T, r, q, sigma, option_type)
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
                for greek in ("delta", "gamma", "vega", "theta", "rho", "vanna", "charm", "volga", "speed", "zomma"):
                    val_an = getattr(an, greek)
                    val_fd = fd[greek]
                    tol = max(1e-4, 5e-3 * abs(val_an))
                    self.assertAlmostEqual(
                        val_an,
                        val_fd,
                        delta=tol,
                        msg=f"Mismatch for {greek}: analytic={val_an}, fd={val_fd}",
                    )

    def test_put_call_parity_and_greeks_parity(self) -> None:
        s, k, t, r, q, sig = 450.0, 460.0, 0.4, 0.045, 0.012, 0.22
        call = gm.bsm_price_and_greeks(s, k, t, r, sig, "call", q)
        put = gm.bsm_price_and_greeks(s, k, t, r, sig, "put", q)

        pcp = gm.check_put_call_parity(call.price, put.price, s, k, t, r, q)
        self.assertTrue(pcp.is_consistent)
        self.assertLess(abs(pcp.residual), 1e-12)

        disc_q = math.exp(-q * t)
        self.assertAlmostEqual(call.delta - put.delta, disc_q, places=12)
        self.assertAlmostEqual(call.gamma, put.gamma, places=12)
        self.assertAlmostEqual(call.vega, put.vega, places=12)
        self.assertAlmostEqual(call.vanna, put.vanna, places=12)
        self.assertAlmostEqual(call.volga, put.volga, places=12)
        self.assertAlmostEqual(call.speed, put.speed, places=12)
        self.assertAlmostEqual(call.zomma, put.zomma, places=12)
        self.assertAlmostEqual(call.charm - put.charm, q * disc_q, places=12)

    def test_implied_vol_roundtrip(self) -> None:
        s, k, t, r, q, true_sig = 100.0, 110.0, 0.75, 0.05, 0.01, 0.33
        for ot in ("call", "put"):
            px = gm.bsm_price(s, k, t, r, true_sig, ot, q)
            iv = gm.implied_volatility_bsm(px, s, k, t, r, ot, q)
            self.assertAlmostEqual(iv, true_sig, places=7)

    def test_extreme_boundaries_and_invalid_inputs(self) -> None:
        # T -> 0 ITM, OTM, ATM
        itm_call = gm.bsm_price_and_greeks(110.0, 100.0, 0.0, 0.05, 0.2, "call")
        self.assertTrue(itm_call.boundary_clamped)
        self.assertAlmostEqual(itm_call.price, 10.0, places=12)
        self.assertAlmostEqual(itm_call.delta, 1.0, places=12)
        self.assertEqual(itm_call.gamma, 0.0)

        otm_put = gm.bsm_price_and_greeks(110.0, 100.0, 0.0, 0.05, 0.2, "put")
        self.assertTrue(otm_put.boundary_clamped)
        self.assertEqual(otm_put.price, 0.0)
        self.assertEqual(otm_put.delta, 0.0)

        atm_call = gm.bsm_price_and_greeks(100.0, 100.0, 1e-12, 0.0, 0.2, "call")
        self.assertTrue(atm_call.boundary_clamped)
        self.assertAlmostEqual(atm_call.delta, 0.5, places=12)

        # sigma -> 0
        zero_vol = gm.bsm_price_and_greeks(100.0, 95.0, 1.0, 0.05, 0.0, "call")
        self.assertTrue(zero_vol.boundary_clamped)
        self.assertAlmostEqual(zero_vol.price, 100.0 - 95.0 * math.exp(-0.05), places=12)

        # Deep ITM / OTM numerical stability (no NaN/Inf)
        deep_otm = gm.bsm_price_and_greeks(100.0, 500.0, 0.1, 0.05, 0.2, "call")
        self.assertTrue(all(math.isfinite(getattr(deep_otm, g)) for g in ("price", "delta", "gamma", "vanna", "charm")))
        self.assertAlmostEqual(deep_otm.price, 0.0, places=12)

        # Invalid negative inputs
        with self.assertRaises(ValueError):
            gm.bsm_price_and_greeks(-100.0, 100.0, 0.5, 0.05, 0.2, "call")
        with self.assertRaises(ValueError):
            gm.bsm_price_and_greeks(100.0, 0.0, 0.5, 0.05, 0.2, "call")
        with self.assertRaises(ValueError):
            gm.bsm_price_and_greeks(100.0, 100.0, -0.1, 0.05, 0.2, "call")
        with self.assertRaises(ValueError):
            gm.bsm_price_and_greeks(100.0, 100.0, 0.5, 0.05, -0.2, "call")
        with self.assertRaises(ValueError):
            gm.bsm_price_and_greeks(100.0, 100.0, 0.5, 0.05, 0.2, "straddle")  # type: ignore[arg-type]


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
        # 2 * 2.0 * 0.04 = 0.16 > 0.3^2 = 0.09 -> satisfied
        ok_params = gm.HestonParams(v0=0.04, kappa=2.0, theta=0.04, xi=0.30, rho=-0.7)
        diag_ok = gm.check_feller_condition(ok_params)
        self.assertTrue(diag_ok.satisfied)
        self.assertEqual(diag_ok.warning, "")

        # 2 * 1.0 * 0.04 = 0.08 <= 0.6^2 = 0.36 -> violated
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
        # Negative spot-vol correlation produces equity-style downward skew
        self.assertGreater(iv_low_k, iv_atm)
        self.assertGreater(iv_atm, iv_high_k)


class TestVolatilitySurfaceSVIAndSABR(unittest.TestCase):
    def test_valid_svi_passes_butterfly_and_jw_conversion(self) -> None:
        # Typical equity-like SVI slice (T = 0.25)
        params = gm.RawSVIParams(a=0.01, b=0.05, rho=-0.5, m=0.0, sigma=0.2)
        chk = gm.check_svi_butterfly_arbitrage(params)
        self.assertTrue(chk.is_arbitrage_free)
        self.assertTrue(chk.rogers_lee_bound_ok)
        self.assertGreaterEqual(chk.min_g, 0.0)
        self.assertGreater(chk.min_w, 0.0)

        jw = gm.svi_raw_to_jw(params, time_to_expiry=0.25)
        self.assertGreater(jw["v_t"], 0.0)
        self.assertLess(jw["psi_t"], 0.0)  # negative rho => negative ATM skew
        self.assertGreater(jw["p_t"], jw["c_t"])  # left wing steeper than right wing

    def test_svi_and_concave_slice_butterfly_arbitrage_detected(self) -> None:
        # Case A: Raw SVI violating Rogers-Lee / Durrleman butterfly condition
        bad_svi = gm.RawSVIParams(a=0.001, b=1.5, rho=-0.9, m=0.0, sigma=0.01)
        chk_svi = gm.check_svi_butterfly_arbitrage(bad_svi)
        self.assertFalse(chk_svi.is_arbitrage_free)
        self.assertLess(chk_svi.min_g, 0.0)

        # Case B: Deliberately concave bump in total variance w(k) -> negative w'' -> g(k) < 0
        ks = np.linspace(-0.5, 0.5, 101)
        ws = 0.04 + 0.03 * np.exp(-((ks / 0.08) ** 2))  # sharp concave peak at k=0
        chk_arb = gm.check_arbitrary_slice_butterfly(ks.tolist(), ws.tolist())
        self.assertFalse(chk_arb.is_arbitrage_free)
        self.assertLess(chk_arb.min_g, 0.0)

    def test_calendar_spread_arbitrage_pass_and_fail(self) -> None:
        p1 = gm.RawSVIParams(a=0.010, b=0.04, rho=-0.4, m=0.0, sigma=0.15)
        p2_good = gm.RawSVIParams(a=0.022, b=0.06, rho=-0.4, m=0.0, sigma=0.15)
        chk_ok = gm.check_calendar_spread_arbitrage(p1, 0.25, p2_good, 0.50)
        self.assertTrue(chk_ok.is_arbitrage_free)
        self.assertGreaterEqual(chk_ok.min_diff_w2_minus_w1, 0.0)

        # Crossing total variance: w(k, T2) < w(k, T1) near ATM
        p2_bad = gm.RawSVIParams(a=0.005, b=0.04, rho=-0.4, m=0.0, sigma=0.15)
        chk_bad = gm.check_calendar_spread_arbitrage(p1, 0.25, p2_bad, 0.50)
        self.assertFalse(chk_bad.is_arbitrage_free)
        self.assertLess(chk_bad.min_diff_w2_minus_w1, 0.0)
        self.assertGreater(len(chk_bad.violations), 0)

    def test_sabr_atm_continuity_and_skew(self) -> None:
        params = gm.SABRParams(alpha=0.20, beta=0.7, rho=-0.5, nu=0.4)
        f, t = 100.0, 0.5
        iv_atm = gm.sabr_implied_vol(f, f, t, params)
        iv_near_atm = gm.sabr_implied_vol(f, f * (1.0 + 1e-6), t, params)
        self.assertAlmostEqual(iv_atm, iv_near_atm, places=5)

        # Negative rho => downward skew
        iv_low = gm.sabr_implied_vol(f, 85.0, t, params)
        iv_high = gm.sabr_implied_vol(f, 115.0, t, params)
        self.assertGreater(iv_low, iv_atm)
        self.assertGreater(iv_atm, iv_high)

        # Lognormal limit: beta=1, nu=0 => exact constant vol alpha
        lognorm = gm.SABRParams(alpha=0.22, beta=1.0, rho=0.0, nu=0.0)
        self.assertAlmostEqual(gm.sabr_implied_vol(100.0, 80.0, 1.0, lognorm), 0.22, places=12)
        self.assertAlmostEqual(gm.sabr_implied_vol(100.0, 100.0, 1.0, lognorm), 0.22, places=12)


class TestCboeAlignedGEXVEXCharmEngine(unittest.TestCase):
    def test_exact_gex_vex_charm_units_and_signs(self) -> None:
        spot, strike, t, iv = 500.0, 510.0, 30.0 / 252.0, 0.20
        c = gm.OptionContractSnapshot(
            strike=strike,
            expiry_years=t,
            option_type="call",
            iv=iv,
            open_interest=1000.0,
            expiry_label="30DTE",
            dealer_net_contracts=1000.0,
        )
        rep = gm.compute_dealer_exposure_report(
            underlying_symbol="SPY",
            spot=spot,
            contracts=[c],
            expiry_scope="SINGLE_EXPIRY",
            counterparty_mode="KNOWN_DEALER_NET",
            rate=0.04,
            spot_move_pct=0.01,
            vol_shock_abs=0.01,
            trading_days_per_year=252.0,
            underlying_liquidity_dollars=1e9,
        )
        self.assertTrue(rep.point_estimate_valid)
        self.assertIsNotNone(rep.known_dealer_estimate)
        est = rep.known_dealer_estimate
        assert est is not None

        g = gm.bsm_price_and_greeks(spot, strike, t, 0.04, iv, "call")
        expected_gex = 1000.0 * 100.0 * g.gamma * spot * spot * 0.01
        expected_vex = 1000.0 * 100.0 * g.vanna * spot * 0.01
        expected_charm = 1000.0 * 100.0 * g.charm * spot * (1.0 / 252.0)

        self.assertAlmostEqual(est.gex_dollars, expected_gex, places=6)
        self.assertAlmostEqual(est.vex_dollars, expected_vex, places=6)
        self.assertAlmostEqual(est.charm_dollars, expected_charm, places=6)
        self.assertGreater(est.gex_dollars, 0.0)
        self.assertFalse(rep.acceleration_trigger_allowed)

    def test_cboe_multi_strike_offset(self) -> None:
        """Mirror Cboe 2023-08-15: 4440 Put dealer net short (-3,337) is offset
        by long gamma at other strikes, yielding positive net book GEX."""
        spot = 4451.0
        t_0dte = 1.0 / (252.0 * 6.5)  # ~1 hour left
        contracts = [
            gm.OptionContractSnapshot(
                strike=4440.0,
                expiry_years=t_0dte,
                option_type="put",
                iv=0.14,
                open_interest=107779.0,
                expiry_label="0DTE",
                dealer_net_contracts=-3337.0,
            ),
            gm.OptionContractSnapshot(
                strike=4450.0,
                expiry_years=t_0dte,
                option_type="put",
                iv=0.13,
                open_interest=80000.0,
                expiry_label="0DTE",
                dealer_net_contracts=5000.0,
            ),
            gm.OptionContractSnapshot(
                strike=4460.0,
                expiry_years=t_0dte,
                option_type="call",
                iv=0.13,
                open_interest=60000.0,
                expiry_label="0DTE",
                dealer_net_contracts=4000.0,
            ),
        ]
        rep = gm.compute_dealer_exposure_report(
            underlying_symbol="SPX",
            spot=spot,
            contracts=contracts,
            expiry_scope="0DTE_ONLY",
            counterparty_mode="KNOWN_DEALER_NET",
            underlying_liquidity_dollars=400e9,
        )
        est = rep.known_dealer_estimate
        assert est is not None
        # Single strike 4440 is negative, yet full-book net GEX is positive!
        self.assertLess(est.per_strike_gex[4440.0], 0.0)
        self.assertGreater(est.gex_dollars, 0.0)
        self.assertIn("ONLY 0DTE", rep.uncovered_scope_note)

    def test_unobserved_counterparty_refuses_fake_point_claim(self) -> None:
        contracts = [
            gm.OptionContractSnapshot(
                strike=4440.0,
                expiry_years=1.0 / 252.0,
                option_type="put",
                iv=0.15,
                open_interest=50000.0,
                expiry_label="0DTE",
                dealer_net_contracts=None,
            ),
            gm.OptionContractSnapshot(
                strike=4460.0,
                expiry_years=1.0 / 252.0,
                option_type="call",
                iv=0.14,
                open_interest=45000.0,
                expiry_label="0DTE",
                dealer_net_contracts=None,
            ),
        ]
        rep = gm.compute_dealer_exposure_report(
            underlying_symbol="SPX",
            spot=4450.0,
            contracts=contracts,
            expiry_scope="0DTE_ONLY",
            counterparty_mode="UNOBSERVED_ASSUMPTION_ENVELOPE",
            underlying_liquidity_dollars=400e9,
        )
        self.assertFalse(rep.point_estimate_valid)
        self.assertIsNone(rep.known_dealer_estimate)
        self.assertTrue(rep.gex_sign_can_flip)
        self.assertLess(rep.gex_interval[0], 0.0)
        self.assertGreater(rep.gex_interval[1], 0.0)
        self.assertFalse(rep.acceleration_trigger_allowed)

        # Requesting KNOWN_DEALER_NET without dealer_net_contracts must raise ValueError
        with self.assertRaises(ValueError):
            gm.compute_dealer_exposure_report(
                underlying_symbol="SPX",
                spot=4450.0,
                contracts=contracts,
                expiry_scope="0DTE_ONLY",
                counterparty_mode="KNOWN_DEALER_NET",
            )

    def test_hedging_impact_ratio_thick_vs_thin_book(self) -> None:
        c = gm.OptionContractSnapshot(
            strike=100.0,
            expiry_years=5.0 / 252.0,
            option_type="call",
            iv=0.25,
            open_interest=50000.0,
            expiry_label="5DTE",
            dealer_net_contracts=-50000.0,
        )
        thick_rep = gm.compute_dealer_exposure_report(
            underlying_symbol="LARGE_CAP",
            spot=100.0,
            contracts=[c],
            expiry_scope="SINGLE_EXPIRY",
            counterparty_mode="KNOWN_DEALER_NET",
            underlying_liquidity_dollars=1e11,  # $100B deep liquidity
        )
        thin_rep = gm.compute_dealer_exposure_report(
            underlying_symbol="THIN_CAP",
            spot=100.0,
            contracts=[c],
            expiry_scope="SINGLE_EXPIRY",
            counterparty_mode="KNOWN_DEALER_NET",
            underlying_liquidity_dollars=5e7,  # $50M thin liquidity
        )
        assert thick_rep.known_dealer_estimate is not None
        assert thin_rep.known_dealer_estimate is not None
        self.assertLess(thick_rep.known_dealer_estimate.gex_dollars, 0.0)
        self.assertEqual(thick_rep.known_dealer_estimate.impact_classification, "ABSORBED_LOW_IMPACT")
        self.assertEqual(thin_rep.known_dealer_estimate.impact_classification, "ELEVATED_SQUEEZE_CAPABLE_IMPACT")
        self.assertGreater(
            thin_rep.known_dealer_estimate.hedging_impact_ratio,  # type: ignore[arg-type]
            thick_rep.known_dealer_estimate.hedging_impact_ratio,  # type: ignore[arg-type]
        )
        self.assertFalse(thick_rep.acceleration_trigger_allowed)
        self.assertFalse(thin_rep.acceleration_trigger_allowed)


if __name__ == "__main__":
    unittest.main()
