#!/usr/bin/env python3
"""
Mathematical Unit Tests, Edge-Case Tests, and Payoff-Curve Verification
for SQRC Option Combo Identification V2.1 (research/option_combo_v2_1.py).
"""

import json
import math
import unittest
from decimal import Decimal

import option_combo_v2_1 as v21


class TestDecimalNetPriceBoundaries(unittest.TestCase):
    def _make_vert(self, p_lo, b_lo, a_lo, p_hi, b_hi, a_hi, sz=10):
        return [
            {"right": "C", "strike": 100.0, "exp": "2027-01-15", "size": sz, "price": p_lo, "bid": b_lo, "ask": a_lo},
            {"right": "C", "strike": 105.0, "exp": "2027-01-15", "size": sz, "price": p_hi, "bid": b_hi, "ask": a_hi},
        ]

    def test_exact_040_and_060_boundaries(self):
        # NetBid = 10*(5.0 - 3.5) = 15, NetAsk = 10*(6.0 - 2.5) = 35, Spread = 20
        # AT = 0.40 => NetPrice = 15 + 8 = 23 => p_lo - p_hi = 2.30
        legs_040 = self._make_vert(5.30, 5.00, 6.00, 3.00, 2.50, 3.50, sz=10)
        res = v21.compute_decimal_net_price(legs_040, [10, -10])
        self.assertEqual(res.at, Decimal("0.4"))
        self.assertEqual(res.zone, "LOW")
        self.assertTrue(res.boundary_sensitive)

        # AT = 0.60 => NetPrice = 15 + 12 = 27 => p_lo - p_hi = 2.70
        legs_060 = self._make_vert(5.70, 5.00, 6.00, 3.00, 2.50, 3.50, sz=10)
        res2 = v21.compute_decimal_net_price(legs_060, [10, -10])
        self.assertEqual(res2.at, Decimal("0.6"))
        self.assertEqual(res2.zone, "HIGH")
        self.assertTrue(res2.boundary_sensitive)

    def test_strict_mid_and_just_outside_boundaries(self):
        # AT = 0.400001 => MID, boundary_sensitive=True
        legs_mid = self._make_vert(5.300002, 5.00, 6.00, 3.00, 2.50, 3.50, sz=10)
        r_mid = v21.compute_decimal_net_price(legs_mid, [10, -10])
        self.assertEqual(r_mid.zone, "MID")
        self.assertTrue(r_mid.boundary_sensitive)

        # AT = 0.399999 => LOW, boundary_sensitive=True
        legs_lo = self._make_vert(5.299998, 5.00, 6.00, 3.00, 2.50, 3.50, sz=10)
        r_lo = v21.compute_decimal_net_price(legs_lo, [10, -10])
        self.assertEqual(r_lo.zone, "LOW")
        self.assertTrue(r_lo.boundary_sensitive)

        # AT = 0.85 => HIGH, NOT boundary_sensitive
        legs_hi = self._make_vert(5.70, 5.00, 6.00, 2.50, 2.50, 3.50, sz=10)
        # NetPrice = 32, NetBid = 15, NetAsk = 35 => AT = 17/20 = 0.85
        r_hi = v21.compute_decimal_net_price(legs_hi, [10, -10])
        self.assertEqual(r_hi.at, Decimal("0.85"))
        self.assertEqual(r_hi.zone, "HIGH")
        self.assertFalse(r_hi.boundary_sensitive)

    def test_outside_nbbo_and_negative_weight_swap(self):
        # Negative weight leg uses Ask for NetBid and Bid for NetAsk
        legs = self._make_vert(8.00, 5.00, 6.00, 2.00, 2.50, 3.50, sz=1)
        res = v21.compute_decimal_net_price(legs, [1, -1])
        self.assertEqual(res.net_bid, Decimal("1.50"))  # 5.00 - 3.50
        self.assertEqual(res.net_ask, Decimal("3.50"))  # 6.00 - 2.50
        self.assertEqual(res.net_price, Decimal("6.00"))
        self.assertEqual(res.zone, "OUTSIDE")


class TestIronPayoffAndGreeksSign(unittest.TestCase):
    def _build_iron_condor(self, S=7000.0, T=30.0 / 365.0, sigma=0.18):
        r, q = 0.043, 0.013
        strikes = [(6800.0, "P"), (6950.0, "P"), (7050.0, "C"), (7200.0, "C")]
        legs = []
        for K, right in strikes:
            p = v21.bsm_european_price(right, S, K, T, r, q, sigma)
            legs.append({
                "symbol": f"SPXW270123{right}{int(K*1000):08d}",
                "right": right, "strike": K, "exp": "2027-01-23",
                "size": 10, "price": p, "bid": p * 0.98, "ask": p * 1.02,
            })
        return legs

    def _build_iron_butterfly(self, S=7000.0, T=30.0 / 365.0, sigma=0.18):
        r, q = 0.043, 0.013
        strikes = [(6850.0, "P"), (7000.0, "P"), (7000.0, "C"), (7150.0, "C")]
        legs = []
        for K, right in strikes:
            p = v21.bsm_european_price(right, S, K, T, r, q, sigma)
            legs.append({
                "symbol": f"SPXW270123{right}{int(K*1000):08d}",
                "right": right, "strike": K, "exp": "2027-01-23",
                "size": 10, "price": p, "bid": p * 0.98, "ask": p * 1.02,
            })
        return legs

    def test_iron_condor_both_orientations(self):
        legs = self._build_iron_condor()
        # Long wings + Short body (+10, -10, -10, +10) => SHORT_VOL / PIN_AT_MIDDLE
        q_credit = [10, -10, -10, 10]
        curv_dir, curv_val = v21.verify_vol_payoff_curvature(legs, q_credit)
        self.assertEqual(curv_dir, "SHORT_VOL / PIN_AT_MIDDLE")
        self.assertGreater(curv_val, 0.0)
        g_credit = v21.compute_combo_greeks(legs, q_credit, "SPX", 7000.0, "2026-12-24", "10:00:00.000")
        self.assertLess(g_credit["gamma"], 0.0)
        self.assertLess(g_credit["vega"], 0.0)

        # Short wings + Long body (-10, +10, +10, -10) => LONG_VOL / AWAY_FROM_MIDDLE
        q_debit = [-10, 10, 10, -10]
        curv_dir2, curv_val2 = v21.verify_vol_payoff_curvature(legs, q_debit)
        self.assertEqual(curv_dir2, "LONG_VOL / AWAY_FROM_MIDDLE")
        self.assertLess(curv_val2, 0.0)
        g_debit = v21.compute_combo_greeks(legs, q_debit, "SPX", 7000.0, "2026-12-24", "10:00:00.000")
        self.assertGreater(g_debit["gamma"], 0.0)
        self.assertGreater(g_debit["vega"], 0.0)

    def test_iron_butterfly_both_orientations(self):
        legs = self._build_iron_butterfly()
        q_credit = [10, -10, -10, 10]
        curv_dir, curv_val = v21.verify_vol_payoff_curvature(legs, q_credit)
        self.assertEqual(curv_dir, "SHORT_VOL / PIN_AT_MIDDLE")
        self.assertGreater(curv_val, 0.0)
        g_credit = v21.compute_combo_greeks(legs, q_credit, "SPX", 7000.0, "2026-12-24", "10:00:00.000")
        self.assertLess(g_credit["gamma"], 0.0)
        self.assertLess(g_credit["vega"], 0.0)

        q_debit = [-10, 10, 10, -10]
        curv_dir2, curv_val2 = v21.verify_vol_payoff_curvature(legs, q_debit)
        self.assertEqual(curv_dir2, "LONG_VOL / AWAY_FROM_MIDDLE")
        self.assertLess(curv_val2, 0.0)
        g_debit = v21.compute_combo_greeks(legs, q_debit, "SPX", 7000.0, "2026-12-24", "10:00:00.000")
        self.assertGreater(g_debit["gamma"], 0.0)
        self.assertGreater(g_debit["vega"], 0.0)


class TestOtherPayoffs(unittest.TestCase):
    def test_box_spread_constant_payoff(self):
        legs = [
            {"right": "C", "strike": 100.0, "size": 1},
            {"right": "C", "strike": 110.0, "size": 1},
            {"right": "P", "strike": 100.0, "size": 1},
            {"right": "P", "strike": 110.0, "size": 1},
        ]
        q = [1, -1, -1, 1]
        for st in [50.0, 99.0, 100.0, 105.0, 110.0, 150.0]:
            self.assertAlmostEqual(v21.terminal_payoff_at(legs, q, st), 10.0, places=6)

    def test_vertical_spread_monotonic_bullish(self):
        legs = [
            {"right": "C", "strike": 100.0, "size": 1},
            {"right": "C", "strike": 110.0, "size": 1},
        ]
        q = [1, -1]
        self.assertAlmostEqual(v21.terminal_payoff_at(legs, q, 90.0), 0.0)
        self.assertAlmostEqual(v21.terminal_payoff_at(legs, q, 105.0), 5.0)
        self.assertAlmostEqual(v21.terminal_payoff_at(legs, q, 120.0), 10.0)

    def test_butterfly_and_condor_curvature(self):
        bfly = [
            {"right": "C", "strike": 100.0, "size": 1},
            {"right": "C", "strike": 105.0, "size": 2},
            {"right": "C", "strike": 110.0, "size": 1},
        ]
        d1, c1 = v21.verify_vol_payoff_curvature(bfly, [1, -2, 1])
        self.assertEqual(d1, "SHORT_VOL / PIN_AT_MIDDLE")
        self.assertGreater(c1, 0.0)


class TestSettlementAndEarlyClose(unittest.TestCase):
    def test_christmas_eve_early_close_0dte(self):
        # Equity / SPXW closes 13:00 ET on 2026-12-24
        T_eq, lbl_eq = v21.compute_exact_time_to_expiry(
            "2026-12-24", "12:00:00.000", "NVDA", "NVDA261224C00140000", "2026-12-24"
        )
        self.assertEqual(lbl_eq, "PM_1300_EARLY")
        self.assertAlmostEqual(T_eq * 365.0 * 24.0, 1.0, places=5)  # exactly 1 hour left

        # ETF closes 13:15 ET on 2026-12-24
        T_etf, lbl_etf = v21.compute_exact_time_to_expiry(
            "2026-12-24", "12:00:00.000", "SPY", "SPY261224C00600000", "2026-12-24"
        )
        self.assertEqual(lbl_etf, "PM_1315_EARLY")
        self.assertAlmostEqual(T_etf * 365.0 * 24.0, 1.25, places=5)  # 1.25 hours left

        # Floor at 60 seconds when trade is right at/after close
        T_floor, _ = v21.compute_exact_time_to_expiry(
            "2026-12-24", "13:00:05.000", "NVDA", "NVDA261224C00140000", "2026-12-24"
        )
        self.assertAlmostEqual(T_floor, 60.0 / (365.0 * 86400.0), places=10)

    def test_am_vs_pm_spx_settlement(self):
        # 2027-01-15 is 3rd Friday of Jan 2027 -> SPX root is AM 09:30 ET
        _, lbl_am = v21.get_settlement_info("SPX", "SPX270115C07000000", "2027-01-15")
        self.assertEqual(lbl_am, "AM_0930")
        # SPXW root on same date is PM 16:00 ET
        _, lbl_pm = v21.get_settlement_info("SPX", "SPXW270115C07000000", "2027-01-15")
        self.assertEqual(lbl_pm, "PM_1600")


class TestAmericanVsEuropeanPricing(unittest.TestCase):
    def test_american_put_ge_european_put_and_early_exercise_premium(self):
        S, K, T, r, q, sigma = 80.0, 120.0, 1.0, 0.043, 0.0, 0.25
        euro_p = v21.bsm_european_price("P", S, K, T, r, q, sigma)
        amer_p = v21.crr_american_price("P", S, K, T, r, q, sigma, steps=100)
        # Deep ITM American Put must exceed European Put and be >= intrinsic (40.0)
        self.assertGreater(amer_p, euro_p + 0.5)
        self.assertGreaterEqual(amer_p, K - S - 1e-9)

    def test_american_call_no_div_equals_european(self):
        S, K, T, r, q, sigma = 100.0, 100.0, 0.5, 0.043, 0.0, 0.30
        euro_c = v21.bsm_european_price("C", S, K, T, r, q, sigma)
        amer_c = v21.crr_american_price("C", S, K, T, r, q, sigma, steps=100)
        self.assertAlmostEqual(amer_c, euro_c, places=6)


class TestGovernanceAndReclassifications(unittest.TestCase):
    def test_incomplete_box_reclassification(self):
        legs = [
            {"symbol": "SPX270115C07000000", "right": "C", "strike": 7000.0, "exp": "2027-01-15",
             "size": 10, "price": 100.0, "bid": 99.0, "ask": 101.0, "codes": {"f"}, "hows": set()},
            {"symbol": "SPX270115P07100000", "right": "P", "strike": 7100.0, "exp": "2027-01-15",
             "size": 10, "price": 150.0, "bid": 149.0, "ask": 151.0, "codes": {"f"}, "hows": set()},
        ]
        flags, blocking = v21.assess_quote_quality(legs, "Box (financing)", "NEUTRAL", False)
        self.assertTrue(blocking)
        self.assertIn("INCOMPLETE", flags)
        self.assertIn("INCOMPLETE_BOX_LEGS", flags)
        sm = v21.identify_structure(legs, "Box (financing)", False)
        self.assertEqual(sm.primary, "POTENTIAL_BOX")
        self.assertFalse(sm.is_complete_structure)

    def test_multi_candidate_per_candidate_greeks_and_quote_ts_cap_on_benchmark(self):
        with open("/tmp/opt_eval/v2_1_summary.json", encoding="utf-8") as f:
            s = json.load(f)
        # Confidence HIGH must be strictly 0 when QUOTE_TS_NA
        self.assertEqual(s["confidence_counts"].get("HIGH", 0), 0)
        # Three structure tiers must sum to total tickets
        tiers = s["structure_match_tiers"]
        self.assertEqual(
            tiers["unique_count"] + tiers["multi_candidate_count"] + tiers["unrecognized_count"],
            s["total_tickets"],
        )
        self.assertAlmostEqual(
            tiers["unique_pct"] + tiers["multi_candidate_pct"] + tiers["unrecognized_pct"],
            100.0, places=1,
        )
        # Per-candidate Greeks populated on multi-candidate combos
        self.assertGreater(s["greeks_summary"]["multi_candidate_per_cand_greeks"], 400)


if __name__ == "__main__":
    unittest.main(verbosity=2)
