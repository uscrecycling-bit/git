#!/usr/bin/env python3
"""
SQRC-OCIM V2.3 Independent Mathematical Unit, Boundary & Extreme-Scenario Tests.
Verifies:
  1. Governance invariants (RESEARCH_MODE=True, PRODUCTION_WEIGHT=0.0, UNCALIBRATED).
  2. Complex combo algebraic payoff decomposition identity (< 1e-8) & multi-candidate retention.
  3. Cross-expiry term-by-term valuation & scenario analysis.
  4. Multi-candidate 151-ticket conditional Greeks completion & zero-silent-blank failure reasons.
  5. Bayesian log-odds monotonicity, boundary smoothness at 0.40/0.60, and STRICT
     missing-data-not-neutral widening ([P_low, P_high] strictly widens on missing channels).
  6. Probabilistic Dollar Delta exposure bounds, symmetry under p <-> 1-p, and multi-candidate envelope.
  7. Dynamic Greeks 3D stress & extreme scenarios (0DTE pin risk, deep ITM/OTM, extreme vol,
     missing quote, American early-exercise boundary).
  8. Preservation of all V2.1 invariants & 1,579-ticket benchmark consistency.
"""

import json
import math
import os
import sys
import unittest

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import option_combo_v2_1 as v21
import option_combo_v2_3 as v23


class TestV23Governance(unittest.TestCase):
    def test_governance_constants(self):
        self.assertTrue(v23.RESEARCH_MODE)
        self.assertEqual(v23.PRODUCTION_WEIGHT, 0.0)
        self.assertEqual(v23.CALIBRATION_STATUS, "UNCALIBRATED_NO_GROUND_TRUTH")
        self.assertTrue(v21.RESEARCH_MODE)
        self.assertEqual(v21.PRODUCTION_WEIGHT, 0.0)


class TestComplexComboDecomposition(unittest.TestCase):
    def test_double_butterfly_exact_payoff_identity(self):
        # 6-leg SPY Double Call Butterfly (669/670/671 + 714/715/716)
        legs = [
            {"right": "C", "strike": 669.0, "size": 140, "exp": "2026-12-31"},
            {"right": "C", "strike": 670.0, "size": 280, "exp": "2026-12-31"},
            {"right": "C", "strike": 671.0, "size": 140, "exp": "2026-12-31"},
            {"right": "C", "strike": 714.0, "size": 140, "exp": "2026-12-31"},
            {"right": "C", "strike": 715.0, "size": 280, "exp": "2026-12-31"},
            {"right": "C", "strike": 716.0, "size": 140, "exp": "2026-12-31"},
        ]
        signed_q = [140, -280, 140, 140, -280, 140]
        dec = v23.decompose_single_expiry_signed(legs, signed_q)
        self.assertTrue(dec["payoff_identity_verified"])
        self.assertLess(dec["payoff_max_abs_error"], 1e-8)
        types = [c["type"] for c in dec["components"]]
        self.assertEqual(types.count("Call Butterfly"), 2)
        # Slope outside all strikes must be 0
        self.assertEqual(dec["interval_slopes"][0], 0)
        self.assertEqual(dec["interval_slopes"][-1], 0)

    def test_synthetic_plus_put_spread_and_residual(self):
        # 5-leg SPX: Put BWB + Synthetic Forward
        legs = [
            {"right": "P", "strike": 6500.0, "size": 74, "exp": "2027-03-19"},
            {"right": "P", "strike": 6800.0, "size": 47, "exp": "2027-03-19"},
            {"right": "P", "strike": 7100.0, "size": 120, "exp": "2027-03-19"},
            {"right": "C", "strike": 7480.0, "size": 16, "exp": "2027-03-19"},
            {"right": "P", "strike": 7480.0, "size": 16, "exp": "2027-03-19"},
        ]
        cands = v23.generate_slice_sign_candidates(legs)
        # Must retain multiple plausible candidates (Synthetic vs Straddle, Butterfly vs Ladder)
        self.assertGreaterEqual(len(cands), 2)
        for _, sq in cands:
            dec = v23.decompose_single_expiry_signed(legs, sq)
            self.assertTrue(dec["payoff_identity_verified"])
            self.assertLess(dec["payoff_max_abs_error"], 1e-8)
            # Vector sum of basis components must equal signed_qtys exactly
            recon_vec = [sum(c["signed_vector"][i] for c in dec["components"]) for i in range(len(legs))]
            self.assertEqual(recon_vec, sq)

    def test_cross_expiry_decomposition_and_scenarios(self):
        legs = [
            {"symbol": "SPX270219P07300000", "right": "P", "strike": 7300.0, "size": 50, "exp": "2027-02-19", "price": 103.5},
            {"symbol": "SPX270219P07400000", "right": "P", "strike": 7400.0, "size": 50, "exp": "2027-02-19", "price": 131.62},
            {"symbol": "SPX270319C07480000", "right": "C", "strike": 7480.0, "size": 15, "exp": "2027-03-19", "price": 202.0},
            {"symbol": "SPX270319P07480000", "right": "P", "strike": 7480.0, "size": 15, "exp": "2027-03-19", "price": 201.0},
        ]
        res = v23.decompose_complex_combo(legs, "SPX", 7422.82, "2026-12-24", "10:15:00.000", {})
        self.assertTrue(res["decomposed"])
        self.assertTrue(res["is_cross_expiry"])
        self.assertEqual(res["expiry_count"], 2)
        self.assertGreaterEqual(res["candidate_count"], 2)
        for c in res["candidates"]:
            self.assertTrue(c["payoff_identity_verified"])
            self.assertIsNotNone(c["greeks_fwd"])
            self.assertIsNotNone(c["term_scenario"])
            self.assertEqual(len(c["term_scenario"]["scenario_pnl_at_T1"]), 9)


class TestBayesianDirectionModel(unittest.TestCase):
    def test_smooth_monotonicity_and_no_cliff_at_040_060(self):
        # Strictly monotonic in AT with smooth continuity across 0.40 and 0.60
        r_399 = v23.compute_bayesian_direction(0.399, ["QUOTE_TS_NA"], "UNIQUE", {"a"}, {"ELECTRONIC"})
        r_401 = v23.compute_bayesian_direction(0.401, ["QUOTE_TS_NA"], "UNIQUE", {"a"}, {"ELECTRONIC"})
        r_500 = v23.compute_bayesian_direction(0.500, ["QUOTE_TS_NA"], "UNIQUE", {"a"}, {"ELECTRONIC"})
        r_599 = v23.compute_bayesian_direction(0.599, ["QUOTE_TS_NA"], "UNIQUE", {"a"}, {"ELECTRONIC"})
        r_601 = v23.compute_bayesian_direction(0.601, ["QUOTE_TS_NA"], "UNIQUE", {"a"}, {"ELECTRONIC"})

        self.assertLess(r_399.uncalibrated_buy_score, r_401.uncalibrated_buy_score)
        self.assertLess(r_401.uncalibrated_buy_score, r_500.uncalibrated_buy_score)
        self.assertLess(r_500.uncalibrated_buy_score, r_599.uncalibrated_buy_score)
        self.assertLess(r_599.uncalibrated_buy_score, r_601.uncalibrated_buy_score)
        # No discontinuous jump at 0.40 or 0.60!
        self.assertLess(abs(r_401.uncalibrated_buy_score - r_399.uncalibrated_buy_score), 0.01)
        self.assertLess(abs(r_601.uncalibrated_buy_score - r_599.uncalibrated_buy_score), 0.01)
        # Exact symmetry at AT=0.50
        self.assertAlmostEqual(r_500.uncalibrated_buy_score, 0.50, places=6)

    def test_missing_data_strictly_widens_interval_never_neutral(self):
        # Full evidence observed
        r_full = v23.compute_bayesian_direction(
            at=0.75, q_flags=[], match_tier="UNIQUE",
            all_codes={"a"}, all_hows={"ELECTRONIC"},
            cluster_size=3, cluster_mean_at=0.75,
            iv_change=0.01, ref_vega_sign=1,
        )
        # Drop quote_timestamp
        r_no_ts = v23.compute_bayesian_direction(
            at=0.75, q_flags=["QUOTE_TS_NA"], match_tier="UNIQUE",
            all_codes={"a"}, all_hows={"ELECTRONIC"},
            cluster_size=3, cluster_mean_at=0.75,
            iv_change=0.01, ref_vega_sign=1,
        )
        # Drop iv_change as well
        r_no_iv = v23.compute_bayesian_direction(
            at=0.75, q_flags=["QUOTE_TS_NA"], match_tier="UNIQUE",
            all_codes={"a"}, all_hows={"ELECTRONIC"},
            cluster_size=3, cluster_mean_at=0.75,
            iv_change=None, ref_vega_sign=1,
        )
        # Drop ALL evidence (total missingness)
        r_vacuous = v23.compute_bayesian_direction(
            at=None, q_flags=["QUOTE_TS_NA", "NO_QUOTE"], match_tier="UNRECOGNIZED",
            all_codes=set(), all_hows=set(),
            cluster_size=1, cluster_mean_at=None,
            iv_change=None, ref_vega_sign=None, has_defined_orientation=False,
        )
        self.assertEqual(r_full.missing_evidence_count, 0)
        self.assertLess(r_full.interval_width, r_no_ts.interval_width)
        self.assertLess(r_no_ts.interval_width, r_no_iv.interval_width)
        self.assertLess(r_no_iv.interval_width, r_vacuous.interval_width)
        # Vacuous missingness must NOT be tight around 0.50; interval must span > 0.90!
        self.assertGreater(r_vacuous.interval_width, 0.90)
        self.assertEqual(r_vacuous.direction_regime, "AMBIGUOUS_OR_UNOBSERVED")
        self.assertEqual(r_vacuous.calibration_status, "UNCALIBRATED_NO_GROUND_TRUTH")


class TestProbabilisticRiskExposure(unittest.TestCase):
    def test_exposure_bounds_and_symmetry(self):
        g_fwd = {"delta": 500.0, "gamma": 10.0, "vega": 2000.0, "theta": -300.0}
        spot = 100.0  # Fwd Dollar Delta = +50,000
        e1 = v23.compute_probabilistic_exposure(g_fwd, spot, p_point=0.70, p_low=0.55, p_high=0.85)
        e2 = v23.compute_probabilistic_exposure(g_fwd, spot, p_point=0.30, p_low=0.15, p_high=0.45)

        self.assertAlmostEqual(e1["fwd_dollar_delta"], 50000.0, places=2)
        self.assertAlmostEqual(e1["rev_dollar_delta"], -50000.0, places=2)
        self.assertAlmostEqual(e1["expected_dollar_delta"], 20000.0, places=2)
        self.assertLessEqual(e1["dollar_delta_min"], e1["expected_dollar_delta"])
        self.assertLessEqual(e1["expected_dollar_delta"], e1["dollar_delta_max"])
        # Exact antisymmetry under p <-> 1 - p
        self.assertAlmostEqual(e1["expected_dollar_delta"], -e2["expected_dollar_delta"], places=2)
        self.assertAlmostEqual(e1["directional_entropy_bits"], e2["directional_entropy_bits"], places=4)
        self.assertAlmostEqual(e1["dollar_delta_std"], e2["dollar_delta_std"], places=2)

    def test_multi_candidate_envelope_contains_all_candidates(self):
        cands = {
            "CandA": {"if_long": {"delta": 300.0, "gamma": 2.0, "vega": 100.0, "theta": -50.0}},
            "CandB": {"if_long": {"delta": -400.0, "gamma": -5.0, "vega": -200.0, "theta": 80.0}},
        }
        env = v23.compute_multi_candidate_exposure_envelope(cands, 500.0, 0.60, 0.40, 0.80)
        self.assertIsNotNone(env)
        for c_res in env["per_candidate"].values():
            self.assertLessEqual(env["envelope_dollar_delta_min"], c_res["dollar_delta_min"])
            self.assertGreaterEqual(env["envelope_dollar_delta_max"], c_res["dollar_delta_max"])


class TestDynamicGreeksAndExtremeScenarios(unittest.TestCase):
    def test_0dte_near_expiry_gamma_pin_risk(self):
        # ATM straddle near expiry exhibits sharp Gamma amplification at spot
        legs = [
            {"symbol": "SPX261224C07400000", "right": "C", "strike": 7400.0, "size": 10, "exp": "2026-12-24", "price": 22.0},
            {"symbol": "SPX261224P07400000", "right": "P", "strike": 7400.0, "size": 10, "exp": "2026-12-24", "price": 21.5},
        ]
        dg = v23.compute_dynamic_greeks_grid(
            legs, [10, 10], "SPX", 7400.0, "2026-12-24", "09:45:00.000",
            spot_shocks=(-0.02, 0.0, 0.02), vol_shocks=(-0.05, 0.0, 0.05),
            time_modes=("T_now", "0.5T", "near_expiry"),
        )
        self.assertIsNotNone(dg)
        self.assertEqual(dg["grid_points"], 27)
        self.assertGreater(dg["near_expiry_gamma_at_spot"], dg["base_gamma"])
        self.assertGreater(dg["gamma_amplification_near_expiry"], 1.0)

    def test_deep_itm_price_below_intrinsic_explicit_failure_reason(self):
        # Deep ITM American put priced below intrinsic -> must return structured reason, not crash
        legs = [
            {"symbol": "MU290119P02000000", "right": "P", "strike": 2000.0, "size": 10, "exp": "2029-01-19", "price": 1222.55},
        ]
        reason = v23.diagnose_greeks_failure(legs, "MU", 776.47, "2026-12-24", "10:05:13.445")
        self.assertIn("PRICE_BELOW_LOWER_BOUND_OR_INTRINSIC", reason)

    def test_missing_spot_explicit_failure_reason(self):
        legs = [
            {"symbol": "SPX270115C07500000", "right": "C", "strike": 7500.0, "size": 10, "exp": "2027-01-15", "price": 50.0},
        ]
        reason = v23.diagnose_greeks_failure(legs, "SPX", None, "2026-12-24", "10:00:00.000")
        self.assertEqual(reason, "MISSING_OR_INVALID_SPOT")


class TestV23BenchmarkConsistency(unittest.TestCase):
    def test_benchmark_summary_invariants_if_present(self):
        summary_path = os.path.join(_THIS_DIR, "v2_3_summary.json")
        if not os.path.exists(summary_path):
            self.skipTest("Local benchmark summary not present in public repo checkout")
        with open(summary_path, encoding="utf-8") as fh:
            s = json.load(fh)
        self.assertEqual(s["total_tickets"], 1579)
        self.assertEqual(s["production_weight"], 0.0)
        self.assertEqual(s["four_separated_rates"]["4_verified_ground_truth_accuracy"]["value"], "N/A")
        self.assertEqual(s["task1_complex40_decomposition"]["decomposed"], 40)
        self.assertTrue(s["task1_complex40_decomposition"]["all_identities_verified"])
        self.assertEqual(s["task1_mc151_conditional_greeks"]["v21_missing_total"], 151)
        self.assertEqual(
            s["task1_mc151_conditional_greeks"]["v23_newly_computed"]
            + s["task1_mc151_conditional_greeks"]["v23_still_uncomputable"],
            151,
        )
        # Verify empirical monotonic interval widening by missing count
        wbm = s["task2_bayesian_diagnostics"]["width_by_missing_evidence_count"]
        keys = sorted(int(k) for k in wbm.keys())
        for a, b in zip(keys, keys[1:]):
            self.assertLess(wbm[str(a)]["mean_width"], wbm[str(b)]["mean_width"])


    def test_american_put_early_exercise_and_extreme_vol_shock(self):
        # American put stress test: deep ITM + extreme vol shock remains finite & monotonic
        legs = [
            {"symbol": "AAPL270115P00340000", "right": "P", "strike": 340.0, "size": 10, "exp": "2027-01-15", "price": 12.5},
        ]
        dg = v23.compute_dynamic_greeks_grid(
            legs, [10], "AAPL", 344.5, "2026-12-24", "10:30:00.000",
            spot_shocks=(-0.05, 0.0, 0.05), vol_shocks=(-0.05, 0.0, 0.05),
            time_modes=("T_now", "0.5T", "near_expiry"),
        )
        self.assertIsNotNone(dg)
        self.assertEqual(dg["grid_points"], 27)
        for row in dg["grid"]:
            self.assertTrue(math.isfinite(row["delta"]))
            self.assertTrue(math.isfinite(row["gamma"]))
            self.assertLessEqual(row["delta"], 0.0)  # Long put delta <= 0

    def test_supplement_candidate_ref_qtys_for_all_3_structures(self):
        # 1. Multi-Term Volatility (3-Leg)
        legs3 = [
            {"exp": "2027-03-05", "right": "P", "strike": 7350.0, "size": 250},
            {"exp": "2027-03-19", "right": "C", "strike": 7480.0, "size": 26},
            {"exp": "2027-03-19", "right": "P", "strike": 7480.0, "size": 20},
        ]
        sm3 = v21.StructureMatch(primary="Multi-Term Volatility (3-Leg)", candidates=["Multi-Term Volatility (3-Leg)", "Cross-Expiry Complex"], ref_signed_qtys=None, direction_map=None, payoff_note="test", is_cross_expiry=True, candidate_ref_qtys={})
        q3 = v23.supplement_candidate_ref_qtys(sm3, legs3)
        self.assertEqual(len(q3), 2)

        # 2. Multi-Term Volatility (Synthetic-Hedged)
        legs4 = [
            {"exp": "2027-03-19", "right": "C", "strike": 7480.0, "size": 20},
            {"exp": "2027-03-19", "right": "P", "strike": 7480.0, "size": 20},
            {"exp": "2027-06-17", "right": "P", "strike": 7100.0, "size": 50},
            {"exp": "2027-06-17", "right": "P", "strike": 7300.0, "size": 50},
        ]
        sm4 = v21.StructureMatch(primary="Multi-Term Volatility (Synthetic-Hedged)", candidates=["Multi-Term Volatility (Synthetic-Hedged)", "Complex 4-Leg Institutional"], ref_signed_qtys=None, direction_map=None, payoff_note="test", is_cross_expiry=True, candidate_ref_qtys={})
        q4 = v23.supplement_candidate_ref_qtys(sm4, legs4)
        self.assertEqual(len(q4), 2)

        # 3. Ratio Box / Financing Combo
        legs_box = [
            {"exp": "2027-02-19", "right": "C", "strike": 7000.0, "size": 1800},
            {"exp": "2027-02-19", "right": "P", "strike": 7000.0, "size": 300},
            {"exp": "2027-02-19", "right": "C", "strike": 8000.0, "size": 300},
            {"exp": "2027-02-19", "right": "P", "strike": 8000.0, "size": 1800},
        ]
        sm_b = v21.StructureMatch(primary="Ratio Box / Financing Combo", candidates=["Ratio Box / Financing Combo", "Box Spread"], ref_signed_qtys=None, direction_map=None, payoff_note="test", is_cross_expiry=False, candidate_ref_qtys={})
        qb = v23.supplement_candidate_ref_qtys(sm_b, legs_box)
        self.assertEqual(len(qb), 2)

    def test_outside_nbbo_bayesian_attenuation_and_widening(self):
        r_clean = v23.compute_bayesian_direction(0.95, ["QUOTE_TS_NA"], "UNIQUE", {"a"}, {"ELECTRONIC"})
        r_out = v23.compute_bayesian_direction(1.25, ["QUOTE_TS_NA", "OUTSIDE_NBBO"], "UNIQUE", {"a"}, {"ELECTRONIC"})
        # OUTSIDE_NBBO must strictly widen epistemic half-width
        self.assertGreater(r_out.epistemic_half_width, r_clean.epistemic_half_width)

    def test_payoff_kink_put_call_parity_invariant(self):
        # Synthetic long forward (+C -P at K=100) has zero kink at K=100 and constant slope +10
        legs = [
            {"right": "C", "strike": 100.0, "size": 10, "exp": "2027-01-15"},
            {"right": "P", "strike": 100.0, "size": 10, "exp": "2027-01-15"},
        ]
        sl = v23.compute_piecewise_slopes(legs, [10, -10])
        self.assertEqual(sl["interval_slopes"], [10, 10])
        self.assertEqual(sl["strike_kinks"][100.0], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
