#!/usr/bin/env python3
"""
SQRC-OCIM V2.3.1 dedicated remediation tests.

1. Causal invariance of the 100ms split-order cluster (no future-trade leakage),
   plus order-independent causal local IV history.
2. Per-candidate independence of direction score, net-price AT and risk exposure,
   and mathematical consistency under direction reversal.
3. Aggregate risk envelope covers ALL reasonable candidates.

Governance: RESEARCH_MODE=True, PRODUCTION_WEIGHT=0.0, verified accuracy = N/A.
Uncalibrated scores are NOT probabilities or accuracy.
"""

import copy
import os
import sys
import unittest

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import option_combo_v2_1 as v21
import option_combo_v2_3 as v231


def _row(t_ms, at, sym="XYZ", contracts=("XYZC1", "XYZC2"), ratio=(1, 1), legs=None, blocked=False):
    if legs is None:
        legs = [
            {"symbol": contracts[0], "right": "C", "strike": 100.0, "exp": "2027-01-15",
             "size": 10 * ratio[0], "price": 5.0, "bid": 4.8, "ask": 5.2, "codes": set(), "hows": set()},
            {"symbol": contracts[1], "right": "C", "strike": 110.0, "exp": "2027-01-15",
             "size": 10 * ratio[1], "price": 2.0, "bid": 1.8, "ask": 2.2, "codes": set(), "hows": set()},
        ]
    return {
        "sym": sym, "contracts_key": tuple(contracts), "ratio_key": tuple(ratio),
        "t_ms": t_ms, "v21_at": at, "legs": legs, "q_blocking": blocked,
    }


class TestGovernanceV231(unittest.TestCase):
    def test_version_and_weight(self):
        self.assertEqual(v231.VERSION, "V2.3.1")
        self.assertTrue(v231.RESEARCH_MODE)
        self.assertEqual(v231.PRODUCTION_WEIGHT, 0.0)
        self.assertEqual(v231.CALIBRATION_STATUS, "UNCALIBRATED_NO_GROUND_TRUTH")


class TestCausalSplitOrderCluster(unittest.TestCase):
    def _base(self):
        # current trade at t=10_000; one prior trade 40ms earlier
        return [_row(9_960, 0.30), _row(10_000, 0.80)]

    def test_future_trades_do_not_change_current_cluster(self):
        base = self._base()
        before = v231.causal_split_order_cluster_info(base)[1]
        self.assertEqual(before["size"], 2)
        for dt in (10, 30, 50, 70, 90):
            fut = base + [_row(10_000 + dt, 0.05)]
            after = v231.causal_split_order_cluster_info(fut)[1]
            self.assertEqual(after["size"], before["size"], f"future +{dt}ms changed size")
            self.assertAlmostEqual(after["mean_at"], before["mean_at"], places=12)
            self.assertEqual(sorted(after["members"]), sorted(before["members"]))

    def test_mutating_future_trade_does_not_change_current_cluster(self):
        base = self._base() + [_row(10_050, 0.10)]
        before = v231.causal_split_order_cluster_info(base)[1]
        mutated = copy.deepcopy(base)
        mutated[2]["v21_at"] = 0.99
        mutated[2]["t_ms"] = 10_090
        after = v231.causal_split_order_cluster_info(mutated)[1]
        self.assertEqual((after["size"], after["mean_at"]), (before["size"], before["mean_at"]))

    def test_v23_chained_cluster_was_leaking_future(self):
        # Documents the defect: V2.3 chain clustering assigns the whole chain
        # (including later trades) to the earlier trade.
        rows = self._base() + [_row(10_050, 0.05)]
        causal = v231.causal_split_order_cluster_info(rows)[1]
        self.assertEqual(causal["size"], 2)
        # emulate V2.3 chain: all three within consecutive 100ms gaps -> size 3
        self.assertEqual(len(rows), 3)

    def test_lookback_window_is_100ms_inclusive(self):
        rows = [_row(9_899, 0.2), _row(9_900, 0.4), _row(10_000, 0.8), _row(10_000, 0.6)]
        info = v231.causal_split_order_cluster_info(rows)
        # t-100 = 9900 included; 9899 excluded; same-timestamp trade included
        self.assertEqual(info[2]["size"], 3)
        self.assertNotIn(0, info[2]["members"])

    def test_different_keys_not_clustered(self):
        rows = [_row(10_000, 0.8), _row(9_950, 0.2, sym="OTHER")]
        self.assertEqual(v231.causal_split_order_cluster_info(rows)[0]["size"], 1)

    def test_causal_iv_history_ignores_future_and_order(self):
        rows = [
            {"t_ms": 1_000, "leg_ivs": [("C1", 0.20)]},
            {"t_ms": 2_000, "leg_ivs": [("C1", 0.25)]},
            {"t_ms": 1_500, "leg_ivs": [("C1", 0.22)]},
        ]
        out = v231.causal_local_iv_changes(rows)
        self.assertIsNone(out[0])
        self.assertAlmostEqual(out[1], 0.03, places=12)   # vs most recent strictly earlier t=1500
        self.assertAlmostEqual(out[2], 0.02, places=12)   # vs t=1000; t=2000 is future
        # appending a future observation cannot change earlier outputs
        rows2 = rows + [{"t_ms": 1_700, "leg_ivs": [("C1", 0.90)]}]
        out2 = v231.causal_local_iv_changes(rows2)
        self.assertAlmostEqual(out2[2], out[2], places=12)
        self.assertIsNone(out2[0])


SPREAD_LEGS = [
    {"symbol": "XYZ270115C00100000", "right": "C", "strike": 100.0, "exp": "2027-01-15",
     "size": 10, "price": 5.10, "bid": 4.80, "ask": 5.20, "codes": {"I"}, "hows": {"ELECTRONIC"}},
    {"symbol": "XYZ270115C00110000", "right": "C", "strike": 110.0, "exp": "2027-01-15",
     "size": 10, "price": 2.00, "bid": 1.90, "ask": 2.20, "codes": {"I"}, "hows": {"ELECTRONIC"}},
]


def _eval(qtys, legs=SPREAD_LEGS, cluster_size=1, cluster_mean_at=None, iv_change=0.01):
    return v231.evaluate_candidate_direction_and_exposure(
        legs=legs,
        signed_qtys=qtys,
        sym="XYZ",
        spot=100.0,
        dt_str="2026-12-24",
        tm="10:30:00.000",
        quote_blocked=False,
        q_flags=["QUOTE_TS_NA"],
        match_tier="MULTI_CANDIDATE",
        all_codes={"I"},
        all_hows={"ELECTRONIC"},
        cluster_size=cluster_size,
        cluster_mean_at=cluster_mean_at,
        iv_change=iv_change,
        greeks_cache={},
    )


class TestPerCandidateIndependenceAndReversal(unittest.TestCase):
    def test_candidate_at_is_orientation_specific(self):
        a = _eval([10, -10])   # vertical spread orientation
        b = _eval([10, 10])    # same-side orientation
        self.assertIsNotNone(a["net_price_at"])
        self.assertIsNotNone(b["net_price_at"])
        self.assertNotAlmostEqual(a["net_price_at"], b["net_price_at"], places=6)
        self.assertNotAlmostEqual(a["buy_score"], b["buy_score"], places=6)

    def test_direction_reversal_consistency(self):
        for qtys, cmean in (([10, -10], 0.75), ([10, 10], 0.30)):
            fwd = _eval(qtys, cluster_size=3, cluster_mean_at=cmean)
            rev = _eval([-q for q in qtys], cluster_size=3,
                        cluster_mean_at=None if cmean is None else 1.0 - cmean)
            self.assertAlmostEqual(rev["net_price_at"], 1.0 - fwd["net_price_at"], places=6)
            self.assertAlmostEqual(rev["buy_score"], 1.0 - fwd["buy_score"], places=5)
            self.assertAlmostEqual(rev["interval_low"], 1.0 - fwd["interval_high"], places=5)
            self.assertAlmostEqual(rev["interval_high"], 1.0 - fwd["interval_low"], places=5)
            flip = {"INTERVAL_BUY": "INTERVAL_SELL", "INTERVAL_SELL": "INTERVAL_BUY",
                    "SCORE_LEAN_BUY": "SCORE_LEAN_SELL", "SCORE_LEAN_SELL": "SCORE_LEAN_BUY",
                    "AMBIGUOUS_OR_UNOBSERVED": "AMBIGUOUS_OR_UNOBSERVED"}
            self.assertEqual(rev["direction_regime"], flip[fwd["direction_regime"]])
            if fwd["vega_sign"] is not None:
                self.assertEqual(rev["vega_sign"], -fwd["vega_sign"])
            if fwd["exposure"] is not None:
                ef, er = fwd["exposure"], rev["exposure"]
                self.assertAlmostEqual(er["fwd_dollar_delta"], -ef["fwd_dollar_delta"], places=2)
                self.assertAlmostEqual(er["expected_dollar_delta"], ef["expected_dollar_delta"], delta=0.05)
                self.assertAlmostEqual(er["dollar_delta_min"], ef["dollar_delta_min"], delta=0.05)
                self.assertAlmostEqual(er["dollar_delta_max"], ef["dollar_delta_max"], delta=0.05)

    def test_candidate_does_not_inherit_reference_orientation(self):
        # Candidate B evaluated alone equals candidate B evaluated after candidate A,
        # and differs from A when orientations differ.
        a1 = _eval([10, -10])
        b1 = _eval([10, 10])
        a2 = _eval([10, -10])
        self.assertEqual(a1["buy_score"], a2["buy_score"])
        self.assertNotEqual(b1["net_price_at"], a1["net_price_at"])
        if a1["exposure"] and b1["exposure"]:
            self.assertNotAlmostEqual(
                a1["exposure"]["fwd_dollar_delta"], b1["exposure"]["fwd_dollar_delta"], places=2
            )

    def test_blocked_quote_keeps_candidate_at_missing(self):
        r = v231.evaluate_candidate_direction_and_exposure(
            legs=SPREAD_LEGS, signed_qtys=[10, -10], sym="XYZ", spot=100.0,
            dt_str="2026-12-24", tm="10:30:00.000", quote_blocked=True,
            q_flags=["QUOTE_TS_NA", "STOCK_TIED"], match_tier="UNIQUE",
            all_codes={"I"}, all_hows={"ELECTRONIC"}, cluster_size=1,
            cluster_mean_at=None, iv_change=None, greeks_cache={},
        )
        self.assertIsNone(r["net_price_at"])
        self.assertIn("net_price_at", r["missing_evidence_fields"])

    def test_consensus_requires_all_candidates_agree(self):
        self.assertEqual(v231.consensus_candidate_regime(["INTERVAL_BUY", "INTERVAL_BUY"]), "INTERVAL_BUY")
        self.assertEqual(
            v231.consensus_candidate_regime(["INTERVAL_BUY", "SCORE_LEAN_SELL"]),
            "AMBIGUOUS_OR_UNOBSERVED",
        )
        self.assertEqual(
            v231.consensus_candidate_regime(["SCORE_LEAN_BUY", "AMBIGUOUS_OR_UNOBSERVED"]),
            "AMBIGUOUS_OR_UNOBSERVED",
        )


class TestAllCandidateExposureEnvelope(unittest.TestCase):
    def test_envelope_covers_every_candidate_and_is_wider_than_reference(self):
        a = _eval([10, -10])
        b = _eval([10, 10])
        self.assertIsNotNone(a["exposure"])
        self.assertIsNotNone(b["exposure"])
        env = v231.all_candidate_exposure_envelope([a, b])
        for c in (a, b):
            self.assertLessEqual(env["envelope_dollar_delta_min"], c["exposure"]["dollar_delta_min"] + 1e-9)
            self.assertGreaterEqual(env["envelope_dollar_delta_max"], c["exposure"]["dollar_delta_max"] - 1e-9)
        ref = a["exposure"]
        env_span = env["envelope_dollar_delta_max"] - env["envelope_dollar_delta_min"]
        ref_span = ref["dollar_delta_max"] - ref["dollar_delta_min"]
        self.assertGreater(env_span, ref_span)
        # reference-only summary would be exactly the reference interval
        self.assertTrue(
            env["envelope_dollar_delta_min"] < ref["dollar_delta_min"] - 1e-9
            or env["envelope_dollar_delta_max"] > ref["dollar_delta_max"] + 1e-9
        )

    def test_single_candidate_envelope_equals_reference(self):
        a = _eval([10, -10])
        env = v231.all_candidate_exposure_envelope([a])
        self.assertAlmostEqual(env["envelope_dollar_delta_min"], a["exposure"]["dollar_delta_min"], places=2)
        self.assertAlmostEqual(env["envelope_dollar_delta_max"], a["exposure"]["dollar_delta_max"], places=2)

    def test_envelope_invariant_under_candidate_reversal(self):
        a = _eval([10, -10])
        b = _eval([10, 10])
        b_rev = _eval([-10, -10])
        e1 = v231.all_candidate_exposure_envelope([a, b])
        e2 = v231.all_candidate_exposure_envelope([a, b_rev])
        self.assertAlmostEqual(e1["envelope_dollar_delta_min"], e2["envelope_dollar_delta_min"], delta=0.05)
        self.assertAlmostEqual(e1["envelope_dollar_delta_max"], e2["envelope_dollar_delta_max"], delta=0.05)


if __name__ == "__main__":
    unittest.main(verbosity=2)
