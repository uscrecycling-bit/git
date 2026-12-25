#!/usr/bin/env python3
"""
SQRC-OCIM V2.3 — Mathematical Research Upgrade
Module: SQRC V3.0 -> SQRC-OIE -> O02/O03
================================================================================
Built strictly on top of option_combo_v2_1.py WITHOUT modifying or overturning
V2.1's baseline algorithms.

Governance:
  RESEARCH_MODE = True
  PRODUCTION_WEIGHT = 0.0
  CALIBRATION_STATUS = "UNCALIBRATED_NO_GROUND_TRUTH"

Key V2.3 Mathematical Additions:
  Task 1: Complex Combo Algebraic Decomposition (single-expiry payoff basis
          decomposition with exact identity verification < 1e-8; cross-expiry
          term-by-term valuation & scenario analysis; multi-candidate retention;
          completion of the 151 missing multi-candidate conditional Greeks with
          explicit structured failure reason codes).
  Task 2: Uncalibrated Bayesian Log-Odds Probabilistic Direction Model
          (6 orthogonal evidence channels; smooth monotonic AT evidence replacing
          0.40/0.60 step jumps; imprecise-probability [P_low, P_high] interval
          where MISSING DATA STRICTLY WIDENS uncertainty and is NEVER treated as
          neutral).
  Task 3: Probabilistic Risk Exposure & Dynamic Greeks Engine
          (Forward +1 / Reverse -1 Greeks & Dollar Delta; E_p[Delta_$], exposure
          [Delta_$_min, Delta_$_max] bounds, binary entropy H_2(p), Bernoulli Std,
          multi-candidate envelope; 3D Spot x Vol x Time dynamic Greeks stress).
  Task 4: Independent Math Verification on 1,579 Dec 24 benchmark tickets,
          strictly separating Structure Coverage Rate, Aggressor Inference Rate,
          Direction Classification Rate, and Verified Ground-Truth Accuracy (N/A).
"""

from __future__ import annotations

import csv
import json
import math
import os
import pickle
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd

# Import V2.1 baseline intact (never overwrite V2.1!)
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import option_combo_v2_1 as v21

# =============================================================================
# Governance Constants
# =============================================================================
VERSION = "V2.3"
MODULE_ID = "SQRC-OCIM V2.3 (SQRC V3.0 -> SQRC-OIE -> O02/O03)"
RESEARCH_MODE: bool = True
PRODUCTION_WEIGHT: float = 0.0
CALIBRATION_STATUS: str = "UNCALIBRATED_NO_GROUND_TRUTH"
CONTRACT_MULTIPLIER: float = v21.CONTRACT_MULTIPLIER

assert v21.RESEARCH_MODE is True and v21.PRODUCTION_WEIGHT == 0.0


# =============================================================================
# Helper Math Utilities
# =============================================================================
def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-min(x, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -60.0))
    return z / (1.0 + z)


def binary_entropy_bits(p: float) -> float:
    """Binary Shannon entropy H_2(p) in bits, range [0, 1]."""
    p_c = min(max(p, 1e-12), 1.0 - 1e-12)
    return -(p_c * math.log2(p_c) + (1.0 - p_c) * math.log2(1.0 - p_c))


def canonicalize_sign_vector(q: Sequence[int]) -> Tuple[int, ...]:
    """Deduplicate signed quantity vectors up to global sign flip q <-> -q."""
    t = tuple(int(x) for x in q)
    for x in t:
        if x != 0:
            return t if x > 0 else tuple(-y for y in t)
    return t


# =============================================================================
# Task 1A: Exact Single-Expiry Payoff Algebra & Basis Decomposition
# =============================================================================
def compute_piecewise_slopes(
    legs: Sequence[dict],
    signed_qtys: Sequence[int],
) -> Dict[str, object]:
    """
    Compute exact terminal payoff piecewise-linear slope vector across strike
    intervals (0, K_1), (K_1, K_2), ..., (K_u, inf) and strike kinks kappa_j.
    """
    strikes = sorted({float(L["strike"]) for L in legs})
    # Test midpoints in each interval
    test_points: List[float] = []
    lo_pt = max(0.01, strikes[0] * 0.5) if strikes else 1.0
    test_points.append(lo_pt)
    for i in range(len(strikes) - 1):
        test_points.append(0.5 * (strikes[i] + strikes[i + 1]))
    hi_pt = (strikes[-1] * 1.5 + 10.0) if strikes else 100.0
    test_points.append(hi_pt)

    slopes: List[int] = []
    for S_mid in test_points:
        sl = 0
        for L, q in zip(legs, signed_qtys):
            K = float(L["strike"])
            if L["right"] == "C" and S_mid > K:
                sl += int(q)
            elif L["right"] == "P" and S_mid < K:
                sl -= int(q)
        slopes.append(sl)

    kinks: Dict[float, int] = {}
    for K in strikes:
        kinks[K] = sum(int(q) for L, q in zip(legs, signed_qtys) if float(L["strike"]) == K)

    return {
        "strikes": strikes,
        "interval_slopes": slopes,
        "strike_kinks": kinks,
    }


def decompose_single_expiry_signed(
    legs: Sequence[dict],
    signed_qtys: Sequence[int],
) -> Dict[str, object]:
    """
    Exact algebraic decomposition of a single-expiry signed leg vector into
    interpretable basis structures:
      - Synthetic Forward / Straddle (same-strike C/P pairs)
      - Symmetric Butterfly / Broken-Wing Butterfly (same-right 3-strike)
      - Condor (same-right 4-strike)
      - Iron Butterfly / Iron Condor (matched opposite Put + Call verticals)
      - Vertical Spread (same-right 2-strike opposite sign)
      - Strangle / Risk Reversal (cross-right remaining pairs)
      - Residual Naked Leg (exact remainder, e.g. ratio excess)

    Guarantees exact payoff identity:
      max_{S in grid} |P_orig(S) - sum_b P_b(S)| < 1e-8.
    """
    n = len(legs)
    rem = [int(q) for q in signed_qtys]
    basis_components: List[dict] = []

    def add_comp(name: str, indices_and_qtys: List[Tuple[int, int]], note: str = "") -> None:
        vec = [0] * n
        desc_legs = []
        for idx, dq in indices_and_qtys:
            rem[idx] -= dq
            vec[idx] += dq
            L = legs[idx]
            desc_legs.append(f"{'+' if dq > 0 else ''}{dq} {L['right']} {L['strike']:g}")
        basis_components.append({
            "type": name,
            "signed_vector": vec,
            "legs_desc": ", ".join(desc_legs),
            "note": note,
        })

    # 1. Same-strike C/P pairs -> Synthetic Forward (opposite) or Straddle (same)
    by_strike_cp: Dict[float, Dict[str, List[int]]] = defaultdict(lambda: {"C": [], "P": []})
    for i, L in enumerate(legs):
        by_strike_cp[float(L["strike"])][L["right"]].append(i)

    for K in sorted(by_strike_cp.keys()):
        c_idxs = by_strike_cp[K]["C"]
        p_idxs = by_strike_cp[K]["P"]
        for ci in c_idxs:
            for pi in p_idxs:
                if rem[ci] == 0 or rem[pi] == 0:
                    continue
                m = min(abs(rem[ci]), abs(rem[pi]))
                sc = 1 if rem[ci] > 0 else -1
                sp = 1 if rem[pi] > 0 else -1
                if sc * sp < 0:
                    label = "Synthetic Forward (Long)" if sc > 0 else "Synthetic Forward (Short)"
                    add_comp(label, [(ci, sc * m), (pi, sp * m)], f"K={K:g}")
                else:
                    label = "Straddle (Long)" if sc > 0 else "Straddle (Short)"
                    add_comp(label, [(ci, sc * m), (pi, sp * m)], f"K={K:g}")

    # 2. Same-right Butterflies / Broken-Wing Butterflies (3 strikes: +,-,+ or -,+,-)
    for right in ("P", "C"):
        idxs = sorted([i for i, L in enumerate(legs) if L["right"] == right], key=lambda i: float(legs[i]["strike"]))
        if len(idxs) >= 3:
            changed = True
            while changed:
                changed = False
                active = [i for i in idxs if rem[i] != 0]
                if len(active) < 3:
                    break
                for a_pos in range(len(active) - 2):
                    i1, i2, i3 = active[a_pos], active[a_pos + 1], active[a_pos + 2]
                    q1, q2, q3 = rem[i1], rem[i2], rem[i3]
                    if (q1 > 0 and q2 < 0 and q3 > 0) or (q1 < 0 and q2 > 0 and q3 < 0):
                        s1 = 1 if q1 > 0 else -1
                        m = min(abs(q1), abs(q3), abs(q2) // 2)
                        if m > 0:
                            K1, K2, K3 = float(legs[i1]["strike"]), float(legs[i2]["strike"]), float(legs[i3]["strike"])
                            is_sym = abs((K2 - K1) - (K3 - K2)) < 1e-6
                            bname = f"{'Call' if right == 'C' else 'Put'} {'Butterfly' if is_sym else 'Broken-Wing Butterfly'}"
                            add_comp(bname, [(i1, s1 * m), (i2, -2 * s1 * m), (i3, s1 * m)], f"{K1:g}/{K2:g}/{K3:g}")
                            changed = True
                            break

    # 3. Same-right 4-Strike Condors (+,-,-,+ or -,+,+,-)
    for right in ("P", "C"):
        idxs = sorted([i for i, L in enumerate(legs) if L["right"] == right], key=lambda i: float(legs[i]["strike"]))
        if len(idxs) >= 4:
            active = [i for i in idxs if rem[i] != 0]
            if len(active) >= 4:
                i1, i2, i3, i4 = active[0], active[1], active[2], active[3]
                q1, q2, q3, q4 = rem[i1], rem[i2], rem[i3], rem[i4]
                if (q1 > 0 and q2 < 0 and q3 < 0 and q4 > 0) or (q1 < 0 and q2 > 0 and q3 > 0 and q4 < 0):
                    s1 = 1 if q1 > 0 else -1
                    m = min(abs(q1), abs(q2), abs(q3), abs(q4))
                    if m > 0:
                        cname = f"{'Call' if right == 'C' else 'Put'} Condor"
                        add_comp(cname, [(i1, s1 * m), (i2, -s1 * m), (i3, -s1 * m), (i4, s1 * m)])

    # 4. Same-right Vertical Spreads (greedy adjacent opposite signs)
    verticals_extracted: List[dict] = []
    for right in ("P", "C"):
        idxs = sorted([i for i, L in enumerate(legs) if L["right"] == right], key=lambda i: float(legs[i]["strike"]))
        changed = True
        while changed:
            changed = False
            active = [i for i in idxs if rem[i] != 0]
            for a_pos in range(len(active) - 1):
                i1, i2 = active[a_pos], active[a_pos + 1]
                if rem[i1] * rem[i2] < 0:
                    m = min(abs(rem[i1]), abs(rem[i2]))
                    s1 = 1 if rem[i1] > 0 else -1
                    vname = f"Vertical {'Call' if right == 'C' else 'Put'} Spread"
                    K1, K2 = float(legs[i1]["strike"]), float(legs[i2]["strike"])
                    verticals_extracted.append({
                        "right": right, "i1": i1, "i2": i2, "K1": K1, "K2": K2,
                        "s1": s1, "m": m, "vname": vname,
                    })
                    add_comp(vname, [(i1, s1 * m), (i2, -s1 * m)], f"{K1:g}/{K2:g}")
                    changed = True
                    break

    # 5. Cross-right remaining pairs -> Strangle (same sign) or Risk Reversal (opposite)
    rem_p = [i for i, L in enumerate(legs) if L["right"] == "P" and rem[i] != 0]
    rem_c = [i for i, L in enumerate(legs) if L["right"] == "C" and rem[i] != 0]
    for pi in rem_p:
        for ci in rem_c:
            if rem[pi] == 0 or rem[ci] == 0:
                continue
            m = min(abs(rem[pi]), abs(rem[ci]))
            sp = 1 if rem[pi] > 0 else -1
            sc = 1 if rem[ci] > 0 else -1
            if sp * sc > 0:
                label = "Strangle (Long)" if sp > 0 else "Strangle (Short)"
            else:
                label = "Risk Reversal (Bullish)" if sc > 0 else "Risk Reversal (Bearish)"
            add_comp(label, [(pi, sp * m), (ci, sc * m)])

    # 6. Residual Naked Legs (exact remainder)
    for i in range(n):
        if rem[i] != 0:
            L = legs[i]
            add_comp(
                f"Residual Naked {'Call' if L['right'] == 'C' else 'Put'}",
                [(i, rem[i])],
                f"K={L['strike']:g}",
            )

    # Exact payoff identity verification on strike-spanning grid
    strikes = sorted({float(L["strike"]) for L in legs})
    grid = [0.0, max(1.0, strikes[0] * 0.5)]
    for i, K in enumerate(strikes):
        grid.extend([max(0.0, K - 1.0), K, K + 1.0])
        if i + 1 < len(strikes):
            grid.append(0.5 * (K + strikes[i + 1]))
    grid.append(strikes[-1] * 1.5 + 50.0)

    max_err = 0.0
    for S_T in grid:
        p_orig = v21.terminal_payoff_at(legs, signed_qtys, S_T)
        p_recon = sum(
            v21.terminal_payoff_at(legs, comp["signed_vector"], S_T)
            for comp in basis_components
        )
        err = abs(p_orig - p_recon)
        if err > max_err:
            max_err = err

    slopes_info = compute_piecewise_slopes(legs, signed_qtys)
    summary_label = " + ".join(comp["type"] for comp in basis_components)

    return {
        "signed_qtys": [int(x) for x in signed_qtys],
        "components": basis_components,
        "summary_label": summary_label,
        "payoff_max_abs_error": max_err,
        "payoff_identity_verified": max_err < 1e-8,
        "interval_slopes": slopes_info["interval_slopes"],
        "strikes": slopes_info["strikes"],
    }


def generate_slice_sign_candidates(legs: Sequence[dict]) -> List[Tuple[str, List[int]]]:
    """
    Generate financially interpretable sign-assignment candidates for an unsigned
    single-expiry leg slice. Retains multiple plausible candidates without
    forcing a single arbitrary classification.
    """
    n = len(legs)
    sizes = [int(L["size"]) for L in legs]
    if n == 0:
        return []
    if n == 1:
        return [("Single Leg", [sizes[0]])]

    # Identify same-strike C/P pairs vs remaining legs
    by_strike_cp: Dict[float, Dict[str, List[int]]] = defaultdict(lambda: {"C": [], "P": []})
    for i, L in enumerate(legs):
        by_strike_cp[float(L["strike"])][L["right"]].append(i)

    cp_pairs: List[Tuple[int, int]] = []
    used = set()
    for K in sorted(by_strike_cp.keys()):
        cs = by_strike_cp[K]["C"]
        ps = by_strike_cp[K]["P"]
        for ci, pi in zip(cs, ps):
            cp_pairs.append((ci, pi))
            used.add(ci)
            used.add(pi)

    rem_idxs = [i for i in range(n) if i not in used]
    rem_p = sorted([i for i in rem_idxs if legs[i]["right"] == "P"], key=lambda i: float(legs[i]["strike"]))
    rem_c = sorted([i for i in rem_idxs if legs[i]["right"] == "C"], key=lambda i: float(legs[i]["strike"]))

    def right_patterns(idxs: List[int]) -> List[Tuple[str, Dict[int, int]]]:
        m = len(idxs)
        if m == 0:
            return [("", {})]
        if m == 1:
            return [("Naked", {idxs[0]: 1})]
        if m == 2:
            return [
                ("Vertical", {idxs[0]: 1, idxs[1]: -1}),
                ("SameSide", {idxs[0]: 1, idxs[1]: 1}),
            ]
        if m == 3:
            return [
                ("Butterfly", {idxs[0]: 1, idxs[1]: -1, idxs[2]: 1}),
                ("Ladder", {idxs[0]: 1, idxs[1]: -1, idxs[2]: -1}),
            ]
        if m == 4:
            return [
                ("Condor", {idxs[0]: 1, idxs[1]: -1, idxs[2]: -1, idxs[3]: 1}),
                ("DualVertical", {idxs[0]: 1, idxs[1]: -1, idxs[2]: 1, idxs[3]: -1}),
            ]
        if m == 6:
            # e.g., Double Butterfly (SPY 669/670/671 + 714/715/716)
            return [
                ("DoubleButterfly_Same", {idxs[0]: 1, idxs[1]: -1, idxs[2]: 1, idxs[3]: 1, idxs[4]: -1, idxs[5]: 1}),
                ("DoubleButterfly_Opp", {idxs[0]: 1, idxs[1]: -1, idxs[2]: 1, idxs[3]: -1, idxs[4]: 1, idxs[5]: -1}),
            ]
        # General alternating fallback
        return [
            ("Alternating", {idx: (1 if k % 2 == 0 else -1) for k, idx in enumerate(idxs)}),
        ]

    p_pats = right_patterns(rem_p)
    c_pats = right_patterns(rem_c)

    cp_modes: List[Tuple[str, Dict[int, int]]] = [("", {})]
    if cp_pairs:
        syn_map: Dict[int, int] = {}
        str_map: Dict[int, int] = {}
        for ci, pi in cp_pairs:
            syn_map[ci] = 1
            syn_map[pi] = -1
            str_map[ci] = 1
            str_map[pi] = 1
        cp_modes = [("SyntheticHedge", syn_map), ("StraddleHedge", str_map)]

    candidates: List[Tuple[str, List[int]]] = []
    seen_canon = set()

    for cp_lbl, cp_m in cp_modes:
        for p_lbl, p_m in p_pats:
            for c_lbl, c_m in c_pats:
                # Try both relative orientations between P-block and C-block when both exist
                rel_signs = [1, -1] if (rem_p and rem_c) else [1]
                for rs in rel_signs:
                    q = [0] * n
                    for idx, sgn in cp_m.items():
                        q[idx] = sgn * sizes[idx]
                    for idx, sgn in p_m.items():
                        q[idx] = sgn * sizes[idx]
                    for idx, sgn in c_m.items():
                        q[idx] = rs * sgn * sizes[idx]
                    canon = canonicalize_sign_vector(q)
                    if canon not in seen_canon:
                        seen_canon.add(canon)
                        parts = [x for x in (p_lbl, c_lbl, cp_lbl) if x]
                        lbl = "+".join(parts) if parts else "Complex"
                        if rs == -1:
                            lbl += "(OppCP)"
                        candidates.append((lbl, list(canon)))
                if len(candidates) >= 4:
                    break
            if len(candidates) >= 4:
                break
        if len(candidates) >= 4:
            break

    return candidates[:4]


# =============================================================================
# Task 1B: Cross-Expiry Term-by-Term Valuation & Scenario Analysis
# =============================================================================
def price_leg_under_scenario(
    leg: dict,
    base_iv: float,
    S_new: float,
    T_new: float,
    underlying: str,
) -> float:
    """Revalue a single leg at (S_new, T_new, iv) using V2.1's exact BSM/CRR."""
    K = float(leg["strike"])
    right = leg["right"]
    if T_new <= 1e-8:
        return max(0.0, S_new - K) if right == "C" else max(0.0, K - S_new)
    r = v21.risk_free_rate(T_new)
    q = v21.dividend_yield(underlying)
    euro = v21.is_european_option(underlying)
    sig = max(0.01, base_iv)
    if euro:
        return v21.bsm_european_price(right, S_new, K, T_new, r, q, sig)
    return v21.crr_american_price(right, S_new, K, T_new, r, q, sig, v21.CRR_STEPS)


def analyze_cross_expiry_scenarios(
    legs: Sequence[dict],
    signed_qtys: Sequence[int],
    underlying: str,
    spot: Optional[float],
    trade_date: str,
    trade_time: str,
    greeks_cache: Optional[dict] = None,
) -> Optional[Dict[str, object]]:
    """
    Term-by-term valuation and near-term expiry (T_1) scenario analysis
    across spot shocks {-5%, 0%, +5%} and vol shocks {-5 vol pts, 0, +5 vol pts}.
    """
    if spot is None or spot <= 0:
        return None
    leg_infos = []
    for L, sq in zip(legs, signed_qtys):
        g = v21.compute_leg_greeks(L, underlying, spot, trade_date, trade_time, greeks_cache)
        if g is None:
            return None
        leg_infos.append((L, int(sq), g))

    T_min = min(info[2]["T"] for info in leg_infos)
    base_val = sum(sq * CONTRACT_MULTIPLIER * float(L["price"]) for L, sq, _ in leg_infos)

    # Term-by-term Greeks breakdown
    by_exp: Dict[str, Dict[str, float]] = {}
    for L, sq, g in leg_infos:
        e = L["exp"]
        if e not in by_exp:
            by_exp[e] = {"delta": 0.0, "gamma": 0.0, "vega": 0.0, "theta": 0.0, "T": round(g["T"], 5)}
        m = float(sq) * CONTRACT_MULTIPLIER
        by_exp[e]["delta"] = round(by_exp[e]["delta"] + m * g["delta"], 2)
        by_exp[e]["gamma"] = round(by_exp[e]["gamma"] + m * g["gamma"], 4)
        by_exp[e]["vega"] = round(by_exp[e]["vega"] + m * g["vega"], 2)
        by_exp[e]["theta"] = round(by_exp[e]["theta"] + m * g["theta"], 2)

    # Scenario matrix evaluated at T_1 (near-term expiry)
    scenarios: Dict[str, float] = {}
    for ds in (-0.05, 0.0, 0.05):
        for dv in (-0.05, 0.0, 0.05):
            S_sc = spot * (1.0 + ds)
            val_sc = 0.0
            for L, sq, g in leg_infos:
                T_rem = max(0.0, g["T"] - T_min)
                p_sc = price_leg_under_scenario(L, g["iv"] + dv, S_sc, T_rem, underlying)
                val_sc += sq * CONTRACT_MULTIPLIER * p_sc
            key = f"S{ds:+.0%}_V{dv*100:+.0f}pt"
            scenarios[key] = round(val_sc - base_val, 2)

    vals = list(scenarios.values())
    return {
        "T_near": round(T_min, 5),
        "term_greeks": by_exp,
        "scenario_pnl_at_T1": scenarios,
        "pnl_min": min(vals),
        "pnl_max": max(vals),
    }


def decompose_complex_combo(
    legs: Sequence[dict],
    underlying: str,
    spot: Optional[float],
    trade_date: str,
    trade_time: str,
    greeks_cache: Optional[dict] = None,
) -> Dict[str, object]:
    """
    Task 1 main entry point: mathematically decompose a 3-6 leg complex combo
    (both single-expiry and cross-expiry) into interpretable basis structures,
    preserving multiple plausible candidates without forcing unique classification.
    """
    exps = sorted({L["exp"] for L in legs})
    is_cross_expiry = len(exps) > 1

    if not is_cross_expiry:
        raw_cands = generate_slice_sign_candidates(legs)
        decomposed_cands = []
        for lbl, sq in raw_cands:
            dec = decompose_single_expiry_signed(legs, sq)
            g_fwd = v21.compute_combo_greeks(legs, sq, underlying, spot, trade_date, trade_time, greeks_cache)
            g_rev = v21.compute_combo_greeks(legs, [-x for x in sq], underlying, spot, trade_date, trade_time, greeks_cache)
            decomposed_cands.append({
                "candidate_id": f"{lbl}: {dec['summary_label']}",
                "hypothesis_tag": lbl,
                "signed_qtys": sq,
                "basis_summary": dec["summary_label"],
                "components": dec["components"],
                "payoff_max_abs_error": dec["payoff_max_abs_error"],
                "payoff_identity_verified": dec["payoff_identity_verified"],
                "interval_slopes": dec["interval_slopes"],
                "greeks_fwd": g_fwd,
                "greeks_rev": g_rev,
            })
        return {
            "decomposed": len(decomposed_cands) > 0,
            "is_cross_expiry": False,
            "expiry_count": 1,
            "expiries": exps,
            "candidate_count": len(decomposed_cands),
            "candidates": decomposed_cands,
            "cross_expiry_tags": [],
        }

    # Cross-expiry complex combo: slice by expiry + detect cross-expiry linkages
    by_exp_idxs: Dict[str, List[int]] = defaultdict(list)
    for i, L in enumerate(legs):
        by_exp_idxs[L["exp"]].append(i)

    # Detect cross-expiry structural tags
    cross_tags: List[str] = []
    # Check if all legs share same strike & right across >=3 expiries (Term-Structure Calendar/Butterfly)
    if len({(L["right"], L["strike"]) for L in legs}) == 1:
        cross_tags.append(f"{len(exps)}-Term Calendar / Term-Structure Butterfly")
    # Check for synthetic C/P pairs in multiple expiries (Jelly Roll / Multi-Term Synthetic)
    syn_exps = []
    for e in exps:
        sub = [legs[i] for i in by_exp_idxs[e]]
        strikes_c = {L["strike"] for L in sub if L["right"] == "C"}
        strikes_p = {L["strike"] for L in sub if L["right"] == "P"}
        if strikes_c & strikes_p:
            syn_exps.append(e)
    if len(syn_exps) >= 2:
        cross_tags.append("Multi-Term Synthetic / Jelly Roll Package")
    elif len(syn_exps) == 1:
        cross_tags.append("Cross-Expiry Synthetic-Hedged Package")
    # Check for shared strikes across different expiries (Calendar / Roll)
    for i in range(len(exps)):
        for j in range(i + 1, len(exps)):
            s_i = {(legs[k]["right"], legs[k]["strike"]) for k in by_exp_idxs[exps[i]]}
            s_j = {(legs[k]["right"], legs[k]["strike"]) for k in by_exp_idxs[exps[j]]}
            if s_i & s_j and "Calendar / Roll Link" not in cross_tags:
                cross_tags.append("Calendar / Roll Link")
    if not cross_tags:
        cross_tags.append("Multi-Term Diagonal / Cross-Expiry Complex")

    # Decompose each expiry slice (up to 2 top candidates per slice to prevent combinatorial explosion)
    slice_cands_per_exp: List[Tuple[str, List[int], List[Tuple[str, List[int], dict]]]] = []
    for e in exps:
        idxs = by_exp_idxs[e]
        sub_legs = [legs[i] for i in idxs]
        sc = generate_slice_sign_candidates(sub_legs)[:2]
        enriched = [(lbl, sq, decompose_single_expiry_signed(sub_legs, sq)) for lbl, sq in sc]
        slice_cands_per_exp.append((e, idxs, enriched))

    # Build up to 3 global cross-expiry candidate sign vectors (combining primary slice patterns + alternating term signs)
    global_cands: List[Tuple[str, List[int], List[str]]] = []
    seen_global = set()

    # Candidate 1: Primary slice patterns with alternating term sign (+1, -1, +1, ...) — typical Roll/Calendar/Hedge
    # Candidate 2: Primary slice patterns with same term sign (+1, +1, +1, ...) — typical Multi-Term Portfolio
    # Candidate 3: Secondary slice pattern (e.g. Straddle instead of Synthetic) where available
    def build_global(pick_alt: bool, term_signs: List[int], tag: str) -> None:
        q_full = [0] * len(legs)
        slice_labels = []
        for t_idx, (e, idxs, enriched) in enumerate(slice_cands_per_exp):
            choice = enriched[1] if (pick_alt and len(enriched) > 1) else enriched[0]
            _, sq_sub, dec_sub = choice
            tsgn = term_signs[t_idx % len(term_signs)]
            for local_i, global_i in enumerate(idxs):
                q_full[global_i] = tsgn * sq_sub[local_i]
            slice_labels.append(f"[{e[5:]}: {dec_sub['summary_label']}]")
        canon = canonicalize_sign_vector(q_full)
        if canon not in seen_global:
            seen_global.add(canon)
            global_cands.append((tag, list(canon), slice_labels))

    build_global(False, [1, -1, 1, -1], "Term-Alternating (Roll/Hedge)")
    build_global(False, [1, 1, 1, 1], "Term-Aligned (Multi-Term)")
    build_global(True, [1, -1, 1, -1], "Alt-Slice (Vol/Straddle)")

    decomposed_cands = []
    for tag, sq, slice_labels in global_cands:
        g_fwd = v21.compute_combo_greeks(legs, sq, underlying, spot, trade_date, trade_time, greeks_cache)
        g_rev = v21.compute_combo_greeks(legs, [-x for x in sq], underlying, spot, trade_date, trade_time, greeks_cache)
        scen = analyze_cross_expiry_scenarios(legs, sq, underlying, spot, trade_date, trade_time, greeks_cache)
        # Verify per-slice payoff identities
        max_slice_err = 0.0
        for e, idxs, _ in slice_cands_per_exp:
            sub_legs = [legs[i] for i in idxs]
            sub_sq = [sq[i] for i in idxs]
            dec_sub = decompose_single_expiry_signed(sub_legs, sub_sq)
            max_slice_err = max(max_slice_err, dec_sub["payoff_max_abs_error"])

        decomposed_cands.append({
            "candidate_id": f"{tag}: {' + '.join(slice_labels)}",
            "hypothesis_tag": tag,
            "signed_qtys": sq,
            "basis_summary": " + ".join(slice_labels),
            "payoff_max_abs_error": max_slice_err,
            "payoff_identity_verified": max_slice_err < 1e-8,
            "greeks_fwd": g_fwd,
            "greeks_rev": g_rev,
            "term_scenario": scen,
        })

    return {
        "decomposed": len(decomposed_cands) > 0,
        "is_cross_expiry": True,
        "expiry_count": len(exps),
        "expiries": exps,
        "candidate_count": len(decomposed_cands),
        "candidates": decomposed_cands,
        "cross_expiry_tags": cross_tags,
    }


# =============================================================================
# Task 1C: Supplement Missing Multi-Candidate Signed Qtys + Failure Diagnostics
# =============================================================================
def supplement_candidate_ref_qtys(sm: v21.StructureMatch, legs: Sequence[dict]) -> Dict[str, List[int]]:
    """
    Preserve all V2.1 candidate_ref_qtys and supplement the 3 multi-candidate
    structures that had empty candidate_ref_qtys in V2.1:
      - Multi-Term Volatility (3-Leg)
      - Multi-Term Volatility (Synthetic-Hedged)
      - Ratio Box / Financing Combo
    """
    out = dict(sm.candidate_ref_qtys) if sm.candidate_ref_qtys else {}
    if out:
        return out

    n = len(legs)
    sizes = [int(L["size"]) for L in legs]

    if sm.primary == "Multi-Term Volatility (3-Leg)" and n == 3:
        # Usually 2 legs share expiry (often same-strike C/P) + 1 leg in another expiry
        exps = [L["exp"] for L in legs]
        exp_counts = Counter(exps)
        pair_exp = next((e for e, c in exp_counts.items() if c == 2), exps[0])
        pair_idxs = [i for i, e in enumerate(exps) if e == pair_exp]
        solo_idx = next(i for i in range(n) if i not in pair_idxs)
        q_syn = [0] * n
        q_str = [0] * n
        # Hypothesis 1: pair as Synthetic Hedge (+C, -P) + solo leg (+)
        q_syn[pair_idxs[0]] = sizes[pair_idxs[0]]
        q_syn[pair_idxs[1]] = -sizes[pair_idxs[1]]
        q_syn[solo_idx] = sizes[solo_idx]
        # Hypothesis 2: pair as Vol Straddle/Strangle (+, +) vs solo leg (-)
        q_str[pair_idxs[0]] = sizes[pair_idxs[0]]
        q_str[pair_idxs[1]] = sizes[pair_idxs[1]]
        q_str[solo_idx] = -sizes[solo_idx]
        out["Multi-Term Volatility (3-Leg)"] = q_syn
        out["Cross-Expiry Complex"] = q_str
        return out

    if sm.primary == "Multi-Term Volatility (Synthetic-Hedged)" and n == 4:
        # Find same-strike C/P pair in same expiry
        pair_idxs = None
        for i in range(n):
            for j in range(i + 1, n):
                if (
                    legs[i]["exp"] == legs[j]["exp"]
                    and legs[i]["strike"] == legs[j]["strike"]
                    and legs[i]["right"] != legs[j]["right"]
                ):
                    pair_idxs = (i, j)
                    break
            if pair_idxs:
                break
        if pair_idxs is None:
            pair_idxs = (0, 1)
        other_idxs = [i for i in range(n) if i not in pair_idxs]
        c_i = pair_idxs[0] if legs[pair_idxs[0]]["right"] == "C" else pair_idxs[1]
        p_i = pair_idxs[1] if c_i == pair_idxs[0] else pair_idxs[0]

        q1 = [0] * n
        q1[c_i], q1[p_i] = sizes[c_i], -sizes[p_i]
        q1[other_idxs[0]], q1[other_idxs[1]] = sizes[other_idxs[0]], -sizes[other_idxs[1]]

        q2 = [0] * n
        q2[c_i], q2[p_i] = sizes[c_i], sizes[p_i]
        q2[other_idxs[0]], q2[other_idxs[1]] = -sizes[other_idxs[0]], -sizes[other_idxs[1]]

        out["Multi-Term Volatility (Synthetic-Hedged)"] = q1
        out["Complex 4-Leg Institutional"] = q2
        return out

    if sm.primary == "Ratio Box / Financing Combo" and n == 4:
        strikes = sorted({float(L["strike"]) for L in legs})
        if len(strikes) == 2:
            k_lo, k_hi = strikes[0], strikes[1]
            q_ratio = []
            min_sz = min(sizes)
            q_bal = []
            for L, sz in zip(legs, sizes):
                K = float(L["strike"])
                if K == k_lo and L["right"] == "C":
                    sgn = 1
                elif K == k_lo and L["right"] == "P":
                    sgn = -1
                elif K == k_hi and L["right"] == "C":
                    sgn = -1
                else:
                    sgn = 1
                q_ratio.append(sgn * sz)
                q_bal.append(sgn * min_sz)
            out["Ratio Box / Financing Combo"] = q_ratio
            out["Box Spread"] = q_bal
            return out

    return out


def diagnose_greeks_failure(
    legs: Sequence[dict],
    underlying: str,
    spot: Optional[float],
    trade_date: str,
    trade_time: str,
) -> str:
    """
    Structured, machine-readable failure diagnosis whenever conditional Greeks
    cannot be mathematically computed. Zero silent blanks.
    """
    if spot is None or (isinstance(spot, float) and math.isnan(spot)) or spot <= 0:
        return "MISSING_OR_INVALID_SPOT"

    reasons = set()
    euro = v21.is_european_option(underlying)
    q = v21.dividend_yield(underlying)

    for L in legs:
        px = float(L["price"]) if L.get("price") is not None else None
        K = float(L["strike"])
        if px is None or px <= 0:
            reasons.add("MISSING_OR_NONPOSITIVE_LEG_PRICE")
            continue
        T, _ = v21.compute_exact_time_to_expiry(trade_date, trade_time, underlying, L["symbol"], L["exp"])
        if T <= 0:
            reasons.add("ZERO_OR_NEGATIVE_TIME_TO_EXPIRY")
            continue
        r = v21.risk_free_rate(T)
        if euro:
            disc_q = math.exp(-q * T)
            disc_r = math.exp(-r * T)
            lb = max(0.0, spot * disc_q - K * disc_r) if L["right"] == "C" else max(0.0, K * disc_r - spot * disc_q)
            p_lo = v21.bsm_european_price(L["right"], spot, K, T, r, q, 1e-4)
            p_hi = v21.bsm_european_price(L["right"], spot, K, T, r, q, 5.0)
        else:
            lb = max(0.0, (spot - K) if L["right"] == "C" else (K - spot))
            p_lo = v21.crr_american_price(L["right"], spot, K, T, r, q, 1e-4, v21.CRR_STEPS)
            p_hi = v21.crr_american_price(L["right"], spot, K, T, r, q, 5.0, v21.CRR_STEPS)

        if px <= lb + 1e-6:
            reasons.add("PRICE_BELOW_LOWER_BOUND_OR_INTRINSIC")
        elif px < p_lo:
            reasons.add("IV_BELOW_MIN_BRACKET_0.01PCT")
        elif px > p_hi:
            reasons.add("IV_ABOVE_MAX_BRACKET_500PCT")

    return "+".join(sorted(reasons)) if reasons else "NONE"


# =============================================================================
# Task 2: Uncalibrated Bayesian Log-Odds Direction Model (Missing != Neutral)
# =============================================================================
@dataclass
class BayesianDirectionResult:
    uncalibrated_buy_score: float
    interval_low: float
    interval_high: float
    interval_width: float
    log_odds_obs: float
    epistemic_half_width: float
    observed_evidence_count: int
    missing_evidence_count: int
    missing_evidence_fields: List[str]
    evidence_coverage_ratio: float
    channel_llrs: Dict[str, Optional[float]]
    direction_regime: str
    calibration_status: str = CALIBRATION_STATUS


def compute_bayesian_direction(
    at: Optional[float],
    q_flags: Sequence[str],
    match_tier: str,
    all_codes: set,
    all_hows: set,
    cluster_size: int = 1,
    cluster_mean_at: Optional[float] = None,
    iv_change: Optional[float] = None,
    ref_vega_sign: Optional[int] = None,
    has_defined_orientation: bool = True,
) -> BayesianDirectionResult:
    """
    Uncalibrated Bayesian log-odds evidence model replacing hard 0.40/0.60 step
    thresholds.

    CRITICAL MATHEMATICAL INVARIANT:
      Missing evidence NEVER collapses toward a tight 0.50 "neutral" point.
      Every missing channel k adds its epistemic uncertainty bound delta_k > 0
      to [ell_obs - Delta, ell_obs + Delta], strictly widening [P_low, P_high].
    """
    q_set = set(q_flags)
    channel_llrs: Dict[str, Optional[float]] = {}
    missing_fields: List[str] = []
    epistemic_delta = 0.0
    ell_obs = 0.0  # Uninformative symmetry research prior ell_0 = 0 (p_0 = 0.50)

    # --- Channel 1: Net Execution Price Position (AT), smooth monotonic LLR ---
    if at is not None and has_defined_orientation and "NO_QUOTE" not in q_set:
        if 0.0 <= at <= 1.0:
            raw_llr1 = 2.20 * math.tanh(3.5 * (at - 0.50))
        else:
            excess = (at - 1.0) if at > 1.0 else (0.0 - at)
            sgn = 1.0 if at > 0.50 else -1.0
            raw_llr1 = sgn * min(2.20, 2.20 * math.tanh(1.75) + 0.35 * math.log1p(excess))
        # Quality attenuation (Channel 2 interaction)
        attn = 1.0
        if "LIKELY_STALE_QUOTE" in q_set:
            attn *= 0.45
            epistemic_delta += 0.55
        if "WIDE_SPREAD" in q_set:
            attn *= 0.70
            epistemic_delta += 0.35
        if "OUTSIDE_NBBO" in q_set:
            attn *= 0.75
            epistemic_delta += 0.30
        llr1 = raw_llr1 * attn
        channel_llrs["net_price_at"] = round(llr1, 4)
        ell_obs += llr1
    else:
        channel_llrs["net_price_at"] = None
        missing_fields.append("net_price_at")
        epistemic_delta += 1.60  # Primary price-position channel missing -> wide ignorance

    # --- Channel 2: Quote Timestamp & Quote Quality ---
    if "QUOTE_TS_NA" in q_set or "NO_QUOTE" in q_set:
        channel_llrs["quote_timestamp"] = None
        missing_fields.append("quote_timestamp")
        epistemic_delta += 0.65  # Missing quote timestamp strictly widens interval
    else:
        channel_llrs["quote_timestamp"] = 0.0

    # --- Channel 3: Trade Conditions (OPRA codes & execution venue) ---
    if all_codes or all_hows:
        if "FLOOR_OR_CROSS" in q_set or "AUCTION" in q_set:
            # Floor/cross/auction prints have weaker aggressor-side signal
            llr3 = 0.0
            epistemic_delta += 0.35
        elif "LATE" in q_set:
            llr3 = 0.0
            epistemic_delta += 0.40
        else:
            # Regular electronic execution slightly reinforces observed price evidence
            llr3 = 0.25 * math.tanh(ell_obs) if channel_llrs["net_price_at"] is not None else 0.0
        channel_llrs["trade_conditions"] = round(llr3, 4)
        ell_obs += llr3
    else:
        channel_llrs["trade_conditions"] = None
        missing_fields.append("trade_conditions")
        epistemic_delta += 0.35

    # --- Channel 4: Combo Structure & Orientation Ambiguity ---
    if match_tier == "UNIQUE" and has_defined_orientation:
        channel_llrs["structure_orientation"] = 0.0
    elif match_tier == "MULTI_CANDIDATE":
        channel_llrs["structure_orientation"] = 0.0
        epistemic_delta += 0.45  # Structural ambiguity widens directional uncertainty
    else:
        channel_llrs["structure_orientation"] = None
        missing_fields.append("structure_orientation")
        epistemic_delta += 0.75

    # --- Channel 5: Split-Order / Institutional Cluster Corroboration ---
    if cluster_size >= 2 and cluster_mean_at is not None and has_defined_orientation:
        w_cl = min(1.0, (cluster_size - 1) / 3.0)
        llr5 = 0.55 * w_cl * math.tanh(3.0 * (cluster_mean_at - 0.50))
        channel_llrs["split_order_cluster"] = round(llr5, 4)
        ell_obs += llr5
    else:
        channel_llrs["split_order_cluster"] = None
        missing_fields.append("split_order_cluster")
        epistemic_delta += 0.15  # Unobserved cluster corroboration (mild epistemic width)

    # --- Channel 6: Local IV Change / Skew Shift ---
    if iv_change is not None and ref_vega_sign is not None and ref_vega_sign != 0:
        llr6 = 0.70 * math.tanh(float(ref_vega_sign) * iv_change / 0.02)
        channel_llrs["iv_change"] = round(llr6, 4)
        ell_obs += llr6
    else:
        channel_llrs["iv_change"] = None
        missing_fields.append("iv_change")
        epistemic_delta += 0.55  # Missing IV change strictly widens interval!

    total_channels = 6
    miss_cnt = len(missing_fields)
    obs_cnt = total_channels - miss_cnt
    cov_ratio = round(obs_cnt / total_channels, 4)

    p_point = sigmoid(ell_obs)
    p_low = sigmoid(ell_obs - epistemic_delta)
    p_high = sigmoid(ell_obs + epistemic_delta)
    width = p_high - p_low

    # Direction classification regime (explicitly uncalibrated research regime)
    if p_low > 0.50:
        regime = "INTERVAL_BUY"
    elif p_high < 0.50:
        regime = "INTERVAL_SELL"
    elif channel_llrs["net_price_at"] is not None and p_point >= 0.60:
        regime = "SCORE_LEAN_BUY"
    elif channel_llrs["net_price_at"] is not None and p_point <= 0.40:
        regime = "SCORE_LEAN_SELL"
    else:
        regime = "AMBIGUOUS_OR_UNOBSERVED"

    return BayesianDirectionResult(
        uncalibrated_buy_score=round(p_point, 6),
        interval_low=round(p_low, 6),
        interval_high=round(p_high, 6),
        interval_width=round(width, 6),
        log_odds_obs=round(ell_obs, 4),
        epistemic_half_width=round(epistemic_delta, 4),
        observed_evidence_count=obs_cnt,
        missing_evidence_count=miss_cnt,
        missing_evidence_fields=missing_fields,
        evidence_coverage_ratio=cov_ratio,
        channel_llrs=channel_llrs,
        direction_regime=regime,
    )


# =============================================================================
# Task 3A: Probabilistic Risk Exposure Model
# =============================================================================
def compute_probabilistic_exposure(
    greeks_fwd: Dict[str, float],
    spot: float,
    p_point: float,
    p_low: float,
    p_high: float,
) -> Dict[str, float]:
    """
    Compute Forward (+1) & Reverse (-1) Dollar Delta, probability-weighted
    expected Dollar Delta E_p[Delta_$], exposure lower/upper bounds over
    p in [p_low, p_high], binary entropy H_2(p), and Bernoulli Std_p(Delta_$).

    Note: v21.compute_combo_greeks already scales delta by qty * CONTRACT_MULTIPLIER
    (share-equivalents), so Dollar Delta = Net_Delta * Spot.
    """
    dd_fwd = float(greeks_fwd["delta"]) * float(spot)
    dd_rev = -dd_fwd

    exp_dd = (2.0 * p_point - 1.0) * dd_fwd
    b1 = (2.0 * p_low - 1.0) * dd_fwd
    b2 = (2.0 * p_high - 1.0) * dd_fwd
    dd_min = min(b1, b2)
    dd_max = max(b1, b2)

    h_bits = binary_entropy_bits(p_point)
    std_dd = 2.0 * math.sqrt(max(0.0, p_point * (1.0 - p_point))) * abs(dd_fwd)
    span_dd = dd_max - dd_min

    return {
        "fwd_delta": round(float(greeks_fwd["delta"]), 2),
        "rev_delta": round(-float(greeks_fwd["delta"]), 2),
        "fwd_gamma": round(float(greeks_fwd["gamma"]), 4),
        "rev_gamma": round(-float(greeks_fwd["gamma"]), 4),
        "fwd_vega": round(float(greeks_fwd["vega"]), 2),
        "rev_vega": round(-float(greeks_fwd["vega"]), 2),
        "fwd_theta": round(float(greeks_fwd["theta"]), 2),
        "rev_theta": round(-float(greeks_fwd["theta"]), 2),
        "fwd_dollar_delta": round(dd_fwd, 2),
        "rev_dollar_delta": round(dd_rev, 2),
        "expected_dollar_delta": round(exp_dd, 2),
        "dollar_delta_min": round(dd_min, 2),
        "dollar_delta_max": round(dd_max, 2),
        "dollar_delta_span": round(span_dd, 2),
        "dollar_delta_std": round(std_dd, 2),
        "directional_entropy_bits": round(h_bits, 4),
        "interval_half_width": round(0.5 * (p_high - p_low), 6),
    }


def compute_multi_candidate_exposure_envelope(
    cand_greeks: Dict[str, dict],
    spot: float,
    p_point: float,
    p_low: float,
    p_high: float,
) -> Optional[Dict[str, object]]:
    """
    Compute per-candidate probabilistic exposure and aggregate structural +
    directional envelope [min_c Delta_$_min^(c), max_c Delta_$_max^(c)].
    """
    if not cand_greeks or spot is None or spot <= 0:
        return None
    per_cand = {}
    mins, maxs, exps = [], [], []
    for cname, cg in cand_greeks.items():
        if "if_long" not in cg or cg["if_long"] is None:
            continue
        res = compute_probabilistic_exposure(cg["if_long"], spot, p_point, p_low, p_high)
        per_cand[cname] = res
        mins.append(res["dollar_delta_min"])
        maxs.append(res["dollar_delta_max"])
        exps.append(res["expected_dollar_delta"])
    if not per_cand:
        return None
    return {
        "envelope_dollar_delta_min": round(min(mins), 2),
        "envelope_dollar_delta_max": round(max(maxs), 2),
        "envelope_dollar_delta_span": round(max(maxs) - min(mins), 2),
        "mean_expected_dollar_delta": round(sum(exps) / len(exps), 2),
        "candidate_count": len(per_cand),
        "per_candidate": per_cand,
    }


# =============================================================================
# Task 3B: Dynamic Greeks 3D Stress Engine (Spot x Vol x Time)
# =============================================================================
def compute_dynamic_greeks_grid(
    legs: Sequence[dict],
    signed_qtys: Sequence[int],
    underlying: str,
    spot: float,
    trade_date: str,
    trade_time: str,
    spot_shocks: Sequence[float] = (-0.05, -0.02, 0.0, 0.02, 0.05),
    vol_shocks: Sequence[float] = (-0.05, 0.0, 0.05),
    time_modes: Sequence[str] = ("T_now", "0.5T", "near_expiry"),
    greeks_cache: Optional[dict] = None,
) -> Optional[Dict[str, object]]:
    """
    Evaluate dynamic Greeks (Delta, Gamma, Vega, Theta, Dollar_Delta) across
    Spot x Volatility x Remaining-Time grid using each leg's solved base IV.
    Also estimates Vanna proxy (dDelta/dVol) and Charm proxy (dDelta/dT).
    """
    if spot is None or spot <= 0 or len(legs) != len(signed_qtys):
        return None

    base_legs = []
    for L, sq in zip(legs, signed_qtys):
        g = v21.compute_leg_greeks(L, underlying, spot, trade_date, trade_time, greeks_cache)
        if g is None:
            return None
        base_legs.append((L, int(sq), g))

    euro = v21.is_european_option(underlying)
    q = v21.dividend_yield(underlying)
    one_hour_yr = 1.0 / (365.25 * 24.0)

    grid_rows: List[dict] = []
    max_abs_dd = 0.0
    max_abs_gamma = 0.0
    base_gamma = 0.0
    near_exp_gamma_at_spot = 0.0
    delta_vol_up = delta_vol_dn = delta_t_now = delta_t_half = None

    for t_mode in time_modes:
        for ds in spot_shocks:
            S_sc = spot * (1.0 + ds)
            for dv in vol_shocks:
                tot_d = tot_g = tot_v = tot_t = 0.0
                for L, sq, g0 in base_legs:
                    T0 = g0["T"]
                    if t_mode == "T_now":
                        T_sc = T0
                    elif t_mode == "0.5T":
                        T_sc = max(1e-5, 0.5 * T0)
                    else:
                        T_sc = max(1e-5, min(T0, one_hour_yr))
                    r_sc = v21.risk_free_rate(T_sc)
                    iv_sc = max(0.01, g0["iv"] + dv)
                    if euro:
                        g_sc = v21.bsm_european_greeks(L["right"], S_sc, float(L["strike"]), T_sc, r_sc, q, iv_sc)
                    else:
                        g_sc = v21.crr_american_greeks(L["right"], S_sc, float(L["strike"]), T_sc, r_sc, q, iv_sc, v21.CRR_STEPS)
                    m = float(sq) * CONTRACT_MULTIPLIER
                    tot_d += m * g_sc["delta"]
                    tot_g += m * g_sc["gamma"]
                    tot_v += m * g_sc["vega"]
                    tot_t += m * g_sc["theta"]
                dd_sc = tot_d * S_sc
                max_abs_dd = max(max_abs_dd, abs(dd_sc))
                max_abs_gamma = max(max_abs_gamma, abs(tot_g))
                if t_mode == "T_now" and ds == 0.0 and dv == 0.0:
                    base_gamma = tot_g
                    delta_t_now = tot_d
                if t_mode == "near_expiry" and ds == 0.0 and dv == 0.0:
                    near_exp_gamma_at_spot = tot_g
                if t_mode == "T_now" and ds == 0.0 and dv == 0.05:
                    delta_vol_up = tot_d
                if t_mode == "T_now" and ds == 0.0 and dv == -0.05:
                    delta_vol_dn = tot_d
                if t_mode == "0.5T" and ds == 0.0 and dv == 0.0:
                    delta_t_half = tot_d

                grid_rows.append({
                    "time_mode": t_mode,
                    "spot_shock": ds,
                    "vol_shock": dv,
                    "spot": round(S_sc, 2),
                    "delta": round(tot_d, 2),
                    "gamma": round(tot_g, 4),
                    "vega": round(tot_v, 2),
                    "theta": round(tot_t, 2),
                    "dollar_delta": round(dd_sc, 2),
                })

    vanna_proxy = round((delta_vol_up - delta_vol_dn) / 0.10, 2) if (delta_vol_up is not None and delta_vol_dn is not None) else None
    charm_proxy = round(delta_t_half - delta_t_now, 2) if (delta_t_half is not None and delta_t_now is not None) else None
    gamma_amp = round(abs(near_exp_gamma_at_spot) / max(abs(base_gamma), 1e-9), 3) if abs(base_gamma) > 1e-9 else None

    return {
        "grid_points": len(grid_rows),
        "max_abs_dollar_delta": round(max_abs_dd, 2),
        "max_abs_gamma": round(max_abs_gamma, 4),
        "base_gamma": round(base_gamma, 4),
        "near_expiry_gamma_at_spot": round(near_exp_gamma_at_spot, 4),
        "gamma_amplification_near_expiry": gamma_amp,
        "vanna_proxy_dDelta_per_100vol": vanna_proxy,
        "charm_proxy_dDelta_half_T": charm_proxy,
        "grid": grid_rows,
    }


# =============================================================================
# Task 4: Full 1,579-Ticket Benchmark Runner (V2.1 Preserved + V2.3 Upgrade)
# =============================================================================
def run_v23_benchmark(base_dir: str = "/tmp/opt_eval/") -> dict:
    assert RESEARCH_MODE is True and PRODUCTION_WEIGHT == 0.0

    G = pickle.load(open(os.path.join(base_dir, "groups.pkl"), "rb"))["groups"]
    ct = pd.read_pickle(os.path.join(base_dir, "ct.pkl"))
    st = pd.read_pickle(os.path.join(base_dir, "st.pkl"))
    tr = pd.read_pickle(os.path.join(base_dir, "trades.pkl"))
    v21_df = pd.read_csv(os.path.join(base_dir, "v2_1_results.csv"))
    assert len(v21_df) == 1579, f"Expected 1579 V2.1 baseline rows, got {len(v21_df)}"

    # Rebuild exact ticket list matching V2.1's Ticket_ID 1..1579
    raw_items: List[Tuple[int, pd.Series, List[dict], bool]] = []
    tid = 0
    for _, row in st.iterrows():
        tid += 1
        x = tr.loc[int(row["ti"])]
        how = x["成交方式"] if isinstance(x["成交方式"], str) else ""
        leg = {
            "symbol": x["合约"],
            "right": "C" if x["类型"] == "看涨" else "P",
            "strike": float(x["行权价"]),
            "exp": str(x["到期"]),
            "size": int(x["张数"]),
            "price": float(x["价格"]),
            "bid": None if pd.isna(x["买价"]) else float(x["买价"]),
            "ask": None if pd.isna(x["卖价"]) else float(x["卖价"]),
            "codes": {str(x["条件码"])} if pd.notna(x["条件码"]) else set(),
            "hows": {how} if how else set(),
        }
        raw_items.append((tid, row, [leg], True))
    for _, row in ct.iterrows():
        tid += 1
        raw_items.append((tid, row, G[int(row["gi"])]["legs"], False))

    assert len(raw_items) == 1579

    # Pass 1: Precompute V2.1 baseline objects, split-order 100ms clusters, and local IV history
    greeks_cache: dict = {}
    pre_rows = []
    last_iv_by_contract: Dict[str, Tuple[int, float]] = {}  # contract -> (time_ms, iv)

    for tid, row, legs, is_single in raw_items:
        sym = row["代码"]
        tm = row["时间"]
        dt_str = row["日期"]
        v1_name = row["单子"]
        v1_label = row["dir"]
        notional = float(row["合计金额"])
        spot = float(row["现价"]) if pd.notna(row["现价"]) else None
        t_ms = v21.parse_time_to_ms(tm)

        q_flags, q_blocking = v21.assess_quote_quality(legs, v1_name, v1_label, is_single)
        sm = v21.identify_structure(legs, v1_name, "STOCK_TIED" in q_flags)

        # Split-order key (matching V2.1)
        legs_sorted_sym = sorted(legs, key=lambda L: L["symbol"])
        g_sz = v21._gcd_list([int(L["size"]) for L in legs_sorted_sym])
        contracts_key = tuple(L["symbol"] for L in legs_sorted_sym)
        ratio_key = tuple(int(L["size"]) // g_sz for L in legs_sorted_sym)
        all_codes = set().union(*(set(L.get("codes", set())) for L in legs))
        all_hows = set().union(*(set(L.get("hows", set())) for L in legs))

        # Local IV change (observable only if same contract traded earlier within 30 min)
        iv_deltas = []
        for L in legs:
            g_leg = v21.compute_leg_greeks(L, sym, spot, dt_str, tm, greeks_cache)
            if g_leg is not None:
                prev = last_iv_by_contract.get(L["symbol"])
                if prev is not None and 0 < (t_ms - prev[0]) <= 30 * 60 * 1000:
                    iv_deltas.append(g_leg["iv"] - prev[1])
                last_iv_by_contract[L["symbol"]] = (t_ms, g_leg["iv"])
        local_iv_change = (sum(iv_deltas) / len(iv_deltas)) if iv_deltas else None

        # V2.1 baseline row for exact side-by-side comparison
        v21_r = v21_df.iloc[tid - 1]
        v21_at = float(v21_r["AT"]) if pd.notna(v21_r["AT"]) and str(v21_r["AT"]).strip() != "" else None

        pre_rows.append({
            "tid": tid, "row": row, "legs": legs, "is_single": is_single,
            "sym": sym, "tm": tm, "dt_str": dt_str, "v1_name": v1_name,
            "notional": notional, "spot": spot, "t_ms": t_ms,
            "q_flags": q_flags, "q_blocking": q_blocking, "sm": sm,
            "contracts_key": contracts_key, "ratio_key": ratio_key,
            "all_codes": all_codes, "all_hows": all_hows,
            "local_iv_change": local_iv_change,
            "v21_r": v21_r, "v21_at": v21_at,
        })

    # Build 100ms split-order clusters for Channel 5
    by_ckey: Dict[tuple, List[int]] = defaultdict(list)
    for idx, pr in enumerate(pre_rows):
        by_ckey[(pr["sym"], pr["contracts_key"], pr["ratio_key"])].append(idx)

    cluster_info: Dict[int, Tuple[int, Optional[float]]] = {}
    for _, idxs in by_ckey.items():
        idxs_sorted = sorted(idxs, key=lambda i: pre_rows[i]["t_ms"])
        cur_cl = [idxs_sorted[0]]
        for i in idxs_sorted[1:]:
            if pre_rows[i]["t_ms"] - pre_rows[cur_cl[-1]]["t_ms"] <= 100:
                cur_cl.append(i)
            else:
                ats = [pre_rows[j]["v21_at"] for j in cur_cl if pre_rows[j]["v21_at"] is not None]
                mean_at = (sum(ats) / len(ats)) if ats else None
                for j in cur_cl:
                    cluster_info[j] = (len(cur_cl), mean_at)
                cur_cl = [i]
        ats = [pre_rows[j]["v21_at"] for j in cur_cl if pre_rows[j]["v21_at"] is not None]
        mean_at = (sum(ats) / len(ats)) if ats else None
        for j in cur_cl:
            cluster_info[j] = (len(cur_cl), mean_at)

    # Pass 2: Run V2.3 mathematical modules on all 1,579 tickets
    v23_records: List[dict] = []
    complex40_stats = {
        "total": 0, "decomposed": 0, "single_expiry": 0, "multi_expiry": 0,
        "max_payoff_error": 0.0, "all_identities_verified": True,
        "with_greeks": 0, "with_term_scenarios": 0,
        "basis_type_counts": Counter(),
        "cross_tag_counts": Counter(),
        "candidate_counts": Counter(),
    }
    mc151_stats = {
        "v21_missing_total": 0,
        "v23_newly_computed": 0,
        "v23_still_uncomputable": 0,
        "uncomputable_reasons": Counter(),
        "newly_computed_by_structure": Counter(),
    }
    dynamic_stress_samples: List[dict] = []
    stress_picked_structures = set()

    for idx, pr in enumerate(pre_rows):
        tid = pr["tid"]
        legs = pr["legs"]
        sym = pr["sym"]
        spot = pr["spot"]
        dt_str = pr["dt_str"]
        tm = pr["tm"]
        sm = pr["sm"]
        v21_r = pr["v21_r"]
        v21_tier = str(v21_r["Structure_Match_Tier"])
        v21_struct = str(v21_r["Structure"])
        v21_at = pr["v21_at"]

        # --- Task 1: Complex Combo Decomposition for the 40 unrecognized 3-6 leg combos ---
        decomp_res = None
        v23_tier = v21_tier
        v23_struct = v21_struct
        v23_candidates = str(v21_r["Candidate_Structures"])
        decomp_summary = ""
        decomp_payoff_err = None

        if v21_struct.startswith("Complex Unmatched"):
            complex40_stats["total"] += 1
            decomp_res = decompose_complex_combo(legs, sym, spot, dt_str, tm, greeks_cache)
            if decomp_res["decomposed"]:
                complex40_stats["decomposed"] += 1
                if decomp_res["is_cross_expiry"]:
                    complex40_stats["multi_expiry"] += 1
                    for t in decomp_res["cross_expiry_tags"]:
                        complex40_stats["cross_tag_counts"][t] += 1
                else:
                    complex40_stats["single_expiry"] += 1
                complex40_stats["candidate_counts"][decomp_res["candidate_count"]] += 1

                c0 = decomp_res["candidates"][0]
                max_e = max(c["payoff_max_abs_error"] for c in decomp_res["candidates"])
                decomp_payoff_err = max_e
                complex40_stats["max_payoff_error"] = max(complex40_stats["max_payoff_error"], max_e)
                if not all(c["payoff_identity_verified"] for c in decomp_res["candidates"]):
                    complex40_stats["all_identities_verified"] = False
                if any(c["greeks_fwd"] is not None for c in decomp_res["candidates"]):
                    complex40_stats["with_greeks"] += 1
                if any(c.get("term_scenario") is not None for c in decomp_res["candidates"]):
                    complex40_stats["with_term_scenarios"] += 1
                for comp in c0.get("components", []):
                    complex40_stats["basis_type_counts"][comp["type"]] += 1

                v23_tier = "DECOMPOSED_MULTI_CANDIDATE" if decomp_res["candidate_count"] > 1 else "DECOMPOSED_UNIQUE"
                v23_struct = (
                    f"Decomposed Cross-Expiry ({decomp_res['cross_expiry_tags'][0]})"
                    if decomp_res["is_cross_expiry"]
                    else f"Decomposed Complex ({c0['basis_summary'][:60]})"
                )
                v23_candidates = " | ".join(c["candidate_id"] for c in decomp_res["candidates"])
                decomp_summary = c0["basis_summary"]

        # --- Task 1C: Complete Multi-Candidate Conditional Greeks & Failure Reasons ---
        cand_greeks: Dict[str, dict] = {}
        greeks_fail_reason = ""
        v21_has_cg = pd.notna(v21_r["Candidate_Greeks_JSON"]) and str(v21_r["Candidate_Greeks_JSON"]).strip() not in ("", "{}", "[]")

        if v21_tier == "MULTI_CANDIDATE":
            if v21_has_cg:
                cand_greeks = json.loads(str(v21_r["Candidate_Greeks_JSON"]))
            else:
                mc151_stats["v21_missing_total"] += 1
                supp_qtys = supplement_candidate_ref_qtys(sm, legs)
                for cname, cq in supp_qtys.items():
                    gl = v21.compute_combo_greeks(legs, cq, sym, spot, dt_str, tm, greeks_cache)
                    gs = v21.compute_combo_greeks(legs, [-x for x in cq], sym, spot, dt_str, tm, greeks_cache)
                    if gl is not None and gs is not None:
                        cand_greeks[cname] = {"if_long": gl, "if_short": gs}
                if cand_greeks:
                    mc151_stats["v23_newly_computed"] += 1
                    mc151_stats["newly_computed_by_structure"][v21_struct] += 1
                else:
                    mc151_stats["v23_still_uncomputable"] += 1
                    greeks_fail_reason = diagnose_greeks_failure(legs, sym, spot, dt_str, tm)
                    if not supp_qtys:
                        greeks_fail_reason = "NO_VALID_CANDIDATE_SIGNS"
                    mc151_stats["uncomputable_reasons"][greeks_fail_reason] += 1
        elif decomp_res is not None and decomp_res["decomposed"]:
            for c in decomp_res["candidates"]:
                if c["greeks_fwd"] is not None and c["greeks_rev"] is not None:
                    cand_greeks[c["candidate_id"]] = {"if_long": c["greeks_fwd"], "if_short": c["greeks_rev"]}
            if not cand_greeks:
                greeks_fail_reason = diagnose_greeks_failure(legs, sym, spot, dt_str, tm)

        # Primary forward reference Greeks for Task 3
        ref_greeks_fwd: Optional[dict] = None
        ref_signed_for_stress: Optional[List[int]] = None
        if sm.ref_signed_qtys is not None:
            ref_greeks_fwd = v21.compute_combo_greeks(legs, sm.ref_signed_qtys, sym, spot, dt_str, tm, greeks_cache)
            ref_signed_for_stress = list(sm.ref_signed_qtys)
        elif cand_greeks:
            first_k = next(iter(cand_greeks))
            ref_greeks_fwd = cand_greeks[first_k]["if_long"]
            if decomp_res and decomp_res["candidates"]:
                ref_signed_for_stress = decomp_res["candidates"][0]["signed_qtys"]
            else:
                supp = supplement_candidate_ref_qtys(sm, legs)
                if first_k in supp:
                    ref_signed_for_stress = supp[first_k]
        elif len(legs) == 1:
            ref_signed_for_stress = [int(legs[0]["size"])]
            ref_greeks_fwd = v21.compute_combo_greeks(legs, ref_signed_for_stress, sym, spot, dt_str, tm, greeks_cache)

        if ref_greeks_fwd is None and not greeks_fail_reason:
            greeks_fail_reason = diagnose_greeks_failure(legs, sym, spot, dt_str, tm)
            if sm.ref_signed_qtys is None and not cand_greeks and len(legs) > 1:
                greeks_fail_reason = (
                    f"AMBIGUOUS_LEG_SIGNS+{greeks_fail_reason}"
                    if greeks_fail_reason != "NONE"
                    else "AMBIGUOUS_LEG_SIGNS"
                )

        # --- Task 2: Uncalibrated Bayesian Probabilistic Direction ---
        cl_sz, cl_mean_at = cluster_info[idx]
        ref_vega_sign = None
        if ref_greeks_fwd is not None and abs(ref_greeks_fwd["vega"]) > 1e-6:
            ref_vega_sign = 1 if ref_greeks_fwd["vega"] > 0 else -1

        has_orient = (sm.ref_signed_qtys is not None) or (v21_at is not None)
        bayes = compute_bayesian_direction(
            at=v21_at,
            q_flags=pr["q_flags"],
            match_tier=v21_tier,
            all_codes=pr["all_codes"],
            all_hows=pr["all_hows"],
            cluster_size=cl_sz,
            cluster_mean_at=cl_mean_at,
            iv_change=pr["local_iv_change"],
            ref_vega_sign=ref_vega_sign,
            has_defined_orientation=has_orient,
        )

        # --- Task 3A: Probabilistic Risk Exposure ---
        exp_res = None
        env_res = None
        if ref_greeks_fwd is not None and spot is not None and spot > 0:
            exp_res = compute_probabilistic_exposure(
                ref_greeks_fwd, spot,
                bayes.uncalibrated_buy_score, bayes.interval_low, bayes.interval_high,
            )
        if cand_greeks and spot is not None and spot > 0:
            env_res = compute_multi_candidate_exposure_envelope(
                cand_greeks, spot,
                bayes.uncalibrated_buy_score, bayes.interval_low, bayes.interval_high,
            )

        # --- Task 3B: Dynamic Greeks Stress on Representative Structures ---
        if (
            ref_signed_for_stress is not None
            and ref_greeks_fwd is not None
            and spot is not None and spot > 0
            and v21_struct not in stress_picked_structures
            and v21_struct in (
                "Vertical Call Spread", "Vertical Put Spread", "Iron Condor",
                "Iron Butterfly", "Call Butterfly", "Straddle", "Calendar Spread",
                "Synthetic Forward", "Multi-Term Volatility (Synthetic-Hedged)",
            )
        ):
            dg = compute_dynamic_greeks_grid(
                legs, ref_signed_for_stress, sym, spot, dt_str, tm, greeks_cache=greeks_cache
            )
            if dg is not None:
                stress_picked_structures.add(v21_struct)
                dynamic_stress_samples.append({
                    "structure": v21_struct,
                    "symbol": sym,
                    "pricing_model": str(v21_r["Pricing_Model"]),
                    "settlement_type": str(v21_r["Settlement_Type"]),
                    "leg_count": len(legs),
                    "base_delta": ref_greeks_fwd["delta"],
                    "base_gamma": dg["base_gamma"],
                    "near_expiry_gamma_at_spot": dg["near_expiry_gamma_at_spot"],
                    "gamma_amplification_near_expiry": dg["gamma_amplification_near_expiry"],
                    "max_abs_dollar_delta": dg["max_abs_dollar_delta"],
                    "max_abs_gamma": dg["max_abs_gamma"],
                    "vanna_proxy_dDelta_per_100vol": dg["vanna_proxy_dDelta_per_100vol"],
                    "charm_proxy_dDelta_half_T": dg["charm_proxy_dDelta_half_T"],
                })

        v23_records.append({
            "Ticket_ID": tid,
            "Date": dt_str,
            "Time": tm,
            "Symbol": sym,
            "Notional": pr["notional"],
            "Spot": spot,
            "Leg_Count": len(legs),
            "V21_Structure_Match_Tier": v21_tier,
            "V23_Structure_Match_Tier": v23_tier,
            "V21_Structure": v21_struct,
            "V23_Structure": v23_struct,
            "V23_Candidate_Structures": v23_candidates,
            "Complex_Decomp_Summary": decomp_summary,
            "Complex_Decomp_Payoff_Max_Err": f"{decomp_payoff_err:.2e}" if decomp_payoff_err is not None else "",
            "V21_Aggressor": str(v21_r["Aggressor"]),
            "V21_Direction": str(v21_r["Direction"]),
            "V21_Confidence": str(v21_r["Confidence"]),
            "AT": f"{v21_at:.6f}" if v21_at is not None else "",
            "Uncalibrated_Buy_Score": bayes.uncalibrated_buy_score,
            "Buy_Score_Interval_Low": bayes.interval_low,
            "Buy_Score_Interval_High": bayes.interval_high,
            "Score_Interval_Width": bayes.interval_width,
            "Log_Odds_Obs": bayes.log_odds_obs,
            "Epistemic_Half_Width": bayes.epistemic_half_width,
            "Observed_Evidence_Count": bayes.observed_evidence_count,
            "Missing_Evidence_Count": bayes.missing_evidence_count,
            "Missing_Evidence_Fields": ",".join(bayes.missing_evidence_fields),
            "Evidence_Coverage_Ratio": bayes.evidence_coverage_ratio,
            "V23_Direction_Regime": bayes.direction_regime,
            "Calibration_Status": bayes.calibration_status,
            "Fwd_Delta": exp_res["fwd_delta"] if exp_res else None,
            "Rev_Delta": exp_res["rev_delta"] if exp_res else None,
            "Fwd_Gamma": exp_res["fwd_gamma"] if exp_res else None,
            "Fwd_Vega": exp_res["fwd_vega"] if exp_res else None,
            "Fwd_Theta": exp_res["fwd_theta"] if exp_res else None,
            "Fwd_Dollar_Delta": exp_res["fwd_dollar_delta"] if exp_res else None,
            "Rev_Dollar_Delta": exp_res["rev_dollar_delta"] if exp_res else None,
            "Prob_Weighted_Dollar_Delta": exp_res["expected_dollar_delta"] if exp_res else None,
            "Dollar_Delta_Min": exp_res["dollar_delta_min"] if exp_res else None,
            "Dollar_Delta_Max": exp_res["dollar_delta_max"] if exp_res else None,
            "Dollar_Delta_Span": exp_res["dollar_delta_span"] if exp_res else None,
            "Dollar_Delta_Std": exp_res["dollar_delta_std"] if exp_res else None,
            "Directional_Entropy_Bits": exp_res["directional_entropy_bits"] if exp_res else None,
            "Envelope_Dollar_Delta_Min": env_res["envelope_dollar_delta_min"] if env_res else None,
            "Envelope_Dollar_Delta_Max": env_res["envelope_dollar_delta_max"] if env_res else None,
            "V23_Candidate_Greeks_Count": len(cand_greeks),
            "Greeks_Uncomputable_Reason": greeks_fail_reason,
        })

    # Save local CSV (never pushed to public repo)
    out_csv = os.path.join(base_dir, "v2_3_results.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(v23_records[0].keys()))
        w.writeheader()
        w.writerows(v23_records)

    # Compute the 4 STRICTLY SEPARATED RATES (Task 4)
    total = len(v23_records)
    tier_counts = Counter(r["V23_Structure_Match_Tier"] for r in v23_records)
    struct_covered = (
        tier_counts["UNIQUE"]
        + tier_counts["MULTI_CANDIDATE"]
        + tier_counts["DECOMPOSED_UNIQUE"]
        + tier_counts["DECOMPOSED_MULTI_CANDIDATE"]
    )
    aggressor_inferred = sum(1 for r in v23_records if "net_price_at" not in r["Missing_Evidence_Fields"].split(","))
    regime_counts = Counter(r["V23_Direction_Regime"] for r in v23_records)
    strict_interval_classified = regime_counts["INTERVAL_BUY"] + regime_counts["INTERVAL_SELL"]
    lean_classified = regime_counts["SCORE_LEAN_BUY"] + regime_counts["SCORE_LEAN_SELL"]
    total_dir_classified = strict_interval_classified + lean_classified

    widths = sorted(r["Score_Interval_Width"] for r in v23_records)
    entropies = sorted(r["Directional_Entropy_Bits"] for r in v23_records if r["Directional_Entropy_Bits"] is not None)

    # Aggregate Probabilistic Dollar Delta Exposure Summary
    exp_rows = [r for r in v23_records if r["Prob_Weighted_Dollar_Delta"] is not None]
    sum_exp_dd = sum(r["Prob_Weighted_Dollar_Delta"] for r in exp_rows)
    sum_dd_min = sum(r["Dollar_Delta_Min"] for r in exp_rows)
    sum_dd_max = sum(r["Dollar_Delta_Max"] for r in exp_rows)
    sum_abs_fwd_dd = sum(abs(r["Fwd_Dollar_Delta"]) for r in exp_rows)
    sum_dd_span = sum(r["Dollar_Delta_Span"] for r in exp_rows)

    # Interval width by missing evidence count (proves missing-data-not-neutral empirically!)
    width_by_missing: Dict[int, dict] = {}
    for mc_val in sorted({r["Missing_Evidence_Count"] for r in v23_records}):
        ws = [r["Score_Interval_Width"] for r in v23_records if r["Missing_Evidence_Count"] == mc_val]
        width_by_missing[mc_val] = {
            "count": len(ws),
            "mean_width": round(sum(ws) / len(ws), 4),
            "min_width": round(min(ws), 4),
            "max_width": round(max(ws), 4),
        }

    summary = {
        "version": VERSION,
        "module_id": MODULE_ID,
        "research_mode": RESEARCH_MODE,
        "production_weight": PRODUCTION_WEIGHT,
        "calibration_status": CALIBRATION_STATUS,
        "total_tickets": total,
        "four_separated_rates": {
            "1_structure_coverage_rate": {
                "covered_count": struct_covered,
                "covered_pct": round(100.0 * struct_covered / total, 2),
                "breakdown": dict(tier_counts),
                "truly_unrecognized_count": tier_counts["UNRECOGNIZED"],
                "truly_unrecognized_pct": round(100.0 * tier_counts["UNRECOGNIZED"] / total, 2),
            },
            "2_aggressor_inference_rate": {
                "observed_at_count": aggressor_inferred,
                "observed_at_pct": round(100.0 * aggressor_inferred / total, 2),
                "missing_at_count": total - aggressor_inferred,
                "note": "Tickets with non-degenerate observed net-price AT evidence (before missing-channel epistemic widening).",
            },
            "3_direction_classification_rate": {
                "strict_interval_classified_count": strict_interval_classified,
                "strict_interval_classified_pct": round(100.0 * strict_interval_classified / total, 2),
                "score_lean_classified_count": lean_classified,
                "score_lean_classified_pct": round(100.0 * lean_classified / total, 2),
                "total_research_classified_count": total_dir_classified,
                "total_research_classified_pct": round(100.0 * total_dir_classified / total, 2),
                "ambiguous_or_unobserved_count": regime_counts["AMBIGUOUS_OR_UNOBSERVED"],
                "ambiguous_or_unobserved_pct": round(100.0 * regime_counts["AMBIGUOUS_OR_UNOBSERVED"] / total, 2),
                "regime_breakdown": dict(regime_counts),
            },
            "4_verified_ground_truth_accuracy": {
                "value": "N/A",
                "verified_count": 0,
                "verified_pct": 0.0,
                "reason": "No ground-truth aggressor/direction or T+1 OI labels exist on Dec 24 dataset; uncalibrated research score only.",
            },
        },
        "task1_complex40_decomposition": {
            "total": complex40_stats["total"],
            "decomposed": complex40_stats["decomposed"],
            "single_expiry": complex40_stats["single_expiry"],
            "multi_expiry": complex40_stats["multi_expiry"],
            "max_payoff_error": complex40_stats["max_payoff_error"],
            "all_identities_verified": complex40_stats["all_identities_verified"],
            "with_greeks": complex40_stats["with_greeks"],
            "with_term_scenarios": complex40_stats["with_term_scenarios"],
            "candidate_counts": dict(complex40_stats["candidate_counts"]),
            "basis_type_counts": dict(complex40_stats["basis_type_counts"]),
            "cross_tag_counts": dict(complex40_stats["cross_tag_counts"]),
        },
        "task1_mc151_conditional_greeks": {
            "v21_missing_total": mc151_stats["v21_missing_total"],
            "v23_newly_computed": mc151_stats["v23_newly_computed"],
            "v23_still_uncomputable": mc151_stats["v23_still_uncomputable"],
            "v23_total_mc_with_greeks": 459 + mc151_stats["v23_newly_computed"],
            "v23_mc_greeks_coverage_pct": round(100.0 * (459 + mc151_stats["v23_newly_computed"]) / 610, 2),
            "newly_computed_by_structure": dict(mc151_stats["newly_computed_by_structure"]),
            "uncomputable_reasons": dict(mc151_stats["uncomputable_reasons"]),
        },
        "task2_bayesian_diagnostics": {
            "interval_width_min": round(widths[0], 4),
            "interval_width_p25": round(widths[len(widths) // 4], 4),
            "interval_width_median": round(widths[len(widths) // 2], 4),
            "interval_width_p75": round(widths[3 * len(widths) // 4], 4),
            "interval_width_max": round(widths[-1], 4),
            "interval_width_mean": round(sum(widths) / len(widths), 4),
            "width_by_missing_evidence_count": width_by_missing,
            "missing_field_counts": dict(Counter(
                f for r in v23_records for f in r["Missing_Evidence_Fields"].split(",") if f
            ).most_common()),
        },
        "task3_probabilistic_exposure": {
            "computable_tickets": len(exp_rows),
            "uncomputable_tickets": total - len(exp_rows),
            "sum_abs_fwd_dollar_delta": round(sum_abs_fwd_dd, 2),
            "sum_prob_weighted_dollar_delta": round(sum_exp_dd, 2),
            "sum_dollar_delta_min": round(sum_dd_min, 2),
            "sum_dollar_delta_max": round(sum_dd_max, 2),
            "sum_dollar_delta_uncertainty_span": round(sum_dd_span, 2),
            "median_directional_entropy_bits": round(entropies[len(entropies) // 2], 4) if entropies else None,
            "multi_candidate_envelopes_computed": sum(1 for r in v23_records if r["Envelope_Dollar_Delta_Min"] is not None),
        },
        "task3_dynamic_greeks_stress_samples": dynamic_stress_samples,
    }

    with open(os.path.join(base_dir, "v2_3_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


if __name__ == "__main__":
    s = run_v23_benchmark()
    print(json.dumps(s, ensure_ascii=False, indent=2))
