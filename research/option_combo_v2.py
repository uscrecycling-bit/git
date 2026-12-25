#!/usr/bin/env python3
"""
SQRC 期权组合方向识别 V2.0 (Research Mode)
==========================================
Research implementation of the V2.0 option combo structure, Decimal net-price,
Black-Scholes Greeks exposure, complex 3-6 leg template engine, multi-window
institutional split-order study, cross-expiry taxonomy, OI validation, and
quote quality control.

Governance:
- RESEARCH_MODE = True
- PRODUCTION_WEIGHT = 0.0
- Do NOT feed into live trading signals without independent mathematical audit.
- Raw private sqrc-data rows remain local / private and are never uploaded.
"""

from __future__ import annotations

import csv
import json
import math
import os
import pickle
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field, asdict
from datetime import datetime
from decimal import Decimal, InvalidOperation, getcontext
from math import gcd
from functools import reduce
from typing import Dict, List, Optional, Sequence, Set, Tuple

import pandas as pd

# High-precision Decimal arithmetic to eliminate floating-point rounding drift
getcontext().prec = 28

RESEARCH_MODE: bool = True
PRODUCTION_WEIGHT: float = 0.0

# Net-price thresholds (exact Decimal, preserving V1.0 / V1.1 bands)
AT_ASK_THRESHOLD = Decimal("0.60")
AT_BID_THRESHOLD = Decimal("0.40")
AT_OUTSIDE_LOW = Decimal("-0.50")
AT_OUTSIDE_HIGH = Decimal("1.50")
BOUNDARY_EPS = Decimal("0.03")  # [0.37, 0.43] and [0.57, 0.63]

# Black-Scholes parameters
RISK_FREE_RATE = 0.043
DIVIDEND_YIELD = 0.0
CONTRACT_MULTIPLIER = 100

# OPRA condition code sets
STOCK_TIED_CODES = {"k", "n", "o", "p"}
FLOOR_CODES = {"t", "m", "e", "i", "p"}
AUCTION_CODES = {"a", "g", "j"}
LATE_CODES = {"D"}

WIDE_SPREAD_RATIO = Decimal("0.25")
SPLIT_WINDOWS_MS = [1, 5, 10, 50, 100, 500, 1000]


def D(val) -> Optional[Decimal]:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return None
    try:
        return Decimal(str(val))
    except (InvalidOperation, ValueError):
        return None


def _gcd_list(nums: Sequence[int]) -> int:
    vals = [abs(int(n)) for n in nums if int(n) != 0]
    if not vals:
        return 1
    return reduce(gcd, vals)


def parse_time_to_ms(time_str: str) -> int:
    """Parse HH:MM:SS.fff to milliseconds since midnight."""
    parts = time_str.strip().split(":")
    h = int(parts[0])
    m = int(parts[1])
    sec_parts = parts[2].split(".")
    s = int(sec_parts[0])
    ms = int(sec_parts[1].ljust(3, "0")[:3]) if len(sec_parts) > 1 else 0
    return ((h * 3600 + m * 60 + s) * 1000) + ms


def parse_ticket_prev_oi(full_text: str) -> Dict[str, Tuple[Optional[int], Optional[int]]]:
    """
    Extract per-leg (day_vol, prev_oi) from ticket text.
    Returns mapping by (exp_mmddyy, strike_str, right_word) -> (day_vol, prev_oi)
    as well as sequential list in order of appearance.
    """
    if not isinstance(full_text, str):
        return {}
    lines = full_text.splitlines()
    out: Dict[int, Tuple[Optional[int], Optional[int]]] = {}
    leg_idx = -1
    for line in lines:
        s = line.strip()
        if s.startswith(("🟢", "🔴", "⚪")):
            leg_idx += 1
            out[leg_idx] = (None, None)
        elif leg_idx >= 0 and ("Day Vol" in s or "Prev OI" in s):
            dv = None
            poi = None
            m_dv = re.search(r"Day Vol\s+([\d,]+)", s)
            if m_dv:
                dv = int(m_dv.group(1).replace(",", ""))
            m_oi = re.search(r"Prev OI\s+([\d,]+)", s)
            if m_oi:
                poi = int(m_oi.group(1).replace(",", ""))
            out[leg_idx] = (dv, poi)
    return out


# =============================================================================
# 2. Exact Decimal Net-Price Engine
# =============================================================================

@dataclass
class NetPriceResult:
    net_price: Optional[Decimal]
    net_bid: Optional[Decimal]
    net_ask: Optional[Decimal]
    at: Optional[Decimal]
    zone: str  # "HIGH", "LOW", "MID", "OUTSIDE", "NO_QUOTE"
    boundary_sensitive: bool


def compute_decimal_net_price(
    legs: Sequence[dict],
    signed_ratios: Sequence[int],
) -> NetPriceResult:
    """
    Exact Decimal net price using signed contract ratios q:
      NetPrice = sum(q * Price)
      NetBid   = sum(q * Bid if q > 0 else q * Ask)
      NetAsk   = sum(q * Ask if q > 0 else q * Bid)
      AT       = (NetPrice - NetBid) / (NetAsk - NetBid)
    """
    if len(legs) != len(signed_ratios) or not legs:
        return NetPriceResult(None, None, None, None, "NO_QUOTE", False)

    net_price = Decimal("0")
    net_bid = Decimal("0")
    net_ask = Decimal("0")

    for leg, q_raw in zip(legs, signed_ratios):
        q = Decimal(int(q_raw))
        p = D(leg.get("price"))
        b = D(leg.get("bid"))
        a = D(leg.get("ask"))
        if p is None or b is None or a is None or b <= 0 or a <= b:
            return NetPriceResult(None, None, None, None, "NO_QUOTE", False)
        net_price += q * p
        if q > 0:
            net_bid += q * b
            net_ask += q * a
        else:
            net_bid += q * a
            net_ask += q * b

    spread = net_ask - net_bid
    if spread <= Decimal("0"):
        return NetPriceResult(net_price, net_bid, net_ask, None, "NO_QUOTE", False)

    at = (net_price - net_bid) / spread

    if at < AT_OUTSIDE_LOW or at > AT_OUTSIDE_HIGH:
        zone = "OUTSIDE"
    elif at >= AT_ASK_THRESHOLD:
        zone = "HIGH"
    elif at <= AT_BID_THRESHOLD:
        zone = "LOW"
    else:
        zone = "MID"

    boundary = (
        abs(at - AT_BID_THRESHOLD) <= BOUNDARY_EPS
        or abs(at - AT_ASK_THRESHOLD) <= BOUNDARY_EPS
    )
    return NetPriceResult(net_price, net_bid, net_ask, at, zone, boundary)


def compute_single_leg_w(leg: dict) -> Tuple[Optional[Decimal], str, bool]:
    p = D(leg.get("price"))
    b = D(leg.get("bid"))
    a = D(leg.get("ask"))
    if p is None or b is None or a is None or b <= 0 or a <= b:
        return None, "NO_QUOTE", False
    w = (p - b) / (a - b)
    if w < AT_OUTSIDE_LOW or w > AT_OUTSIDE_HIGH:
        zone = "OUTSIDE"
    elif w >= AT_ASK_THRESHOLD:
        zone = "HIGH"
    elif w <= AT_BID_THRESHOLD:
        zone = "LOW"
    else:
        zone = "MID"
    boundary = (
        abs(w - AT_BID_THRESHOLD) <= BOUNDARY_EPS
        or abs(w - AT_ASK_THRESHOLD) <= BOUNDARY_EPS
    )
    return w, zone, boundary


# =============================================================================
# 3. Black-Scholes Implied Volatility & Greeks Engine
# =============================================================================

def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def bs_price(
    right: str, S: float, K: float, T: float, r: float, q: float, sigma: float
) -> float:
    if T <= 0 or sigma <= 0 or S <= 0 or K <= 0:
        return max(0.0, (S - K) if right == "C" else (K - S))
    sqrt_T = math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T
    disc_q = math.exp(-q * T)
    disc_r = math.exp(-r * T)
    if right == "C":
        return S * disc_q * _norm_cdf(d1) - K * disc_r * _norm_cdf(d2)
    else:
        return K * disc_r * _norm_cdf(-d2) - S * disc_q * _norm_cdf(-d1)


def bs_greeks(
    right: str, S: float, K: float, T: float, r: float, q: float, sigma: float
) -> Dict[str, float]:
    sqrt_T = math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T
    disc_q = math.exp(-q * T)
    disc_r = math.exp(-r * T)
    pdf_d1 = _norm_pdf(d1)

    if right == "C":
        delta = disc_q * _norm_cdf(d1)
        theta_ann = (
            -(S * disc_q * pdf_d1 * sigma) / (2.0 * sqrt_T)
            - r * K * disc_r * _norm_cdf(d2)
            + q * S * disc_q * _norm_cdf(d1)
        )
    else:
        delta = disc_q * (_norm_cdf(d1) - 1.0)
        theta_ann = (
            -(S * disc_q * pdf_d1 * sigma) / (2.0 * sqrt_T)
            + r * K * disc_r * _norm_cdf(-d2)
            - q * S * disc_q * _norm_cdf(-d1)
        )

    gamma = (disc_q * pdf_d1) / (S * sigma * sqrt_T)
    vega_per_1pct = (S * disc_q * pdf_d1 * sqrt_T) / 100.0
    theta_per_day = theta_ann / 365.0
    return {
        "delta": delta,
        "gamma": gamma,
        "vega": vega_per_1pct,
        "theta": theta_per_day,
    }


def implied_vol(
    right: str,
    price: float,
    S: float,
    K: float,
    T: float,
    r: float = RISK_FREE_RATE,
    q: float = DIVIDEND_YIELD,
) -> Optional[float]:
    """Robust bisection + Newton-Raphson IV solver; returns None on intrinsic/invalid fills."""
    if S is None or K is None or price is None or S <= 0 or K <= 0 or T <= 0 or price <= 0:
        return None
    disc_q = math.exp(-q * T)
    disc_r = math.exp(-r * T)
    intrinsic = (
        max(0.0, S * disc_q - K * disc_r)
        if right == "C"
        else max(0.0, K * disc_r - S * disc_q)
    )
    if price <= intrinsic + 1e-6:
        return None

    lo, hi = 1e-4, 5.0
    p_lo = bs_price(right, S, K, T, r, q, lo)
    p_hi = bs_price(right, S, K, T, r, q, hi)
    if price < p_lo or price > p_hi:
        return None

    mid = 0.30
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        pm = bs_price(right, S, K, T, r, q, mid)
        if abs(pm - price) < 1e-6:
            return mid
        if pm < price:
            lo = mid
        else:
            hi = mid
    return mid


def compute_time_to_expiry(trade_date: str, trade_time: str, exp_date: str) -> float:
    d_tr = datetime.strptime(trade_date, "%Y-%m-%d")
    d_ex = datetime.strptime(exp_date, "%Y-%m-%d")
    days = (d_ex - d_tr).days
    if days > 0:
        return days / 365.0
    # 0DTE: remaining fraction of trading day until 16:00 ET
    ms = parse_time_to_ms(trade_time)
    close_ms = 16 * 3600 * 1000
    rem_sec = max(60.0, (close_ms - ms) / 1000.0)
    return rem_sec / (365.0 * 86400.0)


def compute_combo_greeks(
    legs: Sequence[dict],
    signed_qtys: Sequence[int],
    spot: Optional[float],
    trade_date: str,
    trade_time: str,
) -> Optional[Dict[str, float]]:
    """
    Compute Net Delta, Net Gamma, Net Vega, Net Theta for a given signed quantity vector.
    Returns None if any leg fails IV convergence or spot is missing.
    """
    if spot is None or math.isnan(spot) or spot <= 0:
        return None
    if len(legs) != len(signed_qtys) or not legs:
        return None

    tot_d = tot_g = tot_v = tot_t = 0.0
    for leg, sq in zip(legs, signed_qtys):
        T = compute_time_to_expiry(trade_date, trade_time, leg["exp"])
        iv = implied_vol(leg["right"], float(leg["price"]), float(spot), float(leg["strike"]), T)
        if iv is None:
            return None
        g = bs_greeks(leg["right"], float(spot), float(leg["strike"]), T, RISK_FREE_RATE, DIVIDEND_YIELD, iv)
        mult = float(sq) * CONTRACT_MULTIPLIER
        tot_d += mult * g["delta"]
        tot_g += mult * g["gamma"]
        tot_v += mult * g["vega"]
        tot_t += mult * g["theta"]

    return {
        "delta": round(tot_d, 2),
        "gamma": round(tot_g, 4),
        "vega": round(tot_v, 2),
        "theta": round(tot_t, 2),
    }


# =============================================================================
# 4 & 6. Complex 3-6 Leg Strategy Template Engine & Cross-Expiry Taxonomy
# =============================================================================

@dataclass
class StructureMatch:
    primary: str
    candidates: List[str]
    ref_signed_qtys: Optional[List[int]]  # aligned with input legs order
    direction_map: Optional[Tuple[str, str]]  # (if_HIGH_at_ask, if_LOW_at_bid)
    payoff_note: str
    is_cross_expiry: bool = False
    dual_net_straddle: bool = False  # True for 2-leg C+P requiring both Vol and RR nets


def _map_sorted_weights_to_orig(
    legs: Sequence[dict], sorted_indices: Sequence[int], sorted_signs: Sequence[int]
) -> List[int]:
    out = [0] * len(legs)
    for idx, sgn in zip(sorted_indices, sorted_signs):
        out[idx] = int(sgn) * int(legs[idx]["size"])
    return out


def identify_structure(
    legs: Sequence[dict],
    v1_name: str,
    is_stock_tied: bool,
) -> StructureMatch:
    """
    Match 1-to-6 leg option structures using expiry, strike spacing, Call/Put,
    quantity ratios, and terminal payoff profile. Preserves all candidate
    structures when multiple templates fit.
    """
    n = len(legs)
    if v1_name == "Combo leg (others not seen)" or (n == 1 and "Combo" in v1_name):
        return StructureMatch(
            "Orphan Combo Leg", ["Orphan Combo Leg"], None, None,
            "Only 1 leg recorded from multi-leg print", False
        )
    if v1_name == "Box (financing)" and n < 4:
        return StructureMatch(
            "Box Spread (Incomplete Legs)", ["Box Spread (Incomplete Legs)", "Box Spread"], None, None,
            f"Ticket labeled Box (financing) but only {n}/4 legs present in trades CSV", False
        )

    # --- 1-Leg Single ---
    if n == 1:
        r = legs[0]["right"]
        if r == "C":
            return StructureMatch(
                "Single Call", ["Single Call"], [int(legs[0]["size"])],
                ("BULLISH", "BEARISH"), "Long call (+1) vs Short call (-1)", False
            )
        return StructureMatch(
            "Single Put", ["Single Put"], [int(legs[0]["size"])],
            ("BEARISH", "BULLISH"), "Long put (+1) vs Short put (-1)", False
        )

    exps = sorted({L["exp"] for L in legs})
    rights = sorted({L["right"] for L in legs})
    strikes = sorted({L["strike"] for L in legs})
    sizes = [int(L["size"]) for L in legs]
    equal_size = (len(set(sizes)) == 1)

    # --- 2-Leg Structures ---
    if n == 2:
        # Cross-expiry 2-leg
        if len(exps) == 2:
            if len(rights) == 1:
                if len(strikes) == 1:
                    cands = ["Calendar Spread", "Calendar Roll"] if equal_size else ["Ratio Calendar Spread"]
                    # Reference: sell near, buy far
                    idx_s = sorted(range(2), key=lambda i: legs[i]["exp"])
                    ref_q = _map_sorted_weights_to_orig(legs, idx_s, [-1, +1])
                    return StructureMatch(
                        cands[0], cands, ref_q, None,
                        "Same strike, 2 expiries: time spread or roll (needs OI/intent)", True
                    )
                else:
                    cands = ["Diagonal Spread", "Diagonal Roll"] if equal_size else ["Ratio Diagonal Spread"]
                    idx_s = sorted(range(2), key=lambda i: legs[i]["exp"])
                    ref_q = _map_sorted_weights_to_orig(legs, idx_s, [-1, +1])
                    return StructureMatch(
                        cands[0], cands, ref_q, None,
                        "Different strikes & expiries, same right: diagonal or roll", True
                    )
            else:
                return StructureMatch(
                    "Cross-Expiry C+P", ["Cross-Expiry C+P", "Multi-Term Volatility"], None, None,
                    "Call and Put on different expiries", True
                )

        # Same-expiry 2-leg
        if len(rights) == 1:
            if len(strikes) == 2:
                idx_s = sorted(range(2), key=lambda i: legs[i]["strike"])
                ref_q = _map_sorted_weights_to_orig(legs, idx_s, [+1, -1])
                r_name = "Call" if rights[0] == "C" else "Put"
                if equal_size:
                    if v1_name in ("2x Call same side", "2x Put same side"):
                        return StructureMatch(
                            f"2x Same-Side {r_name}", [f"2x Same-Side {r_name}", f"Vertical {r_name} Spread"],
                            _map_sorted_weights_to_orig(legs, idx_s, [+1, +1]),
                            ("BULLISH", "BEARISH") if rights[0] == "C" else ("BEARISH", "BULLISH"),
                            "Two same-right strikes traded on same side", False
                        )
                    return StructureMatch(
                        f"Vertical {r_name} Spread", [f"Vertical {r_name} Spread"],
                        ref_q, ("BULLISH", "BEARISH"),
                        "Buy low strike / Sell high strike => bullish terminal payoff", False
                    )
                else:
                    return StructureMatch(
                        f"{r_name} Ratio Spread", [f"{r_name} Ratio Spread"],
                        ref_q, None,
                        "Unequal contract sizes across 2 strikes (non-linear ratio payoff)", False
                    )
            return StructureMatch("2-Leg Same-Strike", ["2-Leg Same-Strike"], None, None, "Duplicate strike", False)

        # Same-expiry 1 Call + 1 Put
        if len(rights) == 2:
            if is_stock_tied:
                if len(strikes) == 1 and equal_size:
                    return StructureMatch(
                        "Conversion / Reversal", ["Conversion / Reversal"],
                        None, None, "Same-strike C+P tied to underlying stock (arbitrage/financing)", False
                    )
                return StructureMatch(
                    "Collar", ["Collar", "Stock-Tied Risk Reversal"],
                    None, None, "Different-strike C+P tied to underlying stock", False
                )
            if not equal_size:
                return StructureMatch(
                    "Ratio Straddle/Strangle", ["Ratio Straddle/Strangle"],
                    None, None, "Unequal Call/Put contract sizes", False
                )
            cands = (
                ["Straddle", "Synthetic Forward"]
                if len(strikes) == 1
                else ["Strangle", "Risk Reversal"]
            )
            primary = "Straddle / Synthetic" if len(strikes) == 1 else "Strangle / Risk Reversal"
            return StructureMatch(
                primary, cands, None, None,
                "Requires dual Vol (C+P) and Risk-Reversal (C-P) net-price disambiguation",
                False, dual_net_straddle=True
            )

    # --- 3-Leg Structures ---
    if n == 3:
        # 3-leg same expiry, same right, 3 strikes
        if len(exps) == 1 and len(rights) == 1 and len(strikes) == 3:
            idx_s = sorted(range(3), key=lambda i: legs[i]["strike"])
            k1, k2, k3 = [legs[i]["strike"] for i in idx_s]
            q1, q2, q3 = [int(legs[i]["size"]) for i in idx_s]
            g = _gcd_list([q1, q2, q3])
            r1, r2, r3 = q1 // g, q2 // g, q3 // g
            sym_wings = abs((k2 - k1) - (k3 - k2)) < 1e-6
            r_name = "Call" if rights[0] == "C" else "Put"

            if (r1, r2, r3) == (1, 2, 1):
                ref_q = _map_sorted_weights_to_orig(legs, idx_s, [+1, -1, +1])  # note size already has 2x on mid!
                if sym_wings:
                    return StructureMatch(
                        f"{r_name} Butterfly", [f"{r_name} Butterfly"],
                        ref_q, ("PIN_AT_MIDDLE", "AWAY_FROM_MIDDLE"),
                        "Symmetric 1:-2:1 butterfly payoff peaking at K2", False
                    )
                else:
                    return StructureMatch(
                        f"Broken Wing {r_name} Butterfly",
                        [f"Broken Wing {r_name} Butterfly"],
                        ref_q, ("PIN_AT_MIDDLE", "AWAY_FROM_MIDDLE"),
                        f"Asymmetric 1:-2:1 butterfly (wings {k2-k1:g} vs {k3-k2:g})", False
                    )
            if (r1, r2, r3) == (1, 1, 1):
                # 1-1-1 3-strike ladder / Christmas Tree
                return StructureMatch(
                    f"Christmas Tree ({r_name} 1-1-1 Ladder)",
                    [f"Christmas Tree ({r_name} 1-1-1 Ladder)", f"3-Strike {r_name} Ladder"],
                    None, None,
                    "1:1:1 three-strike same-right structure; payoff depends on which wing is long", False
                )
            # Other ratios (e.g. 1:3:2, 2:3:1, 7:4:2, etc.)
            cands = [f"Ratio {r_name} Butterfly", f"Christmas Tree ({r_name})"]
            return StructureMatch(
                f"Ratio {r_name} Butterfly", cands, None, None,
                f"3-strike same-right ratio {r1}:{r2}:{r3} (wings {k2-k1:g}/{k3-k2:g})", False
            )

        # 3-leg same expiry, C+P, 3 strikes -> Seagull (or Collar if stock-tied)
        if len(exps) == 1 and len(rights) == 2 and len(strikes) == 3 and equal_size:
            if is_stock_tied:
                return StructureMatch(
                    "Collar (3-Leg)", ["Collar (3-Leg)", "Seagull"], None, None,
                    "3-strike C+P tied to stock", False
                )
            return StructureMatch(
                "Seagull", ["Seagull"], None, None,
                "3-strike same-expiry C+P (vertical spread financed by opposite-right wing)", False
            )

        # 3-leg containing a same-expiry same-strike C+P synthetic pair + 1 option leg
        cp_pairs = defaultdict(list)
        for i, L in enumerate(legs):
            cp_pairs[(L["exp"], L["strike"])].append((i, L["right"], L["size"]))
        has_synth_pair = any(
            len(v) == 2 and {x[1] for x in v} == {"C", "P"} and v[0][2] == v[1][2]
            for v in cp_pairs.values()
        )
        if has_synth_pair:
            if len(exps) == 1:
                return StructureMatch(
                    "Synthetic-Hedged Option (Same-Expiry)",
                    ["Synthetic-Hedged Option", "Conversion / Reversal + Wing"],
                    None, None,
                    "Same-strike C+P synthetic paired with 3rd option leg", False
                )
            else:
                return StructureMatch(
                    "Synthetic-Hedged Option (Cross-Expiry)",
                    ["Synthetic-Hedged Option (Cross-Expiry)", "Multi-Term Delta-Hedged Option"],
                    None, None,
                    "Same-strike C+P synthetic paired with option on another expiry", True
                )

        # 3-leg multi-expiry same-right
        if len(exps) >= 2 and len(rights) == 1:
            if len(strikes) == 1:
                return StructureMatch(
                    "Calendar Roll Ladder", ["Calendar Roll Ladder", "Calendar Spread"],
                    None, None, "Same strike across multiple expiries", True
                )
            return StructureMatch(
                "Multi-Expiry Diagonal", ["Multi-Expiry Diagonal", "Calendar Roll"],
                None, None, "3-leg same-right across multiple expiries", True
            )

        if len(exps) >= 2 and len(rights) == 2:
            return StructureMatch(
                "Multi-Term Volatility (3-Leg)",
                ["Multi-Term Volatility (3-Leg)", "Cross-Expiry Complex"],
                None, None, "3-leg C+P across multiple expiries", True
            )

    # --- 4-Leg Structures ---
    if n == 4:
        # 4-leg same expiry
        if len(exps) == 1:
            # Box Spread: 2 strikes, 2C + 2P, equal size
            if len(rights) == 2 and len(strikes) == 2:
                c_legs = [i for i, L in enumerate(legs) if L["right"] == "C"]
                p_legs = [i for i, L in enumerate(legs) if L["right"] == "P"]
                if len(c_legs) == 2 and len(p_legs) == 2:
                    if equal_size:
                        c_s = sorted(c_legs, key=lambda i: legs[i]["strike"])
                        p_s = sorted(p_legs, key=lambda i: legs[i]["strike"])
                        ref_q = _map_sorted_weights_to_orig(legs, [c_s[0], c_s[1], p_s[0], p_s[1]], [+1, -1, -1, +1])
                        return StructureMatch(
                            "Box Spread", ["Box Spread"], ref_q, None,
                            f"Risk-free financing box: constant terminal payoff K2-K1 = {strikes[1]-strikes[0]:g}", False
                        )
                    return StructureMatch(
                        "Ratio Box / Financing Combo", ["Ratio Box / Financing Combo", "Box Spread"],
                        None, None, "2-strike 2C+2P with unequal leg sizes", False
                    )

            # Iron Butterfly: 3 strikes, 2C + 2P, equal size
            if len(rights) == 2 and len(strikes) == 3 and equal_size:
                idx_s = sorted(range(4), key=lambda i: (legs[i]["strike"], legs[i]["right"]))
                ref_q = _map_sorted_weights_to_orig(legs, idx_s, [+1, -1, -1, +1])
                return StructureMatch(
                    "Iron Butterfly", ["Iron Butterfly"],
                    ref_q, ("LONG_VOL", "SHORT_VOL"),
                    "Buy outer wings / Sell middle straddle => long vol payoff", False
                )

            # Iron Condor: 4 strikes, 2C + 2P, equal size
            if len(rights) == 2 and len(strikes) == 4 and equal_size:
                idx_s = sorted(range(4), key=lambda i: legs[i]["strike"])
                ref_q = _map_sorted_weights_to_orig(legs, idx_s, [+1, -1, -1, +1])
                return StructureMatch(
                    "Iron Condor", ["Iron Condor"],
                    ref_q, ("LONG_VOL", "SHORT_VOL"),
                    "Buy outer wings / Sell inner strangle => long vol payoff", False
                )

            # Same-right 4-strike Condor / Broken Wing Condor
            if len(rights) == 1 and len(strikes) == 4 and equal_size:
                idx_s = sorted(range(4), key=lambda i: legs[i]["strike"])
                ks = [legs[i]["strike"] for i in idx_s]
                ref_q = _map_sorted_weights_to_orig(legs, idx_s, [+1, -1, -1, +1])
                sym = abs((ks[1] - ks[0]) - (ks[3] - ks[2])) < 1e-6
                r_name = "Call" if rights[0] == "C" else "Put"
                if sym:
                    return StructureMatch(
                        f"{r_name} Condor", [f"{r_name} Condor"],
                        ref_q, ("PIN_AT_MIDDLE", "AWAY_FROM_MIDDLE"),
                        "Symmetric 4-strike same-right condor (+1,-1,-1,+1)", False
                    )
                else:
                    return StructureMatch(
                        f"Broken Wing {r_name} Condor",
                        [f"Broken Wing {r_name} Condor", f"{r_name} Condor"],
                        ref_q, ("PIN_AT_MIDDLE", "AWAY_FROM_MIDDLE"),
                        f"Asymmetric 4-strike condor (wings {ks[1]-ks[0]:g} vs {ks[3]-ks[2]:g})", False
                    )

        # 4-leg across 2 expiries
        if len(exps) == 2:
            exp_counts = Counter(L["exp"] for L in legs)
            if sorted(exp_counts.values()) == [2, 2]:
                # Jelly Roll: 1 strike, C+P in both expiries, equal size
                if len(rights) == 2 and len(strikes) == 1 and equal_size:
                    # Reference: +C_near -P_near -C_far +P_far (long jelly roll)
                    e_near, e_far = exps[0], exps[1]
                    ref_q = []
                    for L in legs:
                        s = int(L["size"])
                        if L["exp"] == e_near:
                            ref_q.append(+s if L["right"] == "C" else -s)
                        else:
                            ref_q.append(-s if L["right"] == "C" else +s)
                    return StructureMatch(
                        "Jelly Roll", ["Jelly Roll", "Straddle Calendar"],
                        ref_q, None,
                        "Same strike C+P across 2 expiries: time-spread synthetic (Jelly Roll) or Straddle Calendar",
                        True
                    )

                # Same-right 2+2 across 2 expiries
                if len(rights) == 1:
                    if len(strikes) == 2:
                        cands = ["Vertical Spread Roll", "Double Calendar"]
                        return StructureMatch(
                            "Vertical Spread Roll", cands, None, None,
                            "Same 2 strikes across 2 expiries: Vertical Spread Roll or Double Calendar",
                            True
                        )
                    if len(strikes) == 4:
                        cands = ["Vertical Spread Roll", "Double Diagonal"]
                        return StructureMatch(
                            "Vertical Spread Roll", cands, None, None,
                            "2 strikes per expiry (4 total): Vertical Spread Roll or Double Diagonal",
                            True
                        )
                    return StructureMatch(
                        "Double Diagonal", ["Double Diagonal", "Vertical Spread Roll"],
                        None, None, "3 strikes across 2 expiries, same right", True
                    )

                # C+P 2+2 across 2 expiries
                if len(rights) == 2:
                    if len(strikes) == 2:
                        return StructureMatch(
                            "Double Calendar", ["Double Calendar", "Multi-Term Volatility"],
                            None, None, "C+P across 2 strikes and 2 expiries", True
                        )
                    return StructureMatch(
                        "Double Diagonal", ["Double Diagonal", "Multi-Term Volatility"],
                        None, None, "C+P across 3-4 strikes and 2 expiries", True
                    )

        # 4-leg with synthetic pair + 2 legs (e.g. 2-3 expiries)
        cp_pairs = defaultdict(list)
        for i, L in enumerate(legs):
            cp_pairs[(L["exp"], L["strike"])].append((i, L["right"], L["size"]))
        if any(len(v) == 2 and {x[1] for x in v} == {"C", "P"} for v in cp_pairs.values()):
            return StructureMatch(
                "Multi-Term Volatility (Synthetic-Hedged)",
                ["Multi-Term Volatility (Synthetic-Hedged)", "Complex 4-Leg Institutional"],
                None, None, "4-leg multi-expiry structure containing synthetic C+P pair",
                len(exps) >= 2
            )

    # --- 5-6 Leg or Unmatched Complex ---
    return StructureMatch(
        f"Complex Unmatched ({n}-Leg)",
        [f"Complex Unmatched ({n}-Leg)"],
        None, None,
        f"{n}-leg structure ({len(exps)} exp, {''.join(rights)}, {len(strikes)} strikes) — no clean template",
        len(exps) >= 2
    )


# =============================================================================
# 7. OI Validation Engine
# =============================================================================

def evaluate_position_intent(
    legs: Sequence[dict],
    leg_oi_info: Dict[int, Tuple[Optional[int], Optional[int]]],
    structure_primary: str,
    is_cross_expiry: bool,
    trade_date: str,
    oi_post_map: Optional[Dict[str, float]] = None,
) -> Tuple[str, str]:
    """
    Evaluate potential position intent (POTENTIAL_OPEN / POTENTIAL_CLOSE /
    POTENTIAL_ROLL / UNCONFIRMED).
    - If T+1 OI (oi_post_map) is available, compares delta_OI vs trade size.
    - Otherwise (intraday / T+0), applies strict auxiliary-only rules and
      explicitly notes T+1 OI is pending.
    """
    # Check T+1 OI path first (for when next-day OI arrives)
    if oi_post_map:
        open_votes = close_votes = 0
        for i, L in enumerate(legs):
            prev_oi = leg_oi_info.get(i, (None, None))[1]
            post_oi = oi_post_map.get(L["symbol"])
            if prev_oi is not None and post_oi is not None:
                delta_oi = post_oi - prev_oi
                if delta_oi >= 0.5 * L["size"]:
                    open_votes += 1
                elif delta_oi <= -0.5 * L["size"]:
                    close_votes += 1
        if is_cross_expiry and open_votes > 0 and close_votes > 0:
            return "POTENTIAL_ROLL", "T+1 OI shows near-leg reduction and far-leg increase (auxiliary)"
        if open_votes == len(legs) and open_votes > 0:
            return "POTENTIAL_OPEN", "T+1 OI increased across legs (auxiliary, cannot prove single-order intent)"
        if close_votes == len(legs) and close_votes > 0:
            return "POTENTIAL_CLOSE", "T+1 OI decreased across legs (auxiliary, cannot prove single-order intent)"

    # T+0 auxiliary-only mode (2026-12-24 benchmark: OI lags at 2026-12-22)
    if is_cross_expiry and structure_primary in (
        "Vertical Spread Roll", "Calendar Roll", "Calendar Roll Ladder", "Jelly Roll"
    ):
        d_tr = datetime.strptime(trade_date, "%Y-%m-%d")
        min_dte = min((datetime.strptime(L["exp"], "%Y-%m-%d") - d_tr).days for L in legs)
        if min_dte <= 7:
            return "POTENTIAL_ROLL", f"Cross-expiry roll structure with near DTE={min_dte}d (T+1 OI pending)"

    strict_open_legs = 0
    known_oi_legs = 0
    for i, L in enumerate(legs):
        dv, poi = leg_oi_info.get(i, (None, None))
        if poi is not None:
            known_oi_legs += 1
            if L["size"] > poi:
                strict_open_legs += 1

    if known_oi_legs > 0 and strict_open_legs == known_oi_legs:
        return (
            "POTENTIAL_OPEN",
            "Trade size > Prev OI (2026-12-22) on all OI-known legs; auxiliary only, T+1 OI pending",
        )

    if known_oi_legs > 0:
        return "UNCONFIRMED", "Prev OI (2026-12-22) >= trade size; T+1 OI unavailable on trade date"
    return "UNCONFIRMED", "Prev OI missing in ticket/history; T+1 OI unavailable"


# =============================================================================
# 8. Quote Quality Control Engine
# =============================================================================

def assess_quote_quality(
    legs: Sequence[dict],
    v1_name: str,
    v1_label: str,
    is_single: bool,
) -> Tuple[List[str], bool]:
    """
    Inspect quote & execution quality flags.
    Returns (flags, blocking_for_aggressor).
    """
    flags: Set[str] = set()
    blocking = False

    if v1_name == "Combo leg (others not seen)":
        flags.add("ORPHAN_LEG")
        blocking = True
    if v1_name == "Box (financing)" and len(legs) < 4:
        flags.add("INCOMPLETE_BOX_LEGS")
        blocking = True

    all_hows = set()
    all_codes = set()
    for L in legs:
        all_hows |= set(L.get("hows", set()))
        all_codes |= set(L.get("codes", set()))

        b = D(L.get("bid"))
        a = D(L.get("ask"))
        p = D(L.get("price"))
        if b is None or a is None or b <= 0 or a <= b:
            flags.add("NO_QUOTE")
            blocking = True
        else:
            mid = (a + b) / Decimal("2")
            if mid > 0 and (a - b) / mid > WIDE_SPREAD_RATIO:
                flags.add("WIDE_SPREAD")
            if p is not None:
                w = (p - b) / (a - b)
                if w < AT_OUTSIDE_LOW or w > AT_OUTSIDE_HIGH:
                    flags.add("OUTSIDE_NBBO")
                    blocking = True

    if any("STOCK-TIED" in str(h) for h in all_hows) or bool(all_codes & STOCK_TIED_CODES):
        flags.add("STOCK_TIED")
        blocking = True
    if bool(all_codes & LATE_CODES):
        flags.add("LATE")
        blocking = True
    if any("FLOOR" in str(h) or "CROSS" in str(h) for h in all_hows) or bool(all_codes & FLOOR_CODES):
        flags.add("FLOOR_OR_CROSS")
    if any("AUCTION" in str(h) for h in all_hows) or bool(all_codes & AUCTION_CODES):
        flags.add("AUCTION")

    # Note: quote timestamp is not stored in trades.csv
    flags.add("QUOTE_TS_NA")

    # Single-leg stale-quote inference: if V1 stored UNCLEAR despite valid inside-NBBO non-mid quote
    if is_single and v1_label == "UNCLEAR" and not blocking:
        w, z, _ = compute_single_leg_w(legs[0])
        if z in ("HIGH", "LOW"):
            flags.add("LIKELY_STALE_QUOTE")
            blocking = True

    return sorted(flags), blocking


# =============================================================================
# 5. Institutional Split-Order Study (Multi-Window)
# =============================================================================

def run_split_order_study(ticket_records: List[dict]) -> Dict[str, dict]:
    """
    Study institutional split orders across 7 windows:
    1ms, 5ms, 10ms, 50ms, 100ms, 500ms, 1000ms.
    Strict multi-condition matching (never time proximity alone):
      - Same underlying symbol
      - Exact same sorted contract set (expiry + strike + right)
      - Exact same normalized leg quantity ratios
      - Price consistency: max relative per-leg price diff <= 0.5% or abs diff <= $0.05
      - Compatible OPRA condition codes (non-empty intersection) and same execution-mode family
    """
    # Group by (symbol, contract_tuple, ratio_tuple)
    buckets = defaultdict(list)
    for rec in ticket_records:
        key = (rec["Symbol"], rec["_contracts_key"], rec["_ratio_key"])
        buckets[key].append(rec)

    for key in buckets:
        buckets[key].sort(key=lambda r: r["_time_ms"])

    summary: Dict[str, dict] = {}
    for win_ms in SPLIT_WINDOWS_MS:
        clusters = []
        for key, items in buckets.items():
            if len(items) < 2:
                continue
            cur = [items[0]]
            for nxt in items[1:]:
                prev = cur[-1]
                dt = nxt["_time_ms"] - prev["_time_ms"]
                # Check all strict conditions
                price_ok = all(
                    abs(p1 - p2) <= max(0.05, 0.005 * max(p1, p2))
                    for p1, p2 in zip(prev["_leg_prices"], nxt["_leg_prices"])
                )
                code_ok = bool(prev["_codes"] & nxt["_codes"]) or (not prev["_codes"] and not nxt["_codes"])
                how_ok = (prev["_hows"] == nxt["_hows"])
                if 0 <= dt <= win_ms and price_ok and code_ok and how_ok:
                    cur.append(nxt)
                else:
                    if len(cur) >= 2:
                        clusters.append(cur)
                    cur = [nxt]
            if len(cur) >= 2:
                clusters.append(cur)

        tickets_in_clusters = sum(len(c) for c in clusters)
        notional_in_clusters = sum(sum(r["Notional"] for r in c) for c in clusters)
        examples = []
        for c in sorted(clusters, key=lambda cl: -sum(r["Notional"] for r in cl))[:5]:
            examples.append({
                "symbol": c[0]["Symbol"],
                "structure": c[0]["Structure"],
                "count": len(c),
                "span_ms": c[-1]["_time_ms"] - c[0]["_time_ms"],
                "first_time": c[0]["Time"],
                "last_time": c[-1]["Time"],
                "total_notional": round(sum(r["Notional"] for r in c), 2),
                "codes": sorted(c[0]["_codes"]),
            })
        summary[f"{win_ms}ms"] = {
            "window_ms": win_ms,
            "cluster_count": len(clusters),
            "tickets_in_clusters": tickets_in_clusters,
            "pct_of_all_tickets": round(100.0 * tickets_in_clusters / len(ticket_records), 2),
            "total_notional": round(notional_in_clusters, 2),
            "top_examples": examples,
        }
    return summary


# =============================================================================
# Main Benchmark Pipeline
# =============================================================================

def run_benchmark(base_dir: str = "/tmp/opt_eval/") -> dict:
    assert RESEARCH_MODE is True and PRODUCTION_WEIGHT == 0.0, "Must run in research mode with weight 0!"

    G = pickle.load(open(os.path.join(base_dir, "groups.pkl"), "rb"))["groups"]
    ct = pd.read_pickle(os.path.join(base_dir, "ct.pkl"))
    st = pd.read_pickle(os.path.join(base_dir, "st.pkl"))
    tr = pd.read_pickle(os.path.join(base_dir, "trades.pkl"))
    tk = pd.read_csv(os.path.join(base_dir, "tickets.csv"))
    v1_1_df = pd.read_csv(os.path.join(base_dir, "results.csv"))

    # --- Requirement 1: Reproduce V1 Baseline ---
    tk["v1_dir"] = tk["标注"].str.split("|").str[0].str.strip()
    v1_counts = tk["v1_dir"].value_counts().to_dict()
    expected_v1 = {
        "UNCLEAR": 1284, "BEARISH": 107, "NEUTRAL": 91, "BULLISH": 83,
        "LONG VOL": 8, "SHORT VOL": 4, "AWAY FROM MIDDLE": 1, "PIN AT MIDDLE": 1,
    }
    assert v1_counts == expected_v1, f"V1 baseline mismatch: {v1_counts} vs {expected_v1}"
    v1_1_counts = v1_1_df["after"].value_counts().to_dict()

    # Build lookup from (代码, 时间, 单子, 合计金额) -> V1.1 label
    v1_1_map = {}
    for _, r in v1_1_df.iterrows():
        v1_1_map[(r["代码"], r["时间"], r["单子"], float(r["money"]))] = r["after"]

    records: List[dict] = []
    ticket_id = 0

    def process_one(row, legs: List[dict], is_single: bool):
        nonlocal ticket_id
        ticket_id += 1
        sym = row["代码"]
        tm = row["时间"]
        dt_str = row["日期"]
        v1_name = row["单子"]
        v1_label = row["dir"]
        notional = float(row["合计金额"])
        spot = float(row["现价"]) if pd.notna(row["现价"]) else None
        v1_1_label = v1_1_map.get((sym, tm, v1_name, notional), "")

        # 8. Quote Quality Control
        q_flags, q_blocking = assess_quote_quality(legs, v1_name, v1_label, is_single)
        is_stock_tied = "STOCK_TIED" in q_flags

        # 4 & 6. Structure Identification
        sm = identify_structure(legs, v1_name, is_stock_tied)

        # 2. Decimal Net Price & Aggressor / Direction
        np_res = NetPriceResult(None, None, None, None, "NO_QUOTE", False)
        aggressor = "INDETERMINATE"
        direction = "UNCONFIRMED"
        confidence = "NONE"
        evidence_parts = [sm.payoff_note]
        resolved_signed_qtys: Optional[List[int]] = None

        if q_blocking:
            evidence_parts.append(f"Blocked by data quality: {','.join(f for f in q_flags if f != 'QUOTE_TS_NA')}")
            if sm.primary in ("Box Spread", "Box Spread (Incomplete Legs)", "Conversion / Reversal", "Jelly Roll"):
                direction = "NEUTRAL_STRUCTURE"
        elif sm.dual_net_straddle:
            # Dual net-price for 2-leg C+P (Straddle/Strangle/Synthetic/RR)
            c_idx = next(i for i, L in enumerate(legs) if L["right"] == "C")
            p_idx = next(i for i, L in enumerate(legs) if L["right"] == "P")
            sz = int(legs[c_idx]["size"])
            vol_q = [0, 0]
            vol_q[c_idx], vol_q[p_idx] = sz, sz
            rr_q = [0, 0]
            rr_q[c_idx], rr_q[p_idx] = sz, -sz
            np_vol = compute_decimal_net_price(legs, vol_q)
            np_rr = compute_decimal_net_price(legs, rr_q)
            vol_dec = np_vol.zone in ("HIGH", "LOW")
            rr_dec = np_rr.zone in ("HIGH", "LOW")
            if vol_dec and np_rr.zone == "MID":
                np_res = np_vol
                aggressor = "BUY_PACKAGE" if np_vol.zone == "HIGH" else "SELL_PACKAGE"
                direction = "LONG_VOL" if np_vol.zone == "HIGH" else "SHORT_VOL"
                resolved_signed_qtys = vol_q if np_vol.zone == "HIGH" else [-x for x in vol_q]
                sm.primary = "Straddle" if len({L["strike"] for L in legs}) == 1 else "Strangle"
                evidence_parts.append(f"Vol AT={np_vol.at:.4f} decisive, RR AT={np_rr.at:.4f} mid")
            elif rr_dec and np_vol.zone == "MID":
                np_res = np_rr
                aggressor = "BUY_PACKAGE" if np_rr.zone == "HIGH" else "SELL_PACKAGE"
                direction = "BULLISH" if np_rr.zone == "HIGH" else "BEARISH"
                resolved_signed_qtys = rr_q if np_rr.zone == "HIGH" else [-x for x in rr_q]
                sm.primary = "Synthetic Forward" if len({L["strike"] for L in legs}) == 1 else "Risk Reversal"
                evidence_parts.append(f"RR AT={np_rr.at:.4f} decisive, Vol AT={np_vol.at:.4f} mid")
            elif np_vol.zone == "MID" and np_rr.zone == "MID":
                np_res = np_vol
                aggressor = "MID"
                direction = "UNCONFIRMED"
                evidence_parts.append(f"Both Vol AT={np_vol.at:.4f} and RR AT={np_rr.at:.4f} at mid")
            else:
                np_res = np_vol
                aggressor = "INDETERMINATE"
                direction = "UNCONFIRMED"
                evidence_parts.append(f"Dual-net conflict/outside (Vol={np_vol.zone}, RR={np_rr.zone})")
        elif sm.ref_signed_qtys is not None:
            np_res = compute_decimal_net_price(legs, sm.ref_signed_qtys)
            if np_res.zone == "HIGH":
                aggressor = "BUY_PACKAGE"
                resolved_signed_qtys = list(sm.ref_signed_qtys)
                if sm.direction_map:
                    direction = sm.direction_map[0]
                elif sm.primary in ("Box Spread", "Box Spread (Incomplete Legs)", "Conversion / Reversal", "Jelly Roll"):
                    direction = "NEUTRAL_STRUCTURE"
                evidence_parts.append(f"Decimal AT={np_res.at:.4f} >= 0.60 (BUY_PACKAGE)")
            elif np_res.zone == "LOW":
                aggressor = "SELL_PACKAGE"
                resolved_signed_qtys = [-x for x in sm.ref_signed_qtys]
                if sm.direction_map:
                    direction = sm.direction_map[1]
                elif sm.primary in ("Box Spread", "Box Spread (Incomplete Legs)", "Conversion / Reversal", "Jelly Roll"):
                    direction = "NEUTRAL_STRUCTURE"
                evidence_parts.append(f"Decimal AT={np_res.at:.4f} <= 0.40 (SELL_PACKAGE)")
            elif np_res.zone == "MID":
                aggressor = "MID"
                direction = "NEUTRAL_STRUCTURE" if sm.primary in ("Box Spread", "Jelly Roll") else "UNCONFIRMED"
                evidence_parts.append(f"Decimal AT={np_res.at:.4f} in (0.40, 0.60) => MID")
            else:
                aggressor = "INDETERMINATE"
                direction = "UNCONFIRMED"
                evidence_parts.append(f"Decimal net price {np_res.zone}")
        else:
            evidence_parts.append("No unambiguous net-price orientation for structure")

        # Confidence scoring (never HIGH on boundary-sensitive or wide-spread or ambiguous)
        if aggressor in ("BUY_PACKAGE", "SELL_PACKAGE") and direction not in ("UNCONFIRMED",):
            if np_res.boundary_sensitive:
                confidence = "LOW"
                evidence_parts.append("BOUNDARY_SENSITIVE (within ±0.03 of 0.40/0.60)")
            elif "WIDE_SPREAD" in q_flags or "FLOOR_OR_CROSS" in q_flags or len(sm.candidates) > 1:
                confidence = "MEDIUM"
            else:
                confidence = "HIGH"
        elif aggressor == "MID":
            confidence = "LOW" if np_res.boundary_sensitive else "MEDIUM"
        else:
            confidence = "NONE"

        # 3. Black-Scholes Greeks Exposure (exact + conditional for MID/INDETERMINATE)
        net_greeks = None
        cond_long = None
        cond_short = None
        if resolved_signed_qtys is not None:
            net_greeks = compute_combo_greeks(legs, resolved_signed_qtys, spot, dt_str, tm)
        elif sm.ref_signed_qtys is not None:
            cond_long = compute_combo_greeks(legs, sm.ref_signed_qtys, spot, dt_str, tm)
            cond_short = compute_combo_greeks(legs, [-x for x in sm.ref_signed_qtys], spot, dt_str, tm)
        elif sm.dual_net_straddle:
            # For indeterminate/MID straddle or strangle, report conditional long/short vol exposure
            c_idx = next(i for i, L in enumerate(legs) if L["right"] == "C")
            p_idx = next(i for i, L in enumerate(legs) if L["right"] == "P")
            sz = int(legs[c_idx]["size"])
            vol_q = [0, 0]
            vol_q[c_idx], vol_q[p_idx] = sz, sz
            cond_long = compute_combo_greeks(legs, vol_q, spot, dt_str, tm)
            cond_short = compute_combo_greeks(legs, [-x for x in vol_q], spot, dt_str, tm)

        # 7. OI Validation
        leg_oi = parse_ticket_prev_oi(row["完整单子"])
        pos_intent, oi_note = evaluate_position_intent(
            legs, leg_oi, sm.primary, sm.is_cross_expiry, dt_str, oi_post_map=None
        )
        evidence_parts.append(f"OI: {oi_note}")

        # Split-order keys
        legs_sorted_sym = sorted(legs, key=lambda L: L["symbol"])
        g_sz = _gcd_list([int(L["size"]) for L in legs_sorted_sym])
        contracts_key = tuple(L["symbol"] for L in legs_sorted_sym)
        ratio_key = tuple(int(L["size"]) // g_sz for L in legs_sorted_sym)
        leg_prices = [float(L["price"]) for L in legs_sorted_sym]
        all_codes = set().union(*(set(L.get("codes", set())) for L in legs))
        all_hows = frozenset().union(*(set(L.get("hows", set())) for L in legs))

        records.append({
            "Ticket_ID": ticket_id,
            "Date": dt_str,
            "Time": tm,
            "Symbol": sym,
            "Notional": notional,
            "Spot": spot,
            "Leg_Count": len(legs),
            "V1_Name": v1_name,
            "V1_Label": v1_label,
            "V1_1_Label": v1_1_label,
            "Structure": sm.primary,
            "Candidate_Structures": " | ".join(sm.candidates),
            "Ambiguous_Structure": len(sm.candidates) > 1,
            "Aggressor": aggressor,
            "Direction": direction,
            "Net_Price": f"{np_res.net_price:.4f}" if np_res.net_price is not None else "",
            "Net_Bid": f"{np_res.net_bid:.4f}" if np_res.net_bid is not None else "",
            "Net_Ask": f"{np_res.net_ask:.4f}" if np_res.net_ask is not None else "",
            "AT": f"{np_res.at:.6f}" if np_res.at is not None else "",
            "Boundary_Sensitive": np_res.boundary_sensitive,
            "Net_Delta": net_greeks["delta"] if net_greeks else None,
            "Net_Gamma": net_greeks["gamma"] if net_greeks else None,
            "Net_Vega": net_greeks["vega"] if net_greeks else None,
            "Net_Theta": net_greeks["theta"] if net_greeks else None,
            "Cond_Long_Delta": cond_long["delta"] if cond_long else None,
            "Cond_Short_Delta": cond_short["delta"] if cond_short else None,
            "Cond_Long_Vega": cond_long["vega"] if cond_long else None,
            "Cond_Short_Vega": cond_short["vega"] if cond_short else None,
            "Position_Intent": pos_intent,
            "Confidence": confidence,
            "Evidence": " ; ".join(evidence_parts),
            "Data_Quality": ",".join(q_flags),
            # internal fields for split-order study
            "_time_ms": parse_time_to_ms(tm),
            "_contracts_key": contracts_key,
            "_ratio_key": ratio_key,
            "_leg_prices": leg_prices,
            "_codes": all_codes,
            "_hows": all_hows,
        })

    # Process singles
    for _, row in st.iterrows():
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
        process_one(row, [leg], is_single=True)

    # Process combos
    for _, row in ct.iterrows():
        g = G[int(row["gi"])]
        process_one(row, g["legs"], is_single=False)

    # Save full local CSV (without internal _ keys)
    out_cols = [k for k in records[0].keys() if not k.startswith("_")]
    out_csv_path = os.path.join(base_dir, "v2_results.csv")
    with open(out_csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=out_cols)
        w.writeheader()
        for r in records:
            w.writerow({k: r[k] for k in out_cols})

    # Run Requirement 5: Split-Order Study
    split_study = run_split_order_study(records)

    # Aggregate Metrics (Requirement 10)
    total = len(records)
    struct_recognized = sum(
        1 for r in records
        if not r["Structure"].startswith("Complex Unmatched") and r["Structure"] != "Orphan Combo Leg"
    )
    aggressor_decisive = sum(1 for r in records if r["Aggressor"] in ("BUY_PACKAGE", "SELL_PACKAGE"))
    aggressor_mid = sum(1 for r in records if r["Aggressor"] == "MID")
    aggressor_recognized = aggressor_decisive + aggressor_mid
    dir_recognized = sum(
        1 for r in records
        if r["Direction"] not in ("UNCONFIRMED", "NEUTRAL_STRUCTURE")
    )
    dir_with_neutral_struct = sum(1 for r in records if r["Direction"] != "UNCONFIRMED")
    boundary_count = sum(1 for r in records if r["Boundary_Sensitive"])
    boundary_decisive = sum(
        1 for r in records
        if r["Boundary_Sensitive"] and r["Aggressor"] in ("BUY_PACKAGE", "SELL_PACKAGE")
    )
    ambiguous_struct_count = sum(1 for r in records if r["Ambiguous_Structure"])

    # Greeks coverage & MID non-zero delta verification
    greeks_direct = sum(1 for r in records if r["Net_Delta"] is not None)
    greeks_cond = sum(1 for r in records if r["Cond_Long_Delta"] is not None)
    mid_with_nonzero_delta = sum(
        1 for r in records
        if r["Aggressor"] == "MID" and r["Cond_Long_Delta"] is not None and abs(r["Cond_Long_Delta"]) >= 1.0
    )
    mid_total_with_greeks = sum(
        1 for r in records
        if r["Aggressor"] == "MID" and r["Cond_Long_Delta"] is not None
    )

    # Complex 3-6 leg breakdown (all & SPX)
    complex_all = [r for r in records if r["Leg_Count"] >= 3]
    complex_spx = [r for r in complex_all if r["Symbol"] == "SPX"]
    v1_1_complex_unclear = [
        r for r in records
        if r["Leg_Count"] >= 3 and r["V1_1_Label"] == "UNCLEAR"
    ]
    v1_1_complex_unclear_spx = [r for r in v1_1_complex_unclear if r["Symbol"] == "SPX"]

    # Cross-expiry breakdown
    cross_exp_recs = [
        r for r in records
        if r["Structure"] in (
            "Calendar Spread", "Diagonal Spread", "Calendar Roll", "Calendar Roll Ladder",
            "Vertical Spread Roll", "Double Calendar", "Double Diagonal", "Jelly Roll",
            "Multi-Term Volatility", "Multi-Term Volatility (3-Leg)",
            "Multi-Term Volatility (Synthetic-Hedged)", "Cross-Expiry C+P",
            "Synthetic-Hedged Option (Cross-Expiry)", "Multi-Expiry Diagonal",
            "Ratio Calendar Spread", "Ratio Diagonal Spread",
        )
    ]

    # Sample MID fills with large conditional delta (anonymized / aggregate or ticket summary)
    mid_delta_samples = sorted(
        [r for r in records if r["Aggressor"] == "MID" and r["Cond_Long_Delta"] is not None],
        key=lambda r: -abs(r["Cond_Long_Delta"])
    )[:5]

    summary = {
        "research_mode": RESEARCH_MODE,
        "production_weight": PRODUCTION_WEIGHT,
        "total_tickets": total,
        "v1_baseline_counts": v1_counts,
        "v1_1_counts": v1_1_counts,
        "coverage_metrics": {
            "structure_recognized": struct_recognized,
            "structure_recognition_rate_pct": round(100.0 * struct_recognized / total, 2),
            "unrecognized_structure_count": total - struct_recognized,
            "unrecognized_structure_pct": round(100.0 * (total - struct_recognized) / total, 2),
            "ambiguous_multi_candidate_count": ambiguous_struct_count,
            "aggressor_decisive_buy_sell": aggressor_decisive,
            "aggressor_decisive_pct": round(100.0 * aggressor_decisive / total, 2),
            "aggressor_mid": aggressor_mid,
            "aggressor_mid_pct": round(100.0 * aggressor_mid / total, 2),
            "aggressor_total_characterized": aggressor_recognized,
            "aggressor_indeterminate": total - aggressor_recognized,
            "direction_explicit_count": dir_recognized,
            "direction_explicit_pct": round(100.0 * dir_recognized / total, 2),
            "direction_plus_neutral_struct": dir_with_neutral_struct,
            "direction_unconfirmed": total - dir_with_neutral_struct,
            "boundary_sensitive_total": boundary_count,
            "boundary_sensitive_in_decisive": boundary_decisive,
        },
        "structure_counts": dict(Counter(r["Structure"] for r in records).most_common()),
        "aggressor_counts": dict(Counter(r["Aggressor"] for r in records)),
        "direction_counts": dict(Counter(r["Direction"] for r in records)),
        "confidence_counts": dict(Counter(r["Confidence"] for r in records)),
        "position_intent_counts": dict(Counter(r["Position_Intent"] for r in records)),
        "quality_flag_counts": dict(Counter(
            f for r in records for f in r["Data_Quality"].split(",") if f
        ).most_common()),
        "greeks_summary": {
            "direct_net_greeks_computed": greeks_direct,
            "conditional_greeks_computed": greeks_cond,
            "total_with_greeks": greeks_direct + greeks_cond,
            "mid_with_greeks": mid_total_with_greeks,
            "mid_with_abs_cond_delta_ge_1": mid_with_nonzero_delta,
            "mid_delta_samples": [
                {
                    "Symbol": r["Symbol"], "Time": r["Time"], "Structure": r["Structure"],
                    "AT": r["AT"], "Notional": r["Notional"],
                    "Cond_Long_Delta": r["Cond_Long_Delta"], "Cond_Short_Delta": r["Cond_Short_Delta"],
                    "Cond_Long_Vega": r["Cond_Long_Vega"],
                }
                for r in mid_delta_samples
            ],
        },
        "complex_3_to_6_leg": {
            "all_3plus_total": len(complex_all),
            "all_3plus_matched": sum(1 for r in complex_all if not r["Structure"].startswith("Complex Unmatched")),
            "spx_3plus_total": len(complex_spx),
            "spx_3plus_matched": sum(1 for r in complex_spx if not r["Structure"].startswith("Complex Unmatched")),
            "spx_3plus_breakdown": dict(Counter(r["Structure"] for r in complex_spx).most_common()),
            "v1_1_283_complex_unclear_total": len(v1_1_complex_unclear),
            "v1_1_283_matched_in_v2": sum(
                1 for r in v1_1_complex_unclear if not r["Structure"].startswith("Complex Unmatched")
            ),
            "v1_1_283_breakdown": dict(Counter(r["Structure"] for r in v1_1_complex_unclear).most_common()),
            "v1_1_283_spx_total": len(v1_1_complex_unclear_spx),
            "v1_1_283_spx_breakdown": dict(Counter(r["Structure"] for r in v1_1_complex_unclear_spx).most_common()),
        },
        "cross_expiry_taxonomy": {
            "total": len(cross_exp_recs),
            "breakdown": dict(Counter(r["Structure"] for r in cross_exp_recs).most_common()),
        },
        "split_order_study": split_study,
    }

    with open(os.path.join(base_dir, "v2_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    return summary


if __name__ == "__main__":
    s = run_benchmark()
    print(json.dumps(s, ensure_ascii=False, indent=2))
