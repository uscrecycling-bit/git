"""Symmetric structure templates (M02). Structure is not aggressor direction."""
from __future__ import annotations

from math import gcd
from functools import reduce

from quant_lab.ocim_v3.types import Print, StructureMatch


def _gcd_all(values: list[int]) -> int:
    nums = [abs(int(v)) for v in values if int(v) != 0]
    if not nums:
        return 1
    return reduce(gcd, nums)


def reduced_ratios(sizes: list[int]) -> tuple[int, ...]:
    g = _gcd_all(sizes)
    return tuple(int(s) // g for s in sizes)


def _same_spec(legs: list[Print]) -> bool:
    if not legs:
        return False
    m = {(round(p.multiplier, 6), p.settlement, p.underlying) for p in legs}
    return len(m) == 1


def order_legs(legs: list[Print]) -> list[Print]:
    """Puts before calls at the same strike so iron/box ratios stay aligned."""
    return sorted(legs, key=lambda p: (p.expiry, p.strike, 0 if p.right == "P" else 1, p.symbol, p.print_id))


def _ordered(legs: list[Print]) -> list[Print]:
    return order_legs(legs)


def match_structure(legs: list[Print]) -> StructureMatch:
    """Identify a complete template. Does not assign BULL/BEAR from structure."""
    if not legs:
        return StructureMatch("UNKNOWN", (), "NONE", complete=False, notes="EMPTY")
    stock = [p for p in legs if p.stock_leg or p.right == "S"]
    opts = [p for p in legs if not (p.stock_leg or p.right == "S")]
    if stock:
        return StructureMatch(
            "STOCK_TIED",
            tuple(1 for _ in legs),
            "NONE",
            stock_tied=True,
            complete=False,
            notes="STOCK_LEG_PRESENT",
            confidence=0.2,
        )
    if not _same_spec(opts):
        return StructureMatch("UNKNOWN", (), "NONE", complete=False, notes="INCOMPATIBLE_SPEC")
    if len(opts) == 1:
        p = opts[0]
        kind = "COMBO_LEG" if p.multi else "STANDALONE"
        return StructureMatch(kind, (1,), "NONE", complete=kind == "STANDALONE", confidence=0.4 if kind == "STANDALONE" else 0.1)

    ordered = _ordered(opts)
    sizes = [p.size for p in ordered]
    ratios = reduced_ratios(sizes)
    rights = [p.right for p in ordered]
    expiries = [p.expiry for p in ordered]
    strikes = [p.strike for p in ordered]
    n = len(ordered)

    if n == 2:
        a, b = ordered
        same_exp = a.expiry == b.expiry
        same_right = a.right == b.right
        same_k = a.strike == b.strike
        equal = a.size == b.size
        if same_exp and same_right and not same_k:
            name = "VERTICAL" if equal else "RATIO"
            signed = (1, -1) if a.strike < b.strike else (-1, 1)
            if not equal:
                signed = (ratios[0], -ratios[1]) if a.strike < b.strike else (-ratios[0], ratios[1])
            return StructureMatch(name, signed, "NONE", confidence=0.8 if equal else 0.7)
        if (not same_exp) and same_right and same_k:
            return StructureMatch("CALENDAR", (1, -1) if a.expiry > b.expiry else (-1, 1), "NONE", confidence=0.7)
        if (not same_exp) and same_right and not same_k:
            return StructureMatch("DIAGONAL", (1, -1), "NONE", confidence=0.6)
        if same_exp and not same_right and equal:
            call, put = (a, b) if a.right == "C" else (b, a)
            if call.strike == put.strike:
                return StructureMatch("STRADDLE_OR_SYNTHETIC", (1, 1), "NONE", confidence=0.55)
            if put.strike < call.strike:
                return StructureMatch("STRANGLE_OR_RISK_REVERSAL", (1, 1), "NONE", confidence=0.5)
            return StructureMatch("RISK_REVERSAL", (1, -1), "NONE", confidence=0.5)
        return StructureMatch("UNKNOWN", ratios, "NONE", complete=False, notes="UNMATCHED_TWO_LEG")

    if n == 3 and len(set(rights)) == 1 and len(set(expiries)) == 1:
        ks = sorted(strikes)
        if ks[1] - ks[0] == ks[2] - ks[1] and sizes[0] == sizes[2] and sizes[1] == 2 * sizes[0]:
            return StructureMatch("BUTTERFLY", (1, -2, 1), "NONE", confidence=0.85)
        if sizes[0] == sizes[2] and sizes[1] == 2 * sizes[0]:
            return StructureMatch("BROKEN_WING_BUTTERFLY", (1, -2, 1), "NONE", confidence=0.6)

    if n == 4 and rights.count("C") == 2 and rights.count("P") == 2 and len(set(expiries)) == 1:
        uniq_k = sorted(set(strikes))
        equal = len(set(sizes)) == 1
        if equal and len(uniq_k) == 2:
            k1, k2 = uniq_k
            signed = []
            for p in ordered:
                if p.right == "C":
                    signed.append(1 if p.strike == k1 else -1)
                else:
                    signed.append(-1 if p.strike == k1 else 1)
            return StructureMatch("BOX", tuple(signed), "NONE", financing_candidate=True, confidence=0.8)
        if equal and len(uniq_k) == 3:
            k1, k2, k3 = uniq_k
            signed = []
            for p in ordered:
                if p.right == "P":
                    signed.append(1 if p.strike == k1 else -1)
                else:
                    signed.append(-1 if p.strike == k2 else 1)
            return StructureMatch("IRON_BUTTERFLY", tuple(signed), "SHORT_VOL", confidence=0.75)
        if equal and len(uniq_k) == 4:
            k1, k2, k3, k4 = uniq_k
            signed = []
            for p in ordered:
                if p.right == "P":
                    signed.append(1 if p.strike == k1 else -1)
                else:
                    signed.append(-1 if p.strike == k3 else 1)
            return StructureMatch("IRON_CONDOR", tuple(signed), "SHORT_VOL", confidence=0.75)

    if n == 4 and len(set(expiries)) == 2 and len(set(strikes)) == 1 and set(rights) == {"C", "P"}:
        return StructureMatch("STRADDLE_CALENDAR", (1, 1, -1, -1), "NONE", confidence=0.55)

    return StructureMatch("UNKNOWN", ratios, "NONE", complete=False, notes="UNMATCHED_MULTI_LEG", confidence=0.1)


def refine_two_leg_vol(match: StructureMatch, aggressor: str | None) -> StructureMatch:
    """Split straddle/strangle vs synthetic/risk-reversal only after aggressor is known.

    Direction and volatility stay separate. Long premium is LONG_VOL, not NEUT.
    """
    if match.structure_type == "STRADDLE_OR_SYNTHETIC":
        if aggressor == "BUY":
            return StructureMatch("LONG_STRADDLE", (1, 1), "LONG_VOL", confidence=0.7)
        if aggressor == "SELL":
            return StructureMatch("SHORT_STRADDLE", (-1, -1), "SHORT_VOL", confidence=0.7)
        return match
    if match.structure_type == "STRANGLE_OR_RISK_REVERSAL":
        if aggressor == "BUY":
            return StructureMatch("LONG_STRANGLE", (1, 1), "LONG_VOL", confidence=0.65)
        if aggressor == "SELL":
            return StructureMatch("SHORT_STRANGLE", (-1, -1), "SHORT_VOL", confidence=0.65)
        return match
    if match.structure_type in {"IRON_CONDOR", "IRON_BUTTERFLY", "BUTTERFLY"}:
        # Keep template vol as a candidate; aggressor may flip long/short vol later.
        return match
    return match


def apply_aggressor(match: StructureMatch, aggressor: str | None) -> tuple[tuple[int, ...], str]:
    """Return signed ratios after package buy/sell, plus volatility label."""
    ratios = match.signed_ratios
    vol = match.volatility_label
    if aggressor == "SELL":
        ratios = tuple(-r for r in ratios)
        if vol == "LONG_VOL":
            vol = "SHORT_VOL"
        elif vol == "SHORT_VOL":
            vol = "LONG_VOL"
        elif match.structure_type in {"LONG_STRADDLE", "LONG_STRANGLE"}:
            vol = "SHORT_VOL"
    elif aggressor == "BUY":
        if match.structure_type in {"STRADDLE_OR_SYNTHETIC", "LONG_STRADDLE", "LONG_STRANGLE"}:
            vol = "LONG_VOL"
        if match.structure_type in {"IRON_CONDOR", "IRON_BUTTERFLY"}:
            vol = "SHORT_VOL"
    if match.structure_type in {"LONG_STRADDLE", "LONG_STRANGLE"} and aggressor == "BUY":
        vol = "LONG_VOL"
    if match.structure_type in {"SHORT_STRADDLE", "SHORT_STRANGLE"}:
        vol = "SHORT_VOL"
    return ratios, vol
