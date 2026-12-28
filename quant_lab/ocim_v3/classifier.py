"""OCIM V3.0 M01–M04 classifier. Research only, weight 0.0."""
from __future__ import annotations

from datetime import datetime, timezone

from quant_lab.ocim_v3.constants import (
    CLASSIFIER_VERSION,
    EPSILON,
    PRODUCTION_WEIGHT,
    QUOTE_AGE_MS,
    SPECIAL_NO_TICK_CODES,
)
from quant_lab.ocim_v3.greeks import causal_delta
from quant_lab.ocim_v3.net_quote import lambda_clue, package_net_quote
from quant_lab.ocim_v3.pairing import filter_tickets_after_pairing, pair_prints
from quant_lab.ocim_v3.quotes import gate_quote
from quant_lab.ocim_v3.risk import decide_direction, signed_share_delta, worst_case_envelope
from quant_lab.ocim_v3.templates import apply_aggressor, match_structure, order_legs, refine_two_leg_vol
from quant_lab.ocim_v3.types import Classification, PairGroup, Print, StructureMatch

assert PRODUCTION_WEIGHT == 0.0


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _how_tokens(p: Print) -> set[str]:
    text = f"{p.condition} {p.codes}".upper()
    return {tok for tok in SPECIAL_NO_TICK_CODES if tok in text}


def _ordered_legs(group: PairGroup) -> list[Print]:
    return order_legs(group.prints)


def _leg_delta(p: Print) -> tuple[float | None, str]:
    if p.stock_leg or p.right == "S":
        if p.delta is not None and p.greeks_asof_ns is not None and p.greeks_asof_ns <= p.ts_ns:
            return float(p.delta), p.greeks_source or "STOCK_DELTA"
        return None, "UNKNOWN_STOCK_LEG"
    return causal_delta(
        right=p.right,
        strike=p.strike,
        expiry=p.expiry,
        trade_ts_ns=p.ts_ns,
        spot=p.spot,
        iv=p.iv,
        stored_delta=p.delta,
        greeks_asof_ns=p.greeks_asof_ns,
        greeks_source=p.greeks_source,
    )


def _single_leg_direction(p: Print, gated_ok: bool, bid, ask) -> tuple[str, str, str]:
    """True standalone only. Causal quote first, then causal tick at grade D."""
    if _how_tokens(p):
        return "UNKNOWN", "UNKNOWN", "SPECIAL_CONDITION"
    if gated_ok and bid is not None and ask is not None and ask > bid:
        mid = (bid + ask) / 2.0
        if p.price > mid:
            buy = True
        elif p.price < mid:
            buy = False
        else:
            buy = None
        if buy is not None:
            if p.right == "C":
                return ("BULL" if buy else "BEAR"), "SINGLE_LEG_QUOTE", "OK"
            if p.right == "P":
                return ("BEAR" if buy else "BULL"), "SINGLE_LEG_QUOTE", "OK"
    if p.prev_price is not None and p.prev_price != p.price:
        up = p.price > p.prev_price
        if p.right == "C":
            return ("BULL" if up else "BEAR"), "SINGLE_LEG_TICK", "TICK_RULE"
        if p.right == "P":
            return ("BEAR" if up else "BULL"), "SINGLE_LEG_TICK", "TICK_RULE"
    return "UNKNOWN", "UNKNOWN", "SINGLE_LEG_UNCONFIRMED"


def _call_put_packages(legs: list[Print]) -> list[tuple[str, tuple[int, ...], str]]:
    """Same-side straddle/strangle vs opposite-side synthetic/risk-reversal."""
    if len(legs) != 2:
        return []
    a, b = legs
    if a.right == b.right or a.expiry != b.expiry or a.size != b.size:
        return []
    put_i = 0 if a.right == "P" else 1
    call_i = 1 - put_i
    same = [0, 0]
    same[put_i] = 1
    same[call_i] = 1
    opp = [0, 0]
    opp[put_i] = -1
    opp[call_i] = 1
    same_name = "STRADDLE_OR_SYNTHETIC" if a.strike == b.strike else "STRANGLE_OR_RISK_REVERSAL"
    opp_name = "SYNTHETIC" if a.strike == b.strike else "RISK_REVERSAL"
    return [(same_name, tuple(same), "NONE"), (opp_name, tuple(opp), "NONE")]


def _resolve_call_put_package(
    match: StructureMatch,
    legs: list[Print],
    gated,
    *,
    native_bid,
    native_ask,
    native_ts,
    trade_ts: int,
    quote_age_ms: float,
) -> tuple[StructureMatch, object, str]:
    """Pick straddle vs synthetic from causal package net quotes. Conflict stays UNKNOWN."""
    packages = _call_put_packages(legs)
    if not packages:
        ratios = match.signed_ratios if match.signed_ratios and len(match.signed_ratios) == len(legs) else tuple(1 for _ in legs)
        net = package_net_quote(
            ratios, [p.price for p in legs], gated,
            native_bid=native_bid, native_ask=native_ask, native_quote_ts_ns=native_ts,
            trade_ts_ns=trade_ts, max_age_ms=quote_age_ms,
        )
        aggressor = lambda_clue(net.lam) if net.reason == "OK" else "UNKNOWN"
        return match, net, aggressor

    hits: list[tuple[StructureMatch, object, str]] = []
    last_net = None
    for name, ratios, vol in packages:
        net = package_net_quote(
            ratios, [p.price for p in legs], gated,
            native_bid=native_bid, native_ask=native_ask, native_quote_ts_ns=native_ts,
            trade_ts_ns=trade_ts, max_age_ms=quote_age_ms,
        )
        last_net = net
        aggressor = lambda_clue(net.lam) if net.reason == "OK" else "UNKNOWN"
        if aggressor in {"BUY", "SELL"}:
            hits.append((StructureMatch(name, ratios, vol, confidence=0.7), net, aggressor))
    if len(hits) == 1:
        return hits[0]
    if len(hits) > 1:
        unk = StructureMatch("UNKNOWN", tuple(1 for _ in legs), "NONE", complete=False, notes="CALL_PUT_PACKAGE_CONFLICT", confidence=0.0)
        return unk, hits[0][1], "UNKNOWN"
    ratios = match.signed_ratios if match.signed_ratios and len(match.signed_ratios) == len(legs) else tuple(1 for _ in legs)
    net = last_net or package_net_quote(
        ratios, [p.price for p in legs], gated,
        native_bid=native_bid, native_ask=native_ask, native_quote_ts_ns=native_ts,
        trade_ts_ns=trade_ts, max_age_ms=quote_age_ms,
    )
    return match, net, "UNKNOWN"


def classify_group(
    group: PairGroup,
    *,
    quote_age_ms: float = QUOTE_AGE_MS,
    epsilon: float = EPSILON,
    classified_at: str | None = None,
) -> Classification:
    legs = _ordered_legs(group)
    stamp = classified_at or _now()
    available = stamp
    print_ids = tuple(p.print_id for p in legs)
    qtys = tuple(int(a.quantity) for a in group.allocations)
    gross = sum(p.notional for p in legs)
    spot = next((p.spot for p in legs if p.spot), None)

    def row(**kwargs) -> Classification:
        base = dict(
            classifier_version=CLASSIFIER_VERSION,
            group_id=group.group_id,
            structure_type="UNKNOWN",
            direction_label="UNKNOWN",
            direction_source="UNKNOWN",
            evidence_grade="U",
            direction_confidence=0.0,
            structure_confidence=0.0,
            volatility_label="NONE",
            greeks_source="NONE",
            quote_age_ms=None,
            net_delta=None,
            delta_lower=None,
            delta_upper=None,
            known_ratio=None,
            gross_premium=gross,
            net_debit_credit=None,
            dollar_delta=None,
            classified_at=stamp,
            available_at=available,
            reason_code=group.reason,
            print_ids=print_ids,
            allocated_quantities=qtys,
        )
        base.update(kwargs)
        return Classification(**base)

    if group.kind == "COMBO_LEG":
        return row(
            structure_type="COMBO_LEG_OTHERS_NOT_SEEN",
            reason_code="COMBO_LEG_OTHERS_NOT_SEEN",
            notes="Residual combo leg is not a standalone single-leg print",
        )
    if group.kind == "UNKNOWN":
        return row(structure_type="UNKNOWN", reason_code=group.reason or "PAIRING_UNKNOWN")

    if group.kind == "STANDALONE" and len(legs) == 1 and not legs[0].multi:
        p = legs[0]
        gated = gate_quote(p.ts_ns, p.bid, p.ask, p.quote_ts_ns, max_age_ms=quote_age_ms, trade_price=p.price)
        direction, source, reason = _single_leg_direction(p, gated.ok, gated.bid, gated.ask)
        delta, gsrc = _leg_delta(p)
        grade = "D" if direction != "UNKNOWN" else "U"
        signed = None
        if delta is not None and direction in {"BULL", "BEAR"}:
            buy = (direction == "BULL") == (p.right == "C")
            signed = signed_share_delta(p.size if buy else -p.size, p.multiplier, delta)
        return row(
            structure_type="STANDALONE_CALL" if p.right == "C" else "STANDALONE_PUT",
            direction_label=direction,
            direction_source=source,
            evidence_grade=grade,
            direction_confidence=0.35 if grade == "D" else 0.0,
            structure_confidence=0.9,
            greeks_source=gsrc,
            quote_age_ms=gated.quote_age_ms,
            net_delta=signed,
            delta_lower=signed,
            delta_upper=signed,
            known_ratio=1.0 if signed is not None else 0.0,
            dollar_delta=(signed * spot) if signed is not None and spot else None,
            reason_code=reason if direction == "UNKNOWN" else "STANDALONE",
        )

    match = match_structure(legs)
    if match.stock_tied or any(p.stock_leg or p.right == "S" for p in legs):
        # Unknown stock-leg direction/size must never default to NEUT.
        stock_unknown = any(
            (p.stock_leg or p.right == "S") and (p.native_side is None or not p.native_side_verified)
            for p in legs
        )
        if stock_unknown:
            return row(
                structure_type="STOCK_TIED",
                reason_code="UNKNOWN_STOCK_LEG",
                notes="Unknown stock-leg direction/size is not neutral",
            )

    gated = [
        gate_quote(p.ts_ns, p.bid, p.ask, p.quote_ts_ns, max_age_ms=quote_age_ms, trade_price=p.price)
        for p in legs
    ]
    native_bid = next((p.native_complex_bid for p in legs if p.native_complex_bid is not None), None)
    native_ask = next((p.native_complex_ask for p in legs if p.native_complex_ask is not None), None)
    native_ts = next((p.native_complex_quote_ts_ns for p in legs if p.native_complex_quote_ts_ns is not None), None)
    trade_ts = max(p.ts_ns for p in legs)
    match, net, aggressor = _resolve_call_put_package(
        match, legs, gated,
        native_bid=native_bid, native_ask=native_ask, native_ts=native_ts,
        trade_ts=trade_ts, quote_age_ms=quote_age_ms,
    )
    if match.structure_type == "UNKNOWN" and match.notes == "CALL_PUT_PACKAGE_CONFLICT":
        return row(
            structure_type="UNKNOWN",
            quote_age_ms=net.quote_age_ms,
            lambda_value=net.lam,
            quote_source=net.source,
            reason_code="COMPETING_CANDIDATES",
            notes="Call/put package quotes support more than one structure",
        )

    native_sides = [p.native_side for p in legs if p.native_side_verified and p.native_side]
    native_pkg = None
    if native_sides and len(native_sides) == len(legs):
        native_pkg = "VERIFIED_NATIVE_SIDE"

    if native_pkg and aggressor in {"BUY", "SELL"}:
        # Conflict between verified native package side and inferred net quote.
        native_buy = all(s.upper() in {"BUY", "ASK", "B"} for s in native_sides)
        native_sell = all(s.upper() in {"SELL", "BID", "S"} for s in native_sides)
        inferred_buy = aggressor == "BUY"
        if (native_buy and not inferred_buy) or (native_sell and inferred_buy) or not (native_buy or native_sell):
            return row(
                structure_type=match.structure_type,
                structure_confidence=match.confidence,
                quote_age_ms=net.quote_age_ms,
                lambda_value=net.lam,
                quote_source=net.source,
                reason_code="NATIVE_INFERRED_CONFLICT",
            )

    if aggressor == "UNKNOWN" and not native_pkg:
        match = refine_two_leg_vol(match, None)
        # Unique delta-neutral packages stay NEUT from structure. Verticals,
        # synthetics, and risk reversals still need a causal package quote.
        if match.complete and match.structure_type in {"BOX", "IRON_CONDOR", "IRON_BUTTERFLY"}:
            return row(
                structure_type=match.structure_type,
                direction_label="NEUT",
                direction_source="STRUCTURE_DELTA",
                evidence_grade="D",
                direction_confidence=0.35,
                structure_confidence=match.confidence,
                volatility_label="NONE",
                quote_age_ms=net.quote_age_ms,
                lambda_value=net.lam,
                quote_source=net.source,
                reason_code="STRUCTURE_NEUTRAL",
                financing_candidate=match.financing_candidate,
                notes="Verified delta-neutral structure; package aggressor quote absent",
            )
        return row(
            structure_type=match.structure_type,
            structure_confidence=match.confidence,
            volatility_label="NONE",
            quote_age_ms=net.quote_age_ms,
            lambda_value=net.lam,
            quote_source=net.source,
            reason_code=net.reason if net.reason != "OK" else "NET_QUOTE_UNCONFIRMED",
            financing_candidate=match.financing_candidate,
        )

    if match.structure_type == "SYNTHETIC":
        match = StructureMatch(
            "SYNTHETIC",
            match.signed_ratios,
            "NONE",
            confidence=match.confidence,
        )
    elif match.structure_type == "RISK_REVERSAL":
        match = StructureMatch(
            "RISK_REVERSAL",
            match.signed_ratios,
            "NONE",
            confidence=match.confidence,
        )
    else:
        match = refine_two_leg_vol(match, aggressor if aggressor in {"BUY", "SELL"} else None)
    signed, vol = apply_aggressor(match, aggressor if aggressor in {"BUY", "SELL"} else "BUY")
    if match.structure_type in {"SYNTHETIC", "RISK_REVERSAL"}:
        signed = match.signed_ratios if aggressor == "BUY" else tuple(-r for r in match.signed_ratios)
        vol = "NONE"
    if len(signed) != len(legs):
        signed = tuple(1 for _ in legs)

    deltas = []
    sources = []
    weights = []
    unknown = []
    signed_known = []
    for p, r in zip(legs, signed, strict=True):
        d, src = _leg_delta(p)
        sources.append(src)
        deltas.append(d)
        w = abs(float(r) * p.size * (1.0 if p.stock_leg or p.right == "S" else p.multiplier) * (abs(d) if d is not None else 1.0))
        weights.append(w)
        side_unknown = r == 0
        unknown.append(d is None or side_unknown)
        signed_known.append(None if d is None else signed_share_delta(r * p.size if not (p.stock_leg or p.right == "S") else r * p.size, 1.0 if p.stock_leg or p.right == "S" else p.multiplier, d))

    env = worst_case_envelope(signed_known, weights, unknown_mask=unknown, greek_uncertain=any(unknown))
    risk_label = decide_direction(env.delta_lower, env.delta_upper, env.gross_abs, epsilon=epsilon)

    # Structure vs risk: a 1:2 ratio with net negative delta cannot be labeled BULL from the long low strike.
    structure_bias = None
    if match.structure_type == "VERTICAL" and aggressor in {"BUY", "SELL"}:
        low, high = legs[0], legs[1]
        if low.right == high.right and low.right in {"C", "P"}:
            # Buy the lower strike and sell the higher strike is bullish for both calls and puts.
            structure_bias = "BULL" if aggressor == "BUY" else "BEAR"
    if match.structure_type in {"SYNTHETIC", "RISK_REVERSAL"} and aggressor in {"BUY", "SELL"}:
        # Reference package is buy call + sell put. BUY = BULL, SELL = BEAR.
        structure_bias = "BULL" if aggressor == "BUY" else "BEAR"
    if match.structure_type == "RATIO":
        structure_bias = None  # never hardcode ratio spreads
    missing_greeks = env.reason == "MISSING_DELTA" or any(unknown)
    if risk_label == "UNKNOWN" and structure_bias and missing_greeks and aggressor in {"BUY", "SELL"}:
        # Unique vertical / synthetic with a causal package aggressor; do not invent greeks.
        risk_label = structure_bias
        reason = "STRUCTURE_PACKAGE"
    elif (
        risk_label == "UNKNOWN"
        and missing_greeks
        and aggressor in {"BUY", "SELL"}
        and match.structure_type in {
            "BOX", "IRON_CONDOR", "IRON_BUTTERFLY", "BUTTERFLY",
            "LONG_STRADDLE", "SHORT_STRADDLE", "LONG_STRANGLE", "SHORT_STRANGLE",
        }
    ):
        risk_label = "NEUT"
        reason = "STRUCTURE_NEUTRAL"
    elif structure_bias and risk_label in {"BULL", "BEAR", "NEUT"} and structure_bias != risk_label:
        risk_label = "UNKNOWN"
        reason = "STRUCTURE_RISK_CONFLICT"
    else:
        reason = "OK" if risk_label != "UNKNOWN" else (env.reason if env.reason != "OK" else "ENVELOPE_STRADDLES_ZERO")

    net_debit = sum(r * p.price * p.size * p.multiplier for r, p in zip(signed, legs, strict=True))
    dollar = (env.net_delta * spot) if env.net_delta is not None and spot else None
    if native_pkg:
        grade, source = "A", "VERIFIED_NATIVE_SIDE"
    elif net.source == "COMPLEX_NET_QUOTE" and match.complete:
        grade, source = "B", "COMPLEX_NET_QUOTE"
    elif net.source == "SYNTHETIC_NET_QUOTE" and net.reason == "OK":
        grade, source = "C", "SYNTHETIC_NET_QUOTE"
    else:
        grade, source = "U", "UNKNOWN"
    if risk_label == "UNKNOWN":
        grade = "U" if grade != "A" else grade
    elif reason in {"STRUCTURE_PACKAGE", "STRUCTURE_NEUTRAL"} and grade == "U":
        grade = "C"

    gsrc = sources[0] if len(set(sources)) == 1 else "MIXED"
    return row(
        structure_type=match.structure_type,
        direction_label=risk_label,
        direction_source=source if risk_label != "UNKNOWN" else "UNKNOWN",
        evidence_grade=grade if risk_label != "UNKNOWN" else "U",
        direction_confidence=0.55 if grade == "C" and risk_label != "UNKNOWN" else (0.7 if grade in {"A", "B"} and risk_label != "UNKNOWN" else 0.0),
        structure_confidence=match.confidence,
        volatility_label=vol if vol in {"LONG_VOL", "SHORT_VOL", "NONE"} else "NONE",
        greeks_source=gsrc,
        quote_age_ms=net.quote_age_ms,
        net_delta=env.net_delta,
        delta_lower=env.delta_lower,
        delta_upper=env.delta_upper,
        known_ratio=env.known_ratio,
        net_debit_credit=net_debit,
        dollar_delta=dollar,
        reason_code=reason,
        financing_candidate=match.financing_candidate,
        lambda_value=net.lam,
        quote_source=net.source,
        notes=match.notes,
    )


def classify_tape(
    prints: list[Print],
    *,
    quote_age_ms: float = QUOTE_AGE_MS,
    epsilon: float = EPSILON,
    min_ticket_notional: float | None = None,
    classified_at: str | None = None,
) -> list[Classification]:
    groups = pair_prints(prints)
    if min_ticket_notional is not None:
        groups = filter_tickets_after_pairing(groups, min_ticket_notional)
    return [classify_group(g, quote_age_ms=quote_age_ms, epsilon=epsilon, classified_at=classified_at) for g in groups]


def classify_print(prints: list[Print], **kwargs) -> list[Classification]:
    return classify_tape(prints, **kwargs)
