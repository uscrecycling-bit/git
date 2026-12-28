"""G02: Quote coverage, latency, leakage, and data-quality diagnostics.

Produces grouped quote coverage breakdowns by:
- Underlying ticker
- DTE bucket (0DTE, 1-7D, 8-30D, 31-60D, 61-180D, >180D)
- Moneyness bucket (Deep ITM >15%, ITM 5-15%, ATM ±5%, OTM 5-15%, Deep OTM >15%, Unknown Spot)
- Single-leg vs Multi-leg

Reuses `causality.py` (`evaluate_causal_quote`, `parse_strict_int`, `resolve_causal_spot`) so G02
and G03 share exact nanosecond precision, source whitelist, and reception-tier separation
(`REALTIME_CAUSAL_VERIFIED` vs `EVENT_TIME_ONLY_RECEPTION_UNVERIFIED` vs `UNVERIFIED_SOURCE`).
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import date
from typing import Any, Iterable

from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT, QUOTE_AGE_MS
from quant_lab.option_audit.causality import (
    CausalSpotTimeline,
    evaluate_causal_quote,
    parse_strict_int,
    resolve_causal_spot,
)

assert PRODUCTION_WEIGHT == 0.0

DTE_BUCKETS = ("0DTE", "1-7D", "8-30D", "31-60D", "61-180D", ">180D", "UNKNOWN")
MONEYNESS_BUCKETS = (
    "Deep ITM (>15%)",
    "ITM (5-15%)",
    "ATM (±5%)",
    "OTM (5-15%)",
    "Deep OTM (>15%)",
    "Unknown Spot",
)


def classify_dte(trade_day: str | None, expiry: str | None) -> tuple[int | None, str]:
    if not trade_day or not expiry:
        return None, "UNKNOWN"
    try:
        d0 = date.fromisoformat(str(trade_day)[:10])
        d1 = date.fromisoformat(str(expiry)[:10])
    except ValueError:
        return None, "UNKNOWN"
    dte = (d1 - d0).days
    if dte <= 0:
        return dte, "0DTE"
    if dte <= 7:
        return dte, "1-7D"
    if dte <= 30:
        return dte, "8-30D"
    if dte <= 60:
        return dte, "31-60D"
    if dte <= 180:
        return dte, "61-180D"
    return dte, ">180D"


def classify_moneyness(right: str | None, strike: float | None, spot: float | None) -> tuple[float | None, str]:
    """Signed moneyness: positive = ITM, negative = OTM, relative to spot."""
    if spot is None or strike is None or spot <= 0 or strike <= 0 or not right:
        return None, "Unknown Spot"
    r = str(right).upper()
    if r.startswith("C"):
        m = (spot - strike) / spot
    elif r.startswith("P"):
        m = (strike - spot) / spot
    else:
        return None, "Unknown Spot"
    if m > 0.15:
        return m, "Deep ITM (>15%)"
    if m > 0.05:
        return m, "ITM (5-15%)"
    if m >= -0.05:
        return m, "ATM (±5%)"
    if m >= -0.15:
        return m, "OTM (5-15%)"
    return m, "Deep OTM (>15%)"


def _percentile(sorted_vals: list[float], pct: float) -> float | None:
    if not sorted_vals:
        return None
    idx = min(len(sorted_vals) - 1, max(0, int(round((pct / 100.0) * (len(sorted_vals) - 1)))))
    return round(sorted_vals[idx], 2)


def _new_bucket() -> dict[str, Any]:
    return {
        "count": 0,
        "notional": 0.0,
        "has_bid_ask_count": 0,
        "has_bid_ask_notional": 0.0,
        "causal_ok_count": 0,
        "causal_ok_notional": 0.0,
        "realtime_causal_verified_count": 0,
        "event_time_only_count": 0,
        "unverified_source_count": 0,
        "future_quote_count": 0,
        "stale_quote_count": 0,
        "missing_quote_count": 0,
        "locked_crossed_count": 0,
        "missing_ts_count": 0,
    }


def _finalize_bucket(b: dict[str, Any]) -> dict[str, Any]:
    n = b["count"]
    notional = b["notional"]
    out = dict(b)
    out["notional"] = round(notional, 2)
    out["has_bid_ask_notional"] = round(b["has_bid_ask_notional"], 2)
    out["causal_ok_notional"] = round(b["causal_ok_notional"], 2)
    out["bid_ask_rate"] = round(b["has_bid_ask_count"] / n, 4) if n else None
    out["causal_ok_rate"] = round(b["causal_ok_count"] / n, 4) if n else None
    out["realtime_causal_verified_rate"] = round(b["realtime_causal_verified_count"] / n, 4) if n else None
    out["causal_notional_rate"] = round(b["causal_ok_notional"] / notional, 4) if notional > 0 else None
    return out


def audit_quote_coverage(
    records: Iterable[dict[str, Any]],
    *,
    day: str | None = None,
    spots: dict[str, float] | None = None,
    spot_timeline: CausalSpotTimeline | None = None,
    max_age_ms: float = QUOTE_AGE_MS,
) -> dict[str, Any]:
    """Compute comprehensive G02 quote coverage and anomaly diagnostics on normalized trade dicts."""
    spots = spots or {}
    overall = _new_bucket()
    by_ticker: dict[str, dict[str, Any]] = defaultdict(_new_bucket)
    by_dte: dict[str, dict[str, Any]] = defaultdict(_new_bucket)
    by_moneyness: dict[str, dict[str, Any]] = defaultdict(_new_bucket)
    by_leg_kind: dict[str, dict[str, Any]] = defaultdict(_new_bucket)

    reason_counts: Counter[str] = Counter()
    tier_counts: Counter[str] = Counter()
    quote_source_counts: Counter[str] = Counter()
    ages_ms: list[float] = []
    future_leak_examples: list[dict[str, Any]] = []
    early_late_receive = 0
    fallback_disallowed = 0
    unverified_source = 0
    small_multileg_count = 0
    legacy_key_counts: Counter[tuple] = Counter()

    for rec in records:
        und = str(rec.get("underlying") or "")
        sym = str(rec.get("symbol") or "")
        ts_ns = parse_strict_int(rec.get("execution_ts"))
        price = float(rec.get("price") or 0.0)
        size = parse_strict_int(rec.get("size")) or 0
        notional = float(rec.get("premium") if rec.get("premium") is not None else abs(price * size * 100.0))
        bid = rec.get("bid")
        ask = rec.get("ask")
        q_ns = parse_strict_int(rec.get("quote_ts"))
        multi = bool(rec.get("multi") or (rec.get("condition_flags") or {}).get("multi_leg") or (rec.get("condition_flags") or {}).get("stock_tied"))
        leg_kind = "multi_leg" if multi else "single_leg"
        if multi and rec.get("below_display_threshold"):
            small_multileg_count += 1

        if ts_ns is not None:
            legacy_key_counts[(sym, ts_ns // 1_000_000, round(price, 4), size)] += 1

        has_ba = bid is not None and ask is not None and float(bid) > 0 and float(ask) > 0
        q_check = evaluate_causal_quote(rec, max_age_ms=max_age_ms)
        causal_ok = q_check.ok
        reason = q_check.reason
        age = q_check.quote_age_ms

        quote_source_counts[q_check.quote_source] += 1
        tier_counts[q_check.causal_tier] += 1

        if reason == "EARLY_QUOTE_LATE_RECEIVE":
            early_late_receive += 1
        elif reason in {"REST_FALLBACK_DISALLOWED", "EWMA_FALLBACK_DISALLOWED"}:
            fallback_disallowed += 1
        elif reason == "UNVERIFIED_QUOTE_SOURCE":
            unverified_source += 1

        reason_counts[reason] += 1
        if age is not None:
            ages_ms.append(float(age))
        if reason == "FUTURE_QUOTE" and len(future_leak_examples) < 20:
            future_leak_examples.append({
                "symbol": sym,
                "underlying": und,
                "execution_ts": ts_ns,
                "quote_ts": q_ns,
                "delay_ms": round((q_ns - ts_ns) / 1_000_000.0, 6) if q_ns is not None and ts_ns is not None else None,
                "bid": bid,
                "ask": ask,
                "quote_source": q_check.quote_source,
            })

        t_day = day or rec.get("session_date")
        _, dte_b = classify_dte(t_day, rec.get("expiry"))
        spot, _spot_src = resolve_causal_spot(rec, spot_timeline)
        if spot is None:
            # Diagnostic-only fallback for G02 Moneyness bucketing display; never enters G03 direction/Delta
            spot = spots.get(und)
        _, mon_b = classify_moneyness(rec.get("right"), rec.get("strike"), spot)

        for bucket in (overall, by_ticker[und or "UNKNOWN"], by_dte[dte_b], by_moneyness[mon_b], by_leg_kind[leg_kind]):
            bucket["count"] += 1
            bucket["notional"] += notional
            if has_ba:
                bucket["has_bid_ask_count"] += 1
                bucket["has_bid_ask_notional"] += notional
            if causal_ok:
                bucket["causal_ok_count"] += 1
                bucket["causal_ok_notional"] += notional
            if q_check.realtime_causal_verified:
                bucket["realtime_causal_verified_count"] += 1
            elif q_check.causal_tier == "EVENT_TIME_ONLY_RECEPTION_UNVERIFIED":
                bucket["event_time_only_count"] += 1
            if reason == "UNVERIFIED_QUOTE_SOURCE":
                bucket["unverified_source_count"] += 1
            if reason == "FUTURE_QUOTE":
                bucket["future_quote_count"] += 1
            elif reason == "STALE_QUOTE":
                bucket["stale_quote_count"] += 1
            elif reason in {"LOCKED_QUOTE", "CROSSED_QUOTE"}:
                bucket["locked_crossed_count"] += 1
            elif reason == "MISSING_QUOTE_TS":
                bucket["missing_ts_count"] += 1
            elif not causal_ok:
                bucket["missing_quote_count"] += 1

    ages_sorted = sorted(ages_ms)
    positive_ages = [a for a in ages_sorted if a >= 0]
    collisions = sum(v - 1 for v in legacy_key_counts.values() if v > 1)
    collision_groups = sum(1 for v in legacy_key_counts.values() if v > 1)

    return {
        "production_weight": PRODUCTION_WEIGHT,
        "max_age_ms_gate": max_age_ms,
        "overall": _finalize_bucket(overall),
        "by_ticker": {k: _finalize_bucket(v) for k, v in sorted(by_ticker.items(), key=lambda kv: -kv[1]["notional"])},
        "by_dte": {k: _finalize_bucket(by_dte[k]) for k in DTE_BUCKETS if k in by_dte},
        "by_moneyness": {k: _finalize_bucket(by_moneyness[k]) for k in MONEYNESS_BUCKETS if k in by_moneyness},
        "by_leg_kind": {k: _finalize_bucket(v) for k, v in sorted(by_leg_kind.items())},
        "quote_reasons": dict(reason_counts.most_common()),
        "causal_tiers": dict(tier_counts.most_common()),
        "quote_sources": dict(quote_source_counts.most_common()),
        "latency_ms": {
            "count": len(ages_sorted),
            "p50_all": _percentile(ages_sorted, 50),
            "p90_all": _percentile(ages_sorted, 90),
            "p99_all": _percentile(ages_sorted, 99),
            "p50_causal_nonneg": _percentile(positive_ages, 50),
            "p90_causal_nonneg": _percentile(positive_ages, 90),
            "min": round(ages_sorted[0], 6) if ages_sorted else None,
            "max": round(ages_sorted[-1], 6) if ages_sorted else None,
        },
        "anomalies": {
            "post_trade_quote_leak_count": overall["future_quote_count"],
            "early_quote_late_receive_count": early_late_receive,
            "fallback_quote_disallowed_count": fallback_disallowed,
            "unverified_quote_source_count": unverified_source,
            "legacy_ms_key_collision_extra_rows": collisions,
            "legacy_ms_key_collision_groups": collision_groups,
            "small_multileg_below_threshold_count": small_multileg_count,
            "future_leak_examples": future_leak_examples,
        },
    }
