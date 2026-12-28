"""Unified strict causal gating for quotes, spot prices, and Greeks (shared by G02 & G03).

Zero-lookahead & exact-precision invariants enforced:
1. Exact nanosecond integer parsing (`parse_strict_int`): NEVER passes epoch-ns through IEEE 754
   `float` (which loses precision above 2^53 and would round `execution_ts + 1ns` down to `execution_ts`).
   Rejects NaN, Inf, booleans, non-integral decimals, and lossy large floats.
2. Quotes (`evaluate_causal_quote`):
   - Requires verified raw WebSocket NBBO source whitelist (`VERIFIED_RAW_WS_QUOTE_SOURCES`);
     NEVER defaults blank or unknown `quote_source` to `"raw_nbbo"` and preserves original source.
   - Blocks `rest_snapshot_fallback`, `ewma_fallback`, `post_trade_quote`, and upstream negative qualities.
   - Enforces exact `quote_ts <= execution_ts`, age <= `max_age_ms`, non-locked/non-crossed prices.
   - Explicitly separates `REALTIME_CAUSAL_VERIFIED` (both `quote_received_at` and `trade_received_at`
     present with `quote_received_at <= trade_received_at`) from `EVENT_TIME_ONLY_RECEPTION_UNVERIFIED`
     (reception timestamps missing).
3. Spot prices (`resolve_causal_spot` / `CausalSpotTimeline`):
   - ONLY accepts an independent explicit spot timestamp (`underlying_price_asof`, `spot_asof`,
     `spot_ts`, `underlying_ts`) with `spot_asof <= execution_ts` and non-fallback provenance.
   - NEVER substitutes `quote_ts` or `greeks_asof` for spot timestamp; NEVER uses EOD kline Close,
     un-timestamped `live/latest.csv`, or `option_tickets` full-day parity/latest fallback.
4. Greeks (`evaluate_causal_greeks`):
   - ONLY allows Greeks/IV with an explicit `greeks_asof <= execution_ts` and non-fallback provenance.
   - Missing `greeks_asof` is NEVER backfilled with `quote_ts`.
"""
from __future__ import annotations

import math
from bisect import bisect_right
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, localcontext
from typing import Any

from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT, QUOTE_AGE_MS
from quant_lab.ocim_v3.quotes import gate_quote

assert PRODUCTION_WEIGHT == 0.0

VERIFIED_RAW_WS_QUOTE_SOURCES = frozenset({
    "opra_ws",
    "raw_nbbo",
    "ws_nbbo",
    "opra_raw_ws",
    "live_ws_nbbo",
})

DISALLOWED_CAUSAL_QUOTE_SOURCES = frozenset({
    "rest_snapshot_fallback",
    "ewma_fallback",
    "post_trade_quote",
    "post_trade",
    "ewma",
})

DISALLOWED_CAUSAL_SPOT_SOURCES = frozenset({
    "rest_snapshot_fallback",
    "ewma_fallback",
    "post_trade_quote",
    "eod",
    "eod_kline",
    "kline_close",
    "live_latest",
    "latest_price_fallback",
    "option_ticket",
    "option_ticket_parity_median",
    "parity_median",
})

DISALLOWED_RECORDED_QUALITIES = frozenset({
    "FUTURE",
    "STALE",
    "CROSSED",
    "LOCKED",
    "MISSING",
    "EARLY_QUOTE_LATE_RECEIVE",
})

EXPLICIT_SPOT_ASOF_KEYS = (
    "underlying_price_asof",
    "underlying_price_ts",
    "spot_asof",
    "spot_asof_ns",
    "spot_ts",
    "underlying_ts",
)

_MAX_EXACT_FLOAT_INT = 1 << 53


def parse_strict_finite_float(val: Any) -> float | None:
    if val is None or val == "" or isinstance(val, bool):
        return None
    try:
        out = float(val)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def parse_strict_int(val: Any) -> int | None:
    """Exact integer / nanosecond timestamp parser without IEEE 754 float precision loss."""
    if val is None or val == "" or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, Decimal):
        if not val.is_finite():
            return None
        with localcontext() as ctx:
            ctx.prec = 50
            if val != val.to_integral_value():
                return None
            return int(val)
    if isinstance(val, float):
        if not math.isfinite(val) or not val.is_integer():
            return None
        if abs(val) >= _MAX_EXACT_FLOAT_INT:
            # Floats >= 2^53 cannot represent exact nanosecond epochs
            return None
        return int(val)
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        try:
            return int(s)
        except ValueError:
            pass
        try:
            with localcontext() as ctx:
                ctx.prec = 50
                d = Decimal(s)
                if not d.is_finite() or d != d.to_integral_value():
                    return None
                return int(d)
        except (InvalidOperation, ValueError):
            return None
    return None


@dataclass(frozen=True)
class CausalQuoteCheck:
    ok: bool
    bid: float | None
    ask: float | None
    quote_ts: int | None
    quote_age_ms: float | None
    reason: str
    quote_source: str
    causal_tier: str = "UNUSABLE"
    event_time_usable: bool = False
    realtime_causal_verified: bool = False
    diagnostic_rejected_quote: dict[str, Any] | None = None


def evaluate_causal_quote(
    rec: dict[str, Any],
    *,
    max_age_ms: float = QUOTE_AGE_MS,
    require_reception_ts: bool = False,
) -> CausalQuoteCheck:
    """Single source of truth for G02 & G03 strict causal quote gating."""
    ts_ns = parse_strict_int(rec.get("execution_ts"))
    bid = parse_strict_finite_float(rec.get("bid"))
    ask = parse_strict_finite_float(rec.get("ask"))
    q_ns = parse_strict_int(rec.get("quote_ts"))
    price = parse_strict_finite_float(rec.get("price"))
    raw_qsrc = str(rec.get("quote_source") or "").strip()
    preserved_qsrc = raw_qsrc if raw_qsrc else "unknown"
    recorded_q = str(rec.get("quote_quality") or "").strip().upper()

    def _diag() -> dict[str, Any] | None:
        if bid is None and ask is None and q_ns is None:
            return None
        return {
            "bid": bid,
            "ask": ask,
            "quote_ts": q_ns,
            "quote_source": preserved_qsrc,
            "recorded_quote_quality": recorded_q or None,
        }

    if ts_ns is None:
        return CausalQuoteCheck(
            False, None, None, None, None, "MISSING_EXECUTION_TS", preserved_qsrc,
            causal_tier="UNUSABLE", diagnostic_rejected_quote=_diag(),
        )

    # 1. Block known non-raw / fallback / post-trade sources before anything else.
    if raw_qsrc.lower() in DISALLOWED_CAUSAL_QUOTE_SOURCES:
        reason = "EWMA_FALLBACK_DISALLOWED" if "ewma" in raw_qsrc.lower() else "REST_FALLBACK_DISALLOWED"
        age = None if q_ns is None else (ts_ns - q_ns) / 1_000_000.0
        return CausalQuoteCheck(
            False, None, None, None, age, reason, preserved_qsrc,
            causal_tier="DISALLOWED_FALLBACK", diagnostic_rejected_quote=_diag(),
        )

    # 2. Exact-integer OCIM V3 quote gate (diagnoses FUTURE_QUOTE even at +1ns, STALE, LOCKED/CROSSED, MISSING).
    gated = gate_quote(ts_ns, bid, ask, q_ns, max_age_ms=max_age_ms, trade_price=price)
    if not gated.ok:
        return CausalQuoteCheck(
            False, None, None, None, gated.quote_age_ms, gated.reason, preserved_qsrc,
            causal_tier="UNUSABLE", diagnostic_rejected_quote=_diag(),
        )

    # 3. Early-quote late-receive causal reception gate: quote_received_at <= trade_received_at.
    q_recv = parse_strict_int(rec.get("quote_received_at"))
    t_recv = parse_strict_int(rec.get("trade_received_at"))
    if t_recv is None:
        t_recv = parse_strict_int(rec.get("received_at"))
    if q_recv is not None and t_recv is not None and q_recv > t_recv:
        return CausalQuoteCheck(
            False, None, None, None, gated.quote_age_ms, "EARLY_QUOTE_LATE_RECEIVE", preserved_qsrc,
            causal_tier="EARLY_QUOTE_LATE_RECEIVE", diagnostic_rejected_quote=_diag(),
        )

    # 4. Honor explicit upstream negative quality flags even if timestamps look valid.
    if recorded_q in DISALLOWED_RECORDED_QUALITIES:
        reason_map = {
            "FUTURE": "FUTURE_QUOTE",
            "STALE": "STALE_QUOTE",
            "CROSSED": "CROSSED_QUOTE",
            "LOCKED": "LOCKED_QUOTE",
            "MISSING": "MISSING_QUOTE",
            "EARLY_QUOTE_LATE_RECEIVE": "EARLY_QUOTE_LATE_RECEIVE",
        }
        return CausalQuoteCheck(
            False, None, None, None, gated.quote_age_ms, reason_map[recorded_q], preserved_qsrc,
            causal_tier="UPSTREAM_REJECTED", diagnostic_rejected_quote=_diag(),
        )

    # 5. Strict raw WS quote source whitelist: NEVER default blank/unknown source to "raw_nbbo".
    if raw_qsrc.lower() not in VERIFIED_RAW_WS_QUOTE_SOURCES:
        return CausalQuoteCheck(
            False, None, None, None, gated.quote_age_ms, "UNVERIFIED_QUOTE_SOURCE", preserved_qsrc,
            causal_tier="UNVERIFIED_SOURCE", diagnostic_rejected_quote=_diag(),
        )

    # 6. Distinguish full realtime causal verification vs event-time-only (missing reception timestamps).
    if q_recv is not None and t_recv is not None:
        return CausalQuoteCheck(
            True, gated.bid, gated.ask, gated.quote_ts_ns, gated.quote_age_ms,
            "OK", preserved_qsrc,
            causal_tier="REALTIME_CAUSAL_VERIFIED",
            event_time_usable=True,
            realtime_causal_verified=True,
            diagnostic_rejected_quote=None,
        )

    if require_reception_ts:
        return CausalQuoteCheck(
            False, None, None, None, gated.quote_age_ms,
            "MISSING_RECEPTION_TS", preserved_qsrc,
            causal_tier="EVENT_TIME_ONLY_RECEPTION_UNVERIFIED",
            event_time_usable=True,
            realtime_causal_verified=False,
            diagnostic_rejected_quote=_diag(),
        )

    return CausalQuoteCheck(
        True, gated.bid, gated.ask, gated.quote_ts_ns, gated.quote_age_ms,
        "OK_EVENT_TIME_ONLY", preserved_qsrc,
        causal_tier="EVENT_TIME_ONLY_RECEPTION_UNVERIFIED",
        event_time_usable=True,
        realtime_causal_verified=False,
        diagnostic_rejected_quote=None,
    )


@dataclass(frozen=True)
class CausalGreeksCheck:
    delta: float | None
    iv: float | None
    greeks_asof_ns: int | None
    greeks_source: str | None
    reason: str


def evaluate_causal_greeks(rec: dict[str, Any]) -> CausalGreeksCheck:
    """Only allow Greeks/IV with an explicit causal `greeks_asof <= execution_ts`.

    Never fabricates `greeks_asof` from `quote_ts`.
    """
    ts_ns = parse_strict_int(rec.get("execution_ts"))
    delta = parse_strict_finite_float(rec.get("delta"))
    iv = parse_strict_finite_float(rec.get("iv"))
    asof_ns = parse_strict_int(rec.get("greeks_asof"))
    if asof_ns is None:
        asof_ns = parse_strict_int(rec.get("greeks_asof_ns"))
    gsrc = str(rec.get("greeks_source") or "").strip()

    if delta is None and iv is None:
        return CausalGreeksCheck(None, None, None, None, "MISSING_GREEKS")
    if gsrc.lower() in DISALLOWED_CAUSAL_QUOTE_SOURCES:
        return CausalGreeksCheck(None, None, None, None, "GREEKS_REST_FALLBACK_DISALLOWED")
    if asof_ns is None:
        return CausalGreeksCheck(None, None, None, None, "MISSING_GREEKS_ASOF")
    if ts_ns is None or asof_ns > ts_ns:
        return CausalGreeksCheck(None, None, None, None, "POST_TRADE_GREEKS_REJECTED")
    return CausalGreeksCheck(delta, iv, asof_ns, gsrc or "RECORD_PIT_GREEKS", "OK")


class CausalSpotTimeline:
    """Strictly causal point-in-time underlying spot lookup (`obs_ts_ns <= execution_ts`).

    Must ONLY contain independent timestamped intraday underlying observations proven available
    at `obs_ts_ns`. NEVER ingest `option_tickets` full-day parity/latest fallback, same-day EOD
    daily bar closes, or un-timestamped live snapshots.
    """

    def __init__(self) -> None:
        self._series: dict[str, tuple[list[int], list[float], list[str]]] = {}
        self._raw: dict[str, list[tuple[int, float, str]]] = {}

    def add(self, underlying: str, ts_ns: int, spot: float, source: str) -> None:
        u = str(underlying or "").strip().upper()
        ts = parse_strict_int(ts_ns)
        px = parse_strict_finite_float(spot)
        if not u or ts is None or px is None or px <= 0:
            return
        src = str(source or "").strip()
        if src.lower() in DISALLOWED_CAUSAL_SPOT_SOURCES:
            return
        self._raw.setdefault(u, []).append((ts, px, src or "CAUSAL_SPOT_OBS"))
        self._series.pop(u, None)

    def _ensure(self, u: str) -> tuple[list[int], list[float], list[str]] | None:
        if u in self._series:
            return self._series[u]
        pts = self._raw.get(u)
        if not pts:
            return None
        pts_sorted = sorted(pts, key=lambda x: x[0])
        res = ([p[0] for p in pts_sorted], [p[1] for p in pts_sorted], [p[2] for p in pts_sorted])
        self._series[u] = res
        return res

    def lookup(self, underlying: str, execution_ts: int | None) -> tuple[float | None, str]:
        u = str(underlying or "").strip().upper()
        ts = parse_strict_int(execution_ts)
        if not u or ts is None:
            return None, "NO_CAUSAL_SPOT"
        ser = self._ensure(u)
        if not ser:
            return None, "NO_CAUSAL_SPOT"
        times, prices, sources = ser
        idx = bisect_right(times, ts) - 1
        if idx < 0:
            return None, "NO_CAUSAL_SPOT"
        return prices[idx], sources[idx]


def resolve_causal_spot(
    rec: dict[str, Any],
    timeline: CausalSpotTimeline | None = None,
) -> tuple[float | None, str]:
    """Resolve strictly causal underlying spot for a trade record.

    NEVER substitutes `quote_ts` or `greeks_asof` for an independent spot timestamp.
    """
    ts_ns = parse_strict_int(rec.get("execution_ts"))
    und = str(rec.get("underlying") or "").strip().upper()

    rec_spot = parse_strict_finite_float(rec.get("underlying_price"))
    if rec_spot is None:
        rec_spot = parse_strict_finite_float(rec.get("spot"))
    spot_src = str(rec.get("underlying_price_source") or rec.get("spot_source") or "").strip()

    if rec_spot is not None and rec_spot > 0 and spot_src.lower() not in DISALLOWED_CAUSAL_SPOT_SOURCES:
        spot_asof = None
        for k in EXPLICIT_SPOT_ASOF_KEYS:
            spot_asof = parse_strict_int(rec.get(k))
            if spot_asof is not None:
                break
        if spot_asof is not None and ts_ns is not None and spot_asof <= ts_ns:
            return rec_spot, spot_src or "RECORD_CAUSAL_SPOT"

    if timeline is not None and ts_ns is not None:
        val, src = timeline.lookup(und, ts_ns)
        if val is not None:
            return val, src

    return None, "MISSING_CAUSAL_SPOT"
