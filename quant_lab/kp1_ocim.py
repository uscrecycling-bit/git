"""Fast OCIM-01 row builder for KP1. Same fields as recording.build_record.

Avoids pandas on the hot path. Does not change direction rules or thresholds.
Observation only. PRODUCTION_WEIGHT stays 0.0.
"""
from __future__ import annotations

from datetime import datetime

from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT, QUOTE_AGE_MS
from quant_lab.ocim_v3.recording import (
    DEFAULT_MULTIPLIER,
    LATE_REPORT_NS,
    SCHEMA,
    condition_text,
    make_event_key,
    parse_condition_flags,
    parse_contract,
    quote_age_ms,
    quote_quality,
)
from quant_lab.kp1_io import ET

assert PRODUCTION_WEIGHT == 0.0

_CONTRACT_CACHE: dict[str, dict] = {}
_FLAG_CACHE: dict[str, dict] = {}
_SESSION_CACHE: dict[int, str] = {}
_EMPTY_FLAGS = parse_condition_flags(None)


def _finite(value):
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if out == out and out not in (float("inf"), float("-inf")) else None


def _int(value):
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _session_date(ns) -> str | None:
    if ns is None:
        return None
    try:
        sec = int(ns) // 1_000_000_000
    except (TypeError, ValueError):
        return None
    cached = _SESSION_CACHE.get(sec)
    if cached is not None:
        return cached
    try:
        day = datetime.fromtimestamp(sec, tz=ET).date().isoformat()
    except Exception:
        return None
    if len(_SESSION_CACHE) > 4096:
        _SESSION_CACHE.clear()
    _SESSION_CACHE[sec] = day
    return day


def _contract(symbol: str) -> dict:
    spec = _CONTRACT_CACHE.get(symbol)
    if spec is None:
        spec = parse_contract(symbol)
        if len(_CONTRACT_CACHE) > 20_000:
            _CONTRACT_CACHE.clear()
        _CONTRACT_CACHE[symbol] = spec
    return spec


def _flags(condition) -> dict:
    if condition in (None, ""):
        return _EMPTY_FLAGS
    key = condition if isinstance(condition, str) else str(condition)
    got = _FLAG_CACHE.get(key)
    if got is None:
        got = parse_condition_flags(condition)
        if len(_FLAG_CACHE) > 4096:
            _FLAG_CACHE.clear()
        _FLAG_CACHE[key] = got
    return got


def _quality_block_reason(quality: str) -> str | None:
    return {
        "MISSING": "MISSING_QUOTE",
        "FUTURE": "FUTURE_QUOTE",
        "STALE": "STALE_QUOTE",
        "CROSSED": "CROSSED_QUOTE",
        "LOCKED": "LOCKED_QUOTE",
    }.get(quality)


def build_ocim_row(
    *,
    source: str,
    symbol: str,
    price,
    size,
    execution_ts,
    received_at,
    condition=None,
    exchange=None,
    trade_id=None,
    bid=None,
    ask=None,
    bid_size=None,
    ask_size=None,
    quote_ts=None,
    occurrence_index: int = 0,
    sequence=None,
    quote_received_at=None,
    trade_received_at=None,
    display_min: float = 200_000.0,
) -> dict:
    spec = _contract(symbol)
    flags = _flags(condition)
    exec_ns = _int(execution_ts)
    recv_ns = _int(received_at)
    quality = quote_quality(
        exec_ns, bid, ask, quote_ts,
        quote_received_at=quote_received_at,
        trade_received_at=trade_received_at,
    )
    age = quote_age_ms(exec_ns, quote_ts)
    late_receive = (
        _int(quote_received_at) is not None
        and _int(trade_received_at) is not None
        and _int(quote_ts) is not None
        and exec_ns is not None
        and int(quote_ts) <= int(exec_ns)
        and int(quote_received_at) > int(trade_received_at)
    )
    session = _session_date(exec_ns)
    quote_session = _session_date(quote_ts)
    cross_day = bool(session and quote_session and session != quote_session)
    px, sz = _finite(price), _finite(size)
    prem = None
    if px is not None and sz is not None:
        shares = spec["multiplier"] if spec["multiplier"] is not None else DEFAULT_MULTIPLIER
        prem = abs(px * sz * float(shares))

    data_quality: list[str] = []
    if spec["adjusted"]:
        data_quality.append("NONSTANDARD_OCC")
    if exchange in (None, ""):
        data_quality.append("EXCHANGE_UNAVAILABLE")
    if trade_id in (None, ""):
        data_quality.append("TRADE_ID_UNAVAILABLE")
    data_quality.append("NATIVE_COMPLEX_ID_UNAVAILABLE")
    data_quality.append("REPORT_TS_UNAVAILABLE")
    if quality != "CAUSAL_OK":
        data_quality.append(f"QUOTE_{quality}")
    if late_receive:
        data_quality.append("EARLY_QUOTE_LATE_RECEIVE")
        quality = "MISSING"
    if cross_day:
        data_quality.append("QUOTE_TRADE_CROSS_DAY")
        if quality == "CAUSAL_OK":
            quality = "STALE"
    data_quality.extend(["IV_UNAVAILABLE", "GREEKS_UNAVAILABLE", "UNDERLYING_PRICE_UNAVAILABLE", "OI_UNAVAILABLE"])

    late = bool(flags["delayed"])
    if recv_ns is not None and exec_ns is not None and recv_ns - exec_ns > LATE_REPORT_NS:
        late = True
    block = _quality_block_reason(quality)
    if late_receive:
        block = "EARLY_QUOTE_LATE_RECEIVE"
    if flags["cancel"]:
        block = block or "CANCEL"
    raw_ok = quality == "CAUSAL_OK"
    post_trade_quote = None
    if quality == "FUTURE" and _int(quote_ts) is not None:
        post_trade_quote = {
            "bid": _finite(bid), "ask": _finite(ask), "quote_ts": _int(quote_ts),
            "bid_size": _int(bid_size), "ask_size": _int(ask_size),
        }
    ek = make_event_key(
        symbol, exec_ns, px, sz,
        exchange=exchange, source=source, sequence=sequence,
        occurrence=occurrence_index, trade_id=trade_id,
    )
    return {
        "schema": SCHEMA,
        "event_key": ek,
        "occurrence_index": int(occurrence_index),
        "sequence": None if sequence in (None, "") else sequence,
        "source": source,
        "underlying": spec["root"],
        "root": spec["root"],
        "expiry": spec["expiry"],
        "strike": spec["strike"],
        "right": spec["right"],
        "multiplier": spec["multiplier"],
        "exchange": None if exchange in (None, "") else str(exchange),
        "trade_id": None if trade_id in (None, "") else str(trade_id),
        "native_complex_id": None,
        "native_complex_id_available": False,
        "condition": condition_text(condition),
        "condition_flags": flags,
        "size": None if sz is None else (int(sz) if float(sz).is_integer() else sz),
        "price": px,
        "execution_ts": exec_ns,
        "report_ts": None,
        "received_at": recv_ns,
        "decision_time": recv_ns,
        "available_at": recv_ns,
        "record_status": "preliminary",
        "is_cancel": bool(flags["cancel"]),
        "is_correction": bool(flags["correction"]),
        "is_duplicate": False,
        "is_late_report": late,
        "quote_ts": _int(quote_ts) if raw_ok else None,
        "quote_received_at": _int(quote_received_at),
        "trade_received_at": _int(trade_received_at if trade_received_at is not None else recv_ns),
        "bid": _finite(bid) if raw_ok else None,
        "ask": _finite(ask) if raw_ok else None,
        "bid_size": _int(bid_size) if raw_ok else None,
        "ask_size": _int(ask_size) if raw_ok else None,
        "quote_age_ms": None if age is None else round(age, 3),
        "quote_quality": quality,
        "post_trade_quote": post_trade_quote,
        "ewma_quote": None,
        "settlement": None,
        "adjusted_deliverable": None,
        "session_date": session,
        "underlying_price": None,
        "iv": None,
        "delta": None,
        "gamma": None,
        "vega": None,
        "theta": None,
        "oi": None,
        "oi_asof": None,
        "oi_available_at": None,
        "structure_confidence": None,
        "aggressor_confidence": None,
        "position_confidence": None,
        "block_reason": block,
        "residual": None,
        "data_quality": list(dict.fromkeys(data_quality)),
        "symbol": symbol,
        "premium": prem,
        "below_display_threshold": bool(prem is not None and prem < float(display_min)),
        "production_weight": PRODUCTION_WEIGHT,
    }
