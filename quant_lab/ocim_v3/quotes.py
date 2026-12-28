"""Strictly causal pre-trade quote lookup and quality gating."""
from __future__ import annotations

from collections.abc import Iterable, Sequence

from quant_lab.ocim_v3.constants import QUOTE_AGE_MS
from quant_lab.ocim_v3.types import GatedQuote, Quote


def _finite(x) -> bool:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return False
    return v == v and v not in (float("inf"), float("-inf"))


def quote_age_ms(trade_ts_ns: int, quote_ts_ns: int | None) -> float | None:
    if quote_ts_ns is None:
        return None
    return (int(trade_ts_ns) - int(quote_ts_ns)) / 1_000_000.0


def gate_quote(
    trade_ts_ns: int,
    bid,
    ask,
    quote_ts_ns: int | None,
    *,
    max_age_ms: float = QUOTE_AGE_MS,
    source: str = "leg",
    trade_price: float | None = None,
    max_outside: float = 0.5,
) -> GatedQuote:
    """Reject missing, future, stale, locked/crossed, or abnormal quotes."""
    if bid is None or ask is None or not _finite(bid) or not _finite(ask):
        return GatedQuote(False, None, None, quote_ts_ns, None, "MISSING_QUOTE", source)
    bid_f, ask_f = float(bid), float(ask)
    age = quote_age_ms(trade_ts_ns, quote_ts_ns)
    if quote_ts_ns is None:
        return GatedQuote(False, bid_f, ask_f, None, None, "MISSING_QUOTE_TS", source)
    if int(quote_ts_ns) > int(trade_ts_ns):
        return GatedQuote(False, bid_f, ask_f, int(quote_ts_ns), age, "FUTURE_QUOTE", source)
    if age is None or age > float(max_age_ms):
        return GatedQuote(False, bid_f, ask_f, int(quote_ts_ns), age, "STALE_QUOTE", source)
    if bid_f <= 0 or ask_f <= 0:
        return GatedQuote(False, bid_f, ask_f, int(quote_ts_ns), age, "NONPOSITIVE_QUOTE", source)
    if bid_f >= ask_f:
        reason = "LOCKED_QUOTE" if bid_f == ask_f else "CROSSED_QUOTE"
        return GatedQuote(False, bid_f, ask_f, int(quote_ts_ns), age, reason, source)
    if trade_price is not None and _finite(trade_price):
        width = ask_f - bid_f
        pos = (float(trade_price) - bid_f) / width
        if pos < -max_outside or pos > 1.0 + max_outside:
            return GatedQuote(False, bid_f, ask_f, int(quote_ts_ns), age, "ABNORMAL_QUOTE", source)
    return GatedQuote(True, bid_f, ask_f, int(quote_ts_ns), age, "OK", source)


def causal_quote(
    trade_ts_ns: int,
    history: Sequence[Quote] | Iterable[Quote],
    *,
    max_age_ms: float = QUOTE_AGE_MS,
) -> GatedQuote:
    """Latest quote with quote_ts <= trade_ts. Never falls forward to a later quote."""
    chosen: Quote | None = None
    for q in history:
        if q.quote_ts_ns is None:
            continue
        if int(q.quote_ts_ns) > int(trade_ts_ns):
            continue
        if chosen is None or int(q.quote_ts_ns) >= int(chosen.quote_ts_ns or 0):
            chosen = q
    if chosen is None:
        return GatedQuote(False, None, None, None, None, "MISSING_QUOTE", "none")
    return gate_quote(
        trade_ts_ns,
        chosen.bid,
        chosen.ask,
        chosen.quote_ts_ns,
        max_age_ms=max_age_ms,
        source=chosen.source,
    )


def causal_live_tape_quote(
    trade_ts_ns: int,
    recorded: list | None,
    history: Sequence[tuple],
    *,
    prior_record_ns: int,
) -> list | None:
    """Causal replacement for live_tape.Tape.quote after-fallback.

    history items are (quote_row, recorded_at_ns) as stored by Tape.snap.
    quote_row is [bid, ask, quote_ns]. Future quotes are skipped, never used.
    """
    if recorded:
        rec_ns = int(recorded[2]) if len(recorded) > 2 and recorded[2] is not None else None
        if rec_ns is not None and rec_ns <= int(trade_ts_ns):
            return list(recorded)
    prior = None
    for row, got in reversed(list(history)):
        q_ns = int(row[2]) if len(row) > 2 and row[2] is not None else None
        if q_ns is None or q_ns > int(trade_ts_ns):
            continue
        prior = list(row) if got >= int(trade_ts_ns) - int(prior_record_ns) else None
        break
    return prior
