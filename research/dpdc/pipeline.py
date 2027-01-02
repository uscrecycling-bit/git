"""End-to-end DPDC classification on in-memory prints and quotes.

Raw ticks stay in memory. Callers that persist results must write aggregates only.
"""
from __future__ import annotations

from quant_lab.dpim_resolve import D, QuoteIndex, condition_codes, session_of
from research.dpdc import ALGORITHM_VERSION, PRODUCTION_WEIGHT
from research.dpdc.bvc import bars_from_prints, classify_bars
from research.dpdc.fusion import fuse_print
from research.dpdc.process import (
    execution_time,
    is_off_exchange,
    mark_duplicates,
    match_execution_quote,
    prior_tick,
    special_reason,
)

WATCHLIST = (
    "QQQ", "SPY", "IWM", "TSLA", "SPCX", "SPX", "MU", "GOOGL",
    "NVDA", "AVGO", "VST", "SMH", "AMZN", "AMD", "META",
)


def _money(price, size) -> float:
    p, s = D(price), D(size)
    if p is None or s is None:
        return 0.0
    return float(p * s)


def classify_tape(prints: list[dict], quotes_by_symbol: dict, trades_by_symbol: dict | None = None) -> dict:
    """Return per-print research rows plus BVC interval shares.

    ``quotes_by_symbol`` and ``trades_by_symbol`` are SIP-like dict lists.
    Prints that are not exchange D are left out of the dark-pool sample.
    """
    trades_by_symbol = trades_by_symbol or {}
    prepared = mark_duplicates(list(prints))
    indexes = {sym: QuoteIndex(qs) for sym, qs in quotes_by_symbol.items()}
    rows = []
    skipped_on_exchange = 0
    for raw in prepared:
        symbol = str(raw.get("symbol") or raw.get("ticker") or "").upper()
        if not is_off_exchange(raw):
            skipped_on_exchange += 1
            continue
        clock = execution_time(raw)
        special = special_reason(raw)
        price, size = raw.get("price", raw.get("p")), raw.get("size", raw.get("s"))
        gate = None
        gate_reason = ""
        if special:
            gate, gate_reason = "SPECIAL", special
        elif not clock["match_allowed"]:
            gate, gate_reason = "UNKNOWN", clock["reason"]
        elif session_of(clock["execution_ns"], raw.get("when")) != "regular":
            gate, gate_reason = "UNKNOWN", "outside_regular_session"

        quote = match_execution_quote(indexes.get(symbol), clock["execution_ns"])
        tick = prior_tick(trades_by_symbol.get(symbol) or [], clock["execution_ns"], price)
        ctx = {
            "price": price,
            "size": size,
            "execution_ns": clock["execution_ns"],
            "bid": quote["bid"],
            "ask": quote["ask"],
            "quote_ts": quote["quote_ts"],
            "quote_ok": quote["quote_ok"] and gate is None,
            "prev_price": tick.get("prev"),
            "off_exchange": True,
            "quotes": quotes_by_symbol.get(symbol) or [],
            "gate": gate,
            "gate_reason": gate_reason,
        }
        # If the quote itself is bad, fusion still sees quote_ok False and will not
        # match. Special/unknown gates short-circuit before algorithms vote.
        if gate is None and not quote["quote_ok"]:
            ctx["quote_ok"] = False
        fused = fuse_print(ctx)
        evidence = fused["evidence"]
        row = {
            "symbol": symbol,
            "execution_ns": clock["execution_ns"],
            "report_ns": clock["report_ns"],
            "time_basis": clock["time_basis"],
            "delayed": clock["delayed"],
            "price": None if D(price) is None else float(D(price)),
            "size": None if D(size) is None else float(D(size)),
            "money": _money(price, size),
            "exchange": "D",
            "conditions": condition_codes(raw.get("conditions") or raw.get("c")),
            "bid": None if D(quote["bid"]) is None else float(D(quote["bid"])),
            "ask": None if D(quote["ask"]) is None else float(D(quote["ask"])),
            "quote_age_ms": quote["quote_age_ms"],
            "quote_ok": bool(quote["quote_ok"]),
            "quote_reasons": quote["reasons"],
            "prev_price": None if tick.get("prev") is None else float(tick["prev"]),
            "fusion": fused["fusion"],
            "fusion_reason": fused["reason"],
            "grade": fused["grade"],
            "fi_step": fused["fi"].get("step"),
            "weight": PRODUCTION_WEIGHT,
            "version": ALGORITHM_VERSION,
        }
        for name in ("lee_ready", "tick", "emo", "clnv", "fi", "bjzz"):
            if name in evidence:
                row[name] = evidence[name]["label"]
                row[name + "_reason"] = evidence[name]["reason"]
            else:
                row[name] = fused["fusion"]
                row[name + "_reason"] = fused["reason"]
        # BVC is intentionally absent from the per-print label set.
        row["bvc"] = None
        rows.append(row)

    # BVC uses prints that have an execution time, including those later labeled
    # MID/UNKNOWN, because the interval share is a money aggregate, not a label.
    bvc_source = [r for r in rows if r.get("execution_ns") is not None and r.get("price")]
    by_sym: dict[str, list] = {}
    for r in bvc_source:
        by_sym.setdefault(r["symbol"], []).append(r)
    bvc = {}
    for sym, items in by_sym.items():
        bvc[sym] = classify_bars(bars_from_prints(items))
    return {
        "rows": rows,
        "bvc": bvc,
        "skipped_on_exchange": skipped_on_exchange,
        "weight": PRODUCTION_WEIGHT,
        "version": ALGORITHM_VERSION,
    }
