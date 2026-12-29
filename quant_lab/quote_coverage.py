"""Causal NBBO coverage for large option prints.

Observation only. PRODUCTION_WEIGHT stays 0.0. A trade counts as covered only
when a real bid/ask exists and quote_ts <= execution_ts. Post-trade snapshots
and quotes older than the OCIM age gate stay uncovered. Nothing is invented.
"""
from __future__ import annotations

from collections import defaultdict

from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT, QUOTE_AGE_MS

assert PRODUCTION_WEIGHT == 0.0

ALERT_PCT = 90.0
SCHEMA = "sqrc-quote-coverage-v1"


def _finite(value):
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if out == out and out not in (float("inf"), float("-inf")) else None


def quote_age_ms(trade_ns, quote_ns) -> float | None:
    if trade_ns is None or quote_ns is None:
        return None
    try:
        return (int(trade_ns) - int(quote_ns)) / 1_000_000.0
    except (TypeError, ValueError):
        return None


def is_causal_quote(trade_ns, bid, ask, quote_ns, *, max_age_ms: float | None = QUOTE_AGE_MS) -> bool:
    """True only for a usable pre-trade NBBO. Future or stale quotes are rejected."""
    b, a = _finite(bid), _finite(ask)
    if b is None or a is None or b <= 0 or a <= 0 or a < b:
        return False
    if trade_ns is None or quote_ns is None:
        return False
    try:
        t_ns, q_ns = int(trade_ns), int(quote_ns)
    except (TypeError, ValueError):
        return False
    if q_ns > t_ns:
        return False
    if max_age_ms is not None:
        age = (t_ns - q_ns) / 1_000_000.0
        if age > float(max_age_ms):
            return False
    return True


def snapshot_is_causal(trade_ns, snap: dict | None, *, max_age_ms: float | None = QUOTE_AGE_MS) -> bool:
    snap = snap if isinstance(snap, dict) else {}
    return is_causal_quote(
        trade_ns,
        snap.get("bid"),
        snap.get("ask"),
        snap.get("quote_ts", snap.get("quote_ns")),
        max_age_ms=max_age_ms,
    )


def _trade_fields(row: dict) -> tuple:
    symbol = row.get("symbol")
    trade_ns = row.get("execution_ts", row.get("ns", row.get("trade_ns")))
    bid = row.get("bid")
    ask = row.get("ask")
    quote_ns = row.get("quote_ts", row.get("quote_ns"))
    q = row.get("q")
    if (bid is None or ask is None or quote_ns is None) and isinstance(q, (list, tuple)):
        bid = q[0] if len(q) > 0 else bid
        ask = q[1] if len(q) > 1 else ask
        quote_ns = q[2] if len(q) > 2 else quote_ns
    ticker = row.get("ticker") or row.get("underlying") or ""
    premium = row.get("premium", row.get("money"))
    return symbol, trade_ns, bid, ask, quote_ns, str(ticker or ""), premium


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return float(ordered[mid])
    return (float(ordered[mid - 1]) + float(ordered[mid])) / 2.0


def coverage_from_rows(
    rows,
    *,
    day: str | None = None,
    max_age_ms: float | None = QUOTE_AGE_MS,
    large_only: bool = True,
    min_premium: float = 200_000.0,
    alert_pct: float = ALERT_PCT,
) -> dict:
    """Daily and per-ticker coverage of large prints that have a causal quote."""
    by_ticker: dict[str, dict] = {}
    ages: list[float] = []
    n = 0
    covered = 0
    for row in rows or ():
        if not isinstance(row, dict):
            continue
        symbol, trade_ns, bid, ask, quote_ns, ticker, premium = _trade_fields(row)
        if not symbol or trade_ns is None:
            continue
        if large_only:
            try:
                money = float(premium) if premium is not None else None
            except (TypeError, ValueError):
                money = None
            if money is not None and money < float(min_premium):
                continue
        n += 1
        bucket = by_ticker.setdefault(ticker or "?", {"ticker": ticker or "?", "n": 0, "covered": 0, "ages": []})
        bucket["n"] += 1
        if is_causal_quote(trade_ns, bid, ask, quote_ns, max_age_ms=max_age_ms):
            covered += 1
            bucket["covered"] += 1
            age = quote_age_ms(trade_ns, quote_ns)
            if age is not None:
                ages.append(age)
                bucket["ages"].append(age)
    tickers = []
    for ticker, bucket in sorted(by_ticker.items()):
        pct = round(100.0 * bucket["covered"] / bucket["n"], 2) if bucket["n"] else None
        tickers.append({
            "ticker": ticker,
            "n": bucket["n"],
            "covered": bucket["covered"],
            "pct": pct,
            "median_quote_age_ms": _median(bucket["ages"]),
            "alert": bool(pct is not None and pct < float(alert_pct)),
        })
    pct = round(100.0 * covered / n, 2) if n else None
    return {
        "schema": SCHEMA,
        "day": day,
        "n": n,
        "covered": covered,
        "pct": pct,
        "median_quote_age_ms": _median(ages),
        "max_age_ms": max_age_ms,
        "alert_pct": float(alert_pct),
        "alert": bool(pct is not None and pct < float(alert_pct)),
        "tickers": tickers,
        "production_weight": PRODUCTION_WEIGHT,
    }


def coverage_from_tape(tape, *, max_age_ms: float | None = QUOTE_AGE_MS) -> dict:
    rows = []
    ocim = getattr(tape, "ocim01", None)
    if ocim is not None:
        try:
            if hasattr(ocim, "large_records"):
                rows.extend(list(ocim.large_records()))
            else:
                rows.extend(list(ocim.values()))
        except Exception:
            pass
    options = getattr(tape, "options", None)
    if options is not None:
        try:
            display = list(options.all())
        except Exception:
            display = []
        if display:
            seen = {
                (r.get("symbol"), r.get("execution_ts", r.get("ns")), r.get("price"), r.get("size"))
                for r in rows
            }
            for row in display:
                key = (row.get("symbol"), row.get("ns"), row.get("price"), row.get("size"))
                if key not in seen:
                    rows.append(row)
    day = getattr(tape, "opt_day", None)
    return coverage_from_rows(rows, day=day, max_age_ms=max_age_ms)
