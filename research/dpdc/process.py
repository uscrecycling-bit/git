"""Print cleaning, execution-time resolution, and causal NBBO matching.

Reuses DPIM condition parsing, void updates, delayed codes, quote index and
causal quote checks. Does not fetch or store raw ticks.
"""
from __future__ import annotations

from quant_lab.dpim_resolve import (
    DELAYED_CODES,
    SHADOW_MAX_AGE_MS,
    VOID_UPDATES,
    QuoteIndex,
    causal_quote_status,
    condition_codes,
    conservative_condition,
    delayed_only_condition,
    nearest_distinct_prior_trade,
    session_of,
    to_ns,
)

OFF_EXCHANGE = "D"


def _truthy(value) -> bool:
    if value in (True, 1, "1", "是", "true", "TRUE", "yes"):
        return True
    return False


def execution_time(row: dict) -> dict:
    """Resolve the timestamp used for quote matching.

    Prefer an explicit execution timestamp. If the only clock is a report time,
    or a late/out-of-sequence print has no execution time, matching is refused.
    """
    basis = str(row.get("trade_time_basis") or "").strip().lower()
    report_only = bool(row.get("report_only")) or basis == "report"
    exec_ns = row.get("execution_ns")
    if exec_ns is None and not report_only:
        exec_ns = row.get("ns")
        if exec_ns is None:
            exec_ns = to_ns(row.get("execution_ts") or row.get("t") or row.get("at"))
    report_ns = row.get("report_ns")
    if report_ns is None:
        report_ns = to_ns(row.get("report_ts"))
    codes = condition_codes(row.get("conditions") or row.get("c") or row.get("codes"))
    delayed = bool(row.get("delayed") or row.get("is_delayed") or any(c in DELAYED_CODES for c in codes))
    if report_only or exec_ns is None:
        return {
            "execution_ns": None,
            "report_ns": None if report_ns is None else int(report_ns),
            "time_basis": "report" if report_only or basis == "report" else "unknown",
            "delayed": delayed,
            "match_allowed": False,
            "reason": "execution_time_unknown",
        }
    # A delayed print may be classified only when the execution clock is known
    # and is not merely the report clock copied across.
    if delayed and report_ns is not None and int(report_ns) == int(exec_ns) and basis != "execution":
        return {
            "execution_ns": None,
            "report_ns": int(report_ns),
            "time_basis": "report",
            "delayed": True,
            "match_allowed": False,
            "reason": "late_report_execution_unknown",
        }
    return {
        "execution_ns": int(exec_ns),
        "report_ns": None if report_ns is None else int(report_ns),
        "time_basis": "execution",
        "delayed": delayed,
        "match_allowed": True,
        "reason": "",
    }


def special_reason(row: dict) -> str | None:
    update = str(row.get("u") or row.get("update") or "").strip().lower()
    if _truthy(row.get("void")) or update in VOID_UPDATES:
        return "cancel_correct"
    if _truthy(row.get("duplicate")):
        return "duplicate"
    codes = condition_codes(row.get("conditions") or row.get("c") or row.get("codes"))
    if not conservative_condition(codes) and not delayed_only_condition(codes):
        return "special_condition"
    return None


def mark_duplicates(rows: list[dict]) -> list[dict]:
    """Mark later copies of the same trade id, or the same symbol/time/price/size/exchange."""
    seen_id = set()
    seen_key = set()
    out = []
    for row in rows:
        item = dict(row)
        tid = item.get("trade_id") or item.get("i") or item.get("id")
        key = (
            str(item.get("symbol") or item.get("ticker") or "").upper(),
            item.get("execution_ns") or item.get("ns"),
            str(item.get("price")),
            str(item.get("size")),
            str(item.get("exchange") or item.get("x") or ""),
        )
        dup = False
        if tid not in (None, ""):
            if tid in seen_id:
                dup = True
            else:
                seen_id.add(tid)
        elif key[1] is not None:
            if key in seen_key:
                dup = True
            else:
                seen_key.add(key)
        if dup:
            item["duplicate"] = True
        out.append(item)
    return out


def match_execution_quote(quotes, execution_ns: int | None, *, max_age_ms: float = SHADOW_MAX_AGE_MS) -> dict:
    """NBBO strictly before execution time. Never uses a report-time quote."""
    empty = {"bid": None, "ask": None, "quote_ts": None, "quote_ok": False,
             "quote_age_ms": None, "reasons": ["missing_quote"], "quote": None}
    if execution_ns is None:
        empty["reasons"] = ["execution_time_unknown"]
        return empty
    index = quotes if isinstance(quotes, QuoteIndex) else QuoteIndex(quotes)
    picked = index.latest_before(int(execution_ns))
    if picked is None:
        return empty
    bid = picked.get("bp", picked.get("bid"))
    ask = picked.get("ap", picked.get("ask"))
    quote_ts = picked.get("t", picked.get("quote_ts"))
    status = causal_quote_status(int(execution_ns), quote_ts, bid, ask, max_age_ms=max_age_ms)
    return {
        "bid": bid,
        "ask": ask,
        "quote_ts": quote_ts,
        "quote_ok": bool(status["ok"]),
        "quote_age_ms": status["age_ms"],
        "reasons": list(status["reasons"]),
        "quote": picked,
        "bid_size": picked.get("bs", picked.get("bid_size")),
        "ask_size": picked.get("as", picked.get("ask_size")),
    }


def prior_tick(trades: list[dict], execution_ns: int | None, price) -> dict:
    if execution_ns is None:
        return {"prev": None, "reason": "execution_time_unknown"}
    # Tick reference uses the same symbol's earlier ordinary prints. Session gate
    # stays with DPIM: regular session only.
    sess = session_of(int(execution_ns))
    return nearest_distinct_prior_trade(trades, int(execution_ns), price, session=sess)


def is_off_exchange(row: dict) -> bool:
    ex = str(row.get("exchange") or row.get("x") or "").strip().upper()
    return ex == OFF_EXCHANGE or bool(row.get("off_exchange"))
