"""Full-information trade-to-quote matching, Jurkatis (2022), SIP adaptation.

FI matches a print to the NBBO. It does not apply the paper's Step-5 tick
fallback: a tick sign is reported by the separate tick rule, and DPDC never
forces a label to raise coverage. Middle-of-spread hidden executions are MID.

Quote candidates are strictly earlier than the execution timestamp (DPIM causal
rule). A report-time quote is never substituted for an execution-time quote.
"""
from __future__ import annotations

from decimal import Decimal

from quant_lab.dpim_resolve import D, QuoteIndex, causal_quote_status, to_ns
from research.dpdc.algorithms import BUY, MID, SELL, UNKNOWN, clnv_bounds, valid_spread

# Post-trade quote used only to measure the displayed-size footprint, never as the prevailing quote.
FOOTPRINT_LOOKAHEAD_NS = 2_000_000_000


def _q_ns(q: dict) -> int | None:
    return to_ns(q.get("t", q.get("quote_ts")))


def _side_quote(q: dict, side: str):
    if side == "ask":
        return D(q.get("ap", q.get("ask"))), D(q.get("as", q.get("ask_size")))
    return D(q.get("bp", q.get("bid"))), D(q.get("bs", q.get("bid_size")))


def volume_change(price, size, next_price, next_size, *, side: str):
    """Jurkatis Δv. side is 'ask' or 'bid'. Returns Decimal or None if sizes missing."""
    if price is None or size is None or next_price is None or next_size is None:
        return None
    if side == "ask":
        if next_price == price:
            return size - next_size
        if price < next_price:
            return size
        return Decimal(-1)
    if next_price == price:
        return size - next_size
    if price > next_price:
        return size
    return Decimal(-1)


def _next_quote_after(quotes: list[dict], after_ns: int, *, not_after_ns: int) -> dict | None:
    best = None
    best_ns = None
    for q in quotes or []:
        ns = _q_ns(q)
        if ns is None or ns <= after_ns or ns > not_after_ns:
            continue
        if best_ns is None or ns < best_ns:
            best, best_ns = q, ns
    return best


def _candidates(quotes: list[dict], trade_ns: int) -> list[dict]:
    """Last quote cluster strictly before the trade, plus the quote just before that cluster."""
    prior = []
    for q in quotes or []:
        ns = _q_ns(q)
        if ns is None or ns >= trade_ns:
            continue
        prior.append((ns, q))
    if not prior:
        return []
    prior.sort(key=lambda x: x[0])
    t_star = prior[-1][0]
    cluster = [q for ns, q in prior if ns == t_star]
    before = [q for ns, q in prior if ns < t_star]
    if before:
        cluster = [before[-1]] + cluster
    return cluster


def _match_side(candidates: list[dict], quotes: list[dict], trade_ns: int, price, size, side: str):
    """First candidate whose price equals the trade and whose Δv equals trade size."""
    p, v = D(price), D(size)
    if p is None or v is None:
        return None
    horizon = int(trade_ns) + FOOTPRINT_LOOKAHEAD_NS
    for q in candidates:
        q_px, q_sz = _side_quote(q, side)
        qn = _q_ns(q)
        if q_px is None or qn is None or q_px != p:
            continue
        nxt = _next_quote_after(quotes, qn, not_after_ns=horizon)
        if nxt is None:
            continue
        n_px, n_sz = _side_quote(nxt, side)
        delta = volume_change(q_px, q_sz, n_px, n_sz, side=side)
        if delta is not None and delta == v:
            return {"quote": q, "quote_ns": qn, "side": side}
    return None


def fi_classify(*, price, size, trade_ns, quotes, bid, ask, quote_ts, quote_ok: bool) -> dict:
    """Return FI verdict and the matched quote metadata.

    Steps:
    1 candidate quotes strictly before execution
    2 unique price+volume match on ask or bid
    3 both sides match → earlier quote timestamp wins; equal timestamps → UNKNOWN
    4 no match → hidden-order spread rule (CLNV edges); middle → MID
    5 tick fallback is intentionally not applied
    """
    base = {
        "label": UNKNOWN,
        "reason": "fi_unclassified",
        "step": 0,
        "matched_quote_ns": None,
        "bid": bid,
        "ask": ask,
        "quote_ts": quote_ts,
    }
    if trade_ns is None:
        base["reason"] = "fi_missing_execution_time"
        return base
    if not quote_ok or not valid_spread(bid, ask):
        status = causal_quote_status(trade_ns, quote_ts, bid, ask)
        base["reason"] = "fi_" + (",".join(status["reasons"]) or "quote_unavailable")
        return base

    candidates = _candidates(quotes or [], int(trade_ns))
    ask_hit = _match_side(candidates, quotes or [], int(trade_ns), price, size, "ask")
    bid_hit = _match_side(candidates, quotes or [], int(trade_ns), price, size, "bid")

    if ask_hit and not bid_hit:
        base.update(label=BUY, reason="fi_unique_ask", step=2, matched_quote_ns=ask_hit["quote_ns"])
        return base
    if bid_hit and not ask_hit:
        base.update(label=SELL, reason="fi_unique_bid", step=2, matched_quote_ns=bid_hit["quote_ns"])
        return base
    if ask_hit and bid_hit:
        if ask_hit["quote_ns"] < bid_hit["quote_ns"]:
            base.update(label=BUY, reason="fi_earliest_ask", step=3, matched_quote_ns=ask_hit["quote_ns"])
            return base
        if bid_hit["quote_ns"] < ask_hit["quote_ns"]:
            base.update(label=SELL, reason="fi_earliest_bid", step=3, matched_quote_ns=bid_hit["quote_ns"])
            return base
        base.update(label=UNKNOWN, reason="fi_tied_match", step=3)
        return base

    # Step 4 hidden / no displayed footprint. Use the causal prevailing quote.
    p = D(price)
    bounds = clnv_bounds(bid, ask)
    b, a = D(bid), D(ask)
    if p is None or bounds is None or b is None or a is None:
        base["reason"] = "fi_hidden_invalid"
        return base
    sell_edge, buy_edge = bounds
    # Jurkatis Step 4: p > 0.7*ask + 0.3*bid → buy; p < 0.3*ask + 0.7*bid → sell.
    # The closed middle, including the midpoint, stays MID. No tick fallback.
    if a > b and p > buy_edge:
        base.update(label=BUY, reason="fi_hidden_near_ask", step=4)
        return base
    if a > b and p < sell_edge:
        base.update(label=SELL, reason="fi_hidden_near_bid", step=4)
        return base
    if b <= p <= a:
        base.update(label=MID, reason="fi_hidden_mid", step=4)
        return base
    base.update(label=UNKNOWN, reason="fi_outside_unmatched", step=4)
    return base


def prevailing_quote(quotes, trade_ns: int):
    """DPIM latest quote strictly before execution. Wrapper so callers do not reimplement matching."""
    if trade_ns is None:
        return None
    if isinstance(quotes, QuoteIndex):
        return quotes.latest_before(int(trade_ns))
    return QuoteIndex(quotes).latest_before(int(trade_ns))
