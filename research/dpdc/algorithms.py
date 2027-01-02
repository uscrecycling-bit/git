"""Independent trade-direction algorithms for DPDC V1.0.

Each function returns one of BUY, SELL, MID, SPECIAL, UNKNOWN plus a reason.
Tick fallbacks never invent a side when no prior distinct price exists, and
never assign a random sign. BVC is interval-only and lives in ``bvc.py``.

Formulas: shared/设计/SQRC-DPDC-V1.0-公式.md
"""
from __future__ import annotations

import math
from decimal import Decimal

from quant_lab.dpim_resolve import D, quote_position

BUY, SELL, MID, SPECIAL, UNKNOWN = "BUY", "SELL", "MID", "SPECIAL", "UNKNOWN"
DIRECTIONAL = frozenset({BUY, SELL})


def _dec(x) -> Decimal | None:
    return D(x)


def valid_spread(bid, ask) -> bool:
    b, a = _dec(bid), _dec(ask)
    return b is not None and a is not None and b > 0 and a > b


def midpoint(bid, ask) -> Decimal | None:
    if not valid_spread(bid, ask):
        return None
    return (_dec(bid) + _dec(ask)) / Decimal(2)


def clnv_bounds(bid, ask) -> tuple[Decimal, Decimal] | None:
    """Lower sell edge and upper buy edge. CLNV 30% / 40% / 30% of the spread."""
    if not valid_spread(bid, ask):
        return None
    b, a = _dec(bid), _dec(ask)
    # sell if bid <= P < 0.7*bid + 0.3*ask
    # buy  if 0.3*bid + 0.7*ask < P <= ask
    sell_edge = (Decimal("0.7") * b) + (Decimal("0.3") * a)
    buy_edge = (Decimal("0.3") * b) + (Decimal("0.7") * a)
    return sell_edge, buy_edge


def tick_rule(price, prev_price) -> tuple[str, str]:
    """Tick test. Zero-tick must already have been walked back by the caller.

    No prior distinct price → UNKNOWN. Never random.
    """
    p, prev = _dec(price), _dec(prev_price)
    if p is None or p <= 0:
        return UNKNOWN, "invalid_price"
    if prev is None or prev <= 0:
        return UNKNOWN, "no_prior_tick"
    if p > prev:
        return BUY, "uptick"
    if p < prev:
        return SELL, "downtick"
    return UNKNOWN, "zero_tick_unresolved"


def lee_ready(price, bid, ask, prev_price, *, quote_ok: bool) -> tuple[str, str]:
    """Lee-Ready (1991), contemporaneous causal quote.

    P > M → BUY; P < M → SELL; P = M → tick. Invalid quote → UNKNOWN
    (the tick rule is not used as a silent substitute when the quote is missing).
    """
    if not quote_ok or not valid_spread(bid, ask):
        return UNKNOWN, "lr_quote_unavailable"
    p, m = _dec(price), midpoint(bid, ask)
    if p is None or p <= 0 or m is None:
        return UNKNOWN, "invalid_price"
    if p > m:
        return BUY, "lr_above_mid"
    if p < m:
        return SELL, "lr_below_mid"
    side, reason = tick_rule(price, prev_price)
    if side in DIRECTIONAL:
        return side, "lr_mid_" + reason
    return UNKNOWN, "lr_mid_" + reason


def emo(price, bid, ask, prev_price, *, quote_ok: bool) -> tuple[str, str]:
    """Ellis-Michaely-O'Hara (2000).

    P = ask → BUY; P = bid → SELL; otherwise tick.
    """
    if not quote_ok or not valid_spread(bid, ask):
        return UNKNOWN, "emo_quote_unavailable"
    p, b, a = _dec(price), _dec(bid), _dec(ask)
    if p is None or p <= 0:
        return UNKNOWN, "invalid_price"
    if p == a:
        return BUY, "emo_at_ask"
    if p == b:
        return SELL, "emo_at_bid"
    side, reason = tick_rule(price, prev_price)
    if side in DIRECTIONAL:
        return side, "emo_tick_" + reason
    return UNKNOWN, "emo_tick_" + reason


def clnv(price, bid, ask, prev_price, *, quote_ok: bool) -> tuple[str, str]:
    """Chakrabarty-Li-Nguyen-Van Ness (2007).

    Buy if 0.3*bid + 0.7*ask < P <= ask.
    Sell if bid <= P < 0.7*bid + 0.3*ask.
    Otherwise tick, including the middle 40%, prints through the quote, and the midpoint.
    """
    if not quote_ok or not valid_spread(bid, ask):
        return UNKNOWN, "clnv_quote_unavailable"
    p = _dec(price)
    bounds = clnv_bounds(bid, ask)
    b, a = _dec(bid), _dec(ask)
    if p is None or p <= 0 or bounds is None:
        return UNKNOWN, "invalid_price"
    sell_edge, buy_edge = bounds
    if buy_edge < p <= a:
        return BUY, "clnv_near_ask"
    if b <= p < sell_edge:
        return SELL, "clnv_near_bid"
    side, reason = tick_rule(price, prev_price)
    if side in DIRECTIONAL:
        return side, "clnv_tick_" + reason
    return UNKNOWN, "clnv_tick_" + reason


def bjzz_fraction(price) -> Decimal | None:
    """Z = 100 * (P mod 0.01), the fraction of one cent. Domain [0, 1)."""
    p = _dec(price)
    if p is None or p <= 0:
        return None
    scaled = p * Decimal(100)
    whole = scaled.to_integral_value(rounding="ROUND_FLOOR")
    return scaled - whole


def bjzz(price, *, off_exchange: bool) -> tuple[str, str]:
    """Boehmer-Jones-Zhang-Zhang (2021) sub-penny retail rule.

    Valid only for off-exchange prints. Z in (0, 0.4) → SELL; Z in (0.6, 1) → BUY.
    Round pennies and [0.4, 0.6] are outside the valid range → UNKNOWN.
    """
    if not off_exchange:
        return UNKNOWN, "bjzz_not_off_exchange"
    z = bjzz_fraction(price)
    if z is None:
        return UNKNOWN, "invalid_price"
    if Decimal(0) < z < Decimal("0.4"):
        return SELL, "bjzz_subpenny_sell"
    if Decimal("0.6") < z < Decimal(1):
        return BUY, "bjzz_subpenny_buy"
    return UNKNOWN, "bjzz_out_of_range"


def normal_cdf(x: float) -> float:
    """Standard normal CDF via erf. No SciPy dependency."""
    return 0.5 * (1.0 + math.erf(float(x) / math.sqrt(2.0)))


def quote_rule_side(price, bid, ask) -> str:
    """Position helper reused from DPIM. Not a standalone classifier."""
    return quote_position(price, bid, ask)
