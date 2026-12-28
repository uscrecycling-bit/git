"""Signed complex net-quote math (M03)."""
from __future__ import annotations

from collections.abc import Sequence

from quant_lab.ocim_v3.constants import LAMBDA_BUY, LAMBDA_SELL
from quant_lab.ocim_v3.quotes import gate_quote
from quant_lab.ocim_v3.types import GatedQuote, NetQuote


def complex_net_quote(
    ratios: Sequence[float],
    prices: Sequence[float],
    bids: Sequence[float],
    asks: Sequence[float],
) -> tuple[float, float, float, float | None]:
    """P, B, A, lambda for signed ratios. Credit packages may have negative P/B/A."""
    if not (len(ratios) == len(prices) == len(bids) == len(asks)):
        raise ValueError("ratio/price/bid/ask lengths must match")
    p = b = a = 0.0
    for r, px, bid, ask in zip(ratios, prices, bids, asks, strict=True):
        r, px, bid, ask = float(r), float(px), float(bid), float(ask)
        p += r * px
        if r > 0:
            b += r * bid
            a += r * ask
        elif r < 0:
            b += r * ask
            a += r * bid
    width = a - b
    lam = None if abs(width) < 1e-12 else (p - b) / width
    return p, b, a, lam


def sign_flip(p: float, b: float, a: float, lam: float | None) -> tuple[float, float, float, float | None]:
    flipped = None if lam is None else 1.0 - lam
    return -p, -a, -b, flipped


def lambda_clue(lam: float | None) -> str:
    """Uncalibrated aggressor clue. Not a calibrated probability."""
    if lam is None:
        return "UNKNOWN"
    if lam >= LAMBDA_BUY:
        return "BUY"
    if lam <= LAMBDA_SELL:
        return "SELL"
    return "UNKNOWN"


def package_net_quote(
    ratios: Sequence[float],
    prices: Sequence[float],
    gated: Sequence[GatedQuote],
    *,
    native_bid: float | None = None,
    native_ask: float | None = None,
    native_quote_ts_ns: int | None = None,
    trade_ts_ns: int | None = None,
    max_age_ms: float = 1500,
) -> NetQuote:
    if trade_ts_ns is not None and native_bid is not None and native_ask is not None:
        native = gate_quote(
            trade_ts_ns,
            native_bid,
            native_ask,
            native_quote_ts_ns,
            max_age_ms=max_age_ms,
            source="native_complex",
        )
        if native.ok:
            p = sum(float(r) * float(px) for r, px in zip(ratios, prices, strict=True))
            b, a = float(native.bid), float(native.ask)
            if b > a:
                b, a = a, b
            width = a - b
            lam = None if abs(width) < 1e-12 else (p - b) / width
            return NetQuote(p, b, a, lam, "COMPLEX_NET_QUOTE", "OK", native.quote_age_ms)

    if any(not q.ok for q in gated):
        reason = next((q.reason for q in gated if not q.ok), "QUOTE_GATED")
        age = next((q.quote_age_ms for q in gated if q.quote_age_ms is not None), None)
        return NetQuote(0.0, 0.0, 0.0, None, "SYNTHETIC_NET_QUOTE", reason, age)

    bids = [float(q.bid) for q in gated]
    asks = [float(q.ask) for q in gated]
    p, b, a, lam = complex_net_quote(ratios, prices, bids, asks)
    ages = [q.quote_age_ms for q in gated if q.quote_age_ms is not None]
    age = max(ages) if ages else None
    if lam is None:
        return NetQuote(p, b, a, None, "SYNTHETIC_NET_QUOTE", "ZERO_WIDTH_NET", age)
    if lam < -0.5 or lam > 1.5:
        return NetQuote(p, b, a, lam, "SYNTHETIC_NET_QUOTE", "ABNORMAL_NET_PRICE", age)
    return NetQuote(p, b, a, lam, "SYNTHETIC_NET_QUOTE", "OK", age)
