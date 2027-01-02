"""Bulk Volume Classification (Easley, López de Prado, O'Hara 2012).

BVC estimates the buy/sell share of an interval. It never labels a single print.
Sigma for bar τ uses only price changes of bars strictly before τ.
"""
from __future__ import annotations

from research.dpdc.algorithms import normal_cdf

BVC_MIN_CHANGES = 5
BVC_BAR_NS = 60 * 1_000_000_000  # one-minute time bars


def bvc_buy_share(delta_p: float, sigma: float) -> float | None:
    """Buy share = Φ(ΔP / σ). None if sigma is missing or not positive."""
    if sigma is None or not (sigma > 0) or delta_p != delta_p:
        return None
    return float(normal_cdf(float(delta_p) / float(sigma)))


def _sample_std(values: list[float]) -> float | None:
    n = len(values)
    if n < 2:
        return None
    mean = sum(values) / n
    var = sum((v - mean) ** 2 for v in values) / (n - 1)
    if var <= 0:
        return None
    return var ** 0.5


def classify_bars(bars: list[dict], *, min_changes: int = BVC_MIN_CHANGES) -> list[dict]:
    """bars: dicts with bar_end_ns, last_price, volume, money. Sorted by time.

    Returns one row per bar with buy_share, sell_share, sigma, and a status.
    The first bar has no ΔP. Sigma at bar i uses ΔP of bars 1..i-1 only.
    """
    out = []
    changes: list[float] = []
    prev_price = None
    for bar in bars:
        price = float(bar["last_price"])
        row = {
            "bar_end_ns": int(bar["bar_end_ns"]),
            "last_price": price,
            "volume": float(bar.get("volume") or 0.0),
            "money": float(bar.get("money") or 0.0),
            "delta_p": None,
            "sigma": None,
            "buy_share": None,
            "sell_share": None,
            "buy_money": None,
            "sell_money": None,
            "status": "UNKNOWN",
            "reason": "bvc_insufficient_history",
        }
        if prev_price is None:
            prev_price = price
            out.append(row)
            continue
        delta = price - prev_price
        row["delta_p"] = delta
        sigma = _sample_std(changes) if len(changes) >= min_changes else None
        # history used for sigma is strictly prior changes; current delta is appended after
        row["sigma"] = sigma
        share = bvc_buy_share(delta, sigma) if sigma is not None else None
        if share is None:
            row["reason"] = "bvc_sigma_unavailable"
        else:
            row["buy_share"] = share
            row["sell_share"] = 1.0 - share
            row["buy_money"] = row["money"] * share
            row["sell_money"] = row["money"] * (1.0 - share)
            row["status"] = "SHARE"
            row["reason"] = "bvc_interval_share"
        changes.append(delta)
        prev_price = price
        out.append(row)
    return out


def bars_from_prints(prints: list[dict], *, bar_ns: int = BVC_BAR_NS) -> list[dict]:
    """Aggregate classified-eligible prints into time bars. Uses execution time only."""
    buckets: dict[int, dict] = {}
    for pr in prints:
        ns = pr.get("execution_ns")
        if ns is None:
            continue
        end = ((int(ns) // bar_ns) + 1) * bar_ns
        slot = buckets.setdefault(end, {"bar_end_ns": end, "last_price": None, "last_ns": -1,
                                        "volume": 0.0, "money": 0.0})
        px = float(pr["price"])
        sz = float(pr["size"])
        slot["volume"] += sz
        slot["money"] += px * sz
        if int(ns) >= slot["last_ns"]:
            slot["last_ns"] = int(ns)
            slot["last_price"] = px
    return [buckets[k] for k in sorted(buckets)]
