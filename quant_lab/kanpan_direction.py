"""#401 direction for one displayed option print or dark-pool print.

Call buy / put sell = BULL. Put buy / call sell = BEAR. Mid = NEUT.
No causal quote within 1.5 s = ?. Combos that do not bet on direction stay NEUT.
Observation only. PRODUCTION_WEIGHT stays 0.0.
"""
from __future__ import annotations

from quant_lab.live_flow_view import option_aggressor
from quant_lab.live_monitor import option_underlying
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT

assert PRODUCTION_WEIGHT == 0.0

NEUTRAL_NAMES = ("STRADDLE", "STRANGLE", "CONDOR", "BUTTERFLY", "CALENDAR", "BOX", "IRON")


def option_right(symbol: str) -> str:
    text = str(symbol or "")
    for i, ch in enumerate(text):
        if ch in "CP" and i >= 6:
            return ch
    return ""


def classify_option(row: dict) -> dict:
    """Return direction fields. Does not invent a quote."""
    symbol = str(row.get("symbol") or "")
    right = str(row.get("right") or option_right(symbol)).upper()
    name = str(row.get("name") or row.get("structure") or "").upper()
    if row.get("multi") and any(word in name for word in NEUTRAL_NAMES):
        direction = "NEUT"
        side = "pin"
    else:
        got = option_aggressor(row)
        aggressor = got.get("aggressor")
        if aggressor is None:
            direction, side = "?", "unk"
        elif aggressor == "buy":
            direction, side = ("BULL", "bull") if right == "C" else ("BEAR", "bear")
        else:
            direction, side = ("BEAR", "bear") if right == "C" else ("BULL", "bull")
        row = dict(row)
        row["nbbo_pos"] = got.get("nbbo_pos")
        row["side_label"] = got.get("label")
    out = dict(row)
    out["right"] = right
    out["underlying"] = out.get("underlying") or option_underlying(symbol)
    out["ticker"] = out.get("ticker") or out["underlying"]
    out["direction"] = direction
    out["side"] = side
    out["ocim_direction"] = "UNKNOWN" if direction == "?" else direction
    badge = direction if direction in {"BULL", "BEAR", "NEUT"} else "?"
    tier = {"BULL": "bull", "BEAR": "bear", "NEUT": "neut"}.get(badge, "unk")
    out["flow"] = {"tier": tier, "badge": badge}
    return out


def classify_dark(row: dict) -> dict:
    """BUY / SELL / MID / ?. Missing quote stays ? and is still displayed."""
    out = dict(row)
    price = out.get("price")
    bid, ask = out.get("bid"), out.get("ask")
    direction = "?"
    side = "unk"
    try:
        price_f = float(price)
        bid_f = float(bid) if bid is not None else None
        ask_f = float(ask) if ask is not None else None
    except (TypeError, ValueError):
        price_f, bid_f, ask_f = None, None, None
    if price_f is not None and bid_f is not None and ask_f is not None and ask_f > bid_f >= 0:
        mid = (bid_f + ask_f) / 2.0
        if price_f > mid:
            direction, side = "BUY", "bull"
        elif price_f < mid:
            direction, side = "SELL", "bear"
        else:
            direction, side = "MID", "mid"
    out["direction"] = direction
    out["side"] = side
    out["dark"] = {"dir": {"BUY": "buy", "SELL": "sell", "MID": "mid"}.get(direction, "unk"), "badge": direction}
    return out
