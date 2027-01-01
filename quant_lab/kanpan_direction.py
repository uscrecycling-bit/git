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
    if "right" in row and not str(row.get("right") or "").strip():
        right = ""
    else:
        right = str(row.get("right") or option_right(symbol)).upper()
    if right not in {"C", "P"}:
        right = ""
    name = str(row.get("name") or row.get("structure") or row.get("ocim_structure") or "").upper()
    if row.get("multi"):
        direction, side = _classify_combo(row, name)
    else:
        got = option_aggressor(row)
        aggressor = got.get("aggressor")
        if right not in {"C", "P"}:
            direction, side = "?", "unk"
        elif aggressor is None and got.get("label") == "Mid":
            direction, side = "NEUT", "pin"
        elif aggressor is None:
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


def _classify_combo(row: dict, name: str) -> tuple[str, str]:
    """Combos are judged on the net price. A missing leg or quote stays ?."""
    if any(word in name for word in NEUTRAL_NAMES):
        return "NEUT", "pin"
    legs = row.get("legs") or []
    if isinstance(legs, list) and len(legs) == 1:
        return "?", "unk"
    net = row.get("net_price", row.get("price"))
    bid = row.get("net_bid", row.get("bid"))
    ask = row.get("net_ask", row.get("ask"))
    probe = dict(row)
    probe["price"] = net
    probe["bid"] = bid
    probe["ask"] = ask
    got = option_aggressor(probe)
    if got.get("label") == "Mid":
        return "NEUT", "pin"
    if got.get("aggressor") is None:
        return "?", "unk"
    # Net debit bought is bullish only when the combo itself says so.
    lean = str(row.get("lean") or row.get("side") or "").lower()
    if lean in {"bull", "bullish"}:
        return "BULL", "bull"
    if lean in {"bear", "bearish"}:
        return "BEAR", "bear"
    return "?", "unk"


def classify_dark(row: dict) -> dict:
    """BUY / SELL / MID / ?. Missing or stale quote stays ? and is still displayed."""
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
    quote_ok = False
    if bid_f is not None and ask_f is not None and ask_f > bid_f >= 0:
        try:
            from quant_lab.live_nbbo import quote_valid_for_direction
            trade_ns = out.get("ts_ns") or out.get("ns") or out.get("time")
            quote_ok = quote_valid_for_direction(bid_f, ask_f, out.get("quote_ts"), trade_ns)
        except Exception:
            quote_ok = False
    if quote_ok and price_f is not None and bid_f is not None and ask_f is not None and ask_f > bid_f >= 0:
        mid = (bid_f + ask_f) / 2.0
        if price_f > mid:
            direction, side = "BUY", "bull"
        elif price_f < mid:
            direction, side = "SELL", "bear"
        else:
            direction, side = "MID", "mid"
    out["direction"] = direction
    out["side"] = side
    reason = ""
    reason_zh = ""
    if direction == "?":
        if bid_f is None or ask_f is None or out.get("quote_ts") is None:
            reason, reason_zh = "missing_quote", "无报价"
        elif not quote_ok:
            reason, reason_zh = "stale_quote", "报价过时"
        else:
            reason, reason_zh = "unknown", "方向不明"
    elif direction == "MID":
        reason, reason_zh = "mid", "中间价"
    out["reason"] = reason
    out["reason_zh"] = reason_zh
    out["dark"] = {
        "dir": {"BUY": "buy", "SELL": "sell", "MID": "mid"}.get(direction, "unk"),
        "badge": direction,
        "reason": reason,
        "reason_zh": reason_zh,
    }
    return out
