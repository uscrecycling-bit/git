"""DPDC fusion. FI supplies the trade-to-quote match. BVC never labels a print.

Other algorithms contribute evidence only inside their valid ranges. A missing
or conflicting quote match is UNKNOWN or MID. Coverage is not raised by forcing
a side.
"""
from __future__ import annotations

from research.dpdc.algorithms import (
    BUY,
    DIRECTIONAL,
    MID,
    SELL,
    SPECIAL,
    UNKNOWN,
    bjzz,
    clnv,
    emo,
    lee_ready,
    tick_rule,
)
from research.dpdc.fi import fi_classify

QUOTE_ALGOS = ("lee_ready", "emo", "clnv")


def _in_range(name: str, label: str, reason: str) -> bool:
    if label not in DIRECTIONAL:
        return False
    if name == "bjzz" and reason.startswith("bjzz_out"):
        return False
    if reason.endswith("unavailable") or "quote_unavailable" in reason:
        return False
    return True


def consistency_grade(fusion: str, evidence: dict) -> str:
    """A/B/C/D/U from in-range directional votes versus the fusion label."""
    if fusion in (SPECIAL, UNKNOWN):
        return "U"
    votes = [v["label"] for v in evidence.values() if v.get("in_range") and v["label"] in DIRECTIONAL]
    if fusion == MID:
        return "C" if votes else "B"
    agree = sum(v == fusion for v in votes)
    oppose = sum(v != fusion for v in votes)
    if oppose == 0 and agree >= 2:
        return "A"
    if oppose == 0:
        return "B"
    if agree > oppose:
        return "C"
    return "D"


def fuse_print(ctx: dict) -> dict:
    """Classify one prepared print. ``ctx`` is produced by the pipeline."""
    evidence = {}
    if ctx.get("gate") in (SPECIAL, UNKNOWN):
        label = ctx["gate"]
        reason = ctx.get("gate_reason") or label.lower()
        return {
            "fusion": label,
            "reason": reason,
            "grade": "U",
            "evidence": evidence,
            "fi": {"label": label, "reason": reason, "step": 0},
        }

    price = ctx["price"]
    bid, ask = ctx.get("bid"), ctx.get("ask")
    quote_ok = bool(ctx.get("quote_ok"))
    prev = ctx.get("prev_price")
    off = bool(ctx.get("off_exchange"))

    fi = fi_classify(
        price=price, size=ctx.get("size"), trade_ns=ctx.get("execution_ns"),
        quotes=ctx.get("quotes") or [], bid=bid, ask=ask,
        quote_ts=ctx.get("quote_ts"), quote_ok=quote_ok,
    )
    lr = lee_ready(price, bid, ask, prev, quote_ok=quote_ok)
    tick = tick_rule(price, prev)
    emo_v = emo(price, bid, ask, prev, quote_ok=quote_ok)
    clnv_v = clnv(price, bid, ask, prev, quote_ok=quote_ok)
    bj = bjzz(price, off_exchange=off)

    raw = {
        "lee_ready": lr,
        "tick": tick,
        "emo": emo_v,
        "clnv": clnv_v,
        "fi": (fi["label"], fi["reason"]),
        "bjzz": bj,
    }
    for name, (lab, why) in raw.items():
        evidence[name] = {"label": lab, "reason": why, "in_range": _in_range(name, lab, why)}

    # Fusion label comes from the FI quote match, not from tick or BJZZ.
    if fi["label"] in (BUY, SELL) and fi.get("step") in (2, 3, 4):
        opposed = [
            name for name in QUOTE_ALGOS
            if evidence[name]["in_range"] and evidence[name]["label"] in DIRECTIONAL
            and evidence[name]["label"] != fi["label"]
        ]
        if len(opposed) >= 2:
            fusion, reason = UNKNOWN, "fusion_quote_conflict"
        else:
            fusion, reason = fi["label"], fi["reason"]
    elif fi["label"] == MID:
        fusion, reason = MID, fi["reason"]
    elif not quote_ok:
        fusion, reason = UNKNOWN, "fusion_quote_unavailable"
    else:
        fusion, reason = UNKNOWN, fi["reason"]

    return {
        "fusion": fusion,
        "reason": reason,
        "grade": consistency_grade(fusion, evidence),
        "evidence": evidence,
        "fi": fi,
    }
