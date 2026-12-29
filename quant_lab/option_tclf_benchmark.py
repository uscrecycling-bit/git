"""Benchmark tclf classical trade-side rules against SQRC single-leg direction.

Does not change live output. Unclassified tclf trades stay 0 because
ClassicalClassifier is constructed with strategy='const' (never random fill).
"""
from __future__ import annotations

from collections import Counter

from quant_lab.option_dir_resolve import resolve_single_leg

PRODUCTION_WEIGHT = 0.0

# Verified against tclf 0.4.0 ClassicalClassifier:
# layers use ("quote"|"tick"|"lr"|"emo"|"clnv", subset); predict returns 1 / -1 / 0
# when strategy="const". Default strategy="random" would invent sides — never used.
ALGORITHMS = {
    "quote": [("quote", "ex")],
    "tick": [("tick", "ex")],
    "lee_ready": [("lr", "ex")],
    "emo": [("emo", "ex")],
    "clnv": [("clnv", "ex")],
}


def load_tclf():
    try:
        from tclf.classical_classifier import ClassicalClassifier
    except Exception:
        return None
    return ClassicalClassifier


def _fnum(value):
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if out == out else None


def causal_bid_ask(row: dict) -> tuple[float | None, float | None]:
    q = row.get("q") or [row.get("bid"), row.get("ask"), row.get("quote_ts")]
    bid = _fnum(q[0] if q else None)
    ask = _fnum(q[1] if q and len(q) > 1 else None)
    q_ns = None
    if q and len(q) > 2 and q[2] is not None:
        try:
            q_ns = int(q[2])
        except (TypeError, ValueError):
            q_ns = None
    trade_ns = row.get("ns", row.get("execution_ts"))
    if bid is None or ask is None or bid <= 0 or ask <= 0 or ask < bid:
        return None, None
    if q_ns is not None and trade_ns is not None and int(q_ns) > int(trade_ns):
        return None, None
    return bid, ask


def side_to_aggressor(side: str, right: str) -> str:
    side = str(side or "").lower()
    right = str(right or "").upper()
    if side == "bull":
        return "buy" if right == "C" else "sell"
    if side == "bear":
        return "sell" if right == "C" else "buy"
    return "?"


def aggressor_to_side(aggressor: str, right: str) -> str:
    right = str(right or "").upper()
    if aggressor == "buy":
        return "bull" if right == "C" else "bear"
    if aggressor == "sell":
        return "bear" if right == "C" else "bull"
    return "unk"


def tclf_label(pred) -> str:
    try:
        value = float(pred)
    except (TypeError, ValueError):
        return "?"
    if value > 0:
        return "buy"
    if value < 0:
        return "sell"
    return "?"


def build_frame(rows: list[dict]):
    import pandas as pd

    records = []
    for row in rows:
        bid, ask = causal_bid_ask(row)
        records.append({
            "trade_price": _fnum(row.get("price")),
            "bid_ex": bid,
            "ask_ex": ask,
            "price_ex_lag": _fnum(row.get("prev", row.get("prev_price"))),
        })
    return pd.DataFrame.from_records(records)


def run_algorithm(rows: list[dict], name: str) -> list[str]:
    clf_cls = load_tclf()
    if clf_cls is None:
        raise RuntimeError("tclf is not installed")
    layers = ALGORITHMS[name]
    frame = build_frame(rows)
    clf = clf_cls(layers=layers, strategy="const")
    clf.fit(frame)
    pred = clf.predict(frame)
    return [tclf_label(v) for v in pred]


def sqrc_sides(rows: list[dict]) -> list[str]:
    out = []
    for row in rows:
        resolved = resolve_single_leg(row, mode="improved")
        out.append(resolved.get("side") or "unk")
    return out


def compare(rows: list[dict]) -> dict:
    """Agreement, confusion, disagreements, and SQRC '?' that tclf can resolve."""
    sqrc = sqrc_sides(rows)
    report = {
        "n": len(rows),
        "production_weight": PRODUCTION_WEIGHT,
        "tclf_available": load_tclf() is not None,
        "algorithms": {},
    }
    if not report["tclf_available"]:
        return report
    sqrc_unknown = [i for i, side in enumerate(sqrc) if side not in ("bull", "bear")]
    for name in ALGORITHMS:
        preds = run_algorithm(rows, name)
        mapped = [aggressor_to_side(pred, rows[i].get("right")) for i, pred in enumerate(preds)]
        both = [(sqrc[i], mapped[i]) for i in range(len(rows)) if sqrc[i] in ("bull", "bear") and mapped[i] in ("bull", "bear")]
        agree = sum(1 for a, b in both if a == b)
        confusion = Counter((a, b) for a, b in zip(sqrc, mapped))
        disagreements = []
        resolved_unknown = []
        for i, row in enumerate(rows):
            if sqrc[i] in ("bull", "bear") and mapped[i] in ("bull", "bear") and sqrc[i] != mapped[i]:
                disagreements.append({
                    "i": i,
                    "symbol": row.get("symbol"),
                    "right": row.get("right"),
                    "price": row.get("price"),
                    "sqrc": sqrc[i],
                    "tclf": mapped[i],
                    "rule": name,
                })
            if i in sqrc_unknown and mapped[i] in ("bull", "bear"):
                resolved_unknown.append({
                    "i": i,
                    "symbol": row.get("symbol"),
                    "right": row.get("right"),
                    "price": row.get("price"),
                    "tclf": mapped[i],
                    "rule": name,
                })
        report["algorithms"][name] = {
            "compared": len(both),
            "agree": agree,
            "agreement_pct": None if not both else round(100.0 * agree / len(both), 2),
            "confusion": {f"{a}|{b}": n for (a, b), n in sorted(confusion.items())},
            "disagreements": disagreements,
            "sqrc_unknown_resolved": len(resolved_unknown),
            "sqrc_unknown_resolved_rows": resolved_unknown,
        }
    # Union: SQRC '?' that any listed rule can resolve, tagged with the first rule.
    union = {}
    for name, block in report["algorithms"].items():
        for item in block["sqrc_unknown_resolved_rows"]:
            union.setdefault(item["i"], item)
    report["sqrc_unknown"] = len(sqrc_unknown)
    report["sqrc_unknown_resolved_any"] = len(union)
    report["sqrc_unknown_resolved_any_rows"] = list(union.values())
    return report
