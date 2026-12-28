"""Live-tape adapter for OCIM V3. Observation only; never writes raw CSVs."""
from __future__ import annotations

from quant_lab.ocim_v3.classifier import classify_group
from quant_lab.ocim_v3.constants import CLASSIFIER_VERSION, PRODUCTION_WEIGHT
from quant_lab.ocim_v3.pairing import pair_prints
from quant_lab.ocim_v3.types import Classification, PairGroup, Print

assert PRODUCTION_WEIGHT == 0.0

QUOTE_FAIL = frozenset({
    "MISSING_QUOTE",
    "MISSING_QUOTE_TS",
    "FUTURE_QUOTE",
    "STALE_QUOTE",
    "LOCKED_QUOTE",
    "CROSSED_QUOTE",
    "NONPOSITIVE_QUOTE",
    "ABNORMAL_QUOTE",
    "NET_QUOTE_UNCONFIRMED",
    "ZERO_WIDTH_NET",
    "ABNORMAL_NET_PRICE",
})

AMBIGUOUS_REASONS = frozenset({
    "COMBO_LEG_OTHERS_NOT_SEEN",
    "COMPETING_CANDIDATES",
    "COMPETING_OR_RESIDUAL",
    "UNMATCHED_MULTILEG",
    "WINDOW_EXCEEDED",
    "INVALID_RATIO",
    "NATIVE_INFERRED_CONFLICT",
    "STRUCTURE_RISK_CONFLICT",
    "UNKNOWN_STOCK_LEG",
    "PAIRING_UNKNOWN",
    "CALL_PUT_PACKAGE_CONFLICT",
}) | QUOTE_FAIL

SIDE_OF = {"BULL": "bull", "BEAR": "bear", "NEUT": "pin", "UNKNOWN": "unk"}
LEAN_OF = {"BULL": "Bullish", "BEAR": "Bearish", "NEUT": "Neutral", "UNKNOWN": "Unclear"}

STRUCTURE_EN = {
    "VERTICAL": "",
    "LONG_STRADDLE": "Straddle",
    "SHORT_STRADDLE": "Straddle",
    "STRADDLE_OR_SYNTHETIC": "Straddle",
    "SYNTHETIC": "Synthetic",
    "LONG_STRANGLE": "Strangle",
    "SHORT_STRANGLE": "Strangle",
    "STRANGLE_OR_RISK_REVERSAL": "Strangle",
    "RISK_REVERSAL": "Risk Reversal",
    "IRON_CONDOR": "Iron Condor",
    "IRON_BUTTERFLY": "Iron Butterfly",
    "BOX": "Box",
    "BUTTERFLY": "Butterfly",
    "BROKEN_WING_BUTTERFLY": "Butterfly",
    "CALENDAR": "Calendar",
    "DIAGONAL": "Diagonal",
    "RATIO": "Ratio Spread",
    "COMBO_LEG": "Multi-leg",
    "COMBO_LEG_OTHERS_NOT_SEEN": "Multi-leg",
    "UNKNOWN": "Multi-leg",
    "STOCK_TIED": "Multi-leg",
}


def _quote_fields(row: dict) -> tuple[float | None, float | None, int | None]:
    q = row.get("q") or (None, None, None)
    bid = q[0] if len(q) > 0 else None
    ask = q[1] if len(q) > 1 else None
    q_ns = int(q[2]) if len(q) > 2 and q[2] is not None else None
    try:
        bid = float(bid) if bid is not None else None
    except (TypeError, ValueError):
        bid = None
    try:
        ask = float(ask) if ask is not None else None
    except (TypeError, ValueError):
        ask = None
    return bid, ask, q_ns


def row_to_print(row: dict, spot: float | None = None) -> Print:
    bid, ask, q_ns = _quote_fields(row)
    return Print(
        print_id=str(row["id"]),
        underlying=str(row.get("ticker") or ""),
        symbol=str(row.get("symbol") or ""),
        expiry=str(row.get("exp") or ""),
        strike=float(row.get("strike") or 0.0),
        right=str(row.get("right") or ""),
        size=int(row.get("size") or 0),
        price=float(row.get("price") or 0.0),
        ts_ns=int(row.get("ns") or 0),
        condition=str(row.get("how") or ""),
        codes=str(row.get("codes") or ""),
        multi=bool(row.get("multi")),
        bid=bid,
        ask=ask,
        quote_ts_ns=q_ns,
        iv=row.get("iv"),
        delta=row.get("delta"),
        greeks_asof_ns=row.get("greeks_asof_ns"),
        greeks_source=row.get("greeks_source"),
        spot=spot if spot is not None else row.get("spot"),
        prev_price=row.get("prev"),
    )


def structure_label(structure: str, legs: list[dict] | None = None) -> str:
    name = STRUCTURE_EN.get(structure, "")
    if structure == "VERTICAL" and legs:
        right = str(legs[0].get("right") or "")
        name = "Call Spread" if right == "C" else "Put Spread" if right == "P" else "Spread"
    if not name:
        name = "Multi-leg"
    return name


def ocim_tag(structure: str, direction: str, tier: str, legs: list[dict] | None = None) -> str:
    label = structure_label(structure, legs)
    mark = "?" if direction == "UNKNOWN" or not tier or tier == "U" else tier
    if direction == "UNKNOWN" and label != "Multi-leg":
        return f"{label} · ?"
    if direction == "UNKNOWN":
        return "Multi-leg · ?"
    return f"{label} · {mark}"


def pair_rows(rows: list[dict], spots: dict[str, float | None] | None = None) -> list[PairGroup]:
    spots = spots or {}
    prints = [row_to_print(r, spots.get(str(r.get("ticker") or ""))) for r in rows]
    return pair_prints(prints)


def classify_rows(rows: list[dict], spots: dict[str, float | None] | None = None) -> list[tuple[PairGroup, Classification]]:
    return [(g, classify_group(g)) for g in pair_rows(rows, spots)]


def apply_classification(order: dict, classification: Classification, legs: list[dict] | None = None) -> dict:
    """Overlay V3 direction onto a live order. Ambiguous stays UNKNOWN / unk."""
    direction = classification.direction_label if classification.direction_label in SIDE_OF else "UNKNOWN"
    reason = classification.reason_code or ""
    if direction != "UNKNOWN" and reason in AMBIGUOUS_REASONS:
        direction = "UNKNOWN"
    if classification.structure_type in {"COMBO_LEG_OTHERS_NOT_SEEN", "COMBO_LEG", "UNKNOWN", "STOCK_TIED"}:
        if direction != "UNKNOWN":
            direction = "UNKNOWN"
            reason = reason or classification.structure_type
    tier = classification.evidence_grade if direction != "UNKNOWN" else "U"
    tag = ocim_tag(classification.structure_type, direction, tier, legs or order.get("legs"))
    side = SIDE_OF[direction]
    lean = LEAN_OF[direction]
    name = structure_label(classification.structure_type, legs or order.get("legs"))
    out = dict(order)
    out.update({
        "ocim_v3": True,
        "ocim_engine": CLASSIFIER_VERSION,
        "ocim_direction": direction,
        "ocim_tier": tier,
        "ocim_structure": classification.structure_type,
        "ocim_reason": reason or ("OK" if direction != "UNKNOWN" else "DIRECTION_UNRESOLVED"),
        "ocim_group_id": classification.group_id,
        "ocim_tag": tag,
        "ocim_vol": classification.volatility_label,
        "side": side if order.get("multi") else order.get("side", side),
        "lean": lean if order.get("multi") else order.get("lean", lean),
        "name": name if order.get("multi") else order.get("name"),
        "reason": reason if order.get("multi") else order.get("reason", reason),
        "confidence": {"A": "HIGH", "B": "HIGH", "C": "MEDIUM", "D": "LOW"}.get(tier, "NONE"),
        "confidence_label": {"A": "高", "B": "高", "C": "中", "D": "低"}.get(tier, "无法判定"),
    })
    if order.get("multi") and direction == "UNKNOWN":
        out["side"] = "unk"
        out["lean"] = "Unclear"
        out["confidence"] = "NONE"
        out["confidence_label"] = "无法判定"
    return out


def fallback_fields(order: dict) -> dict:
    """Older installs without ocim_v3: keep the row usable, never crash."""
    multi = bool(order.get("multi"))
    direction = {"bull": "BULL", "bear": "BEAR", "pin": "NEUT"}.get(order.get("side"), "UNKNOWN")
    if multi and order.get("side") in {"combo", "unk", "mid"}:
        direction = "UNKNOWN"
    tag = "Multi-leg · ?" if multi and direction == "UNKNOWN" else (
        f"{order.get('name') or 'Multi-leg'} · ?" if multi else ""
    )
    return order | {
        "ocim_v3": False,
        "ocim_direction": direction if not multi else direction,
        "ocim_tier": "U",
        "ocim_structure": order.get("ocim_structure") or order.get("name") or "",
        "ocim_reason": order.get("reason") or ("OCIM_V3_UNAVAILABLE" if multi else ""),
        "ocim_group_id": "",
        "ocim_tag": tag,
    }
