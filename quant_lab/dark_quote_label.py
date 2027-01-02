"""Dark-pool Method 1 labels: SIP NBBO 60/40 when DPIM is still ?.

Observation only. PRODUCTION_WEIGHT stays 0.0. Does not use a tick test.
Session comes from the print timestamp in America/New_York, not from a stored
when-tag. Labels are BULL / BEAR / MID / ?. Missing evidence stays ?.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from quant_lab.dpim_resolve import (
    REASON_ZH,
    SHADOW_MAX_AGE_MS,
    causal_quote_status,
    condition_codes,
    conservative_condition,
    delayed_only_condition,
    to_ns,
)
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT

assert PRODUCTION_WEIGHT == 0.0

NY = ZoneInfo("America/New_York")
BULL_MIN = 0.60
BEAR_MAX = 0.40
LABELS = ("BULL", "BEAR", "MID", "?")
FRONT_TO_LABEL = {"BUY": "BULL", "SELL": "BEAR", "BULL": "BULL", "BEAR": "BEAR", "MID": "MID", "?": "?"}
LABEL_TO_FRONT = {"BULL": "BUY", "BEAR": "SELL", "MID": "MID", "?": "?"}
WHEN_ZH = {
    "premarket": "盘前",
    "regular": "",
    "after_hours": "盘后",
    "overnight": "夜盘",
    "unknown": "",
}
CONFIDENCE_QUOTE = "quote_6040"
CONFIDENCE_SPECIAL = "quote_special"
CONFIDENCE_EXT = "quote_ext"
CONFIDENCE_EXT_SPECIAL = "quote_ext_special"


def session_from_ns(trade_ns: int | None) -> str:
    """04:00-09:30 pre, 09:30-16:00 regular, 16:00-20:00 post, else overnight. NY clock, DST-aware."""
    if trade_ns is None:
        return "unknown"
    try:
        ts = datetime.fromtimestamp(int(trade_ns) / 1_000_000_000, tz=NY)
    except (TypeError, ValueError, OSError, OverflowError):
        return "unknown"
    hm = (ts.hour, ts.minute, ts.second, ts.microsecond)
    if hm < (4, 0, 0, 0):
        return "overnight"
    if hm < (9, 30, 0, 0):
        return "premarket"
    if hm < (16, 0, 0, 0):
        return "regular"
    if hm < (20, 0, 0, 0):
        return "after_hours"
    return "overnight"


def when_from_ns(trade_ns: int | None) -> str:
    return WHEN_ZH.get(session_from_ns(trade_ns), "")


def stamp_session(row: dict) -> dict:
    """Overwrite when from the print timestamp. A stale 夜盘 tag cannot stick."""
    ns = row.get("ns")
    if ns is None:
        ns = to_ns(row.get("at") or row.get("t") or row.get("provider_trade_ts"))
    if ns is None:
        return row
    try:
        ns = int(ns)
    except (TypeError, ValueError):
        return row
    row["ns"] = ns
    row["session"] = session_from_ns(ns)
    row["when"] = when_from_ns(ns)
    return row


def canonical_label(front) -> str:
    text = str(front or "?").strip()
    return FRONT_TO_LABEL.get(text, "?")


def display_front(label) -> str:
    return LABEL_TO_FRONT.get(canonical_label(label), "?")


def _quote_from_row(row: dict) -> tuple:
    bid, ask = row.get("bid"), row.get("ask")
    q = row.get("q")
    if (bid is None or ask is None) and isinstance(q, (list, tuple)) and len(q) >= 2:
        bid, ask = q[0], q[1]
        if row.get("quote_ts") is None and len(q) >= 3:
            row = dict(row)
            row["quote_ts"] = q[2]
    quote_ts = row.get("quote_ts")
    return bid, ask, quote_ts


def _special(row: dict) -> bool:
    codes = condition_codes(row.get("conditions") or row.get("codes") or row.get("条件码"))
    if conservative_condition(codes) or delayed_only_condition(codes):
        return False
    return True


def _confidence(session: str, special: bool) -> str:
    extended = session in ("premarket", "after_hours", "overnight")
    if extended and special:
        return CONFIDENCE_EXT_SPECIAL
    if extended:
        return CONFIDENCE_EXT
    if special:
        return CONFIDENCE_SPECIAL
    return CONFIDENCE_QUOTE


def _reason_zh(reason: str) -> str:
    parts = [REASON_ZH.get(p, p) for p in str(reason or "").split(",") if p]
    return " / ".join(parts)


def classify_quote_6040(*, price, bid, ask, trade_ns, quote_ts, conditions=None, max_age_ms: float = SHADOW_MAX_AGE_MS) -> dict:
    """Method 1. Quote must be strictly before the print and at most 1.5 s old."""
    session = session_from_ns(None if trade_ns is None else int(trade_ns))
    special = _special({"conditions": conditions})
    status = causal_quote_status(trade_ns, quote_ts, bid, ask, max_age_ms=max_age_ms)
    reasons = list(status.get("reasons") or [])
    label = "?"
    position = None
    try:
        px = float(price)
        bp = float(bid) if bid is not None else None
        ap = float(ask) if ask is not None else None
    except (TypeError, ValueError):
        px, bp, ap = None, None, None
    if px is None or px <= 0:
        reasons.append("invalid_price")
    inside = False
    if bp is not None and ap is not None and ap > bp > 0 and px is not None:
        if px > ap or px < bp:
            reasons.append("outside_spread")
        else:
            inside = True
            position = (px - bp) / (ap - bp)
    ok = bool(status.get("ok")) and inside and px is not None and px > 0
    if ok:
        if position >= BULL_MIN:
            label = "BULL"
        elif position <= BEAR_MAX:
            label = "BEAR"
        else:
            label = "MID"
        reasons = [r for r in reasons if r not in ("after_hours", "premarket", "special_condition")]
    seen = []
    for item in reasons:
        if item and item not in seen:
            seen.append(item)
    reason = ",".join(seen) if label == "?" else ("mid" if label == "MID" else "")
    return {
        "label": label,
        "front": display_front(label),
        "source": "quote_6040" if label != "?" else "",
        "confidence": _confidence(session, special) if label != "?" else "",
        "session": session,
        "position": position,
        "reason": reason,
        "reason_zh": _reason_zh(reason),
        "quote_age_ms": status.get("age_ms"),
        "special": special,
        "weight": PRODUCTION_WEIGHT,
    }


def classify_row_quote_6040(row: dict) -> dict:
    bid, ask, quote_ts = _quote_from_row(row)
    trade_ns = row.get("ns")
    if trade_ns is None:
        trade_ns = to_ns(row.get("at") or row.get("provider_trade_ts") or row.get("t"))
    return classify_quote_6040(
        price=row.get("price"),
        bid=bid,
        ask=ask,
        trade_ns=None if trade_ns is None else int(trade_ns),
        quote_ts=quote_ts,
        conditions=row.get("conditions") or row.get("codes") or row.get("条件码"),
    )


def apply_method1_if_unknown(row: dict) -> dict:
    """If DPIM/front is still ?, try Method 1 from quotes already on the row. No network."""
    stamp_session(row)
    dpim = dict(row.get("dpim") or {})
    if dpim.get("excluded"):
        dpim["front"] = "?"
        dpim["label"] = "?"
        row["dpim"] = dpim
        row["label"] = "?"
        return row
    current = canonical_label(dpim.get("front") or row.get("direction") or "?")
    if current != "?":
        dpim["label"] = current
        src = str(dpim.get("source") or "dpim")
        if src in ("live", ""):
            src = "dpim"
        dpim["source"] = src
        row["dpim"] = dpim
        row["label"] = current
        row["label_source"] = src
        return row
    got = classify_row_quote_6040(row)
    if got["label"] == "?":
        if got.get("reason"):
            dpim["reason"] = got["reason"]
            dpim["reason_zh"] = got["reason_zh"]
        dpim["front"] = "?"
        dpim["label"] = "?"
        dpim.setdefault("source", "dpim")
        dpim["session"] = got["session"]
        row["dpim"] = dpim
        row["label"] = "?"
        row["label_source"] = dpim.get("source") or "dpim"
        row["when"] = when_from_ns(row.get("ns"))
        return row
    dpim["front"] = got["front"]
    dpim["label"] = got["label"]
    dpim["source"] = "quote_6040"
    dpim["confidence"] = got["confidence"]
    dpim["session"] = got["session"]
    dpim["position_frac"] = got["position"]
    dpim["reason"] = got["reason"]
    dpim["reason_zh"] = got["reason_zh"]
    dpim["quote_age_ms"] = got["quote_age_ms"]
    row["dpim"] = dpim
    row["label"] = got["label"]
    row["label_source"] = "quote_6040"
    row["confidence"] = got["confidence"]
    row["direction"] = got["front"]
    row["when"] = when_from_ns(row.get("ns"))
    return row


def overlay_quote_labels(row: dict, labels: dict[str, dict] | None) -> dict:
    """Read-time overlay from the local Method 1 labels file. Does not rewrite raw prints."""
    if not labels:
        return row
    from quant_lab.dpim_labels import lookup_label

    dpim = dict(row.get("dpim") or {})
    if canonical_label(dpim.get("front") or "?") != "?":
        return row
    lab = lookup_label(row, labels)
    if not lab:
        return row
    label = canonical_label(lab.get("label") or lab.get("front"))
    if label == "?":
        if lab.get("reason") and not dpim.get("reason"):
            dpim["reason"] = lab.get("reason")
            dpim["reason_zh"] = lab.get("reason_zh") or _reason_zh(str(lab.get("reason") or ""))
            row["dpim"] = dpim
        return row
    dpim["front"] = display_front(label)
    dpim["label"] = label
    dpim["source"] = lab.get("source") or "quote_6040"
    dpim["confidence"] = lab.get("confidence") or ""
    dpim["reason"] = lab.get("reason") or ""
    dpim["reason_zh"] = lab.get("reason_zh") or ""
    if lab.get("session"):
        dpim["session"] = lab.get("session")
    row["dpim"] = dpim
    row["label"] = label
    row["label_source"] = dpim["source"]
    row["confidence"] = dpim.get("confidence") or ""
    return row


def resolution_summary(rows: list[dict]) -> dict:
    """Count and amount resolution over prints >= $1M. ? stays in the denominator."""
    n = classified_n = 0
    amount = classified_amt = 0.0
    reasons: dict[str, int] = {}
    labels = {"BULL": 0, "BEAR": 0, "MID": 0, "?": 0}
    for row in rows or []:
        try:
            money = float(row.get("money") or 0)
        except (TypeError, ValueError):
            money = 0.0
        if money < 1_000_000:
            continue
        n += 1
        amount += money
        lab = canonical_label((row.get("dpim") or {}).get("label") or (row.get("dpim") or {}).get("front") or row.get("label"))
        labels[lab] = labels.get(lab, 0) + 1
        if lab != "?":
            classified_n += 1
            classified_amt += money
        else:
            reason = str((row.get("dpim") or {}).get("reason") or row.get("reason") or "unknown")
            reasons[reason] = reasons.get(reason, 0) + 1
    return {
        "n": n,
        "amount": amount,
        "classified_n": classified_n,
        "classified_amount": classified_amt,
        "count_resolution": (classified_n / n) if n else 0.0,
        "amount_resolution": (classified_amt / amount) if amount else 0.0,
        "labels": labels,
        "unknown_reasons": reasons,
    }


def quote_label_folder(data_root: Path | str | None = None) -> Path:
    if data_root:
        return Path(data_root) / "dark_quote_labels"
    return Path("data/live_window/dark_quote_labels")
