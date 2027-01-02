"""Alpaca free-tier vs paid feed selection for SQRC看盘.

Free tier (verified): OPRA and recent SIP are denied; REST limit is 200/min.
Realtime stocks use IEX (websocket v2/iex, 30-symbol cap). Options use
indicative. SIP historical trades/quotes are only requested for data older
than 15 minutes. Observation only. PRODUCTION_WEIGHT stays 0.0.
"""
from __future__ import annotations

import os
import threading
import time
from datetime import datetime, timedelta, timezone

PRODUCTION_WEIGHT = 0.0
ENV_NAME = "SQRC_ALPACA_TIER"
IEX_SYMBOL_CAP = 30
SIP_DELAY = timedelta(minutes=15)
SIP_DELAY_PAD = timedelta(minutes=16)

_LOCK = threading.Lock()
_FREE = False
_REASON = ""
_DETECTED_AT = 0.0

FREE_MARKERS = (
    "subscription does not permit querying opra",
    "subscription does not permit querying recent sip",
    "subscription does not permit",
    "insufficient subscription",
    "opra_error_409",
)


def configured_tier() -> str:
    raw = os.environ.get(ENV_NAME, "auto").strip().lower()
    if raw in {"free", "basic", "iex"}:
        return "free"
    if raw in {"paid", "plus", "algo", "sip", "opra"}:
        return "paid"
    return "auto"


def is_free() -> bool:
    tier = configured_tier()
    if tier == "free":
        return True
    if tier == "paid":
        return False
    with _LOCK:
        return bool(_FREE)


def mark_free(reason: str = "") -> None:
    global _FREE, _REASON, _DETECTED_AT
    with _LOCK:
        _FREE = True
        _REASON = str(reason or "subscription does not permit")[:160]
        _DETECTED_AT = time.time()


def reset_for_tests() -> None:
    global _FREE, _REASON, _DETECTED_AT
    with _LOCK:
        _FREE = False
        _REASON = ""
        _DETECTED_AT = 0.0


def note_http(status: int | None, body: str = "") -> bool:
    """Return True if this response means the account is free-tier."""
    text = str(body or "").lower()
    hit = int(status or 0) in {403, 409, 422} and any(m in text for m in FREE_MARKERS)
    hit = hit or any(m in text for m in FREE_MARKERS)
    if hit:
        mark_free(text[:160] or f"HTTP {status}")
        return True
    return False


def stock_feed(*, delayed_ok: bool = False) -> str:
    if is_free() and not delayed_ok:
        return "iex"
    return "sip"


def option_feed() -> str:
    return "indicative" if is_free() else "opra"


def option_ws_allowed() -> bool:
    return not is_free()


def iex_cap(symbols: list[str]) -> list[str]:
    out = []
    for raw in symbols or []:
        name = str(raw).strip().upper()
        if name and name not in out:
            out.append(name)
        if len(out) >= IEX_SYMBOL_CAP:
            break
    return out


def sip_history_end(end=None):
    """Latest SIP timestamp free tier may request. Paid tier returns end unchanged."""
    now = datetime.now(timezone.utc)
    cap = now - SIP_DELAY_PAD
    if end is None:
        return cap if is_free() else now
    ts = end
    if hasattr(ts, "to_pydatetime"):
        ts = ts.to_pydatetime()
    if getattr(ts, "tzinfo", None) is None:
        ts = ts.replace(tzinfo=timezone.utc)
    if is_free() and ts > cap:
        return cap
    return end


def status() -> dict:
    free = is_free()
    with _LOCK:
        reason = _REASON
        detected = _DETECTED_AT
    return {
        "tier": "free" if free else ("paid" if configured_tier() == "paid" else "auto"),
        "free_tier": free,
        "delayed": free,
        "stock_feed": stock_feed(),
        "option_feed": option_feed(),
        "iex_symbol_cap": IEX_SYMBOL_CAP,
        "sip_delay_min": 15,
        "reason": reason,
        "detected_at": detected or None,
        "label": "免费档 / 延迟行情" if free else "",
        "production_weight": PRODUCTION_WEIGHT,
    }
