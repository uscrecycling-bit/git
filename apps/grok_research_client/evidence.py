"""Versioned evidence gate.

Maps the unmerged #159 `sqrc-data-2` payload (quality / freshness /
is_realtime / session) and the older status/ok/market_open shape into one
internal row. Mock, failed, unauthorized, mismatched, and stale rows never
count as an authorized realtime connection.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any

from .contracts import DATA_SCHEMA

OPEN_SESSIONS = frozenset({"regular", "regular_early_close_session"})
SUCCESS_STATUS = frozenset({"ok", "snapshot", "available"})
NON_REALTIME_SOURCES = frozenset({
    "yahoo_finance",
    "repository",
    "repository_snapshot",
    "alpaca_repository",
    "mock",
    "mock-snapshot",
})
_BLOCK_FLAGS = frozenset({
    "default_denied",
    "yahoo_unofficial_delayed",
    "repository_snapshot",
    "not_for_third_party_redistribution",
})
_REALTIME_MAX_AGE = 15.0


def strict_bool(value: Any) -> bool | None:
    if value is True or value is False:
        return value
    return None


def finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    return None


def unwrap_rpc(raw: Any, request_id: str, *, require_id: bool) -> tuple[dict, str | None]:
    """Return payload, error. isError wins over structuredContent.ok."""
    if not isinstance(raw, dict):
        return {}, "malformed_result"
    rpc = any(key in raw for key in ("jsonrpc", "result", "error", "isError"))
    if not rpc:
        if "id" in raw and str(raw.get("id")) != str(request_id):
            return {}, "rpc_id_mismatch"
        return raw, None
    if require_id or "id" in raw:
        if "id" not in raw or str(raw.get("id")) != str(request_id):
            return {}, "rpc_id_mismatch"
    if raw.get("error"):
        return {}, "rpc_error"
    if raw.get("isError") is True:
        return {}, "rpc_error"
    result = raw.get("result") if isinstance(raw.get("result"), dict) else raw
    if result.get("isError") is True:
        return {}, "rpc_error"
    content = result.get("structuredContent")
    if isinstance(content, dict):
        if content.get("isError") is True:
            return {}, "rpc_error"
        return content, None
    if isinstance(result, dict) and "structuredContent" in result:
        return {}, "malformed_result"
    if isinstance(result, dict):
        return result, None
    return {}, "malformed_result"


def map_payload(raw: dict) -> dict:
    schema = raw.get("schema_version")
    if schema == DATA_SCHEMA or "license_status" in raw or "is_realtime" in raw:
        mapped = _map_data_v2(raw)
    else:
        mapped = _map_legacy(raw)
    if mapped["ok"] is not True and mapped["status"] in SUCCESS_STATUS:
        mapped["status"] = "rejected"
        mapped["reason"] = mapped["reason"] or "not_ok"
    return mapped


def claim_realtime(row: dict, *, now: datetime | None = None) -> bool:
    """True only for an authorized live row that still passes the #159 guard."""
    if row.get("evidence") != "live" or row.get("ok") is not True:
        return False
    if row.get("is_realtime") is not True or row.get("market_open") is not True:
        return False
    if row.get("market_session") not in OPEN_SESSIONS:
        return False
    if row.get("license_status") not in (None, "granted"):
        return False
    flags = [flag for flag in (row.get("license_flags") or []) if isinstance(flag, str)]
    if any(flag in _BLOCK_FLAGS for flag in flags):
        return False
    entitled = "realtime_authorized" in flags or row.get("realtime_entitled") is True
    if row.get("schema_version") == DATA_SCHEMA:
        if row.get("license_status") != "granted" or row.get("source_verified") is not True:
            return False
    elif not entitled:
        return False
    source = str(row.get("source") or "").lower()
    provider = str(row.get("source_provider") or source).lower()
    if provider in NON_REALTIME_SOURCES or source in NON_REALTIME_SOURCES or "mock" in source:
        return False
    delay = finite_number(row.get("delay_seconds"))
    if delay is None or delay < 0 or delay > _REALTIME_MAX_AGE:
        return False
    return _as_of_is_fresh(row.get("as_of"), now)


def _as_of_is_fresh(value: Any, now: datetime | None) -> bool:
    if not isinstance(value, str) or len(value) < 19:
        return False
    text = value.replace("Z", "+00:00")
    try:
        stamp = datetime.fromisoformat(text)
    except ValueError:
        return False
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    current = now or datetime.now(timezone.utc)
    age = (current - stamp.astimezone(timezone.utc)).total_seconds()
    return 0 <= age <= _REALTIME_MAX_AGE


def _flags(value: Any) -> list:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, str)]


def _map_legacy(raw: dict) -> dict:
    ok_value = raw.get("ok")
    ok = ok_value is True or (ok_value is None and str(raw.get("status") or "") in SUCCESS_STATUS)
    market_open = strict_bool(raw.get("market_open"))
    freshness = raw.get("freshness") if isinstance(raw.get("freshness"), str) else None
    is_rt = raw.get("is_realtime") is True or (
        "is_realtime" not in raw and freshness == "realtime" and market_open is True
    )
    status = str(raw.get("status") or ("ok" if ok else "unavailable"))
    return _common(raw, ok=ok, status=status, market_open=market_open, is_rt=is_rt, contract="legacy")


def _map_data_v2(raw: dict) -> dict:
    license_status = raw.get("license_status") if isinstance(raw.get("license_status"), str) else None
    freshness = raw.get("freshness") if isinstance(raw.get("freshness"), str) else None
    quality = raw.get("quality") if isinstance(raw.get("quality"), str) else freshness
    bad = (quality or freshness or "") in {"unavailable", "invalid", "future", "missing", "empty", "gappy"}
    verified = raw.get("source_verified")
    ok = license_status == "granted" and verified is True and not bad
    if "ok" in raw and raw.get("ok") is not True:
        ok = False
    session = raw.get("session") if isinstance(raw.get("session"), str) else None
    market_open = session in OPEN_SESSIONS
    if "market_open" in raw and strict_bool(raw.get("market_open")) is False:
        market_open = False
    is_rt = raw.get("is_realtime") is True and market_open
    status = "ok" if ok else "unavailable"
    mapped = _common(raw, ok=ok, status=status, market_open=market_open, is_rt=is_rt, contract=DATA_SCHEMA)
    mapped["schema_version"] = DATA_SCHEMA
    return mapped


def _common(raw: dict, *, ok: bool, status: str, market_open: bool | None, is_rt: bool, contract: str) -> dict:
    session = raw.get("session") if isinstance(raw.get("session"), str) else None
    if session is None and isinstance(raw.get("market_session"), str):
        session = raw.get("market_session")
    return {
        "ok": ok,
        "status": status,
        "reason": raw.get("reason") if isinstance(raw.get("reason"), str) else (
            raw.get("detail") if isinstance(raw.get("detail"), str) else None
        ),
        "source": raw.get("source") if isinstance(raw.get("source"), str) else raw.get("source_provider"),
        "source_provider": raw.get("source_provider") if isinstance(raw.get("source_provider"), str) else None,
        "source_verified": raw.get("source_verified") is True,
        "as_of": raw.get("as_of") if isinstance(raw.get("as_of"), str) else None,
        "freshness": raw.get("freshness") if isinstance(raw.get("freshness"), str) else None,
        "coverage": raw.get("coverage"),
        "quality": raw.get("quality") if isinstance(raw.get("quality"), str) else raw.get("data_quality"),
        "license_flags": _flags(raw.get("license_flags")),
        "license_status": raw.get("license_status") if isinstance(raw.get("license_status"), str) else None,
        "model_version": raw.get("model_version") if isinstance(raw.get("model_version"), str) else None,
        "market_session": session,
        "market_open": market_open,
        "is_realtime": is_rt,
        "realtime_entitled": raw.get("realtime_entitled") is True,
        "schema_version": raw.get("schema_version") if isinstance(raw.get("schema_version"), str) else contract,
        "contract": contract,
        "frequency": raw.get("frequency") if isinstance(raw.get("frequency"), str) else None,
        "delay_seconds": finite_number(raw.get("delay_seconds")),
        "archive_report_id": raw.get("archive_report_id") if isinstance(raw.get("archive_report_id"), str) else None,
        "archive_authorized": raw.get("archive_authorized") is True,
        "events": raw.get("events") if isinstance(raw.get("events"), list) else None,
        "data": raw.get("data") if isinstance(raw.get("data"), dict) else None,
    }
