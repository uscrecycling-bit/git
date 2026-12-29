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
    """Return payload, error. Live calls must be a JSON-RPC 2.0 envelope.

    isError wins over structuredContent.ok. A bare dict is not an envelope
    when require_id is set, even if it contains ok=True.
    """
    if not isinstance(raw, dict):
        return {}, "malformed_result"
    if require_id:
        if raw.get("jsonrpc") != "2.0":
            return {}, "rpc_not_envelope"
        if type(raw.get("id")) is not str or raw.get("id") != request_id:
            return {}, "rpc_id_mismatch"
        if raw.get("error") or raw.get("isError") is True:
            return {}, "rpc_error"
        result = raw.get("result")
        if not isinstance(result, dict) or result.get("isError") is True:
            return {}, "rpc_error" if isinstance(result, dict) else "malformed_result"
        content = result.get("structuredContent")
        if not isinstance(content, dict) or content.get("isError") is True:
            return {}, "rpc_error" if isinstance(content, dict) else "malformed_result"
        schema = content.get("schema_version")
        if schema not in {DATA_SCHEMA, "sqrc-bot-readonly-1"}:
            return {}, "unknown_schema"
        return content, None
    rpc = any(key in raw for key in ("jsonrpc", "result", "error", "isError"))
    if not rpc:
        if "id" in raw and str(raw.get("id")) != str(request_id):
            return {}, "rpc_id_mismatch"
        return raw, None
    if "id" in raw and str(raw.get("id")) != str(request_id):
        return {}, "rpc_id_mismatch"
    if raw.get("error") or raw.get("isError") is True:
        return {}, "rpc_error"
    result = raw.get("result") if isinstance(raw.get("result"), dict) else raw
    if isinstance(result, dict) and result.get("isError") is True:
        return {}, "rpc_error"
    content = result.get("structuredContent") if isinstance(result, dict) else None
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
    """Fail closed. Payload flags alone never prove a live session."""
    if row.get("evidence") != "live" or row.get("ok") is not True:
        return False
    if row.get("realtime_entitled") is not True:
        return False
    if row.get("freshness") != "fresh" or row.get("quality") != "fresh":
        return False
    if row.get("stream_status") != "ok":
        return False
    if row.get("connection_mode") not in {"live", "streaming"}:
        return False
    heartbeat = finite_number(row.get("heartbeat_age_seconds"))
    if heartbeat is None or heartbeat < 0 or heartbeat > 90:
        return False
    if row.get("license_status") != "granted" or row.get("source_verified") is not True:
        return False
    flags = [flag for flag in (row.get("license_flags") or []) if isinstance(flag, str)]
    if any(flag in _BLOCK_FLAGS for flag in flags):
        return False
    source = str(row.get("source") or "").lower()
    provider = str(row.get("source_provider") or source).lower()
    if not source or provider in NON_REALTIME_SOURCES or source in NON_REALTIME_SOURCES or "mock" in source:
        return False
    delay = finite_number(row.get("delay_seconds"))
    if delay is None or delay < 0 or delay > _REALTIME_MAX_AGE:
        return False
    current = now or datetime.now(timezone.utc)
    if not _as_of_is_fresh(row.get("as_of"), current):
        return False
    event = _parse_time(row.get("as_of"))
    if event is None or not in_nyse_regular(current) or not in_nyse_regular(event):
        return False
    return True


_NYSE_HOLIDAYS = frozenset({
    "2024-01-01", "2024-01-15", "2024-02-19", "2024-03-29", "2024-05-27",
    "2024-06-19", "2024-07-04", "2024-09-02", "2024-11-28", "2024-12-25",
    "2025-01-01", "2025-01-09", "2025-01-20", "2025-02-17", "2025-04-18",
    "2025-05-26", "2025-06-19", "2025-07-04", "2025-09-01", "2025-11-27",
    "2025-12-25",
    "2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25",
    "2026-06-19", "2026-07-03", "2026-09-07", "2026-11-26", "2026-12-25",
    "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31",
    "2027-06-18", "2027-07-05", "2027-09-06", "2027-11-25", "2027-12-24",
})
_NYSE_EARLY = frozenset({
    "2024-07-03", "2024-11-29", "2024-12-24",
    "2025-07-03", "2025-11-28", "2025-12-24",
    "2026-11-27", "2026-12-24",
    "2027-11-26",
})


def in_nyse_regular(stamp: datetime) -> bool:
    """Weekday regular session in New York. Ignores a caller's market_open flag."""
    try:
        from zoneinfo import ZoneInfo
        local = stamp.astimezone(ZoneInfo("America/New_York"))
    except Exception:
        return False
    if local.weekday() >= 5:
        return False
    day = local.date().isoformat()
    if day in _NYSE_HOLIDAYS:
        return False
    minutes = local.hour * 60 + local.minute
    close = 13 * 60 if day in _NYSE_EARLY else 16 * 60
    return 9 * 60 + 30 <= minutes < close


def _parse_time(value: Any) -> datetime | None:
    if not isinstance(value, str) or len(value) < 19:
        return None
    try:
        stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    return stamp.astimezone(timezone.utc)


def _as_of_is_fresh(value: Any, now: datetime | None) -> bool:
    stamp = _parse_time(value)
    if stamp is None:
        return False
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    age = (current.astimezone(timezone.utc) - stamp).total_seconds()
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
        "connection_mode": raw.get("connection_mode") if isinstance(raw.get("connection_mode"), str) else None,
        "stream_status": raw.get("stream_status") if isinstance(raw.get("stream_status"), str) else None,
        "heartbeat_age_seconds": finite_number(raw.get("heartbeat_age_seconds")),
        "archive_report_id": raw.get("archive_report_id") if isinstance(raw.get("archive_report_id"), str) else None,
        "archive_authorized": raw.get("archive_authorized") is True,
        "events": raw.get("events") if isinstance(raw.get("events"), list) else None,
        "data": raw.get("data") if isinstance(raw.get("data"), dict) else None,
    }
