"""Adapt news evidence that is already inside an authorized payload.

No fetching, no new paid source, and no alert fan-out. Publish time is
never treated as the event time.
"""

from __future__ import annotations

_TRUST = {"primary", "exchange", "regulator", "company", "unknown"}


def adapt_events(events: list | None, license_flags: list | None = None) -> dict:
    flags = list(license_flags or [])
    rows = list(events or [])
    if any(flag in flags for flag in ("no_redistribution", "default_denied")):
        return {
            "status": "unavailable",
            "reason": "license_blocks_text",
            "items": [],
            "count_withheld": len(rows),
        }
    kept: list[dict] = []
    seen: set[tuple] = set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        source = row.get("source")
        title = row.get("title")
        if not isinstance(source, str) or not isinstance(title, str) or not source or not title:
            continue
        event_time = row.get("event_time") if isinstance(row.get("event_time"), str) else None
        published_at = row.get("published_at") if isinstance(row.get("published_at"), str) else None
        key = (source, title, event_time)
        if key in seen:
            continue
        seen.add(key)
        trust = row.get("trust") if row.get("trust") in _TRUST else "unknown"
        kept.append({
            "source": source,
            "title": title,
            "published_at": published_at,
            "event_time": event_time,
            "trust": trust,
            "event_time_known": event_time is not None,
        })
    if not kept:
        return {"status": "unavailable", "reason": "no_authorized_events", "items": [], "count_withheld": 0}
    return {"status": "ok", "reason": None, "items": kept, "count_withheld": 0}
