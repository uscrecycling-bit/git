"""Adapt news evidence that is already inside an authorized payload.

No fetching, no new paid source, and no alert fan-out. Publish time is
never treated as the event time. Missing license flags withhold the text.
"""

from __future__ import annotations

_TRUST = {"primary", "exchange", "regulator", "company", "unknown"}
_ALLOW = {"display_authorized", "research_display_allowed"}
_BLOCK = {
    "no_redistribution",
    "default_denied",
    "not_for_third_party_redistribution",
    "research_only_no_redistribution",
}


def adapt_events(events: list | None, license_flags: list | None = None) -> dict:
    flags = [flag for flag in (license_flags or []) if isinstance(flag, str)]
    rows = list(events or [])
    if any(flag in _BLOCK for flag in flags) or not any(flag in _ALLOW for flag in flags):
        reason = "license_blocks_text" if flags else "license_not_declared"
        if any(flag in _BLOCK for flag in flags):
            reason = "license_blocks_text"
        return {
            "status": "unavailable",
            "reason": reason,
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
