"""Pause historical flow API work during the close-time focus collection window."""
from __future__ import annotations

import os
import time
from datetime import datetime
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")


def quiet_window_end(now: datetime) -> datetime | None:
    """Return the end of weekday 16:00–17:00 ET, or None outside the window."""
    local = now.replace(tzinfo=ET) if now.tzinfo is None else now.astimezone(ET)
    if local.weekday() < 5 and local.hour == 16:
        return local.replace(hour=17, minute=0, second=0, microsecond=0)
    return None


def wait_for_alpaca_capacity(*, now_fn=datetime.now, sleep_fn=time.sleep) -> float:
    """Wait out the historical-collection quiet window. Focus flow may opt in."""
    if os.getenv("FLOW_ALLOW_DURING_QUIET_HOUR") == "1":
        return 0.0
    waited = 0.0
    while True:
        now = now_fn(ET)
        end = quiet_window_end(now)
        if end is None:
            return waited
        seconds = max(0.0, (end - now.astimezone(ET)).total_seconds())
        if seconds <= 0:
            return waited
        sleep_fn(seconds)
        waited += seconds
