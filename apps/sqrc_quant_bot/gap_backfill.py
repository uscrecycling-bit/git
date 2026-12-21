"""Bounded optional Alpaca minute-bar recovery after a detected same-session gap."""
from __future__ import annotations

import json
import os
from datetime import datetime
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


def fetch_minute_bars(ticker: str, start: datetime, end: datetime, feed: str) -> list[dict]:
    """Fetch at most 1,000 bars for one reconnect gap using existing credentials.

    Caller must opt in with SQRC_ALPACA_GAP_BACKFILL=1. No retries/pagination are
    made here, keeping reconnect requests bounded and never switching feeds.
    """
    key, secret = os.getenv("APCA_API_KEY_ID"), os.getenv("APCA_API_SECRET_KEY")
    if not key or not secret:
        raise RuntimeError("Alpaca credentials missing")
    query = urlencode({"timeframe": "1Min", "start": start.isoformat(), "end": end.isoformat(),
                       "limit": 1000, "sort": "asc", "feed": feed})
    url = f"https://data.alpaca.markets/v2/stocks/{ticker}/bars?{query}"
    request = Request(url, headers={"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret,
                                    "Accept": "application/json"})
    try:
        with urlopen(request, timeout=8) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (HTTPError, URLError, TimeoutError, ValueError) as exc:
        raise RuntimeError(f"minute-bar gap recovery failed: {type(exc).__name__}") from exc
    rows = payload.get("bars", []) if isinstance(payload, dict) else []
    return rows if isinstance(rows, list) else []

