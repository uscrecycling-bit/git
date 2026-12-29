"""Binance market-data endpoints for the home-PC recorder.

Ohio / US PCs get HTTP 451 from api.binance.com and fapi.binance.com.
Official public market data:
  REST  https://data-api.binance.vision
  WS    wss://data-stream.binance.vision
Fallback: Binance.US https://api.binance.us and wss://stream.binance.us:9443.

cryptofeed's Binance class hard-codes the global hosts. A subclass can replace
websocket_endpoints and rest_endpoints; no native client is required.
"""
from __future__ import annotations

import os
import urllib.error
import urllib.request

VISION_REST = "https://data-api.binance.vision"
VISION_WS = "wss://data-stream.binance.vision"
US_REST = "https://api.binance.us"
US_WS = "wss://stream.binance.us:9443"
GLOBAL_REST = "https://api.binance.com"
PROBE_PATH = "/api/v3/exchangeInfo?symbol=BTCUSDT"
GEO_BLOCK_STATUS = "geo_blocked"
GEO_BACKOFF_SECONDS = 300.0
PROBE_TIMEOUT = 8.0

VENUES = {
    "vision": {"rest": VISION_REST, "ws": VISION_WS, "source": "binance"},
    "us": {"rest": US_REST, "ws": US_WS, "source": "binance.us"},
}


class GeoBlockedError(RuntimeError):
    """Raised when every configured Binance market-data host returns HTTP 451."""


def is_geo_blocked(exc: BaseException | None = None, status: int | None = None, text: str = "") -> bool:
    if status == 451:
        return True
    blob = f"{text} {exc or ''}"
    return "451" in blob


def probe_url(url: str, timeout: float = PROBE_TIMEOUT) -> int:
    req = urllib.request.Request(url, method="GET", headers={"User-Agent": "sqrc-crypto-recorder"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(getattr(resp, "status", 200) or 200)
    except urllib.error.HTTPError as exc:
        return int(exc.code)
    except Exception:  # noqa: BLE001
        return 0


def venue_order(raw: str | None = None) -> list[str]:
    choice = (raw if raw is not None else os.environ.get("CRYPTO_BINANCE_VENUE", "auto")).strip().lower()
    if choice in {"vision", "us"}:
        return [choice]
    if choice in {"us-first", "binance.us"}:
        return ["us", "vision"]
    return ["vision", "us"]


def select_venue(probe=probe_url, order: list[str] | None = None) -> dict:
    """Pick the first reachable market-data venue. 451 on every host is geo_blocked."""
    blocked = []
    last = []
    for name in order or venue_order():
        info = dict(VENUES[name])
        info["name"] = name
        code = int(probe(info["rest"] + PROBE_PATH) or 0)
        info["http_status"] = code
        last.append(info)
        if code == 200:
            return info
        if code == 451:
            blocked.append(name)
    if blocked and len(blocked) == len(last):
        raise GeoBlockedError("HTTP 451 from " + ",".join(blocked))
    raise ConnectionError("no Binance market-data host reachable: " + ",".join(
        f"{item['name']}={item['http_status']}" for item in last
    ))


def cryptofeed_binance_class(venue: dict):
    """Subclass cryptofeed Binance so REST snapshots and websocket use the chosen host."""
    from cryptofeed.connection import RestEndpoint, Routes, WebsocketEndpoint
    from cryptofeed.exchanges import Binance

    rest = venue["rest"]
    ws = venue["ws"]

    class BinanceMarketData(Binance):
        websocket_endpoints = [WebsocketEndpoint(ws)]
        rest_endpoints = [RestEndpoint(
            rest,
            routes=Routes("/api/v3/exchangeInfo", l2book="/api/v3/depth?symbol={}&limit={}"),
        )]

    BinanceMarketData.__name__ = f"BinanceMarketData_{venue['name']}"
    return BinanceMarketData
