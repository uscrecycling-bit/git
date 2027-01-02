"""Pluggable option-quote backfill for SQRC看盘.

Alpaca has no historical option quotes endpoint (GET /v1beta1/options/quotes
returns 404). Live REST is GET /v1beta1/options/quotes/latest only.

When MASSIVE_API_KEY is present, Massive (formerly Polygon) REST
GET /v3/quotes/{O:OCC}?timestamp.lte=<trade ns>&order=desc&limit=1 returns the
NBBO at or just before the trade. Alpaca latest is the fallback and is labeled
separately so it is never passed off as a live websocket quote.

Unresolved trades stay unknown (`unk` / UI `?`). Nothing is invented.
Observation only. PRODUCTION_WEIGHT stays 0.0. Keys are never logged.
"""
from __future__ import annotations

import json
import os
import threading
import time
from collections import deque
from pathlib import Path
from typing import Callable
from urllib.parse import urlencode

from quant_lab.live_nbbo import parse_latest_quote, parse_quote_ns, ticker_of_contract
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT

assert PRODUCTION_WEIGHT == 0.0

SOURCE_LIVE_WS = "ws"
SOURCE_MASSIVE = "rest"
SOURCE_ALPACA_LATEST = "rest"
SOURCE_NONE = "none"
BACKFILL_SOURCES = frozenset({"rest", "alpaca_latest", "massive_rest", "rest_backfill"})


def short_quote_source(source: str | None) -> str:
    text = str(source or "").strip()
    if text in {"ws", "live_ws", "live", "opra_ws"}:
        return "ws"
    if text in {"rest", "alpaca_latest", "massive_rest", "rest_backfill", "snapshot"}:
        return "rest"
    return "none"

ALPACA_LATEST_URL = "https://data.alpaca.markets/v1beta1/options/quotes/latest"
MASSIVE_QUOTES_URL = "https://api.massive.com/v3/quotes/{ticker}"

DEFAULT_LAG_TOLERANCE_MS = 1000.0
DEFAULT_QUEUE_MAX = 8000
DEFAULT_MAX_PER_MIN = 180  # shared free-tier budget; never above the account cap
DEFAULT_BATCH_MS = 250
DEFAULT_PENDING_MS = 500
DEFAULT_PENDING_MAX = 4000
ALPACA_BATCH = 100
WATCHLIST = (
    "QQQ", "SPY", "IWM", "TSLA", "SPCX", "SPX", "MU", "GOOGL", "NVDA", "AVGO", "VST", "SMH",
)

INDEX_ETF = frozenset({
    "SPX", "SPXW", "SPY", "QQQ", "IWM", "SMH", "SPCX", "DIA", "NDX", "NDXP",
    "RUT", "RUTW", "VIX", "VIXW", "XSP",
})


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return float(default)
    try:
        return float(raw)
    except ValueError:
        return float(default)


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return int(default)
    try:
        return int(raw)
    except ValueError:
        return int(default)


def lag_tolerance_ms() -> float:
    return max(0.0, _env_float("OPTION_BACKFILL_LAG_MS", DEFAULT_LAG_TOLERANCE_MS))


def pending_wait_ms() -> float:
    return max(50.0, min(2000.0, _env_float("OPTION_QUOTE_PENDING_MS", DEFAULT_PENDING_MS)))


def batch_interval_s() -> float:
    ms = _env_float("OPTION_QUOTE_BATCH_MS", DEFAULT_BATCH_MS)
    return max(0.20, min(0.50, ms / 1000.0))


def quote_lag_ms(trade_ns, quote_ns) -> int | None:
    """Signed lag in ms: quote_ts - trade_ts. Positive means the quote is after the trade."""
    if trade_ns is None or quote_ns is None:
        return None
    try:
        return int(round((int(quote_ns) - int(trade_ns)) / 1_000_000.0))
    except (TypeError, ValueError):
        return None


def quote_after_trade(trade_ns, quote_ns) -> bool | None:
    if trade_ns is None or quote_ns is None:
        return None
    try:
        return int(quote_ns) > int(trade_ns)
    except (TypeError, ValueError):
        return None


def massive_enabled() -> bool:
    """Massive stays pluggable and off unless explicitly opted in."""
    flag = os.environ.get("OPTION_QUOTE_MASSIVE", "").strip().lower()
    return flag in {"1", "true", "yes", "on"} and bool(load_massive_key())


def load_massive_key(*, extra_paths: list[Path] | None = None) -> str:
    """Read MASSIVE_API_KEY from env or a local_keys.json-style file. Never logs the value."""
    env = os.environ.get("MASSIVE_API_KEY", "").strip()
    if env:
        return env
    candidates = list(extra_paths or [])
    root = Path(__file__).resolve().parents[1]
    candidates.extend([
        root / "local_keys.json",
        root / "apps" / "sqrc_quant_bot" / "local_keys.json",
        Path.home() / "sqrc" / "local_keys.json",
        Path.home() / ".sqrc" / "local_keys.json",
        Path(os.environ["SQRC_LOCAL_KEYS"]) if os.environ.get("SQRC_LOCAL_KEYS") else None,
    ])
    for path in candidates:
        if path is None:
            continue
        try:
            if not Path(path).is_file():
                continue
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(payload, dict):
            continue
        for key_name in ("MASSIVE_API_KEY", "massive_api_key", "POLYGON_API_KEY", "polygon_api_key"):
            value = str(payload.get(key_name) or "").strip()
            if value:
                return value
    return ""


def massive_configured() -> bool:
    return bool(load_massive_key())


def occ_to_massive(symbol: str) -> str:
    text = str(symbol or "").strip()
    if text.startswith("O:"):
        return text
    return f"O:{text}"


def backfill_premium_floor(symbol: str, *, massive: bool = False) -> float:
    """Alpaca latest covers every recorded trade. An optional floor can still raise the bar."""
    optional = os.environ.get("OPTION_BACKFILL_OPTIONAL_MIN", "").strip()
    if optional:
        try:
            return max(0.0, float(optional))
        except ValueError:
            pass
    if os.environ.get("OPTION_BACKFILL_ALPACA_LARGE_ONLY", "0").strip() in {"1", "true", "True"}:
        ticker = ticker_of_contract(symbol)
        return 1_000_000.0 if ticker in INDEX_ETF else 250_000.0
    _ = massive
    return 0.0


def usable_for_direction(trade_ns, quote_ns, *, tolerance_ms: float | None = None) -> bool:
    lag = quote_lag_ms(trade_ns, quote_ns)
    if lag is None:
        return False
    limit = lag_tolerance_ms() if tolerance_ms is None else float(tolerance_ms)
    return abs(lag) <= limit


def watchlist_ticker(symbol: str, ticker: str | None = None) -> bool:
    name = str(ticker or ticker_of_contract(symbol) or "").upper()
    return name in WATCHLIST or name == "SPXW"


class RateLimiter:
    """Sliding one-minute window. Thread-safe. Default stays well under 10,000/min."""

    def __init__(self, max_per_min: int | None = None, clock: Callable[[], float] | None = None):
        self.max_per_min = max(1, int(max_per_min if max_per_min is not None else _env_int("OPTION_BACKFILL_MAX_PER_MIN", DEFAULT_MAX_PER_MIN)))
        self._clock = clock or time.monotonic
        self._hits: deque[float] = deque()
        self._lock = threading.Lock()
        self.blocked = 0

    def allow(self) -> bool:
        now = float(self._clock())
        with self._lock:
            cutoff = now - 60.0
            while self._hits and self._hits[0] < cutoff:
                self._hits.popleft()
            if len(self._hits) >= self.max_per_min:
                self.blocked += 1
                return False
            self._hits.append(now)
            return True

    def wait(self, timeout_s: float = 2.0) -> bool:
        deadline = float(self._clock()) + max(0.0, float(timeout_s))
        while True:
            if self.allow():
                return True
            if float(self._clock()) >= deadline:
                return False
            time.sleep(0.01)


def parse_massive_quote(payload: dict | None, trade_ns: int) -> dict | None:
    """Take the newest Massive quote with sip_timestamp <= trade_ns. Never invents prices."""
    if not isinstance(payload, dict):
        return None
    rows = payload.get("results")
    if not isinstance(rows, list) or not rows:
        return None
    chosen = None
    for row in rows:
        if not isinstance(row, dict):
            continue
        q_ns = parse_quote_ns(row.get("sip_timestamp", row.get("participant_timestamp")))
        bid = row.get("bid_price", row.get("bid"))
        ask = row.get("ask_price", row.get("ask"))
        parsed = parse_latest_quote({
            "bid": bid, "ask": ask, "quote_ts": q_ns,
            "bid_size": row.get("bid_size"), "ask_size": row.get("ask_size"),
        })
        if not parsed:
            continue
        if int(parsed["quote_ts"]) > int(trade_ns):
            continue
        if chosen is None or int(parsed["quote_ts"]) >= int(chosen["quote_ts"]):
            chosen = parsed
    return chosen


def parse_alpaca_latest(payload: dict | None, symbol: str) -> dict | None:
    if not isinstance(payload, dict):
        return None
    quotes = payload.get("quotes") if isinstance(payload.get("quotes"), dict) else payload
    raw = None
    if isinstance(quotes, dict):
        raw = quotes.get(symbol) or quotes.get(str(symbol))
        if raw is None and "bp" in quotes:
            raw = quotes
    return parse_latest_quote(raw if isinstance(raw, dict) else None)


class MassiveQuoteProvider:
    name = SOURCE_MASSIVE

    def __init__(self, key: str | None = None, http_get: Callable | None = None, timeout: float = 4.0):
        self._key = (key if key is not None else load_massive_key()).strip()
        self._http_get = http_get
        self.timeout = float(timeout)

    @property
    def available(self) -> bool:
        if not self._key:
            return False
        # Tests pass an explicit key. Live use also requires OPTION_QUOTE_MASSIVE=1.
        if self._http_get is not None:
            return True
        return massive_enabled()

    def fetch(self, symbol: str, trade_ns: int) -> dict | None:
        if not self._key:
            return None
        ticker = occ_to_massive(symbol)
        params = {
            "timestamp.lte": str(int(trade_ns)),
            "order": "desc",
            "sort": "timestamp",
            "limit": "1",
        }
        url = MASSIVE_QUOTES_URL.format(ticker=ticker)
        headers = {"Authorization": f"Bearer {self._key}"}
        getter = self._http_get or _default_get
        # Prefer Authorization header. apiKey query is supported as a fallback by the caller mock.
        payload = getter(url, params=params, headers=headers, timeout=self.timeout)
        parsed = parse_massive_quote(payload, int(trade_ns))
        if not parsed:
            return None
        return {
            **parsed,
            "quote_source": SOURCE_MASSIVE,
            "quote_lag_ms": quote_lag_ms(trade_ns, parsed["quote_ts"]),
            "quote_after_trade": quote_after_trade(trade_ns, parsed["quote_ts"]),
        }


class AlpacaLatestQuoteProvider:
    name = SOURCE_ALPACA_LATEST

    def __init__(self, http_get: Callable | None = None, headers: dict | None = None, timeout: float = 4.0):
        self._http_get = http_get
        self._headers = headers
        self.timeout = float(timeout)

    @property
    def available(self) -> bool:
        if self._headers is not None:
            return True
        return bool(os.environ.get("APCA_API_KEY_ID") and os.environ.get("APCA_API_SECRET_KEY"))

    def _headers_or_env(self) -> dict | None:
        if self._headers is not None:
            return self._headers
        try:
            from quant_lab import alpaca_data as ad
            return ad._headers()
        except Exception:
            return None

    def fetch_many(self, symbols: list[str]) -> dict[str, dict]:
        headers = self._headers_or_env()
        if headers is None:
            return {}
        getter = self._http_get or _default_get
        out: dict[str, dict] = {}
        names = [str(s) for s in symbols if s]
        for i in range(0, len(names), ALPACA_BATCH):
            batch = names[i:i + ALPACA_BATCH]
            if getter is not _default_get:
                from quant_lab.alpaca_rate_budget import acquire
                acquire()
            payload = getter(
                ALPACA_LATEST_URL,
                params={"symbols": ",".join(batch), "feed": __import__("quant_lab.alpaca_tier", fromlist=["option_feed"]).option_feed()},
                headers=headers,
                timeout=self.timeout,
            )
            for symbol in batch:
                parsed = parse_alpaca_latest(payload, symbol)
                if parsed:
                    out[symbol] = parsed
        return out

    def fetch(self, symbol: str, trade_ns: int) -> dict | None:
        parsed = self.fetch_many([symbol]).get(symbol)
        if not parsed:
            return None
        return {
            **parsed,
            "quote_source": SOURCE_ALPACA_LATEST,
            "quote_lag_ms": quote_lag_ms(trade_ns, parsed["quote_ts"]),
            "quote_after_trade": quote_after_trade(trade_ns, parsed["quote_ts"]),
        }


def _default_get(url, *, params=None, headers=None, timeout=4.0):
    import requests
    from quant_lab.alpaca_rate_budget import acquire

    acquire()
    response = requests.get(url, params=params, headers=headers or {}, timeout=timeout)
    response.raise_for_status()
    return response.json()


class QuoteBackfillService:
    """Bounded, rate-limited backfill queue. Large notionals are dequeued first."""

    def __init__(
        self,
        *,
        massive: MassiveQuoteProvider | None = None,
        alpaca: AlpacaLatestQuoteProvider | None = None,
        limiter: RateLimiter | None = None,
        queue_max: int | None = None,
        on_result: Callable[[dict], None] | None = None,
    ):
        self.massive = massive if massive is not None else MassiveQuoteProvider()
        self.alpaca = alpaca if alpaca is not None else AlpacaLatestQuoteProvider()
        self.limiter = limiter if limiter is not None else RateLimiter(
            max_per_min=_env_int("OPTION_BACKFILL_MAX_PER_MIN", DEFAULT_MAX_PER_MIN)
        )
        self.queue_max = max(8, int(queue_max if queue_max is not None else _env_int("OPTION_BACKFILL_QUEUE", DEFAULT_QUEUE_MAX)))
        self.on_result = on_result
        self._lock = threading.Lock()
        self._queue: list[dict] = []
        self._queued_keys: set[str] = set()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.stats = {
            "queued": 0,
            "done": 0,
            "errors": 0,
            "dropped": 0,
            "massive_hits": 0,
            "alpaca_hits": 0,
            "misses": 0,
        }

    @property
    def massive_on(self) -> bool:
        return bool(self.massive and self.massive.available)

    def snapshot_stats(self) -> dict:
        with self._lock:
            queued = len(self._queue)
        return {
            "backfill_queue": queued,
            "backfill_errors": int(self.stats["errors"]),
            "backfill_done": int(self.stats["done"]),
            "backfill_dropped": int(self.stats["dropped"]),
            "backfill_provider": SOURCE_MASSIVE if self.massive_on else SOURCE_ALPACA_LATEST,
            "rate_blocked": int(self.limiter.blocked),
        }

    def enqueue(self, trade: dict) -> bool:
        symbol = str(trade.get("symbol") or "")
        trade_ns = trade.get("ns", trade.get("execution_ts", trade.get("trade_ns")))
        price, size = trade.get("price"), trade.get("size")
        if not symbol or trade_ns is None or price is None or size is None:
            return False
        premium = trade.get("premium", trade.get("money"))
        if premium is None:
            try:
                premium = float(price) * float(size) * 100.0
            except (TypeError, ValueError):
                premium = 0.0
        floor = backfill_premium_floor(symbol, massive=self.massive_on)
        if float(premium or 0.0) < float(floor):
            return False
        key = f"{symbol}|{int(trade_ns)}|{float(price):.8f}|{int(size)}"
        item = {
            "key": key,
            "symbol": symbol,
            "ns": int(trade_ns),
            "price": float(price),
            "size": float(size),
            "premium": float(premium or 0.0),
            "ticker": trade.get("ticker") or ticker_of_contract(symbol),
        }
        with self._lock:
            if key in self._queued_keys:
                return False
            if len(self._queue) >= self.queue_max:
                # Drop the smallest queued notional if the new trade is larger.
                self._queue.sort(key=lambda row: (row["premium"], row["ns"]))
                victim = self._queue[0]
                if item["premium"] <= victim["premium"]:
                    self.stats["dropped"] += 1
                    return False
                dropped = self._queue.pop(0)
                self._queued_keys.discard(dropped["key"])
                self.stats["dropped"] += 1
            self._queue.append(item)
            self._queued_keys.add(key)
            self.stats["queued"] += 1
        return True

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="option-quote-backfill", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def process_batch(self) -> list[dict]:
        """Micro-batch Alpaca latest quotes, up to 100 symbols per HTTP call. Large trades first."""
        items = self._pop_many(limit=400)
        if not items:
            return []
        items.sort(key=lambda row: (-row["premium"], row["ns"]))
        quotes_by_symbol: dict[str, dict] = {}
        if self.massive_on:
            for item in items:
                if not self.limiter.allow():
                    self._requeue(item)
                    continue
                try:
                    got = self.massive.fetch(item["symbol"], item["ns"])
                except Exception:
                    self.stats["errors"] += 1
                    got = None
                if got:
                    quotes_by_symbol[item["key"]] = got
        missing = [item for item in items if item["key"] not in quotes_by_symbol]
        symbols = list(dict.fromkeys(item["symbol"] for item in missing))
        alpaca_quotes: dict[str, dict] = {}
        if missing and self.alpaca and self.alpaca.available:
            for i in range(0, len(symbols), ALPACA_BATCH):
                if not self.limiter.allow():
                    break
                batch_syms = symbols[i:i + ALPACA_BATCH]
                try:
                    alpaca_quotes.update(self.alpaca.fetch_many(batch_syms))
                except Exception:
                    self.stats["errors"] += 1
        results = []
        for item in items:
            quote = quotes_by_symbol.get(item["key"])
            if quote is None and item["symbol"] in alpaca_quotes:
                parsed = alpaca_quotes[item["symbol"]]
                quote = {
                    **parsed,
                    "quote_source": SOURCE_ALPACA_LATEST,
                    "quote_lag_ms": quote_lag_ms(item["ns"], parsed["quote_ts"]),
                    "quote_after_trade": quote_after_trade(item["ns"], parsed["quote_ts"]),
                }
            if not quote:
                self.stats["misses"] += 1
                self.stats["done"] += 1
                result = {
                    **item, "quote": None, "quote_source": SOURCE_NONE,
                    "quote_lag_ms": None, "quote_after_trade": None, "usable": False,
                }
            else:
                source = quote.get("quote_source")
                if source == SOURCE_MASSIVE:
                    self.stats["massive_hits"] += 1
                elif source == SOURCE_ALPACA_LATEST:
                    self.stats["alpaca_hits"] += 1
                usable = usable_for_direction(item["ns"], quote.get("quote_ts"))
                result = {
                    **item, "quote": quote, "quote_source": source,
                    "quote_lag_ms": quote.get("quote_lag_ms"),
                    "quote_after_trade": quote.get("quote_after_trade"),
                    "usable": usable,
                }
                self.stats["done"] += 1
            if self.on_result:
                try:
                    self.on_result(result)
                except Exception:
                    self.stats["errors"] += 1
            results.append(result)
        return results

    def process_one(self) -> dict | None:
        item = self._pop()
        if item is None:
            return None
        if not self.limiter.allow():
            self._requeue(item)
            return None
        try:
            quote = self._fetch(item)
        except Exception:
            self.stats["errors"] += 1
            return None
        if not quote:
            self.stats["misses"] += 1
            self.stats["done"] += 1
            result = {**item, "quote": None, "quote_source": "", "quote_lag_ms": None, "usable": False}
        else:
            source = quote.get("quote_source")
            if source == SOURCE_MASSIVE:
                self.stats["massive_hits"] += 1
            elif source == SOURCE_ALPACA_LATEST:
                self.stats["alpaca_hits"] += 1
            lag = quote.get("quote_lag_ms")
            usable = usable_for_direction(item["ns"], quote.get("quote_ts"))
            result = {**item, "quote": quote, "quote_source": source, "quote_lag_ms": lag, "usable": usable}
            self.stats["done"] += 1
        if self.on_result:
            try:
                self.on_result(result)
            except Exception:
                self.stats["errors"] += 1
        return result

    def drain(self, limit: int = 10_000) -> list[dict]:
        out = []
        for _ in range(max(0, int(limit))):
            got = self.process_one()
            if got is None:
                break
            out.append(got)
        return out

    def _fetch(self, item: dict) -> dict | None:
        if self.massive_on:
            got = self.massive.fetch(item["symbol"], item["ns"])
            if got:
                return got
        if self.alpaca and self.alpaca.available:
            return self.alpaca.fetch(item["symbol"], item["ns"])
        return None

    def _pop(self) -> dict | None:
        got = self._pop_many(limit=1)
        return got[0] if got else None

    def _pop_many(self, limit: int = 400) -> list[dict]:
        with self._lock:
            if not self._queue:
                return []
            self._queue.sort(key=lambda row: (-row["premium"], row["ns"]))
            take = self._queue[: max(1, int(limit))]
            self._queue = self._queue[len(take):]
            for item in take:
                self._queued_keys.discard(item["key"])
            return take

    def _requeue(self, item: dict) -> None:
        with self._lock:
            if item["key"] in self._queued_keys:
                return
            if len(self._queue) >= self.queue_max:
                self.stats["dropped"] += 1
                return
            self._queue.append(item)
            self._queued_keys.add(item["key"])

    def _run(self) -> None:
        interval = batch_interval_s()
        while not self._stop.is_set():
            got = self.process_batch()
            if not got:
                self._stop.wait(interval)
            else:
                self._stop.wait(min(interval, 0.05))


def massive_quote_url(symbol: str, trade_ns: int, *, api_key: str | None = None) -> str:
    """Helper for tests / docs. Production calls use the Authorization header."""
    params = {"timestamp.lte": str(int(trade_ns)), "order": "desc", "sort": "timestamp", "limit": "1"}
    if api_key:
        params["apiKey"] = api_key
    return MASSIVE_QUOTES_URL.format(ticker=occ_to_massive(symbol)) + "?" + urlencode(params)
