"""暗池大单方向补全：成交当时 NBBO 缺失时，按固定顺序回补，尽量不留 `?`。

顺序（确定性，观察用，不构成投资建议）：
1. 成交当时 NBBO（调用方已写入的 bid/ask，quote_source=NBBO）
2. 历史 SIP NBBO：Alpaca `/v2/stocks/{symbol}/quotes` feed=sip，取成交时刻及之前、有界回看内最近一条
3. Lee-Ready tick：同一标的、成交时刻及之前最近一笔不同成交价；零涨跌沿用上一非零 tick
4. 收盘参照：成交前最近一笔常规时段成交 / 官方收盘价；价格相等则用当日最后非零 tick

查询按 (symbol, ts-bucket) 缓存，遵守 APCA_MIN_INTERVAL。网络失败不抛到实时循环。
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pandas as pd

from quant_lab import alpaca_data as ad
from quant_lab.live_flow_view import dark_side

HIST_NBBO_LOOKBACK_S = 60.0
TICK_LOOKBACK_S = 300.0
TICK_LOOKBACK_MAX_S = 1800.0
QUOTE_BUCKET_NS = 1_000_000_000  # 1 秒
RESOLVE_BATCH = 8
MISS_TTL_S = 30.0

_PACE_LOCK = threading.Lock()
_PACE_LAST = [0.0]


def _iso_ns(t: pd.Timestamp) -> str:
    t = pd.Timestamp(t)
    if t.tzinfo is None:
        t = t.tz_localize(ad.NY)
    t = t.tz_convert("UTC")
    return t.strftime("%Y-%m-%dT%H:%M:%S.") + f"{t.microsecond * 1000 + t.nanosecond:09d}Z"


def _pace() -> None:
    """Respect APCA_MIN_INTERVAL even when a shared requests session is used."""
    with _PACE_LOCK:
        wait = _PACE_LAST[0] + float(ad.MIN_INTERVAL) - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _PACE_LAST[0] = time.monotonic()


def ts_bucket(ns: int, width: int = QUOTE_BUCKET_NS) -> int:
    return int(ns) // int(width)


def row_timestamp(row: dict) -> pd.Timestamp | None:
    at = row.get("at")
    if at is not None:
        try:
            t = pd.Timestamp(at)
            if t.tzinfo is None:
                t = t.tz_localize(ad.NY)
            return t.tz_convert(ad.NY)
        except Exception:  # noqa: BLE001
            pass
    ns = row.get("ns")
    if ns is None:
        return None
    try:
        return pd.Timestamp(int(ns), tz="UTC").tz_convert(ad.NY)
    except Exception:  # noqa: BLE001
        return None


def session_bounds_for(ts: pd.Timestamp, bounds=None):
    if bounds and len(bounds) >= 2 and bounds[0] is not None and bounds[1] is not None:
        return pd.Timestamp(bounds[0]), pd.Timestamp(bounds[1])
    day = ts.tz_convert(ad.NY).normalize()
    return day + pd.Timedelta(hours=9, minutes=30), day + pd.Timedelta(hours=16)


class DirCache:
    """In-memory + optional disk cache keyed by (kind, symbol, bucket)."""

    def __init__(self, directory: str | Path | None = None):
        self.directory = Path(directory) if directory else None
        self._lock = threading.Lock()
        self._data: dict[str, dict] = {}
        self._miss: dict[str, float] = {}
        self._dirty = False
        self.hits = 0
        self.misses = 0
        self.fetches = 0
        if self.directory:
            self.load()

    @staticmethod
    def key(kind: str, symbol: str, bucket) -> str:
        return f"{kind}|{str(symbol).upper()}|{bucket}"

    def load(self) -> None:
        if not self.directory:
            return
        path = self.directory / "cache.json"
        if not path.is_file():
            return
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return
        if isinstance(raw, dict):
            with self._lock:
                self._data.update({str(k): v for k, v in raw.items() if isinstance(v, dict)})

    def save(self) -> None:
        if not self.directory or not self._dirty:
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / "cache.json"
        tmp = path.with_name(path.name + ".tmp")
        with self._lock:
            payload = dict(self._data)
            self._dirty = False
        tmp.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        tmp.replace(path)

    def get(self, kind: str, symbol: str, bucket):
        k = self.key(kind, symbol, bucket)
        with self._lock:
            got = self._data.get(k)
            if got is not None:
                self.hits += 1
                return dict(got)
            until = self._miss.get(k)
            if until and until > time.monotonic():
                self.hits += 1
                return None
            self.misses += 1
            return False  # sentinel: not cached

    def put(self, kind: str, symbol: str, bucket, value: dict | None) -> None:
        k = self.key(kind, symbol, bucket)
        with self._lock:
            if value is None:
                self._miss[k] = time.monotonic() + MISS_TTL_S
                return
            self._data[k] = dict(value)
            self._miss.pop(k, None)
            self._dirty = True

    def mark_fetch(self) -> None:
        with self._lock:
            self.fetches += 1


def fetch_hist_quote(symbol: str, ts: pd.Timestamp, lookback_s: float = HIST_NBBO_LOOKBACK_S, session=None) -> dict | None:
    """Latest SIP NBBO at or before ts, within lookback_s. Returns {bp, ap, t} or None."""
    start = ts - pd.Timedelta(seconds=float(lookback_s))
    params = {"start": _iso_ns(start), "end": _iso_ns(ts + pd.Timedelta(nanoseconds=1)),
              "limit": 100, "feed": "sip", "sort": "desc"}
    _pace()
    try:
        quotes = ad._get(f"{ad.BASE}/{symbol}/quotes", params, session).get("quotes") or []
    except Exception:  # noqa: BLE001
        return None
    for q in quotes:
        try:
            qt = pd.Timestamp(q["t"])
        except Exception:  # noqa: BLE001
            continue
        if qt.tzinfo is None:
            qt = qt.tz_localize("UTC")
        if qt > ts.tz_convert("UTC"):
            continue
        bp, ap = q.get("bp") or 0, q.get("ap") or 0
        try:
            bp, ap = float(bp), float(ap)
        except (TypeError, ValueError):
            continue
        if bp > 0 and ap > 0 and ap >= bp:
            return {"bp": bp, "ap": ap, "t": q.get("t")}
    return None


def fetch_prev_trade(symbol: str, ts: pd.Timestamp, price: float, lookback_s: float = TICK_LOOKBACK_S,
                     session=None) -> dict | None:
    """Previous distinct-price SIP trade at or before ts. Also returns last non-zero tick dir."""
    start = ts - pd.Timedelta(seconds=float(lookback_s))
    params = {"start": _iso_ns(start), "end": _iso_ns(ts + pd.Timedelta(nanoseconds=1)),
              "limit": 1000, "feed": "sip", "sort": "desc"}
    _pace()
    try:
        trades = ad._get(f"{ad.BASE}/{symbol}/trades", params, session).get("trades") or []
    except Exception:  # noqa: BLE001
        return None
    prev = None
    last_tick = None
    seen_px = None
    # trades are newest-first when sort=desc
    ordered = []
    for tr in trades:
        try:
            tt = pd.Timestamp(tr["t"])
            px = float(tr["p"])
        except Exception:  # noqa: BLE001
            continue
        if tt.tzinfo is None:
            tt = tt.tz_localize("UTC")
        if tt > ts.tz_convert("UTC"):
            continue
        ordered.append((tt, px))
    ordered.sort(key=lambda x: x[0])  # oldest → newest, causal
    for _, px in ordered:
        if seen_px is None:
            seen_px = px
            continue
        if px != seen_px:
            last_tick = "buy" if px > seen_px else "sell"
            seen_px = px
        if abs(px - float(price)) > 1e-9:
            prev = px
    if prev is None and last_tick is None:
        return None
    return {"prev": prev, "last_tick_dir": last_tick}


def fetch_close_ref(symbol: str, ts: pd.Timestamp, bounds=None, session=None) -> dict | None:
    """Most recent regular-session last trade / official close before the print."""
    open_, close = session_bounds_for(ts, bounds)
    end = min(ts, close)
    start = open_
    if ts < open_:
        # 夜盘 / 盘前：用上一常规时段收盘。向前找最多 5 个日历日的日 K。
        day_end = (open_ - pd.Timedelta(days=1)).tz_convert(ad.NY)
        params = {"symbols": symbol, "timeframe": "1Day", "start": ad._iso(day_end - pd.Timedelta(days=7)),
                  "end": ad._iso(open_), "limit": 10, "feed": "sip", "adjustment": "raw"}
        _pace()
        try:
            bars = (ad._get(f"{ad.BASE}/bars", params, session).get("bars") or {}).get(symbol) or []
        except Exception:  # noqa: BLE001
            bars = []
        close_px = None
        for b in bars:
            try:
                close_px = float(b["c"])
            except Exception:  # noqa: BLE001
                continue
        if close_px and close_px > 0:
            return {"close_ref": close_px, "last_tick_dir": None}
        return None
    params = {"start": _iso_ns(start), "end": _iso_ns(end + pd.Timedelta(nanoseconds=1)),
              "limit": 1, "feed": "sip", "sort": "desc"}
    _pace()
    last_px, last_tick = None, None
    try:
        trades = ad._get(f"{ad.BASE}/{symbol}/trades", params, session).get("trades") or []
    except Exception:  # noqa: BLE001
        trades = []
    for tr in trades:
        try:
            tt = pd.Timestamp(tr["t"])
            px = float(tr["p"])
        except Exception:  # noqa: BLE001
            continue
        if tt.tzinfo is None:
            tt = tt.tz_localize("UTC")
        if tt <= end.tz_convert("UTC") and px > 0:
            last_px = px
            break
    # last non-zero tick of the session up to the print
    tick_params = {"start": _iso_ns(max(start, end - pd.Timedelta(seconds=TICK_LOOKBACK_S))),
                   "end": _iso_ns(end + pd.Timedelta(nanoseconds=1)),
                   "limit": 1000, "feed": "sip", "sort": "asc"}
    _pace()
    try:
        window = ad._get(f"{ad.BASE}/{symbol}/trades", tick_params, session).get("trades") or []
    except Exception:  # noqa: BLE001
        window = []
    prev_px = None
    for tr in window:
        try:
            px = float(tr["p"])
        except Exception:  # noqa: BLE001
            continue
        if prev_px is not None and px != prev_px:
            last_tick = "buy" if px > prev_px else "sell"
        prev_px = px
    if last_px is None:
        bar_params = {"symbols": symbol, "timeframe": "1Day",
                      "start": ad._iso(open_ - pd.Timedelta(days=1)), "end": ad._iso(close + pd.Timedelta(hours=1)),
                      "limit": 5, "feed": "sip", "adjustment": "raw"}
        _pace()
        try:
            bars = (ad._get(f"{ad.BASE}/bars", bar_params, session).get("bars") or {}).get(symbol) or []
        except Exception:  # noqa: BLE001
            bars = []
        for b in bars:
            try:
                last_px = float(b["c"])
            except Exception:  # noqa: BLE001
                continue
    if last_px is None or last_px <= 0:
        return None
    return {"close_ref": last_px, "last_tick_dir": last_tick}


def _cached_fetch(cache: DirCache | None, kind: str, symbol: str, bucket, fetcher):
    if cache is not None:
        hit = cache.get(kind, symbol, bucket)
        if hit is not False:
            return hit
        cache.mark_fetch()
    got = fetcher()
    if cache is not None:
        cache.put(kind, symbol, bucket, got)
    return got


def needs_resolution(row: dict) -> bool:
    got = dark_side(row)
    return got.get("dir") not in ("buy", "sell")


def apply_side_fields(row: dict) -> dict:
    """Write dir_source / confidence / consistent side onto the row from dark_side."""
    got = dark_side(row)
    row["dir_source"] = got.get("dir_source") or ""
    row["dir_confidence"] = got.get("dir_confidence") or ""
    row["side"] = {"buy": "bull", "sell": "bear"}.get(got.get("dir"), "unk")
    return got


def resolve_row(row: dict, *, cache: DirCache | None = None, session=None, bounds=None,
                allow_network: bool = True,
                fetch_quote=None, fetch_tick=None, fetch_close=None) -> dict:
    """Fill missing quote / prev / close_ref on the row, then classify. Mutates row."""
    fetch_quote = fetch_quote or fetch_hist_quote
    fetch_tick = fetch_tick or fetch_prev_trade
    fetch_close = fetch_close or fetch_close_ref
    symbol = str(row.get("ticker") or row.get("symbol") or "").upper()
    ts = row_timestamp(row)
    price = row.get("price")
    try:
        price = float(price)
    except (TypeError, ValueError):
        price = None

    got = dark_side(row)
    if got.get("dir") in ("buy", "sell"):
        apply_side_fields(row)
        return dark_side(row)

    if not allow_network or not symbol or ts is None or price is None:
        apply_side_fields(row)
        return dark_side(row)

    ns = int(row["ns"]) if row.get("ns") is not None else int(ts.tz_convert("UTC").value)
    bucket = ts_bucket(ns)

    # a. Historical SIP NBBO
    q = row.get("q")
    has_quote = False
    if isinstance(q, (list, tuple)) and len(q) >= 2:
        try:
            has_quote = float(q[0] or 0) > 0 and float(q[1] or 0) > 0
        except (TypeError, ValueError):
            has_quote = False
    if not has_quote:
        quote = _cached_fetch(cache, "quote", symbol, bucket,
                              lambda: fetch_quote(symbol, ts, HIST_NBBO_LOOKBACK_S, session))
        if quote and quote.get("bp") and quote.get("ap"):
            row["q"] = (float(quote["bp"]), float(quote["ap"]))
            row["quote_source"] = "HIST_NBBO"
            got = dark_side(row)
            if got.get("dir") in ("buy", "sell"):
                apply_side_fields(row)
                if cache:
                    cache.save()
                return dark_side(row)

    # b. Lee-Ready tick vs previous distinct SIP trade
    prev = row.get("prev")
    if prev is None:
        prev = row.get("prev_price")
    if prev is None:
        tick = _cached_fetch(cache, "tick", symbol, bucket,
                             lambda: fetch_tick(symbol, ts, price, TICK_LOOKBACK_S, session))
        if (not tick or tick.get("prev") is None) and TICK_LOOKBACK_MAX_S > TICK_LOOKBACK_S:
            tick = _cached_fetch(cache, "tickmax", symbol, bucket,
                                 lambda: fetch_tick(symbol, ts, price, TICK_LOOKBACK_MAX_S, session))
        if tick:
            if tick.get("prev") is not None:
                row["prev"] = float(tick["prev"])
            if tick.get("last_tick_dir") in ("buy", "sell"):
                row["last_tick_dir"] = tick["last_tick_dir"]
            got = dark_side(row)
            if got.get("dir") in ("buy", "sell"):
                apply_side_fields(row)
                if cache:
                    cache.save()
                return dark_side(row)

    # c. Close / last RTH trade reference
    if row.get("close_ref") is None:
        day_bucket = str(ts.tz_convert(ad.NY).date())
        close = _cached_fetch(cache, "close", symbol, day_bucket,
                              lambda: fetch_close(symbol, ts, bounds, session))
        if close and close.get("close_ref"):
            row["close_ref"] = float(close["close_ref"])
            if close.get("last_tick_dir") in ("buy", "sell") and not row.get("last_tick_dir"):
                row["last_tick_dir"] = close["last_tick_dir"]
    apply_side_fields(row)
    if cache:
        cache.save()
    return dark_side(row)


def resolve_rows(rows: list[dict], **kw) -> int:
    n = 0
    for row in rows:
        if needs_resolution(row):
            resolve_row(row, **kw)
            n += 1
        else:
            apply_side_fields(row)
    return n
