"""暗池大单方向补全：成交当时 NBBO 缺失时，按固定顺序回补，尽量不留 `?`。

顺序（确定性，观察用，不构成投资建议）：
1. 成交前有效 NBBO（调用方已写入的 bid/ask，或历史 SIP NBBO）
2. Lee-Ready tick：同一标的、成交时刻之前最近一笔不同成交价；零涨跌沿用上一非零 tick
   分页回看；取消/更正、Prior Reference、均价、乱序成交不进入参照序列
3. 不用前一日收盘价强行给方向。收盘参照只作离线对照（tclf），不进运行时分类

查询按 (symbol, ts-bucket) 缓存，遵守 APCA_MIN_INTERVAL。网络失败不抛到实时循环。
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

import pandas as pd

from quant_lab import alpaca_data as ad
from quant_lab.darkpool_board import prior_quote, quote_lookback_s
from quant_lab.live_flow_view import dark_side

HIST_NBBO_LOOKBACK_S = 60.0
TICK_LOOKBACK_S = 300.0
TICK_LOOKBACK_MAX_S = 1800.0
TICK_LOOKBACK_SESSION_S = 16 * 3600.0  # 23h session cap; paginate until a distinct prior price
QUOTE_BUCKET_NS = 1_000_000_000  # 1 秒
RESOLVE_BATCH = 32  # fair batch; resolve_dark_dirs walks every due unresolved row
MISS_TTL_S = 30.0
RESOLVE_BACKOFF_CAP_S = 60.0
VOID_UPDATES = {"canceled", "cancelled", "incorrect", "corrected"}
# Prior reference / average price / out of sequence — not a valid tick reference
TICK_EXCLUDE_CONDITIONS = frozenset({"P", "W", "Z", "U"})

_PACE_LOCK = threading.Lock()
_PACE_LAST = [0.0]


def _iso_ns(t: pd.Timestamp) -> str:
    t = pd.Timestamp(t)
    if t.tzinfo is None:
        t = t.tz_localize(ad.NY)
    t = t.tz_convert("UTC")
    return t.strftime("%Y-%m-%dT%H:%M:%S.") + f"{t.microsecond * 1000 + t.nanosecond:09d}Z"


def _pace() -> None:
    """Optional spacing only. The Alpaca token is taken once in alpaca_data._get."""
    with _PACE_LOCK:
        wait = _PACE_LAST[0] + float(ad.MIN_INTERVAL) - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _PACE_LAST[0] = time.monotonic()


def _dark_kind():
    from quant_lab.alpaca_rate_budget import KIND_DARK_BACKFILL, using_kind

    return using_kind(KIND_DARK_BACKFILL)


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
            from quant_lab.live_record_io import shared_read_text
            raw = json.loads(shared_read_text(path))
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
        tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        with self._lock:
            payload = dict(self._data)
            self._dirty = False
        try:
            with tmp.open("w", encoding="utf-8") as fh:
                fh.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
                fh.flush()
                os.fsync(fh.fileno())
            from quant_lab.live_record_io import replace_with_retry
            replace_with_retry(tmp, path)
        except Exception:
            self._dirty = True
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            raise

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


def tick_reference_ok(trade: dict) -> bool:
    """Canceled/corrected, prior-reference, average-price, out-of-sequence prints are not tick refs."""
    update = str(trade.get("u") or "").strip().lower()
    if update in VOID_UPDATES:
        return False
    conds = trade.get("c") or trade.get("conditions") or []
    if isinstance(conds, str):
        conds = [c.strip() for c in conds.replace(",", " ").split()]
    codes = {str(c).strip().upper() for c in conds}
    return not bool(TICK_EXCLUDE_CONDITIONS.intersection(codes))


def fetch_hist_quote(symbol: str, ts: pd.Timestamp, lookback_s: float | None = None, session=None) -> dict | None:
    """Latest valid SIP NBBO strictly before ts. Returns {bp, ap, t, quote_age_s} or None."""
    lookback = float(lookback_s if lookback_s is not None else quote_lookback_s(ts))
    _pace()
    try:
        with _dark_kind():
            q = prior_quote(symbol, ts, session, lookback_s=lookback)
    except Exception:  # noqa: BLE001
        return None
    if not q:
        return None
    return {"bp": q["bp"], "ap": q["ap"], "t": q.get("t"), "quote_age_s": q.get("quote_age_s")}


def _trade_ns(trade: dict) -> int | None:
    try:
        tt = pd.Timestamp(trade["t"])
    except Exception:  # noqa: BLE001
        return None
    if tt.tzinfo is None:
        tt = tt.tz_localize("UTC")
    return int(tt.tz_convert("UTC").value)


def fetch_prev_trade(symbol: str, ts: pd.Timestamp, price: float, lookback_s: float = TICK_LOOKBACK_S,
                     session=None, trade_ns: int | None = None) -> dict | None:
    """Previous distinct-price SIP trade strictly before ts. Paginates the lookback window."""
    start = ts - pd.Timedelta(seconds=float(lookback_s))
    end_ns = int(trade_ns) if trade_ns is not None else int(pd.Timestamp(ts).tz_convert("UTC").value)
    params = {"start": _iso_ns(start), "end": _iso_ns(ts), "limit": 10000, "feed": "sip"}
    ordered = []
    try:
        for page in ad._paged(f"{ad.BASE}/{symbol}/trades", params, "trades", session):
            for tr in page or []:
                if not tick_reference_ok(tr):
                    continue
                ns = _trade_ns(tr)
                if ns is None or ns >= end_ns:
                    continue
                try:
                    px = float(tr["p"])
                except Exception:  # noqa: BLE001
                    continue
                if px > 0:
                    ordered.append((ns, px))
    except Exception:  # noqa: BLE001
        return None
    ordered.sort(key=lambda x: x[0])  # oldest → newest, causal
    prev = None
    prev_ns = None
    last_tick = None
    seen_px = None
    for ns, px in ordered:
        if seen_px is None:
            seen_px = px
            continue
        if px != seen_px:
            last_tick = "buy" if px > seen_px else "sell"
            seen_px = px
        if abs(px - float(price)) > 1e-9:
            prev = px
            prev_ns = ns
    if prev is None and last_tick is None:
        return None
    return {"prev": prev, "prev_ns": prev_ns, "last_tick_dir": last_tick}


def fetch_prev_trade_expanding(symbol: str, ts: pd.Timestamp, price: float, session=None,
                               trade_ns: int | None = None) -> dict | None:
    """Paginate lookback: 300s, then 1800s, then the session cap, until a distinct prior price."""
    last = None
    for window in (TICK_LOOKBACK_S, TICK_LOOKBACK_MAX_S, TICK_LOOKBACK_SESSION_S):
        got = fetch_prev_trade(symbol, ts, price, window, session, trade_ns=trade_ns)
        if got:
            last = got
            if got.get("prev") is not None:
                return got
    return last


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
            with _dark_kind():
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
        with _dark_kind():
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
        with _dark_kind():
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
            with _dark_kind():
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


def close_ref_side(row: dict) -> dict:
    """Offline tclf cross-check only. Runtime classification never uses previous-day close."""
    price = row.get("price")
    close_ref = row.get("close_ref")
    try:
        price = float(price)
        close_ref = float(close_ref)
    except (TypeError, ValueError):
        return {"dir": "unk", "dir_source": "tclf", "dir_confidence": ""}
    if price <= 0 or close_ref <= 0:
        return {"dir": "unk", "dir_source": "tclf", "dir_confidence": ""}
    if abs(price - close_ref) > 1e-9:
        direction = "buy" if price > close_ref else "sell"
        return {"dir": direction, "dir_source": "tclf", "dir_confidence": "inferred"}
    last = row.get("last_tick_dir")
    if last in ("buy", "sell", "bull", "bear"):
        direction = "buy" if last in ("buy", "bull") else "sell"
        return {"dir": direction, "dir_source": "tclf", "dir_confidence": "inferred"}
    return {"dir": "unk", "dir_source": "tclf", "dir_confidence": ""}


def resolve_row(row: dict, *, cache: DirCache | None = None, session=None, bounds=None,
                allow_network: bool = True,
                fetch_quote=None, fetch_tick=None, fetch_close=None) -> dict:
    """Fill missing quote / prev on the row, then classify. Mutates row. Does not use close_ref."""
    fetch_quote = fetch_quote or fetch_hist_quote
    fetch_tick = fetch_tick or (lambda symbol, ts, price, lookback_s, session: fetch_prev_trade(
        symbol, ts, price, lookback_s, session, trade_ns=row.get("ns")))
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
    lookback = quote_lookback_s(ts)

    # a. Historical SIP NBBO strictly before execution ns
    q = row.get("q")
    has_quote = False
    if isinstance(q, (list, tuple)) and len(q) >= 2:
        try:
            has_quote = float(q[0] or 0) > 0 and float(q[1] or 0) > 0
        except (TypeError, ValueError):
            has_quote = False
    if not has_quote:
        quote = _cached_fetch(cache, "quote", symbol, bucket,
                              lambda: fetch_quote(symbol, ts, lookback, session))
        if quote and quote.get("bp") and quote.get("ap"):
            row["q"] = (float(quote["bp"]), float(quote["ap"]))
            row["quote_source"] = "HIST_NBBO"
            if quote.get("t") is not None:
                row["quote_ts"] = quote.get("t")
            if quote.get("quote_age_s") is not None:
                row["quote_age_s"] = quote.get("quote_age_s")
            got = dark_side(row)
            if got.get("dir") in ("buy", "sell"):
                apply_side_fields(row)
                if cache:
                    cache.save()
                return dark_side(row)

    # b. Lee-Ready tick vs previous distinct SIP trade (paginated lookback)
    prev = row.get("prev")
    if prev is None:
        prev = row.get("prev_price")
    if prev is None:
        tick = _cached_fetch(cache, "tick", symbol, bucket,
                             lambda: fetch_tick(symbol, ts, price, TICK_LOOKBACK_S, session))
        if (not tick or tick.get("prev") is None) and TICK_LOOKBACK_MAX_S > TICK_LOOKBACK_S:
            tick = _cached_fetch(cache, "tickmax", symbol, bucket,
                                 lambda: fetch_tick(symbol, ts, price, TICK_LOOKBACK_MAX_S, session))
        if (not tick or tick.get("prev") is None) and TICK_LOOKBACK_SESSION_S > TICK_LOOKBACK_MAX_S:
            tick = _cached_fetch(cache, "ticksess", symbol, bucket,
                                 lambda: fetch_tick(symbol, ts, price, TICK_LOOKBACK_SESSION_S, session))
        if tick:
            if tick.get("prev") is not None and row.get("prev") is None:
                row["prev"] = float(tick["prev"])
                if tick.get("prev_ns") is not None:
                    row["prev_ns"] = int(tick["prev_ns"])
            if tick.get("last_tick_dir") in ("buy", "sell"):
                row["last_tick_dir"] = tick["last_tick_dir"]
            got = dark_side(row)
            if got.get("dir") in ("buy", "sell"):
                apply_side_fields(row)
                if cache:
                    cache.save()
                return dark_side(row)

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
