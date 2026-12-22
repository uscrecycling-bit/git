"""Canonical read-only market data schemas, multi-provider normalizers, and quality checks.

Supports unified read-only data formatting for:
- Repository / Alpaca SIP daily & bar snapshots (`alpaca` / `repository_snapshot`)
- Yahoo Finance (`yahoo_finance`)
- Schwab Market Data read-only payloads (`schwab` — pure schema normalizer ONLY;
  zero OAuth, token, credential, or network code, strictly isolated from Codex #156).

Guarantees:
- Every OHLCV bar explicitly carries `date` (YYYY-MM-DD) and `event_time` (ISO-8601).
- OHLCV arrays are checked for monotonic order, duplicate dates, trading-day gaps,
  and finite OHLCV bounds.
- Timestamps, delay, freshness, and stream-drop/disconnect detection are explicit;
  stale/snapshot data can NEVER be marked `is_realtime=True`.
- `snapshot_id` includes schema version and a stable SHA-256 content digest.
- No live quotes, institutional net inflows, or option block orders are ever fabricated.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time as dt_time, timedelta, timezone
import hashlib
import json
import math
import re
from typing import Any
from zoneinfo import ZoneInfo

SCHEMA_VERSION = "sqrc-data-2"
ET = ZoneInfo("America/New_York")
UTC = timezone.utc

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_DATE_COLUMN_CANDIDATES = ("date", "Date", "DATE", "日期", "timestamp", "Timestamp", "t", "datetime")


def utc_now_iso(now: datetime | None = None) -> str:
    dt = (now or datetime.now(UTC)).astimezone(UTC)
    return dt.replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if hasattr(val, "item"):
        val = val.item()
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _coerce_date_and_event_time(raw: Any, *, default_et_close: bool = True) -> tuple[str | None, str | None]:
    """Normalize a date/timestamp/epoch-ms value into `(YYYY-MM-DD, ISO-8601 event_time)`."""
    if raw is None or isinstance(raw, bool):
        return None, None
    # Epoch milliseconds or seconds (e.g. Schwab candles `datetime` in ms, Yahoo `regularMarketTime` in s)
    if isinstance(raw, (int, float)):
        if not math.isfinite(float(raw)):
            return None, None
        epoch_sec = float(raw) / 1000.0 if abs(float(raw)) >= 1e11 else float(raw)
        dt_utc = datetime.fromtimestamp(epoch_sec, tz=UTC)
        dt_et = dt_utc.astimezone(ET)
        return dt_et.date().isoformat(), dt_utc.replace(microsecond=0).isoformat().replace("+00:00", "Z")
    # pandas Timestamp or datetime
    if hasattr(raw, "to_pydatetime"):
        raw = raw.to_pydatetime()
    if isinstance(raw, datetime):
        if raw.tzinfo is None:
            if default_et_close and raw.hour == 0 and raw.minute == 0 and raw.second == 0:
                dt_et = datetime.combine(raw.date(), dt_time(16, 0), tzinfo=ET)
                return raw.date().isoformat(), dt_et.isoformat()
            dt_et = raw.replace(tzinfo=ET)
            return dt_et.date().isoformat(), dt_et.replace(microsecond=0).isoformat()
        dt_et = raw.astimezone(ET)
        return dt_et.date().isoformat(), raw.astimezone(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    if isinstance(raw, date):
        dt_et = datetime.combine(raw, dt_time(16, 0), tzinfo=ET)
        return raw.isoformat(), dt_et.isoformat()

    text = str(raw).strip()
    if not text or text.lower() in ("nat", "nan", "none", "null"):
        return None, None
    if _DATE_RE.fullmatch(text):
        d = date.fromisoformat(text)
        dt_et = datetime.combine(d, dt_time(16, 0), tzinfo=ET)
        return d.isoformat(), dt_et.isoformat()
    # Date prefix with space or T (e.g. "2026-12-18 00:00:00" or ISO-8601 Z)
    iso = text.replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(iso)
        return _coerce_date_and_event_time(dt, default_et_close=default_et_close)
    except ValueError:
        if len(text) >= 10 and _DATE_RE.fullmatch(text[:10]):
            d = date.fromisoformat(text[:10])
            dt_et = datetime.combine(d, dt_time(16, 0), tzinfo=ET)
            return d.isoformat(), dt_et.isoformat()
        return None, None


def _parse_iso_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    text = str(value).strip()
    if _DATE_RE.fullmatch(text):
        d = date.fromisoformat(text)
        return datetime.combine(d, dt_time(16, 0), tzinfo=ET).astimezone(UTC)
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=ET)
        return dt.astimezone(UTC)
    except ValueError:
        return None


def _business_days_between(start_d: date, end_d: date) -> list[str]:
    """Return weekday dates strictly between start_d and end_d (excluding weekends)."""
    missing: list[str] = []
    cur = start_d + timedelta(days=1)
    while cur < end_d:
        if cur.weekday() < 5:
            missing.append(cur.isoformat())
        cur += timedelta(days=1)
    return missing


@dataclass(frozen=True)
class OHLCVIntegrity:
    valid: bool
    bar_count: int
    ordered: bool
    has_duplicates: bool
    duplicate_dates: tuple[str, ...]
    gap_count: int
    gaps: tuple[str, ...]
    invalid_rows: int
    issues: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "bar_count": self.bar_count,
            "ordered": self.ordered,
            "has_duplicates": self.has_duplicates,
            "duplicate_dates": list(self.duplicate_dates),
            "gap_count": self.gap_count,
            "gaps": list(self.gaps[:10]),
            "invalid_rows": self.invalid_rows,
            "issues": list(self.issues),
        }


def validate_ohlcv_bars(
    bars: list[dict[str, Any]],
    *,
    expected_holidays: set[str] | None = None,
    max_normal_gap_weekdays: int = 1,
) -> OHLCVIntegrity:
    """Validate canonical OHLCV bars for explicit dates, order, duplicates, gaps, and bounds."""
    if not bars:
        return OHLCVIntegrity(
            valid=False,
            bar_count=0,
            ordered=True,
            has_duplicates=False,
            duplicate_dates=(),
            gap_count=0,
            gaps=(),
            invalid_rows=0,
            issues=("empty_bars",),
        )

    holidays = expected_holidays or set()
    issues: list[str] = []
    seen: set[str] = set()
    dups: list[str] = []
    parsed_dates: list[date] = []
    ordered = True
    invalid_rows = 0

    for row in bars:
        d_str = row.get("date")
        ev = row.get("event_time")
        o = _finite_float(row.get("open"))
        h = _finite_float(row.get("high"))
        lo = _finite_float(row.get("low"))
        c = _finite_float(row.get("close"))
        v = _finite_float(row.get("volume"))

        row_bad = False
        if not isinstance(d_str, str) or not _DATE_RE.fullmatch(d_str) or not ev:
            row_bad = True
        if None in (o, h, lo, c, v):
            row_bad = True
        elif o <= 0 or h <= 0 or lo <= 0 or c <= 0 or v < 0 or h < max(o, lo, c) or lo > min(o, h, c):
            row_bad = True

        if row_bad:
            invalid_rows += 1
            continue

        if d_str in seen:
            if d_str not in dups:
                dups.append(d_str)
        seen.add(d_str)
        d_obj = date.fromisoformat(d_str)
        if parsed_dates and d_obj < parsed_dates[-1]:
            ordered = False
        parsed_dates.append(d_obj)

    gaps: list[str] = []
    if ordered and len(parsed_dates) >= 2:
        for prev_d, cur_d in zip(parsed_dates, parsed_dates[1:]):
            between = [d for d in _business_days_between(prev_d, cur_d) if d not in holidays]
            # Allow 1 weekday holiday gap when no exchange calendar is supplied; flag larger gaps
            if len(between) > max_normal_gap_weekdays:
                gaps.extend(between)

    if invalid_rows > 0:
        issues.append(f"invalid_ohlcv_rows:{invalid_rows}")
    if not ordered:
        issues.append("dates_out_of_order")
    if dups:
        issues.append(f"duplicate_dates:{len(dups)}")
    if gaps:
        issues.append(f"date_gaps:{len(gaps)}")

    valid = invalid_rows == 0 and ordered and not dups
    return OHLCVIntegrity(
        valid=valid,
        bar_count=len(bars),
        ordered=ordered,
        has_duplicates=bool(dups),
        duplicate_dates=tuple(dups),
        gap_count=len(gaps),
        gaps=tuple(gaps),
        invalid_rows=invalid_rows,
        issues=tuple(issues),
    )


def _extract_raw_rows_with_dates(frame: Any) -> list[dict[str, Any]]:
    """Extract dict rows from either a pandas DataFrame (preserving index dates!) or list[dict]."""
    if frame is None:
        return []
    if isinstance(frame, list):
        return [dict(r) for r in frame]
    # Duck-typed pandas DataFrame support without requiring pandas at import time
    if hasattr(frame, "iterrows") and hasattr(frame, "columns"):
        cols = list(frame.columns)
        has_date_col = any(c in cols for c in _DATE_COLUMN_CANDIDATES)
        rows: list[dict[str, Any]] = []
        for idx_val, series in frame.iterrows():
            rec = {str(k): (v.item() if hasattr(v, "item") else v) for k, v in series.to_dict().items()}
            if not has_date_col:
                rec["Date"] = idx_val
            rows.append(rec)
        return rows
    raise TypeError("unsupported_frame_type")


def _normalize_bar(
    row: dict[str, Any],
    *,
    provider: str,
    adjusted: bool = True,
) -> dict[str, Any]:
    raw_date = None
    for key in _DATE_COLUMN_CANDIDATES:
        if key in row and row[key] is not None:
            raw_date = row[key]
            break
    d_str, ev_time = _coerce_date_and_event_time(raw_date)
    o = _finite_float(row.get("open", row.get("Open", row.get("o"))))
    h = _finite_float(row.get("high", row.get("High", row.get("h"))))
    lo = _finite_float(row.get("low", row.get("Low", row.get("l"))))
    c = _finite_float(row.get("close", row.get("Close", row.get("c"))))
    v = _finite_float(row.get("volume", row.get("Volume", row.get("v"))))
    return {
        "date": d_str,
        "event_time": ev_time,
        "open": o,
        "high": h,
        "low": lo,
        "close": c,
        "volume": v,
        "adjusted": bool(adjusted),
        "source_provider": provider,
    }


# ---------------- Unified Multi-Provider Normalizers ----------------

def normalize_alpaca_ohlcv(
    frame_or_bars: Any,
    *,
    limit: int | None = None,
    adjusted: bool = True,
    provider: str = "alpaca",
) -> tuple[list[dict[str, Any]], OHLCVIntegrity]:
    """Normalize Alpaca bar list or repository Alpaca-derived DataFrame preserving explicit dates."""
    raw_rows = _extract_raw_rows_with_dates(frame_or_bars)
    if limit is not None:
        raw_rows = raw_rows[-limit:]
    bars = [_normalize_bar(r, provider=provider, adjusted=adjusted) for r in raw_rows]
    return bars, validate_ohlcv_bars(bars)


def normalize_yahoo_ohlcv(
    frame_or_bars: Any,
    *,
    limit: int | None = None,
    adjusted: bool = True,
) -> tuple[list[dict[str, Any]], OHLCVIntegrity]:
    """Normalize Yahoo Finance OHLCV rows into the canonical SQRC bar schema."""
    raw_rows = _extract_raw_rows_with_dates(frame_or_bars)
    if limit is not None:
        raw_rows = raw_rows[-limit:]
    bars = [_normalize_bar(r, provider="yahoo_finance", adjusted=adjusted) for r in raw_rows]
    return bars, validate_ohlcv_bars(bars)


def normalize_schwab_ohlcv(
    payload_or_candles: Any,
    *,
    limit: int | None = None,
    adjusted: bool = False,
) -> tuple[list[dict[str, Any]], OHLCVIntegrity]:
    """Pure schema normalizer for Schwab Market Data pricehistory candles (zero OAuth/network)."""
    candles = payload_or_candles.get("candles", []) if isinstance(payload_or_candles, dict) else list(payload_or_candles or [])
    if limit is not None:
        candles = candles[-limit:]
    bars = [_normalize_bar(c, provider="schwab", adjusted=adjusted) for c in candles]
    return bars, validate_ohlcv_bars(bars)


def _canonical_quote(
    *,
    ticker: str,
    provider: str,
    price: float | None,
    open_px: float | None = None,
    high_px: float | None = None,
    low_px: float | None = None,
    close_px: float | None = None,
    volume: float | None = None,
    bid: float | None = None,
    ask: float | None = None,
    as_of_raw: Any = None,
    received_at: str,
    session: str = "closed_daily_snapshot",
    price_basis: str = "adjusted_close",
    is_realtime: bool = False,
) -> dict[str, Any]:
    d_str, ev_time = _coerce_date_and_event_time(as_of_raw)
    return {
        "ticker": ticker,
        "source_provider": provider,
        "date": d_str,
        "event_time": ev_time,
        "received_at": received_at,
        "session": session,
        "price_basis": price_basis,
        "is_realtime": bool(is_realtime),
        "price": _finite_float(price),
        "open": _finite_float(open_px),
        "high": _finite_float(high_px),
        "low": _finite_float(low_px),
        "close": _finite_float(close_px if close_px is not None else price),
        "volume": _finite_float(volume),
        "bid": _finite_float(bid),
        "ask": _finite_float(ask),
    }


def normalize_alpaca_quote(
    ticker: str,
    raw: dict[str, Any],
    *,
    received_at: str | None = None,
    is_realtime: bool = False,
    session: str = "closed_daily_snapshot",
    provider: str = "alpaca",
) -> dict[str, Any]:
    """Normalize an Alpaca quote dict or latest OHLCV bar into the canonical quote format."""
    recv = received_at or utc_now_iso()
    close_px = _finite_float(raw.get("close", raw.get("Close", raw.get("c", raw.get("price")))))
    bid = _finite_float(raw.get("bp", raw.get("bid")))
    ask = _finite_float(raw.get("ap", raw.get("ask")))
    price = close_px
    if price is None and bid is not None and ask is not None:
        price = round((bid + ask) / 2.0, 6)
    as_of_raw = raw.get("event_time") or raw.get("t") or raw.get("date") or raw.get("Date")
    return _canonical_quote(
        ticker=ticker,
        provider=provider,
        price=price,
        open_px=raw.get("open", raw.get("Open", raw.get("o"))),
        high_px=raw.get("high", raw.get("High", raw.get("h"))),
        low_px=raw.get("low", raw.get("Low", raw.get("l"))),
        close_px=close_px,
        volume=raw.get("volume", raw.get("Volume", raw.get("v"))),
        bid=bid,
        ask=ask,
        as_of_raw=as_of_raw,
        received_at=recv,
        session=session,
        price_basis="raw_trade" if is_realtime else "adjusted_close",
        is_realtime=is_realtime,
    )


def normalize_yahoo_quote(
    ticker: str,
    raw: dict[str, Any],
    *,
    received_at: str | None = None,
) -> dict[str, Any]:
    """Normalize Yahoo Finance quote payload into canonical format (always delayed / non-realtime)."""
    recv = received_at or utc_now_iso()
    state = str(raw.get("marketState", "")).upper()
    session_map = {"REGULAR": "regular", "PRE": "pre_market", "POST": "after_hours", "CLOSED": "closed_daily_snapshot"}
    session = session_map.get(state, "closed_daily_snapshot")
    return _canonical_quote(
        ticker=ticker,
        provider="yahoo_finance",
        price=raw.get("regularMarketPrice", raw.get("Close", raw.get("close"))),
        open_px=raw.get("regularMarketOpen", raw.get("Open", raw.get("open"))),
        high_px=raw.get("regularMarketDayHigh", raw.get("High", raw.get("high"))),
        low_px=raw.get("regularMarketDayLow", raw.get("Low", raw.get("low"))),
        close_px=raw.get("regularMarketPreviousClose", raw.get("Close", raw.get("close"))),
        volume=raw.get("regularMarketVolume", raw.get("Volume", raw.get("volume"))),
        bid=raw.get("bid"),
        ask=raw.get("ask"),
        as_of_raw=raw.get("regularMarketTime", raw.get("Date", raw.get("date"))),
        received_at=recv,
        session=session,
        price_basis="delayed_quote",
        is_realtime=False,
    )


def normalize_schwab_quote(
    ticker: str,
    raw: dict[str, Any],
    *,
    received_at: str | None = None,
    is_realtime: bool = False,
) -> dict[str, Any]:
    """Pure schema normalizer for Schwab Market Data quote JSON (zero OAuth/network)."""
    recv = received_at or utc_now_iso()
    quote = raw.get("quote", raw) if isinstance(raw, dict) else {}
    return _canonical_quote(
        ticker=ticker,
        provider="schwab",
        price=quote.get("lastPrice", quote.get("mark")),
        open_px=quote.get("openPrice"),
        high_px=quote.get("highPrice"),
        low_px=quote.get("lowPrice"),
        close_px=quote.get("closePrice", quote.get("lastPrice")),
        volume=quote.get("totalVolume"),
        bid=quote.get("bidPrice"),
        ask=quote.get("askPrice"),
        as_of_raw=quote.get("tradeTime", quote.get("quoteTime")),
        received_at=recv,
        session="regular" if is_realtime else "closed_daily_snapshot",
        price_basis="raw_trade" if is_realtime else "delayed_quote",
        is_realtime=is_realtime,
    )


# ---------------- Freshness, Delay, & Stream-Drop Detection ----------------

def assess_freshness_and_stream(
    *,
    as_of: str | None,
    quality_status: str,
    received_at: str | None = None,
    is_streaming: bool = False,
    last_heartbeat_at: str | None = None,
    max_heartbeat_gap_seconds: float = 90.0,
    max_realtime_delay_seconds: float = 15.0,
    is_daily_snapshot: bool = True,
    ohlcv_integrity: OHLCVIntegrity | None = None,
) -> dict[str, Any]:
    """Compute standardized timestamps, delay, freshness, realtime guard, and stream-drop state."""
    recv = received_at or utc_now_iso()
    recv_dt = _parse_iso_datetime(recv)
    as_of_dt = _parse_iso_datetime(as_of)

    delay_seconds: float | None = None
    if recv_dt is not None and as_of_dt is not None:
        delay_seconds = round(max(0.0, (recv_dt - as_of_dt).total_seconds()), 2)

    freshness = str(quality_status or "unknown")
    if ohlcv_integrity is not None and not ohlcv_integrity.valid:
        freshness = "invalid"
    elif ohlcv_integrity is not None and ohlcv_integrity.gap_count > 0 and freshness == "fresh":
        freshness = "gappy"

    # Stream-drop / disconnect detection
    heartbeat_age_seconds: float | None = None
    if is_streaming:
        hb_dt = _parse_iso_datetime(last_heartbeat_at)
        if hb_dt is None or recv_dt is None:
            stream_status = "disconnected"
        else:
            heartbeat_age_seconds = round(max(0.0, (recv_dt - hb_dt).total_seconds()), 2)
            if heartbeat_age_seconds > max_heartbeat_gap_seconds:
                stream_status = "disconnected"
            elif delay_seconds is not None and delay_seconds > max_realtime_delay_seconds:
                stream_status = "degraded_delayed"
            else:
                stream_status = "ok"
    else:
        if freshness in ("missing", "unavailable", "empty"):
            stream_status = "disconnected"
        elif freshness == "stale":
            stream_status = "stale_snapshot"
        elif freshness == "gappy":
            stream_status = "gap_detected"
        elif freshness in ("invalid", "future"):
            stream_status = "degraded_invalid"
        else:
            stream_status = "not_streaming"

    # Hard guard: old/daily/missing/stale/disconnected snapshots are NEVER realtime!
    is_realtime = bool(
        is_streaming
        and not is_daily_snapshot
        and stream_status == "ok"
        and freshness == "fresh"
        and delay_seconds is not None
        and delay_seconds <= max_realtime_delay_seconds
    )

    if freshness in ("missing", "unavailable"):
        delay_label = "unavailable"
    elif is_daily_snapshot:
        delay_label = "daily_snapshot"
    elif is_realtime:
        delay_label = "realtime"
    elif delay_seconds is not None:
        delay_label = f"delayed_{int(delay_seconds)}s"
    else:
        delay_label = "unknown"

    session = "closed_daily_snapshot" if is_daily_snapshot else ("regular" if is_realtime else "delayed_or_offline")
    return {
        "as_of": as_of,
        "received_at": recv,
        "session": session,
        "delay": delay_label,
        "delay_seconds": delay_seconds,
        "freshness": freshness,
        "is_realtime": is_realtime,
        "stream_status": stream_status,
        "heartbeat_age_seconds": heartbeat_age_seconds,
    }


def compute_snapshot_id(
    *,
    schema_version: str,
    source: str,
    tool: str,
    ticker: str,
    as_of: str | None,
    payload: Any,
) -> str:
    """Build a deterministic, versioned snapshot ID containing a content hash."""
    canonical = json.dumps(
        {
            "schema_version": schema_version,
            "source": source,
            "tool": tool,
            "ticker": ticker,
            "as_of": as_of,
            "payload": payload,
        },
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    digest = hashlib.sha256(canonical).hexdigest()[:16]
    return f"{schema_version}:{source}:{ticker}:{as_of or 'none'}:{digest}"
