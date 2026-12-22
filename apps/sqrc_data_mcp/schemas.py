"""Canonical read-only market data schemas, multi-provider normalizers, and quality checks.

Round-3 hardening per ChatGPT independent review of PR #159:
1. Hard `connection_mode` + `entitlement_verified` realtime gate: only
   `live_verified_stream` with verified entitlement and non-restricted provider
   can ever be `is_realtime=True`; simulated/format-only bindings are ALWAYS
   `is_realtime=False` and `source_verified=False`.
2. Explicit timestamp columns (`event_time`, `timestamp`, `datetime`, `t`) ALWAYS
   take precedence over date-only columns (`date`, `Date`); intraday (`frequency != "1d"`)
   bars NEVER infer a daily close timestamp; unparseable `event_time` strings
   (e.g. `"not-a-time"`) fail `validate_ohlcv_bars` (`valid=False`).
3. Canonical `snapshot_id` strips ALL delivery/state metadata (`received_at`,
   `delay_seconds`, `heartbeat_age_seconds`, `is_realtime`, `session`, `delay`,
   `freshness`, `stream_status`, `clock_skew_detected`) so crossing the realtime
   delay threshold or exchange session boundary does NOT change `snapshot_id`.
4. Built-in NYSE holiday/early-close fallback covers 2024–2027 ONLY; dates outside
   that range without `pandas_market_calendars` explicitly report
   `calendar_source="calendar_range_unknown"` and `completeness_verified=False`.
   Non-daily frequencies explicitly report `completeness_verified=False` and
   `gap_check_status="intraday_gap_check_not_implemented"`.
5. Adjustment status (`adjusted` / `adjustment_status`) defaults to `None` /
   `"unknown"` — never defaults to `True`.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time as dt_time, timedelta, timezone
from functools import lru_cache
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

# Explicit timestamp columns ALWAYS take precedence over date-only columns!
_TIMESTAMP_COLUMN_CANDIDATES = (
    "event_time",
    "timestamp",
    "Timestamp",
    "datetime",
    "t",
    "tradeTime",
    "quoteTime",
)
_DATE_ONLY_COLUMN_CANDIDATES = ("date", "Date", "DATE", "日期")
_ALL_TIME_COLUMNS = _TIMESTAMP_COLUMN_CANDIDATES + _DATE_ONLY_COLUMN_CANDIDATES

# Sources that are structurally non-realtime regardless of any dataset claim.
NON_REALTIME_PROVIDERS = frozenset({
    "yahoo_finance",
    "repository",
    "repository_snapshot",
    "alpaca_repository",
})

# Only explicitly verified live connections can ever qualify for realtime or verified status.
LIVE_VERIFIED_CONNECTION_MODES = frozenset({"live_verified_stream"})
VERIFIED_SOURCE_CONNECTION_MODES = frozenset({"repository_snapshot", "live_verified_stream"})

# Delivery-layer and transport-state keys strictly excluded from canonical market `snapshot_id`.
_DELIVERY_METADATA_KEYS = frozenset({
    "received_at",
    "delay_seconds",
    "heartbeat_age_seconds",
    "clock_skew_detected",
    "future_timestamp_rejected",
    "is_realtime",
    "session",
    "delay",
    "freshness",
    "stream_status",
})

# Built-in NYSE full holidays & 13:00 ET early-close sessions (valid ONLY for 2024–2027).
_BUILTIN_MIN_YEAR = 2024
_BUILTIN_MAX_YEAR = 2027
_BUILTIN_NYSE_HOLIDAYS = frozenset({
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
_BUILTIN_NYSE_EARLY_CLOSES = frozenset({
    "2024-07-03", "2024-11-29", "2024-12-24",
    "2025-07-03", "2025-11-28", "2025-12-24",
    "2026-11-27", "2026-12-24",
    "2027-11-26",
})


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


def normalize_adjustment_status(
    adjusted: bool | None = None,
    adjustment_status: str | None = None,
) -> tuple[bool | None, str]:
    """Resolve explicit adjustment metadata; never defaults to True when unknown."""
    if adjustment_status is not None:
        low = str(adjustment_status).strip().lower()
        if low in ("adjusted", "split_adjusted", "split_and_dividend_adjusted"):
            return True, "adjusted"
        if low in ("unadjusted", "raw"):
            return False, "unadjusted"
        return None, "unknown"
    if adjusted is True:
        return True, "adjusted"
    if adjusted is False:
        return False, "unadjusted"
    return None, "unknown"


@lru_cache(maxsize=64)
def _nyse_schedule_map(start_iso: str, end_iso: str) -> tuple[dict[str, tuple[datetime, datetime]], str]:
    """Return `{YYYY-MM-DD: (open_et, close_et)}` and calendar source name."""
    try:
        import pandas_market_calendars as mcal

        cal = mcal.get_calendar("NYSE")
        sched = cal.schedule(start_date=start_iso, end_date=end_iso)
        out: dict[str, tuple[datetime, datetime]] = {}
        for idx, row in sched.iterrows():
            d_iso = idx.date().isoformat()
            op = row["market_open"].to_pydatetime().astimezone(ET)
            cl = row["market_close"].to_pydatetime().astimezone(ET)
            out[d_iso] = (op, cl)
        return out, "nyse_exchange_calendar"
    except Exception:  # noqa: BLE001
        start_d = date.fromisoformat(start_iso)
        end_d = date.fromisoformat(end_iso)
        # Never fabricate weekday assumptions outside the verified 2024–2027 holiday table!
        if start_d.year < _BUILTIN_MIN_YEAR or end_d.year > _BUILTIN_MAX_YEAR:
            return {}, "calendar_range_unknown"
        out = {}
        cur = start_d
        while cur <= end_d:
            d_iso = cur.isoformat()
            if cur.weekday() < 5 and d_iso not in _BUILTIN_NYSE_HOLIDAYS:
                close_t = dt_time(13, 0) if d_iso in _BUILTIN_NYSE_EARLY_CLOSES else dt_time(16, 0)
                out[d_iso] = (
                    datetime.combine(cur, dt_time(9, 30), tzinfo=ET),
                    datetime.combine(cur, close_t, tzinfo=ET),
                )
            cur += timedelta(days=1)
        return out, "builtin_nyse_fallback"


def nyse_session_bounds(day: date) -> tuple[datetime | None, datetime | None, bool, str]:
    """Return `(open_et, close_et, is_half_day, calendar_source)` for a date."""
    d_iso = day.isoformat()
    # 按整年取一次交易日历并缓存；逐日调用 pandas_market_calendars 会让几千根 K 线卡住数分钟
    sched, cal_source = _nyse_schedule_map(f"{day.year}-01-01", f"{day.year}-12-31")
    if cal_source == "calendar_range_unknown":
        return None, None, False, cal_source
    if d_iso not in sched:
        return None, None, False, cal_source
    op_et, cl_et = sched[d_iso]
    is_half_day = cl_et.hour < 16
    return op_et, cl_et, is_half_day, cal_source


def is_nyse_regular_session_open(ts_utc: datetime) -> tuple[bool, str]:
    """Verify whether `ts_utc` falls inside an actual NYSE regular trading session."""
    dt_et = ts_utc.astimezone(ET)
    op_et, cl_et, is_half_day, cal_source = nyse_session_bounds(dt_et.date())
    if cal_source == "calendar_range_unknown":
        return False, "calendar_range_unknown"
    if op_et is None or cl_et is None:
        return False, "exchange_closed_holiday_or_weekend"
    if op_et <= dt_et <= cl_et:
        return True, "regular_early_close_session" if is_half_day else "regular"
    if dt_et < op_et:
        return False, "pre_market"
    return False, "after_hours"


def _coerce_date_and_event_time(raw: Any, *, allow_inferred_close: bool = True) -> dict[str, Any]:
    """Normalize a date/timestamp/epoch into date + explicit inferred vs actual event_time metadata."""
    empty = {
        "date": None,
        "event_time": None,
        "event_time_inferred": True,
        "event_time_basis": "missing",
        "is_half_day": False,
    }
    if raw is None or isinstance(raw, bool):
        return empty

    def inferred_from_date(d_obj: date) -> dict[str, Any]:
        if not allow_inferred_close:
            return {
                "date": d_obj.isoformat(),
                "event_time": None,
                "event_time_inferred": True,
                "event_time_basis": "missing_intraday_timestamp",
                "is_half_day": False,
            }
        op_et, cl_et, is_half_day, cal_source = nyse_session_bounds(d_obj)
        if cal_source == "calendar_range_unknown":
            return {
                "date": d_obj.isoformat(),
                "event_time": datetime.combine(d_obj, dt_time(16, 0), tzinfo=ET).isoformat(),
                "event_time_inferred": True,
                "event_time_basis": "inferred_close_calendar_unknown",
                "is_half_day": False,
            }
        if cl_et is not None:
            basis = "inferred_nyse_early_close" if is_half_day else "inferred_nyse_regular_close"
            return {
                "date": d_obj.isoformat(),
                "event_time": cl_et.isoformat(),
                "event_time_inferred": True,
                "event_time_basis": basis,
                "is_half_day": is_half_day,
            }
        return {
            "date": d_obj.isoformat(),
            "event_time": datetime.combine(d_obj, dt_time(0, 0), tzinfo=ET).isoformat(),
            "event_time_inferred": True,
            "event_time_basis": "inferred_non_trading_date",
            "is_half_day": False,
        }

    # Epoch milliseconds or seconds (actual event timestamp)
    if isinstance(raw, (int, float)):
        if not math.isfinite(float(raw)):
            return empty
        epoch_sec = float(raw) / 1000.0 if abs(float(raw)) >= 1e11 else float(raw)
        dt_utc = datetime.fromtimestamp(epoch_sec, tz=UTC)
        dt_et = dt_utc.astimezone(ET)
        _, _, is_half, _ = nyse_session_bounds(dt_et.date())
        return {
            "date": dt_et.date().isoformat(),
            "event_time": dt_utc.replace(microsecond=0).isoformat().replace("+00:00", "Z"),
            "event_time_inferred": False,
            "event_time_basis": "actual_event_timestamp",
            "is_half_day": is_half,
        }

    if hasattr(raw, "to_pydatetime"):
        raw = raw.to_pydatetime()
    if isinstance(raw, datetime):
        if raw.tzinfo is None and raw.hour == 0 and raw.minute == 0 and raw.second == 0 and raw.microsecond == 0:
            return inferred_from_date(raw.date())
        dt_utc = (raw.replace(tzinfo=ET) if raw.tzinfo is None else raw).astimezone(UTC)
        dt_et = dt_utc.astimezone(ET)
        _, _, is_half, _ = nyse_session_bounds(dt_et.date())
        return {
            "date": dt_et.date().isoformat(),
            "event_time": dt_utc.replace(microsecond=0).isoformat().replace("+00:00", "Z"),
            "event_time_inferred": False,
            "event_time_basis": "actual_event_timestamp",
            "is_half_day": is_half,
        }
    if isinstance(raw, date):
        return inferred_from_date(raw)

    text = str(raw).strip()
    if not text or text.lower() in ("nat", "nan", "none", "null"):
        return empty
    if _DATE_RE.fullmatch(text):
        return inferred_from_date(date.fromisoformat(text))
    iso = text.replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(iso)
        return _coerce_date_and_event_time(dt, allow_inferred_close=allow_inferred_close)
    except ValueError:
        # Unparseable timestamp strings (e.g. "not-a-time") MUST NOT silently fall back!
        return empty


def parse_iso_datetime(value: str | None) -> datetime | None:
    """Strictly parse an ISO-8601 datetime or YYYY-MM-DD date into UTC datetime."""
    if not value or not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    if _DATE_RE.fullmatch(text):
        d_obj = date.fromisoformat(text)
        _, cl_et, _, _ = nyse_session_bounds(d_obj)
        ref_et = cl_et or datetime.combine(d_obj, dt_time(16, 0), tzinfo=ET)
        return ref_et.astimezone(UTC)
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=ET)
        return dt.astimezone(UTC)
    except ValueError:
        return None


def _parse_strict_event_timestamp(value: Any) -> datetime | None:
    """Strictly parse an event_time field (must be a valid ISO timestamp, never 'not-a-time')."""
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text or _DATE_RE.fullmatch(text):
        return None
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            return None
        return dt.astimezone(UTC)
    except ValueError:
        return None


@dataclass(frozen=True)
class OHLCVIntegrity:
    valid: bool
    completeness_verified: bool
    gap_check_status: str
    bar_count: int
    frequency: str
    calendar_source: str
    ordered: bool
    has_duplicates: bool
    duplicate_dates: tuple[str, ...]
    non_trading_dates: tuple[str, ...]
    gap_count: int
    gaps: tuple[str, ...]
    halted_sessions: tuple[str, ...]
    pre_listing_excluded: int
    invalid_rows: int
    issues: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "completeness_verified": self.completeness_verified,
            "gap_check_status": self.gap_check_status,
            "bar_count": self.bar_count,
            "frequency": self.frequency,
            "calendar_source": self.calendar_source,
            "ordered": self.ordered,
            "has_duplicates": self.has_duplicates,
            "duplicate_dates": list(self.duplicate_dates),
            "non_trading_dates": list(self.non_trading_dates[:10]),
            "gap_count": self.gap_count,
            "gaps": list(self.gaps[:10]),
            "halted_sessions": list(self.halted_sessions[:10]),
            "pre_listing_excluded": self.pre_listing_excluded,
            "invalid_rows": self.invalid_rows,
            "issues": list(self.issues),
        }


def validate_ohlcv_bars(
    bars: list[dict[str, Any]],
    *,
    frequency: str = "1d",
    halted_dates: set[str] | None = None,
    listing_date: str | None = None,
) -> OHLCVIntegrity:
    """Validate canonical OHLCV bars for strict timestamps, order, duplicates, and exchange gaps."""
    if not bars:
        return OHLCVIntegrity(
            valid=False,
            completeness_verified=False,
            gap_check_status="empty",
            bar_count=0,
            frequency=frequency,
            calendar_source="none",
            ordered=True,
            has_duplicates=False,
            duplicate_dates=(),
            non_trading_dates=(),
            gap_count=0,
            gaps=(),
            halted_sessions=(),
            pre_listing_excluded=0,
            invalid_rows=0,
            issues=("empty_bars",),
        )

    halts = set(halted_dates or set())
    listing_d = date.fromisoformat(listing_date) if listing_date and _DATE_RE.fullmatch(listing_date) else None
    issues: list[str] = []
    seen_keys: set[str] = set()
    dups: list[str] = []
    parsed_dates: list[date] = []
    parsed_times: list[datetime] = []
    ordered = True
    invalid_rows = 0

    for row in bars:
        d_str = row.get("date")
        ev = row.get("event_time")
        ev_dt = _parse_strict_event_timestamp(ev)
        o = _finite_float(row.get("open"))
        h = _finite_float(row.get("high"))
        lo = _finite_float(row.get("low"))
        c = _finite_float(row.get("close"))
        v = _finite_float(row.get("volume"))

        row_bad = False
        if not isinstance(d_str, str) or not _DATE_RE.fullmatch(d_str) or ev_dt is None:
            row_bad = True
        elif frequency != "1d" and row.get("event_time_inferred") is True:
            row_bad = True
        elif ev_dt.astimezone(ET).date().isoformat() != d_str:
            row_bad = True

        if None in (o, h, lo, c, v):
            row_bad = True
        elif o <= 0 or h <= 0 or lo <= 0 or c <= 0 or v < 0 or h < max(o, lo, c) or lo > min(o, h, c):
            row_bad = True

        if row_bad:
            invalid_rows += 1
            continue

        dedup_key = d_str if frequency == "1d" else ev_dt.isoformat()
        if dedup_key in seen_keys:
            if dedup_key not in dups:
                dups.append(dedup_key)
        seen_keys.add(dedup_key)

        d_obj = date.fromisoformat(d_str)
        if frequency == "1d":
            if parsed_dates and d_obj < parsed_dates[-1]:
                ordered = False
        else:
            if parsed_times and ev_dt < parsed_times[-1]:
                ordered = False
        parsed_dates.append(d_obj)
        parsed_times.append(ev_dt)

    gaps: list[str] = []
    halted_found: list[str] = []
    non_trading: list[str] = []
    pre_listing_excluded = 0
    cal_source = "none"
    gap_check_status = "unverified"
    completeness_verified = False

    if parsed_dates:
        min_d, max_d = min(parsed_dates), max(parsed_dates)
        sched_map, cal_source = _nyse_schedule_map(min_d.isoformat(), max_d.isoformat())
        if cal_source == "calendar_range_unknown":
            gap_check_status = "unknown_calendar_out_of_range"
            issues.append("calendar_range_unknown")
        else:
            expected_sessions = set(sched_map.keys())
            observed_dates = {d.isoformat() for d in parsed_dates}
            non_trading = sorted(observed_dates - expected_sessions)
            if frequency != "1d":
                gap_check_status = "intraday_gap_check_not_implemented"
                completeness_verified = False
                issues.append("intraday_continuity_unverified")
            elif ordered:
                if len(parsed_dates) >= 2:
                    for s_iso in sorted(expected_sessions):
                        s_date = date.fromisoformat(s_iso)
                        if listing_d is not None and s_date < listing_d:
                            if s_iso not in observed_dates:
                                pre_listing_excluded += 1
                            continue
                        if s_iso not in observed_dates:
                            if s_iso in halts:
                                halted_found.append(s_iso)
                            else:
                                gaps.append(s_iso)
                gap_check_status = "gaps_detected" if gaps else "verified_complete"
                completeness_verified = not gaps and not non_trading and invalid_rows == 0 and not dups

    if invalid_rows > 0:
        issues.append(f"invalid_ohlcv_rows:{invalid_rows}")
    if not ordered:
        issues.append("dates_out_of_order")
    if dups:
        issues.append(f"duplicate_dates:{len(dups)}")
    if non_trading:
        issues.append(f"non_trading_dates:{len(non_trading)}")
    if gaps:
        issues.append(f"date_gaps:{len(gaps)}")

    # Calendar unknown or unexplained gaps or invalid/unparseable rows MUST fail `valid`!
    valid = (
        invalid_rows == 0
        and ordered
        and not dups
        and not non_trading
        and not gaps
        and cal_source != "calendar_range_unknown"
    )
    return OHLCVIntegrity(
        valid=valid,
        completeness_verified=completeness_verified,
        gap_check_status=gap_check_status,
        bar_count=len(bars),
        frequency=frequency,
        calendar_source=cal_source,
        ordered=ordered,
        has_duplicates=bool(dups),
        duplicate_dates=tuple(dups),
        non_trading_dates=tuple(non_trading),
        gap_count=len(gaps),
        gaps=tuple(gaps),
        halted_sessions=tuple(halted_found),
        pre_listing_excluded=pre_listing_excluded,
        invalid_rows=invalid_rows,
        issues=tuple(issues),
    )


def _extract_raw_rows_with_dates(frame: Any) -> list[dict[str, Any]]:
    """Extract dict rows from either a pandas DataFrame (preserving index dates!) or list[dict]."""
    if frame is None:
        return []
    if isinstance(frame, list):
        return [dict(r) for r in frame]
    if hasattr(frame, "iterrows") and hasattr(frame, "columns"):
        cols = list(frame.columns)
        has_time_col = any(c in cols for c in _ALL_TIME_COLUMNS)
        rows: list[dict[str, Any]] = []
        for idx_val, series in frame.iterrows():
            rec = {str(k): (v.item() if hasattr(v, "item") else v) for k, v in series.to_dict().items()}
            if not has_time_col:
                rec["Date"] = idx_val
            rows.append(rec)
        return rows
    raise TypeError("unsupported_frame_type")


def _normalize_bar(
    row: dict[str, Any],
    *,
    provider: str,
    adjusted: bool | None = None,
    adjustment_status: str | None = None,
    frequency: str = "1d",
) -> dict[str, Any]:
    # 1) Prioritize explicit timestamp columns over date-only columns!
    raw_ts = None
    for key in _TIMESTAMP_COLUMN_CANDIDATES:
        if key in row and row[key] is not None:
            raw_ts = row[key]
            break
    raw_date_only = None
    for key in _DATE_ONLY_COLUMN_CANDIDATES:
        if key in row and row[key] is not None:
            raw_date_only = row[key]
            break

    allow_inferred = frequency == "1d"
    if raw_ts is not None:
        ts = _coerce_date_and_event_time(raw_ts, allow_inferred_close=allow_inferred)
        # If row also carries an explicit date column that conflicts with real event_time's ET date, preserve date for validator to flag!
        if raw_date_only is not None and ts["date"] is not None:
            d_check = _coerce_date_and_event_time(raw_date_only, allow_inferred_close=True)["date"]
            if d_check is not None and d_check != ts["date"]:
                ts["date"] = d_check
    else:
        ts = _coerce_date_and_event_time(raw_date_only, allow_inferred_close=allow_inferred)

    adj_bool, adj_status = normalize_adjustment_status(
        adjusted=row.get("adjusted", adjusted),
        adjustment_status=row.get("adjustment_status", adjustment_status),
    )
    o = _finite_float(row.get("open", row.get("Open", row.get("o"))))
    h = _finite_float(row.get("high", row.get("High", row.get("h"))))
    lo = _finite_float(row.get("low", row.get("Low", row.get("l"))))
    c = _finite_float(row.get("close", row.get("Close", row.get("c"))))
    v = _finite_float(row.get("volume", row.get("Volume", row.get("v"))))
    return {
        "date": ts["date"],
        "event_time": ts["event_time"],
        "event_time_inferred": ts["event_time_inferred"],
        "event_time_basis": ts["event_time_basis"],
        "is_half_day": ts["is_half_day"],
        "frequency": frequency,
        "open": o,
        "high": h,
        "low": lo,
        "close": c,
        "volume": v,
        "adjusted": adj_bool,
        "adjustment_status": adj_status,
        "source_provider": provider,
    }


# ---------------- Unified Multi-Provider Pure Format Normalizers ----------------

def normalize_alpaca_ohlcv(
    frame_or_bars: Any,
    *,
    limit: int | None = None,
    adjusted: bool | None = None,
    adjustment_status: str | None = None,
    provider: str = "alpaca",
    frequency: str = "1d",
    halted_dates: set[str] | None = None,
    listing_date: str | None = None,
) -> tuple[list[dict[str, Any]], OHLCVIntegrity]:
    """Pure schema normalizer for Alpaca bars or repository Alpaca-derived DataFrames."""
    raw_rows = _extract_raw_rows_with_dates(frame_or_bars)
    if limit is not None:
        raw_rows = raw_rows[-limit:]
    bars = [
        _normalize_bar(r, provider=provider, adjusted=adjusted, adjustment_status=adjustment_status, frequency=frequency)
        for r in raw_rows
    ]
    return bars, validate_ohlcv_bars(bars, frequency=frequency, halted_dates=halted_dates, listing_date=listing_date)


def normalize_yahoo_ohlcv(
    frame_or_bars: Any,
    *,
    limit: int | None = None,
    adjusted: bool | None = None,
    adjustment_status: str | None = None,
    frequency: str = "1d",
    halted_dates: set[str] | None = None,
    listing_date: str | None = None,
) -> tuple[list[dict[str, Any]], OHLCVIntegrity]:
    """Pure schema normalizer for Yahoo Finance OHLCV rows (does NOT connect to Yahoo)."""
    raw_rows = _extract_raw_rows_with_dates(frame_or_bars)
    if limit is not None:
        raw_rows = raw_rows[-limit:]
    bars = [
        _normalize_bar(
            r,
            provider="yahoo_finance",
            adjusted=adjusted,
            adjustment_status=adjustment_status,
            frequency=frequency,
        )
        for r in raw_rows
    ]
    return bars, validate_ohlcv_bars(bars, frequency=frequency, halted_dates=halted_dates, listing_date=listing_date)


def normalize_schwab_ohlcv(
    payload_or_candles: Any,
    *,
    limit: int | None = None,
    adjusted: bool | None = None,
    adjustment_status: str | None = None,
    frequency: str = "1d",
    halted_dates: set[str] | None = None,
    listing_date: str | None = None,
) -> tuple[list[dict[str, Any]], OHLCVIntegrity]:
    """Pure schema normalizer for Schwab pricehistory candles (zero OAuth/network)."""
    candles = payload_or_candles.get("candles", []) if isinstance(payload_or_candles, dict) else list(payload_or_candles or [])
    if limit is not None:
        candles = candles[-limit:]
    bars = [
        _normalize_bar(r, provider="schwab", adjusted=adjusted, adjustment_status=adjustment_status, frequency=frequency)
        for r in candles
    ]
    return bars, validate_ohlcv_bars(bars, frequency=frequency, halted_dates=halted_dates, listing_date=listing_date)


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
    price_basis: str = "unknown",
    adjusted: bool | None = None,
    adjustment_status: str | None = None,
    is_realtime: bool = False,
    frequency: str = "1d",
    allow_inferred_close: bool = True,
    quote_source_mode: str = "provider_quote_endpoint",
) -> dict[str, Any]:
    """Canonical market-content quote dict (delivery timing stays at top-level envelope)."""
    ts = _coerce_date_and_event_time(as_of_raw, allow_inferred_close=allow_inferred_close)
    adj_bool, adj_status = normalize_adjustment_status(adjusted=adjusted, adjustment_status=adjustment_status)
    effective_rt = False if provider in NON_REALTIME_PROVIDERS or quote_source_mode == "history_close_fallback" else bool(is_realtime)
    return {
        "ticker": ticker,
        "source_provider": provider,
        "quote_source_mode": quote_source_mode,
        "date": ts["date"],
        "event_time": ts["event_time"],
        "event_time_inferred": ts["event_time_inferred"],
        "event_time_basis": ts["event_time_basis"],
        "is_half_day": ts["is_half_day"],
        "frequency": frequency,
        "price_basis": price_basis,
        "adjusted": adj_bool,
        "adjustment_status": adj_status,
        "is_realtime": effective_rt,
        "price": _finite_float(price),
        "open": _finite_float(open_px),
        "high": _finite_float(high_px),
        "low": _finite_float(low_px),
        "close": _finite_float(close_px if close_px is not None else price),
        "volume": _finite_float(volume),
        "bid": _finite_float(bid),
        "ask": _finite_float(ask),
    }


def quote_from_canonical_bar(
    ticker: str,
    bar: dict[str, Any],
    *,
    provider: str,
) -> dict[str, Any]:
    """Explicit history-close fallback quote built from a canonical OHLCV bar (always non-realtime)."""
    adj_b, adj_s = normalize_adjustment_status(
        adjusted=bar.get("adjusted"),
        adjustment_status=bar.get("adjustment_status"),
    )
    basis = "adjusted_close" if adj_b is True else "unadjusted_close" if adj_b is False else "close_adjustment_unknown"
    return {
        "ticker": ticker,
        "source_provider": provider,
        "quote_source_mode": "history_close_fallback",
        "date": bar.get("date"),
        "event_time": bar.get("event_time"),
        "event_time_inferred": bool(bar.get("event_time_inferred", True)),
        "event_time_basis": str(bar.get("event_time_basis", "missing")),
        "is_half_day": bool(bar.get("is_half_day", False)),
        "frequency": str(bar.get("frequency", "1d")),
        "price_basis": basis,
        "adjusted": adj_b,
        "adjustment_status": adj_s,
        "is_realtime": False,
        "price": _finite_float(bar.get("close")),
        "open": _finite_float(bar.get("open")),
        "high": _finite_float(bar.get("high")),
        "low": _finite_float(bar.get("low")),
        "close": _finite_float(bar.get("close")),
        "volume": _finite_float(bar.get("volume")),
        "bid": None,
        "ask": None,
    }


def normalize_alpaca_quote(
    ticker: str,
    raw: dict[str, Any],
    *,
    is_realtime: bool = False,
    provider: str = "alpaca",
    adjusted: bool | None = None,
    adjustment_status: str | None = None,
    frequency: str = "1d",
) -> dict[str, Any]:
    """Pure schema normalizer for a raw Alpaca quote/trade payload."""
    close_px = _finite_float(raw.get("p", raw.get("close", raw.get("Close", raw.get("c", raw.get("price"))))))
    bid = _finite_float(raw.get("bp", raw.get("bid")))
    ask = _finite_float(raw.get("ap", raw.get("ask")))
    price = close_px
    if price is None and bid is not None and ask is not None:
        price = round((bid + ask) / 2.0, 6)
    as_of_raw = raw.get("event_time") or raw.get("t") or raw.get("timestamp") or raw.get("date") or raw.get("Date")
    adj_b, adj_s = normalize_adjustment_status(
        adjusted=raw.get("adjusted", adjusted),
        adjustment_status=raw.get("adjustment_status", adjustment_status),
    )
    basis = "raw_trade" if is_realtime else ("adjusted_close" if adj_b is True else "unadjusted_close" if adj_b is False else "quote_adjustment_unknown")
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
        price_basis=basis,
        adjusted=adj_b,
        adjustment_status=adj_s,
        is_realtime=is_realtime,
        frequency=frequency,
        allow_inferred_close=frequency == "1d",
        quote_source_mode="provider_quote_endpoint",
    )


def normalize_yahoo_quote(
    ticker: str,
    raw: dict[str, Any],
    *,
    adjusted: bool | None = None,
    adjustment_status: str | None = None,
    frequency: str = "1d",
) -> dict[str, Any]:
    """Pure schema normalizer for raw Yahoo Finance quote payload (hard-locked is_realtime=False)."""
    as_of_raw = raw.get("regularMarketTime")
    if as_of_raw is None:
        as_of_raw = raw.get("event_time") or raw.get("timestamp") or raw.get("Date") or raw.get("date")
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
        as_of_raw=as_of_raw,
        price_basis="delayed_quote",
        adjusted=raw.get("adjusted", adjusted),
        adjustment_status=raw.get("adjustment_status", adjustment_status),
        is_realtime=False,
        frequency=frequency,
        allow_inferred_close=frequency == "1d",
        quote_source_mode="provider_quote_endpoint",
    )


def normalize_schwab_quote(
    ticker: str,
    raw: dict[str, Any],
    *,
    is_realtime: bool = False,
    adjusted: bool | None = None,
    adjustment_status: str | None = None,
    frequency: str = "1d",
) -> dict[str, Any]:
    """Pure schema normalizer for raw Schwab quote JSON (zero OAuth/network)."""
    quote = raw.get("quote", raw) if isinstance(raw, dict) else {}
    as_of_raw = quote.get("tradeTime") or quote.get("quoteTime") or quote.get("event_time")
    return _canonical_quote(
        ticker=ticker,
        provider="schwab",
        price=quote.get("lastPrice", quote.get("mark", quote.get("closePrice"))),
        open_px=quote.get("openPrice"),
        high_px=quote.get("highPrice"),
        low_px=quote.get("lowPrice"),
        close_px=quote.get("closePrice", quote.get("lastPrice")),
        volume=quote.get("totalVolume"),
        bid=quote.get("bidPrice"),
        ask=quote.get("askPrice"),
        as_of_raw=as_of_raw,
        price_basis="raw_trade" if is_realtime else "delayed_quote",
        adjusted=quote.get("adjusted", adjusted),
        adjustment_status=quote.get("adjustment_status", adjustment_status),
        is_realtime=is_realtime,
        frequency=frequency,
        allow_inferred_close=frequency == "1d",
        quote_source_mode="provider_quote_endpoint",
    )


# ---------------- Freshness, Clock-Skew, Realtime Guard & Stream-Drop Detection ----------------

def assess_freshness_and_stream(
    *,
    as_of: str | None,
    quality_status: str,
    provider: str = "repository_snapshot",
    connection_mode: str = "repository_snapshot",
    entitlement_verified: bool = False,
    received_at: str | None = None,
    is_streaming: bool = False,
    realtime_entitled: bool = False,
    last_heartbeat_at: str | None = None,
    row_event_time: str | None = None,
    row_event_time_inferred: bool = True,
    max_heartbeat_gap_seconds: float = 90.0,
    max_realtime_delay_seconds: float = 15.0,
    max_clock_skew_seconds: float = 2.0,
    is_daily_snapshot: bool = True,
    ohlcv_integrity: OHLCVIntegrity | None = None,
) -> dict[str, Any]:
    """Compute signed timestamps/delay, reject future/mismatched events, and enforce hard realtime gate."""
    recv = received_at or utc_now_iso()
    recv_dt = parse_iso_datetime(recv)
    as_of_dt = parse_iso_datetime(as_of)
    row_ev_dt = _parse_strict_event_timestamp(row_event_time) if row_event_time else None

    # Use explicit row_event_time when present and non-inferred, and check consistency vs dataset.as_of!
    timestamp_mismatch = False
    effective_event_dt = as_of_dt
    if row_ev_dt is not None and not row_event_time_inferred:
        if as_of_dt is not None and abs((as_of_dt - row_ev_dt).total_seconds()) > max_clock_skew_seconds:
            timestamp_mismatch = True
        effective_event_dt = row_ev_dt

    raw_delay: float | None = None
    if recv_dt is not None and effective_event_dt is not None:
        raw_delay = round((recv_dt - effective_event_dt).total_seconds(), 2)

    # Also check dataset.as_of itself for future timestamp even if row_event_time differed
    as_of_raw_delay: float | None = None
    if recv_dt is not None and as_of_dt is not None:
        as_of_raw_delay = round((recv_dt - as_of_dt).total_seconds(), 2)

    raw_hb_age: float | None = None
    if is_streaming and recv_dt is not None:
        hb_dt = parse_iso_datetime(last_heartbeat_at)
        if hb_dt is not None:
            raw_hb_age = round((recv_dt - hb_dt).total_seconds(), 2)

    clock_skew_detected = False
    future_event_rejected = False
    future_heartbeat_rejected = False

    for lag in (raw_delay, as_of_raw_delay):
        if lag is not None:
            if lag < -max_clock_skew_seconds:
                future_event_rejected = True
            elif lag < 0.0:
                clock_skew_detected = True

    if raw_hb_age is not None:
        if raw_hb_age < -max_clock_skew_seconds:
            future_heartbeat_rejected = True
        elif raw_hb_age < 0.0:
            clock_skew_detected = True

    freshness = str(quality_status or "unknown")
    if future_event_rejected:
        freshness = "future"
    elif timestamp_mismatch:
        freshness = "invalid"
    elif ohlcv_integrity is not None and not ohlcv_integrity.valid:
        if (
            ohlcv_integrity.gap_count > 0
            and ohlcv_integrity.invalid_rows == 0
            and ohlcv_integrity.ordered
            and not ohlcv_integrity.has_duplicates
            and not ohlcv_integrity.non_trading_dates
            and ohlcv_integrity.calendar_source != "calendar_range_unknown"
        ):
            freshness = "gappy"
        else:
            freshness = "invalid"

    # Stream-drop & anomaly detection
    if future_event_rejected:
        stream_status = "clock_anomaly_future_event"
    elif future_heartbeat_rejected:
        stream_status = "clock_anomaly_future_heartbeat"
    elif timestamp_mismatch:
        stream_status = "degraded_timestamp_mismatch"
    elif is_streaming:
        if raw_hb_age is None or raw_hb_age > max_heartbeat_gap_seconds:
            stream_status = "disconnected"
        elif clock_skew_detected:
            stream_status = "degraded_clock_skew"
        elif raw_delay is not None and raw_delay > max_realtime_delay_seconds:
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

    session_open, session_label = (
        (False, "closed_daily_snapshot")
        if is_daily_snapshot
        else (is_nyse_regular_session_open(recv_dt) if recv_dt is not None else (False, "unknown"))
    )

    # Hard realtime gate: requires live_verified_stream + verified entitlement + non-restricted source + open NYSE session
    source_rt_allowed = provider not in NON_REALTIME_PROVIDERS
    live_conn_verified = connection_mode in LIVE_VERIFIED_CONNECTION_MODES
    is_realtime = bool(
        source_rt_allowed
        and live_conn_verified
        and entitlement_verified
        and realtime_entitled
        and is_streaming
        and not is_daily_snapshot
        and session_open
        and not future_event_rejected
        and not future_heartbeat_rejected
        and not timestamp_mismatch
        and not clock_skew_detected
        and stream_status == "ok"
        and freshness == "fresh"
        and raw_delay is not None
        and 0.0 <= raw_delay <= max_realtime_delay_seconds
        and raw_hb_age is not None
        and 0.0 <= raw_hb_age <= max_heartbeat_gap_seconds
    )

    if future_event_rejected:
        delay_label = "future_timestamp_rejected"
    elif future_heartbeat_rejected:
        delay_label = "future_heartbeat_rejected"
    elif timestamp_mismatch:
        delay_label = "timestamp_mismatch_rejected"
    elif freshness in ("missing", "unavailable"):
        delay_label = "unavailable"
    elif is_daily_snapshot:
        delay_label = "daily_snapshot"
    elif is_realtime:
        delay_label = "realtime"
    elif clock_skew_detected:
        delay_label = "clock_skew_non_realtime"
    elif raw_delay is not None:
        delay_label = f"delayed_{int(raw_delay)}s"
    else:
        delay_label = "unknown"

    return {
        "as_of": as_of,
        "received_at": recv,
        "session": session_label,
        "delay": delay_label,
        "delay_seconds": raw_delay,
        "freshness": freshness,
        "is_realtime": is_realtime,
        "stream_status": stream_status,
        "heartbeat_age_seconds": raw_hb_age,
        "clock_skew_detected": clock_skew_detected,
        "future_timestamp_rejected": future_event_rejected or future_heartbeat_rejected,
        "timestamp_mismatch": timestamp_mismatch,
    }


def _strip_delivery_metadata(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_delivery_metadata(v) for k, v in obj.items() if k not in _DELIVERY_METADATA_KEYS}
    if isinstance(obj, list):
        return [_strip_delivery_metadata(v) for v in obj]
    return obj


def compute_snapshot_id(
    *,
    schema_version: str,
    source: str,
    tool: str,
    ticker: str,
    as_of: str | None,
    payload: Any,
    frequency: str = "1d",
    adjustment_status: str = "unknown",
) -> str:
    """Build a deterministic, versioned content-hash snapshot ID independent of delivery/session state."""
    canonical = json.dumps(
        {
            "schema_version": schema_version,
            "source": source,
            "tool": tool,
            "ticker": ticker,
            "as_of": as_of,
            "frequency": frequency,
            "adjustment_status": adjustment_status,
            "market_content": _strip_delivery_metadata(payload),
        },
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    digest = hashlib.sha256(canonical).hexdigest()[:16]
    return f"{schema_version}:{source}:{ticker}:{as_of or 'none'}:{digest}"
