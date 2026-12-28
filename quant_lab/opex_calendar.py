"""Monthly US equity options expiration (OPEX) calendar and dual-basis flow helpers (G1).

Rules:
- Standard monthly equity OPEX is the 3rd Friday of each calendar month.
- If the exchange is closed on that 3rd Friday (e.g., Good Friday or Juneteenth such as 2026-06-19),
  OPEX moves to the last trading session of that same week (typically Thursday, e.g., 2026-06-18).
- Never mutates raw `data/flow/*.csv` columns; computes both `全部` (all sessions) and
  `去掉到期日` (excluding monthly OPEX sessions) rolling 1/5/20/60-day large-order net buy
  and turnover-normalized ratios.
"""
from __future__ import annotations

import datetime as _dt
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


def _easter_sunday(year: int) -> _dt.date:
    """Anonymous Gregorian algorithm for Easter Sunday (used to detect Good Friday)."""
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month, day = divmod(h + l - 7 * m + 114, 31)
    return _dt.date(year, month, day + 1)


def _is_known_friday_nyse_holiday(day: _dt.date) -> bool:
    """True if `day` is a Friday that is a fixed/movable US equity market holiday."""
    if day.weekday() != 4:
        return False
    # Good Friday (2 days before Easter Sunday)
    if day == _easter_sunday(day.year) - _dt.timedelta(days=2):
        return True
    # Juneteenth (NYSE holiday since 2022; June 19 on Friday, e.g. 2026-06-19)
    if day.year >= 2022 and day.month == 6 and day.day == 19:
        return True
    # Independence Day (July 4 on Friday, or observed July 3 when July 4 is Saturday)
    if day.month == 7 and day.day in (3, 4):
        return True
    # Christmas / New Year's Day observed on Friday
    if (day.month == 12 and day.day in (24, 25)) or (day.month == 1 and day.day == 1):
        return True
    return False


def _normalize_sessions(sessions: Iterable) -> pd.DatetimeIndex:
    idx = pd.to_datetime(list(sessions), errors="coerce")
    idx = pd.DatetimeIndex(idx).dropna()
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    return idx.normalize().unique().sort_values()


@lru_cache(maxsize=8)
def _load_spy_sessions_cached(spy_path_str: str, mtime_ns: int) -> pd.DatetimeIndex:
    del mtime_ns
    df = pd.read_csv(spy_path_str, usecols=[0])
    return _normalize_sessions(df.iloc[:, 0])


def load_trading_calendar(root: Path | str | None = None) -> pd.DatetimeIndex | None:
    """Load canonical US equity trading sessions from `data/kline/SPY.csv` if present."""
    base = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    spy_path = base / "data" / "kline" / "SPY.csv"
    if not spy_path.is_file():
        return None
    try:
        st = spy_path.stat()
        cal = _load_spy_sessions_cached(str(spy_path.resolve()), st.st_mtime_ns)
        return cal if len(cal) else None
    except Exception:  # noqa: BLE001
        return None


def third_friday(year: int, month: int) -> pd.Timestamp:
    """Return the calendar 3rd Friday of `(year, month)`."""
    first = _dt.date(year, month, 1)
    first_fri_day = 1 + (4 - first.weekday()) % 7
    return pd.Timestamp(_dt.date(year, month, first_fri_day + 14))


def monthly_opex_dates(sessions: Iterable) -> pd.DatetimeIndex:
    """Return monthly equity OPEX trading dates for a given trading calendar `sessions`.

    For each calendar month represented in `sessions`:
    - If the 3rd Friday is a trading session in `sessions`, return that 3rd Friday.
    - If the 3rd Friday is closed (absent from `sessions` while `sessions` spans past it,
      or it is a known NYSE Friday holiday such as Good Friday / Juneteenth), return the
      last trading session in that same week (`Monday..Friday`) strictly on or before the 3rd Friday.
    - If `sessions` ends mid-week before a regular (non-holiday) 3rd Friday, do NOT mislabel
      an earlier weekday as OPEX.
    """
    cal = _normalize_sessions(sessions)
    if cal.empty:
        return pd.DatetimeIndex([])

    cal_set = set(cal)
    cal_max = cal[-1]
    ym_pairs = sorted({(int(ts.year), int(ts.month)) for ts in cal})
    opex: list[pd.Timestamp] = []

    for year, month in ym_pairs:
        fri3 = third_friday(year, month)
        if fri3 in cal_set:
            opex.append(fri3)
            continue
        week_start = fri3 - pd.Timedelta(days=4)
        week_days = cal[(cal >= week_start) & (cal <= fri3)]
        if week_days.empty:
            continue
        # Confirmed closed 3rd Friday: either calendar extends past 3rd Friday, or known Friday holiday
        if cal_max > fri3 or _is_known_friday_nyse_holiday(fri3.date()):
            opex.append(week_days[-1])

    return pd.DatetimeIndex(opex).sort_values()


def is_monthly_opex(dates: Iterable, sessions: Iterable | None = None) -> pd.Series:
    """Return a boolean Series marking monthly OPEX dates.

    Degrades gracefully (all False) if `dates` cannot be parsed as calendar dates.
    """
    raw = pd.Series(list(dates))
    parsed = pd.to_datetime(raw, errors="coerce")
    if parsed.isna().all():
        return pd.Series(False, index=raw.index, dtype=bool)
    if getattr(parsed.dt, "tz", None) is not None:
        parsed = parsed.dt.tz_localize(None)
    norm = parsed.dt.normalize()
    cal = _normalize_sessions(sessions if sessions is not None else norm.dropna())
    opex_set = set(monthly_opex_dates(cal))
    return norm.isin(opex_set).fillna(False).astype(bool)


def _extract_flow_frame(
    frame: pd.DataFrame,
    *,
    date_col: str = "日期",
    big_col: str = "大单净买",
    turnover_col: str = "成交额",
) -> tuple[pd.DataFrame, pd.Series]:
    """Return a non-mutating copy of `frame` along with parsed normalized dates."""
    df = frame.copy()
    if date_col in df.columns:
        dates = pd.to_datetime(df[date_col], errors="coerce")
    else:
        dates = pd.to_datetime(df.index, errors="coerce")
    dates = pd.Series(dates, index=df.index)
    if getattr(dates.dt, "tz", None) is not None:
        dates = dates.dt.tz_localize(None)
    dates = dates.dt.normalize()
    if dates.notna().any():
        order = dates.argsort(kind="mergesort")
        df = df.iloc[order].copy()
        dates = dates.iloc[order]
    for col in (big_col, turnover_col):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df, dates


def flow_windows_dual(
    frame: pd.DataFrame,
    windows: tuple[int, ...] = (1, 5, 20, 60),
    *,
    sessions: Iterable | None = None,
    date_col: str = "日期",
    big_col: str = "大单净买",
    turnover_col: str = "成交额",
) -> dict:
    """Compute dual-basis (`全部` vs `去掉到期日`) 1/5/20/60-day large-order net buy & ratios.

    Methodology (matches repo audit on GOOGL):
    - `all`: trailing `w` trading sessions (`NaN` when fewer than `w` valid rows exist).
    - `ex_opex`: exclude monthly OPEX sessions first, then take trailing `w` non-OPEX sessions
      (`NaN` when fewer than `w` valid non-OPEX rows exist).
    - Original `frame` is never modified; missing data stays `np.nan` (never fabricated).
    """
    if frame is None or frame.empty or big_col not in frame.columns:
        empty_w = {w: {"big": np.nan, "turnover": np.nan, "ratio": np.nan} for w in windows}
        return {
            "as_of": None, "is_opex_day": False, "opex_days_count": 0,
            "all": empty_w, "ex_opex": {w: dict(v) for w, v in empty_w.items()},
        }

    df, dates = _extract_flow_frame(frame, date_col=date_col, big_col=big_col, turnover_col=turnover_col)
    if dates.notna().any():
        opex_mask = is_monthly_opex(dates, sessions=sessions if sessions is not None else dates.dropna())
        opex_mask.index = df.index
        as_of = str(dates.dropna().iloc[-1].date())
        is_last_opex = bool(opex_mask.iloc[-1])
        opex_cnt = int(opex_mask.sum())
    else:
        opex_mask = pd.Series(False, index=df.index, dtype=bool)
        as_of = None
        is_last_opex = False
        opex_cnt = 0

    def _agg(sub: pd.DataFrame) -> dict[int, dict[str, float]]:
        big = sub[big_col]
        trn = sub[turnover_col].where(sub[turnover_col] > 0) if turnover_col in sub.columns else pd.Series(np.nan, index=sub.index)
        out: dict[int, dict[str, float]] = {}
        for w in windows:
            b_tail = big.tail(w)
            t_tail = trn.tail(w)
            b_sum = float(b_tail.sum()) if len(b_tail) >= w and b_tail.notna().sum() == w else np.nan
            t_sum = float(t_tail.sum()) if len(t_tail) >= w and t_tail.notna().sum() == w else np.nan
            ratio = (b_sum / t_sum) if (np.isfinite(b_sum) and np.isfinite(t_sum) and t_sum > 0) else np.nan
            out[w] = {"big": b_sum, "turnover": t_sum, "ratio": ratio}
        return out

    non_op = df.loc[~opex_mask]
    return {
        "as_of": as_of,
        "is_opex_day": is_last_opex,
        "opex_days_count": opex_cnt,
        "all": _agg(df),
        "ex_opex": _agg(non_op),
    }


def rolling_flow_dual(
    frame: pd.DataFrame,
    windows: tuple[int, ...] = (1, 5, 20, 60),
    *,
    sessions: Iterable | None = None,
    date_col: str = "日期",
    big_col: str = "大单净买",
    turnover_col: str = "成交额",
) -> pd.DataFrame:
    """Build strictly causal daily rolling dual-basis (`全部` and `去掉到期日`) flow features.

    On a monthly OPEX day `t`, the `去掉到期日` rolling series carries forward the value from
    the immediately preceding non-OPEX session (`ffill(limit=1)`), ensuring zero lookahead
    and zero OPEX contamination.
    """
    if frame is None or frame.empty or big_col not in frame.columns:
        return pd.DataFrame()

    df, dates = _extract_flow_frame(frame, date_col=date_col, big_col=big_col, turnover_col=turnover_col)
    if dates.notna().any():
        opex_mask = is_monthly_opex(dates, sessions=sessions if sessions is not None else dates.dropna())
        opex_mask.index = df.index
    else:
        opex_mask = pd.Series(False, index=df.index, dtype=bool)

    out = pd.DataFrame(index=df.index)
    if date_col in df.columns:
        out[date_col] = df[date_col]
    out["是否期权到期日"] = opex_mask

    big_all = df[big_col]
    trn_all = df[turnover_col].where(df[turnover_col] > 0) if turnover_col in df.columns else pd.Series(np.nan, index=df.index)

    non_op = df.loc[~opex_mask]
    big_ex = non_op[big_col]
    trn_ex = non_op[turnover_col].where(non_op[turnover_col] > 0) if turnover_col in non_op.columns else pd.Series(np.nan, index=non_op.index)

    for w in windows:
        b_all_w = big_all.rolling(w, min_periods=w).sum()
        t_all_w = trn_all.rolling(w, min_periods=w).sum()
        out[f"大单{w}日_全部"] = b_all_w
        out[f"大单{w}日占成交_全部"] = b_all_w / t_all_w.where(t_all_w > 0)

        b_ex_w = big_ex.rolling(w, min_periods=w).sum().reindex(df.index).ffill(limit=1)
        t_ex_w = trn_ex.rolling(w, min_periods=w).sum().reindex(df.index).ffill(limit=1)
        out[f"大单{w}日_去到期日"] = b_ex_w
        out[f"大单{w}日占成交_去到期日"] = b_ex_w / t_ex_w.where(t_ex_w > 0)

    return out
