"""Pre-registered, point-in-time event construction for OCC call/put walls.

This module only constructs wall-touch events from caller-supplied frames. It
does not load repository/Release data, calculate p-values, or change model votes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HORIZONS = (5, 20)
MIN_SIGNAL_DATES = 60
EVENT_COOLDOWN_SESSIONS = 20
PRICE_COLUMNS = ("date", "ticker", "open", "high", "low", "close")
WALL_COLUMNS = ("date", "ticker", "call_wall", "put_wall")
EVENT_COLUMNS = (
    "signal_date", "wall_date", "entry_date", "exit_date", "ticker", "wall_type",
    "wall", "horizon_sessions", "entry_open", "exit_close", "outcome",
)


def _validated(frame: pd.DataFrame, required: tuple[str, ...], label: str) -> pd.DataFrame:
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"{label} missing columns: {', '.join(sorted(missing))}")
    out = frame.loc[:, required].copy()
    out["date"] = pd.to_datetime(out["date"], errors="coerce").dt.tz_localize(None).dt.normalize()
    out["ticker"] = out["ticker"].astype("string").str.strip().str.upper().str.replace(".", "-", regex=False)
    for col in required[2:]:
        out[col] = pd.to_numeric(out[col], errors="coerce")
        out[col] = out[col].replace([np.inf, -np.inf], np.nan)
    out = out.dropna(subset=["date", "ticker"])
    return out.drop_duplicates(["date", "ticker"], keep="last").sort_values(["ticker", "date"], kind="stable")


def build_wall_events(prices: pd.DataFrame, walls: pd.DataFrame, *,
                      horizons: tuple[int, ...] = HORIZONS,
                      cooldown_sessions: int = EVENT_COOLDOWN_SESSIONS) -> pd.DataFrame:
    """Build touch events using only the immediately prior session's OCC walls.

    Touches are confirmed with day-t OHLC after the close. A call wall must be
    approached from below, a put wall from above, and the wall must lie inside
    day-t's range. Entry uses day-(t+1) open. The endpoint label uses the close
    exactly N observed ticker sessions after t. Events of the same ticker/wall
    type are kept at most once per cooldown window.
    """
    if not horizons or any(int(h) < 1 for h in horizons):
        raise ValueError("horizons must contain positive session counts")
    if cooldown_sessions < max(horizons):
        raise ValueError("cooldown_sessions must be at least the longest horizon")
    p = _validated(prices, PRICE_COLUMNS, "prices")
    w = _validated(walls, WALL_COLUMNS, "walls")
    if p.empty or w.empty:
        return pd.DataFrame(columns=EVENT_COLUMNS)
    p = p.dropna(subset=["open", "high", "low", "close"])
    p["prior_session_date"] = p.groupby("ticker", sort=False)["date"].shift(1)
    p["prior_close"] = p.groupby("ticker", sort=False)["close"].shift(1)
    w = w.rename(columns={"date": "wall_date"})
    joined = p.merge(w, left_on=["ticker", "prior_session_date"],
                     right_on=["ticker", "wall_date"], how="left", validate="many_to_one")

    events = []
    for ticker, g in joined.groupby("ticker", sort=False):
        g = g.reset_index(drop=True)
        last_event = {"call": -10**12, "put": -10**12}
        for i, row in g.iterrows():
            # Without both an immediately prior price bar and an exact prior-session
            # OCC snapshot, the observation cannot be used as a point-in-time event.
            if pd.isna(row["prior_session_date"]) or pd.isna(row["wall_date"]):
                continue
            for wall_type, wall_col in (("call", "call_wall"), ("put", "put_wall")):
                wall = row[wall_col]
                if pd.isna(wall) or wall <= 0 or i - last_event[wall_type] <= cooldown_sessions:
                    continue
                in_range = row["low"] <= wall <= row["high"]
                approached = row["prior_close"] < wall if wall_type == "call" else row["prior_close"] > wall
                if not (in_range and approached):
                    continue
                last_event[wall_type] = i
                for horizon in horizons:
                    exit_i = i + int(horizon)
                    if i + 1 >= len(g) or exit_i >= len(g):
                        continue
                    entry = g.iloc[i + 1]
                    exit_row = g.iloc[exit_i]
                    if not np.isfinite(entry["open"]) or not np.isfinite(exit_row["close"]):
                        continue
                    reversal = exit_row["close"] <= wall if wall_type == "call" else exit_row["close"] >= wall
                    events.append({
                        "signal_date": row["date"], "wall_date": row["wall_date"],
                        "entry_date": entry["date"], "exit_date": exit_row["date"],
                        "ticker": ticker, "wall_type": wall_type, "wall": float(wall),
                        "horizon_sessions": int(horizon), "entry_open": float(entry["open"]),
                        "exit_close": float(exit_row["close"]),
                        "outcome": "reversal" if reversal else "breakout",
                    })
    if not events:
        return pd.DataFrame(columns=EVENT_COLUMNS)
    return pd.DataFrame(events, columns=EVENT_COLUMNS).sort_values(
        ["signal_date", "ticker", "wall_type", "horizon_sessions"], kind="stable"
    ).reset_index(drop=True)


def sample_readiness(events: pd.DataFrame, *, min_signal_dates: int = MIN_SIGNAL_DATES) -> pd.DataFrame:
    """Report preregistered sample sufficiency; never compute an efficacy result."""
    if min_signal_dates < 1:
        raise ValueError("min_signal_dates must be positive")
    required = {"signal_date", "wall_type", "horizon_sessions", "outcome"}
    missing = required - set(events.columns)
    if missing:
        raise ValueError(f"events missing columns: {', '.join(sorted(missing))}")
    columns = ["wall_type", "horizon_sessions", "events", "unique_signal_dates", "ready"]
    if events.empty:
        return pd.DataFrame(columns=columns)
    rows = []
    for (wall_type, horizon), group in events.groupby(["wall_type", "horizon_sessions"], sort=True):
        dates = pd.to_datetime(group["signal_date"], errors="coerce").dropna().dt.normalize().nunique()
        n = int(group["outcome"].isin(["reversal", "breakout"]).sum())
        rows.append({"wall_type": wall_type, "horizon_sessions": int(horizon), "events": n,
                     "unique_signal_dates": int(dates), "ready": bool(dates >= min_signal_dates)})
    return pd.DataFrame(rows, columns=columns)
