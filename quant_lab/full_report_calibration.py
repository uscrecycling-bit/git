"""Shared full-report scoring and held-out historical scenario statistics."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

SPLIT = pd.Timestamp("2021-01-04")
HORIZONS = (5, 20)
COST = 0.001
MIN_DATES = 60
MIN_SAMPLES = 120
MIN_ABS_T = 2.576  # Two-sided normal approximation, p < 0.01.


def trend_score(close):
    m50, m200 = close.rolling(50).mean(), close.rolling(200).mean()
    slope = m50 - m50.shift(10)
    return (close.gt(m50) & slope.gt(0)).astype(int) - (
        close.lt(m50) & close.lt(m200) & slope.lt(0)
    ).astype(int)


def stock_sentiment(score):
    low = score.rolling(10, min_periods=1).min()
    values = pd.Series(np.select([low.le(25) & score.gt(low + 5), score.ge(75)], [1, -1]),
                       index=score.index)
    return values.where(score.notna())


def money_score(close, big):
    b5, b15 = big.rolling(5).sum(), big.rolling(15).sum()
    change = close / close.shift(14) - 1
    values = np.select([(change > 0.03) & (b15 < 0), (change < -0.03) & (b15 > 0),
                        (b5 > 0) & (b15 > 0), (b5 < 0) & (b15 < 0)], [-1, 1, 1, -1])
    return pd.Series(values, index=close.index).where(close.rolling(15).count().eq(15) & b15.notna())


def market_score(close):
    average = close.rolling(200).mean()
    return pd.Series(np.where(close > average, 1, -1), index=close.index).where(average.notna())


def cohort_dates(sessions, horizon):
    signals = pd.DatetimeIndex(sessions[: -horizon - 1])
    entry = pd.DatetimeIndex(sessions[1:-horizon])
    exit_ = pd.DatetimeIndex(sessions[horizon + 1:])
    return pd.DataFrame({"entry": entry, "exit": exit_}, index=signals).assign(
        discovery=exit_ < SPLIT, validation=entry >= SPLIT)


def combination(technology, money, sentiment, market):
    return "/".join(str(int(v)) if pd.notna(v) else "NA" for v in (technology, money, sentiment, market))


def scenario_stats(path, scores, as_of):
    """Only use a fit whose last outcome was already known on the report date."""
    if any(pd.isna(v) for v in (scores[0], scores[2], scores[3])):
        return []
    try:
        artifact = json.loads(path.read_text(encoding="utf-8"))
        if (artifact["schema"] != 1 or artifact["source"] != "alpaca_sip"
                or pd.Timestamp(artifact["as_of"]) > pd.Timestamp(as_of)):
            return []
        by_horizon = artifact["validation"].get(combination(*scores), {})
        return [(h, stats) for h in HORIZONS if (stats := by_horizon.get(str(h)))
                and stats["samples"] >= MIN_SAMPLES and stats["dates"] >= MIN_DATES]
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return []

def historical_direction(stats):
    """Return the relative direction only when significant horizons agree."""
    directions = set()
    for _, row in stats:
        t = row.get("newey_west_t")
        if t is not None and np.isfinite(t) and abs(t) >= MIN_ABS_T:
            directions.add(1 if t > 0 else -1)
    return directions.pop() if len(directions) == 1 else 0
