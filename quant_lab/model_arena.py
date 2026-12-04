"""Point-in-time comparisons for independent stock-selection research models."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from quant_lab.backtest_utils import exit_prices, split_cohorts

SPLIT = pd.Timestamp("2021-01-01")
FEE = 0.001
HOLD = 20
SELECTION = 0.20
FUNDAMENTAL = ("同池等权", "价值", "质量", "12-1 动量", "价值加质量")
FIXED_EXIT = ("55 日突破", "突破加相对强度", "突破加放量", "突破加相对强度和放量")
TURTLE = "突破加海龟式退出"

COHORT_COLUMNS = (*FUNDAMENTAL, "pool", "picked", "members", "unfilled",
                  "exit_proxy", "zero_recovery", "period")
EVENT_COLUMNS = ("date", "stock", "period", "fixed", "turtle", "random",
                 "relative", "volume", "turtle_early", "fixed_proxy", "turtle_proxy",
                 "fixed_zero", "turtle_zero", "filled")


def quarterly_dates(sessions, roster_end):
    """Only completed quarters within the known roster and price coverage."""
    end = min(sessions[-1], roster_end)
    last_by_quarter = sessions.to_series().groupby(sessions.to_period("Q")).last()
    completed = last_by_quarter.index < end.to_period("Q")
    return pd.DatetimeIndex(last_by_quarter[completed])


def net_return(entry, sell):
    return sell / entry * (1 - FEE) / (1 + FEE) - 1


def cohort_returns(open_, close, members, value, quality):
    sessions = close.index
    dates = value.index
    momentum = (close.shift(21) / close.shift(252) - 1).reindex(dates)
    discovery, validation = split_cohorts(dates, 12, SPLIT, sessions)
    rows = {}
    for date, is_discovery, is_validation in zip(dates, discovery, validation):
        a = sessions.searchsorted(date, side="right")
        b = sessions.searchsorted(date + pd.DateOffset(months=12), side="right")
        if b >= len(sessions) or not (is_discovery or is_validation):
            continue
        ranks = pd.DataFrame({"价值": value.loc[date], "质量": quality.loc[date],
                              "12-1 动量": momentum.loc[date]})
        ranks = ranks.loc[members.loc[date]].replace([np.inf, -np.inf], np.nan).dropna()
        if ranks.empty:
            continue
        ranks = ranks.sort_index().rank(pct=True)
        ranks["价值加质量"] = (ranks["价值"] + ranks["质量"]) / 2
        count = max(1, math.ceil(len(ranks) * SELECTION))
        entry = open_.iloc[a][ranks.index]
        filled = np.isfinite(entry) & (entry > 0)
        entered = entry.index[filled]
        sell = exit_prices(open_, close, a, b, entered)
        known = np.isfinite(sell) & (sell > 0)
        returns = pd.Series(0.0, index=ranks.index)
        returns.loc[entered] = net_return(entry.loc[entered], sell.where(known, 0))
        row = {name: returns[ranks[name].nlargest(count).index].mean() for name in ranks}
        row.update({"同池等权": returns.mean(), "pool": len(ranks), "picked": count,
                    "members": int(members.loc[date].sum()), "unfilled": int((~filled).sum()),
                    "exit_proxy": int((~np.isfinite(open_.iloc[b][entered])).sum()),
                    "zero_recovery": int((~known).sum()),
                    "period": "discovery" if is_discovery else "validation"})
        rows[date] = row
    return pd.DataFrame.from_dict(rows, orient="index").reindex(columns=COHORT_COLUMNS)


def technical_signals(close, high, low, volume, spy, members):
    prior_high = high.shift().rolling(55).max()
    volume_mean = volume.shift().rolling(50).mean()
    relative = close.div(close.shift(63)).div(spy / spy.shift(63), axis=0)
    eligible = (members & close.gt(0) & prior_high.gt(0) & volume.gt(0) & volume_mean.gt(0)
                & np.isfinite(relative))
    strength = relative.where(eligible).rank(axis=1, pct=True).gt(1 - SELECTION)
    return {
        "eligible": eligible,
        "breakout": eligible & close.gt(prior_high),
        "relative": strength,
        "volume": volume.ge(1.5 * volume_mean),
        "exit": close.lt(low.shift().rolling(20).min()),
    }


def event_returns(open_, close, signals):
    """Pair filters and the exit experiment with each underlying breakout event."""
    rows = []
    sessions = close.index
    next_signal = np.zeros(len(close.columns), dtype=int)
    opens = open_.to_numpy()
    closes = close.to_numpy()
    eligible = signals["eligible"].to_numpy()
    breakout = signals["breakout"].to_numpy()
    relative = signals["relative"].to_numpy()
    volume = signals["volume"].to_numpy()
    exit_signal = signals["exit"].to_numpy()

    def sell_at(a, b, stocks):
        sales = opens[b, stocks].copy()
        missing = ~np.isfinite(sales) | (sales <= 0)
        if missing.any():
            fallback = closes[a:b, stocks[missing]]
            valid = np.isfinite(fallback) & (fallback > 0)
            # Include the entry day close, but exclude anything at/after the planned exit open.
            latest = len(fallback) - 1 - valid[::-1].argmax(axis=0)
            sales[missing] = np.where(valid.any(axis=0), fallback[latest, np.arange(len(latest))], 0)
        return sales, missing

    for t in range(len(sessions) - HOLD - 1):
        a, b = t + 1, t + 1 + HOLD
        period = "discovery" if sessions[b] < SPLIT else "validation" if sessions[a] >= SPLIT else None
        candidates = np.flatnonzero(breakout[t] & (next_signal <= t))
        if not len(candidates):
            continue
        next_signal[candidates] = t + HOLD
        if period is None:
            continue
        fill = np.isfinite(opens[a]) & (opens[a] > 0)
        same_day = np.flatnonzero(eligible[t] & fill)
        sale, fixed_missing = sell_at(a, b, same_day)
        by_stock = dict(zip(same_day, zip(net_return(opens[a, same_day], sale),
                                        fixed_missing, sale == 0)))
        benchmark = np.mean([result[0] for result in by_stock.values()]) if by_stock else np.nan
        for stock in candidates:
            row = {"date": sessions[t], "stock": close.columns[stock], "period": period,
                   "relative": relative[t, stock], "volume": volume[t, stock],
                   "filled": fill[stock], "random": benchmark}
            if fill[stock]:
                fixed, fixed_proxy, fixed_zero = by_stock[stock]
                stops = np.flatnonzero(exit_signal[a:b - 1, stock])
                turtle, turtle_proxy, turtle_zero = fixed, fixed_proxy, fixed_zero
                if len(stops):
                    turtle_sale, turtle_missing = sell_at(a, a + stops[0] + 1, np.array([stock]))
                    turtle = net_return(opens[a, stock], turtle_sale[0])
                    turtle_proxy, turtle_zero = turtle_missing[0], turtle_sale[0] == 0
                row.update(fixed=fixed, turtle=turtle, turtle_early=bool(len(stops)),
                           fixed_proxy=fixed_proxy, turtle_proxy=turtle_proxy,
                           fixed_zero=fixed_zero, turtle_zero=turtle_zero)
            rows.append(row)
    return pd.DataFrame(rows, columns=EVENT_COLUMNS)


def event_comparisons(events):
    """Each entry filter uses the base breakout average on its own event dates."""
    base = events["fixed"].groupby(events["date"]).mean()
    groups = (
        (FIXED_EXIT[0], events, events["fixed"] - events["random"]),
        (FIXED_EXIT[1], events[events["relative"]], None),
        (FIXED_EXIT[2], events[events["volume"]], None),
        (FIXED_EXIT[3], events[events["relative"] & events["volume"]], None),
        (TURTLE, events, events["turtle"] - events["fixed"]),
    )
    for name, sample, diff in groups:
        returns = sample["turtle"] if name == TURTLE else sample["fixed"]
        if diff is None:
            diff = returns - sample["date"].map(base)
        yield name, sample, returns, diff.groupby(sample["date"]).mean()
