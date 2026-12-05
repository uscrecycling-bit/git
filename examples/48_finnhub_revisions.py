"""Monthly Finnhub recommendation and upcoming-quarter EPS revision research."""
from __future__ import annotations

import importlib
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "examples")]
from quant_lab import alpaca_data, pro_model, sip_sessions
from quant_lab.backtest_utils import exit_prices, newey_west_t

SPLIT = pd.Timestamp("2027-07-01")


def revision(history, cutoff, field):
    cutoff = pd.Timestamp(cutoff)
    prev = cutoff - pd.DateOffset(months=1)
    visible = history.loc[history.observed_at.le(cutoff.tz_convert("UTC"))].sort_values("observed_at")
    latest = visible.loc[visible.observed_at.ge(cutoff - pd.Timedelta(days=10))]
    if latest.empty:
        return np.nan
    now = latest.iloc[-1]
    before = visible.loc[visible.observed_at.between(prev - pd.Timedelta(days=10), prev)]
    if field == "eps_estimate":
        before = before.loc[before.fiscal_year.eq(now.fiscal_year) & before.fiscal_quarter.eq(now.fiscal_quarter)]
    if before.empty:
        return np.nan
    old = before.iloc[-1][field]
    if field == "eps_estimate":
        return (now[field] - old) / abs(old) if abs(old) >= .01 else np.nan
    return now[field] - old


def archive(name, field):
    files = sorted((ROOT / "data" / "finnhub" / name).glob("*.csv"))
    if len(files) < 2:
        return pd.DataFrame()
    data = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    data["observed_at"] = pd.to_datetime(data.observed_at, utc=True, errors="coerce")
    data[field] = pd.to_numeric(data[field], errors="coerce")
    return data.dropna(subset=[field, "observed_at"])


def study(history, field, prices, schedule, members):
    dates = prices["Close"]["SPY"].dropna().index
    close, opens = prices["Close"].reindex(dates), prices["Open"].reindex(dates)
    cohorts = pd.Series(dates, index=dates).groupby(dates.to_period("M")).last()
    tested = {"discovery": {1: [], 3: []}, "validation": {1: [], 3: []}}
    groups = dict(tuple(history.groupby("ticker")))
    for t in cohorts:
        if t not in schedule or t > members.index.max():
            continue
        time = schedule[t][1]
        a = dates.searchsorted(t, side="right")
        i = members.index.searchsorted(t, side="right") - 1
        pool = set(members["set"].iloc[i]) & set(close.columns) if i >= 0 else set()
        values = pd.Series({x: revision(groups[x], time, field) for x in pool & groups.keys()}, dtype=float).dropna()
        if len(values) < 10:
            continue
        long = values.index[values.ge(values.quantile(.8)) & values.gt(0)]
        if len(long) == 0:
            continue
        for horizon in (1, 3):
            b = dates.searchsorted(t + pd.DateOffset(months=horizon), side="right")
            if a >= b or b >= len(dates):
                continue
            phase = "discovery" if dates[b] < SPLIT else "validation" if dates[a] >= SPLIT else None
            if phase:
                ret = exit_prices(opens, close, a, b, values.index) / opens.iloc[a].reindex(values.index) * .999 / 1.001 - 1
                tested[phase][horizon].append(ret.reindex(long).mean() - ret.mean())
    for phase, outcomes in tested.items():
        for horizon, values in outcomes.items():
            data = pd.Series(values, dtype=float).dropna()
            print(field, phase, horizon, "months/mean_excess/t", len(data), data.mean(), newey_west_t(data, horizon - 1))


def main():
    histories = [(archive("recommendation", "buy_share"), "buy_share"),
                 (archive("eps_estimates", "eps_estimate"), "eps_estimate")]
    for history, field in histories:
        print("FINNHUB ARCHIVE", field, len(history))
    usable = [(h, f) for h, f in histories if len(h) and
              h.observed_at.max() - h.observed_at.min() >= pd.Timedelta(days=28)]
    if not usable:
        print("At least one month of point-in-time snapshots is required.")
        return
    os.environ["PRICE_SOURCE"] = "alpaca"
    members = importlib.import_module("18_honest_eval").load_members()
    if members is None or members.empty:
        raise SystemExit("PIT S&P 500 history required.")
    start = min(h.observed_at.min().date() for h, _ in usable)
    today = pd.Timestamp.now(tz=alpaca_data.NY).date()
    sessions = sip_sessions.completed_sessions(sip_sessions.session_schedule(start, today))
    tickers = set().union(*(set(h.ticker) for h, _ in usable))
    prices = pro_model.download_prices(sorted(tickers | {"SPY"}), str(start), end=str(today))
    for history, field in usable:
        study(history, field, prices, sessions, members)


if __name__ == "__main__":
    main()
