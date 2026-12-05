"""Preregistered Alpaca SIP flow reversal study. Full run waits for coverage."""
from __future__ import annotations

import argparse
from datetime import date
import importlib
from math import erfc, sqrt
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from flow_backfill import default_tickers, load, POWER, QUANTUM, TIER2, TIER2_ETF
from quant_lab import pro_model
from quant_lab.backtest_utils import newey_west_t

SPLIT = pd.Timestamp("2026-06-01")
ANCHOR = pd.Timestamp("2026-12-04")
MIN_COVERAGE = .9
MIN_DATES = 60
COST = .001
PRICE_CUT = .02
HORIZONS = (5, 20)


def classify(close, big, turnover):
    price = close / close.shift(5) - 1
    normalized = big.rolling(5).sum() / turnover.where(turnover.gt(0)).rolling(5).sum()
    regimes = pd.Series(np.select([price > PRICE_CUT, price < -PRICE_CUT], ["up", "down"], default="flat"),
                        index=close.index).where(price.notna())
    flows = pd.Series(np.where(normalized.gt(0), "in", "out"), index=close.index).where(
        normalized.notna() & normalized.ne(0))
    return regimes.str.cat(flows, sep="/")


def cohorts(sessions, horizon):
    signal = sessions[:-horizon]
    exit_ = sessions[horizon:]
    entry = sessions[1:len(signal) + 1]
    return (signal[exit_ < SPLIT], signal[entry >= SPLIT])


def forward(prices, horizon):
    opens, closes = prices["Open"], prices["Close"]
    # If the position can no longer trade, use the last close inside its holding window.
    exit_ = closes.ffill(limit=horizon - 1).shift(-horizon)
    return (exit_ / opens.shift(-1) * (1 - COST) / (1 + COST) - 1).iloc[:-horizon]


def coverage(sessions, flow):
    ratio = {}
    for ticker, data in flow.items():
        days = 120 if ticker in (set(TIER2) | set(TIER2_ETF)) - (set(POWER) | set(QUANTUM)) else 365
        window = sessions[(sessions >= ANCHOR - pd.Timedelta(days=days)) & (sessions <= ANCHOR)]
        ratio[ticker] = (data.reindex(window)["成交额"].gt(0).mean()
                         if len(window) else 0)
    return ratio


def describe(returns, horizon):
    returns = returns.dropna()
    t = newey_west_t(returns, horizon - 1)
    return len(returns), returns.mean(), t, erfc(abs(t) / sqrt(2)) if np.isfinite(t) else np.nan


def study(prices, groups, members):
    sessions = prices["Close"].index
    groups = groups.where(members).reindex(sessions)
    for horizon in HORIZONS:
        ret = forward(prices, horizon)
        spy = ret["SPY"]
        excess = ret.drop(columns="SPY").sub(spy, axis=0)
        primary = {}
        for phase, dates in zip(("discovery", "validation"), cohorts(sessions, horizon)):
            metrics = {}
            for price in ("up", "down", "flat"):
                for flow in ("in", "out"):
                    key = f"{price}/{flow}"
                    chosen = excess.where(groups.eq(key))
                    daily = chosen.mean(axis=1).reindex(dates)
                    metrics[key] = daily
                    print(phase, horizon, key, "rows", int(chosen.reindex(dates).count().sum()),
                          "date_count/mean_excess_vs_SPY/t/p", describe(daily, horizon))
            for price in ("up", "down"):
                n, mean, t, p = describe(metrics[f"{price}/in"] - metrics[f"{price}/out"], horizon)
                adjusted = min(1., 4 * p) if np.isfinite(p) else np.nan
                primary[phase, price] = n, mean, adjusted
                print(phase, horizon, price, "in-out", n, mean, t, p, "Bonferroni p", adjusted)
        for price, sign in [("up", -1), ("down", 1)]:
            train_n, train_edge, _ = primary["discovery", price]
            test_n, test_edge, adjusted = primary["validation", price]
            passes = (train_n >= MIN_DATES and test_n >= MIN_DATES and sign * train_edge > 0
                      and sign * test_edge > 0 and adjusted < .01)
            print("PRIMARY", horizon, price, "review" if passes else "observation")


def main(check_only):
    os.environ["PRICE_SOURCE"] = "alpaca"
    names = default_tickers()
    flows = {t: load(t).sort_index() for t in names}
    print(f"FLOW FILE COVERAGE {sum(not f.empty for f in flows.values())}/{len(names)} tickers")
    if check_only:
        return
    start = str((ANCHOR - pd.Timedelta(days=375)).date())
    end = str(min(date.today(), ANCHOR.date() + pd.Timedelta(days=45)))
    spy_prices = pro_model.download_prices(["SPY"], start, end=end)
    sessions = spy_prices["Close"]["SPY"].dropna().index
    ratio = coverage(sessions, flows)
    pending = [t for t, value in ratio.items() if value < MIN_COVERAGE]
    if pending:
        raise SystemExit(f"数据回补未达到预注册门槛：{len(pending)}/{len(ratio)} 只低于 90%。")
    membership = importlib.import_module("18_honest_eval")
    snapshots = membership.load_members()
    if snapshots is None or snapshots.empty:
        raise SystemExit("需要有日期的标普历史成分。")
    eligible = {t.replace(".", "-"): f for t, f in flows.items() if t != "SPY"}
    mask = membership.make_mask(snapshots)(sessions, sorted(eligible)).shift(1, fill_value=False)
    mask.loc[mask.index > min(snapshots.index.max(), ANCHOR)] = False
    symbols = [t for t in mask if mask[t].any()]
    prices = pro_model.download_prices([*symbols, "SPY"], start, end=end)
    prices = {k: v.reindex(index=sessions, columns=[*symbols, "SPY"]) for k, v in prices.items()}
    groups = {}
    for t in symbols:
        data = eligible[t].reindex(sessions)
        groups[t] = classify(prices["Close"][t], data["大单净买"], data["成交额"])
    study(prices, pd.DataFrame(groups), mask[symbols])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true")
    main(parser.parse_args().check_only)
