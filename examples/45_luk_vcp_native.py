"""Point-in-time Luk/VCP event study with native risk exits and matched random entries."""
from __future__ import annotations

import argparse
import importlib
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "examples")]
from quant_lab import alpaca_data, pro_model, scanners
from quant_lab.backtest_utils import newey_west_t

FIELDS = ("Open", "High", "Low", "Close", "Volume")
SPLIT = pd.Timestamp("2023-01-03")
COST = .001
CAP = 120
KINDS = ("突破", "EP跳空", "回踩收回", "VCP突破")


def eligible_pool(prices):
    close = prices["Close"]
    vol = (close * prices["Volume"]).rolling(20).mean()
    adr = (prices["High"] / prices["Low"] - 1).rolling(20).mean()
    rank = (close / close.shift(63) - 1).rank(axis=1, pct=True)
    return close.ge(10) & vol.ge(20_000_000) & adr.ge(.05) & rank.ge(.90)


def environments(spy, breadth, ratio):
    below = breadth.le(.40)
    reset = pd.Series(False, index=breadth.index)
    armed = False
    for day, level in breadth.dropna().items():
        if below.loc[day]:
            armed = True
        if level >= .50 and armed:
            reset.loc[day], armed = True, False
    recovered = ratio.le(1) & ratio.shift().gt(1)
    return {"A_all": pd.Series(True, index=spy.index),
            "B_trend": spy.gt(spy.rolling(200).mean()),
            "C_panic_recovery": recovered.rolling(60, min_periods=1).max().gt(0) & ratio.notna(),
            "D_breadth_recovery": reset.rolling(40, min_periods=1).max().gt(0) & breadth.notna()}


def atr(prices):
    previous = prices["Close"].shift()
    high, low = prices["High"], prices["Low"]
    ranges = np.maximum(high - low, np.maximum((high - previous).abs(), (low - previous).abs()))
    return ranges.ewm(alpha=1/14, adjust=False, min_periods=14).mean()


def simulate(opens, lows, closes, trail, i, known_atr, fixed=False):
    start = i + 1
    n = len(opens)
    if start >= n or not np.isfinite(known_atr) or known_atr <= 0:
        return None
    entry = opens[start]
    if not np.isfinite(entry) or entry <= 0:
        return None
    risk = min(known_atr, entry * .08)
    stop = entry - risk
    end = start + (20 if fixed else CAP) - 1
    last = entry
    exit_due = False
    for j in range(start, min(end + 1, n)):
        open_ = opens[j]
        if not np.isfinite(open_):
            # A temporary missing session does not prove a delisting.
            if j == end:
                return j, (last * (1 - COST) - entry * (1 + COST)) / risk
            continue
        if exit_due or open_ <= stop:
            return j, (open_ * (1 - COST) - entry * (1 + COST)) / risk
        if lows[j] <= stop:
            return j, (stop * (1 - COST) - entry * (1 + COST)) / risk
        if np.isfinite(closes[j]):
            last = closes[j]
        if j == end:
            return j, (last * (1 - COST) - entry * (1 + COST)) / risk
        if j == start and np.isfinite(lows[j]):
            stop = max(stop, lows[j])
        exit_due = not fixed and np.isfinite(trail[j]) and last < trail[j]
    return None


def compare(prices, pool, modes):
    close = prices["Close"]
    idx = close.index
    signals = {**scanners.luk_signals(prices), **scanners.vcp_signals(prices)}
    ema = {n: scanners.ema(close, n).to_numpy() for n in (9, 21)}
    rang = atr(prices).to_numpy()
    o, l, c = (prices[k].to_numpy() for k in ("Open", "Low", "Close"))
    pools = pool.to_numpy()
    rng = np.random.default_rng(20261205)
    rows = []
    for kind in KINDS:
        hits = (signals[kind] & pool).to_numpy()
        pairs = []
        for i in np.flatnonzero(hits.any(axis=1)):
            observed = np.flatnonzero(hits[i])
            controls = rng.choice(np.flatnonzero(pools[i]), size=len(observed), replace=False)
            for obs, control in zip(observed, controls):
                pairs.append((i, obs, control))
        for i, obs, control in pairs:
            trail = ema[21 if kind == "VCP突破" else 9]
            for fixed in (False, True):
                real = simulate(o[:, obs], l[:, obs], c[:, obs], trail[:, obs], i, rang[i, obs], fixed)
                rand = simulate(o[:, control], l[:, control], c[:, control], trail[:, control], i, rang[i, control], fixed)
                if real is None or rand is None:
                    continue
                phase = "discovery" if max(idx[real[0]], idx[rand[0]]) < SPLIT else "validation" if idx[i+1] >= SPLIT else None
                if phase is None:
                    continue
                for name, enabled in modes.items():
                    if enabled.iloc[i]:
                        rows.append((phase, kind, name, fixed, idx[i], real[1], rand[1]))
    return pd.DataFrame(rows, columns=["phase", "pattern", "mode", "fixed", "date", "native", "random"])


def source(tickers, start):
    prices = {k: [] for k in FIELDS}
    for i in range(0, len(tickers), 180):
        p = pro_model.download_prices(tickers[i:i+180], start)
        for k in FIELDS:
            prices[k].append(p[k].astype("float32"))
    combined = {k: pd.concat(v, axis=1).sort_index() for k, v in prices.items()}
    dates = combined["Close"]["SPY"].dropna().index
    today = pd.Timestamp.now(tz=alpaca_data.NY).normalize().tz_localize(None)
    return {k: v.reindex(dates[dates < today]) for k, v in combined.items()}


def report(result):
    for key, group in result.groupby(["phase", "pattern", "mode", "fixed"]):
        edge = (group.native - group.random).groupby(group.date).mean()
        wins = group.native.gt(0)
        loss = -group.native.loc[group.native.lt(0)].mean()
        payoff = group.native[wins].mean() / loss if loss > 0 else np.nan
        horizon = 20 if key[-1] else CAP
        t_stat = newey_west_t(edge, horizon - 1) if len(edge) >= 2 * horizon else np.nan
        print(*key, "n/dates/meanR/win/payoff/randomR/difference/t",
              len(group), len(edge), group.native.mean(), wins.mean(), payoff, group.random.mean(),
              edge.mean(), t_stat)


def main(smoke):
    os.environ["PRICE_SOURCE"] = "alpaca"
    membership = importlib.import_module("18_honest_eval")
    history = membership.load_members()
    if history is None or history.empty:
        raise SystemExit("PIT membership required for the breadth gate.")
    current = ({"AAPL", "AMZN", "NVDA", "TSLA", "AMD", "MSTR", "COIN", "PLTR", "SMCI", "META"}
               if smoke else set(alpaca_data.assets().symbol.str.replace(".", "-", regex=False)))
    historic = set().union(*history.loc[history.index >= "2016-01-01", "set"])
    symbols = sorted((current | historic) - {"SPY"})
    px = source(["SPY", *symbols], "2021-01-04" if smoke else "2016-01-04")
    close = px["Close"]
    spy = close["SPY"]
    stock_frames = {k: v.drop(columns="SPY") for k, v in px.items()}
    members = membership.make_mask(history)(spy.index, close.columns).shift(1, fill_value=False)
    members.loc[members.index > history.index.max()] = False
    average = close.rolling(200).mean()
    present = members & average.notna() & close.notna()
    breadth = (close.gt(average) & present).sum(axis=1) / present.sum(axis=1).where(
        present.sum(axis=1) >= .9 * members.sum(axis=1))
    vol = pd.read_csv(ROOT / "data/macro/vol_family.csv", index_col=0, parse_dates=True)
    ratio = (vol["VIX"] / vol["VIX3M"]).reindex(spy.index)
    gates = environments(spy, breadth, ratio)
    if smoke:
        stock_frames = {k: v.loc[:, v.columns.intersection(current)] for k, v in stock_frames.items()}
    result = compare(stock_frames, eligible_pool(stock_frames), gates)
    print("LUK VCP NATIVE", "smoke" if smoke else "full", len(result), len(stock_frames["Close"].columns),
          "PIT breadth through", history.index.max().date())
    report(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    main(parser.parse_args().smoke)
