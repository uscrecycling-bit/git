"""Point-in-time event construction and evaluation for dark-pool proxies.

FINRA off-exchange short volume is not ATS volume, short interest, or institutional
positioning. The position field below is explicitly a net-short-volume proxy.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from quant_lab.backtest_utils import newey_west_t, split_cohorts

ONE_WAY_COST = 0.001
SPLIT = pd.Timestamp("2021-01-04")
HORIZONS = (5, 20, 60)


def members_at(members: pd.DataFrame, date: pd.Timestamp) -> frozenset[str]:
    date = pd.Timestamp(date)
    if not len(members) or date > members.index.max():
        return frozenset()
    pos = members.index.searchsorted(date, side="right") - 1
    return members["members"].iloc[pos] if pos >= 0 else frozenset()


def pit_member_mask(events: pd.DataFrame, members: pd.DataFrame) -> np.ndarray:
    keep = np.zeros(len(events), dtype=bool)
    if events.empty:
        return keep
    frame = events.reset_index(drop=True)
    for date, positions in frame.groupby("date", sort=False).groups.items():
        roster = members_at(members, pd.Timestamp(date))
        indices = np.asarray(list(positions), dtype=int)
        keep[indices] = frame.iloc[indices]["ticker"].astype(str).isin(roster).to_numpy()
    return keep


def finra_signals(finra: pd.DataFrame, *, min_percentile_observations: int = 126,
                  tickers: set[str] | None = None) -> pd.DataFrame:
    """Compute trailing signals per ticker; no row may use later observations.

    The percentile includes the current close-known observation and at most the
    preceding 251 observations. W3 and net-short directions use close-known data.
    """
    required = {"date", "ticker", "short", "total"}
    if required - set(finra):
        raise ValueError(f"FINRA missing columns: {sorted(required - set(finra))}")
    x = finra.loc[:, ["date", "ticker", "short", "total"]].copy()
    x["date"] = pd.to_datetime(x["date"]).dt.normalize()
    x["ticker"] = x["ticker"].astype(str)
    if tickers is not None:
        x = x.loc[x["ticker"].isin(tickers)].copy()
    for col in ("short", "total"):
        x[col] = pd.to_numeric(x[col], errors="coerce")
    if x.duplicated(["date", "ticker"]).any():
        raise ValueError("FINRA date/ticker keys must be unique")
    x = x.sort_values(["ticker", "date"], kind="stable")
    x["net_short_proxy"] = 2 * x["short"] - x["total"]
    pieces = []
    for ticker, g in x.groupby("ticker", sort=False):
        position = g["net_short_proxy"].rolling(20, min_periods=20).sum()
        rank = position.rolling(252, min_periods=min_percentile_observations).rank(pct=True)
        mean250 = g["short"].rolling(250, min_periods=250).mean()
        pieces.append(pd.DataFrame({
            "date": g["date"].to_numpy(), "ticker": ticker,
            "position20_proxy": position.to_numpy(), "position20_pct": rank.to_numpy(),
            "short_mean250": mean250.to_numpy(), "short": g["short"].to_numpy(),
            "net_short_proxy": g["net_short_proxy"].to_numpy(),
        }))
    if not pieces:
        return pd.DataFrame(columns=["date", "ticker", "signal", "direction"])
    s = pd.concat(pieces, ignore_index=True)
    s["signal"] = ""
    s["direction"] = 0
    specs = {
        "position20_high": (s["position20_pct"].ge(.95), 1),
        "position20_low": (s["position20_pct"].le(.05), -1),
        "w3_short_above_mean": (s["short"].ge(s["short_mean250"]), 1),
        "w3_short_below_mean": (s["short"].lt(s["short_mean250"]), -1),
        "net_short_positive": (s["net_short_proxy"].ge(0), 1),
        "net_short_negative": (s["net_short_proxy"].lt(0), -1),
    }
    events = []
    for name, (condition, direction) in specs.items():
        active = condition.fillna(False)
        starts = active & ~active.groupby(s["ticker"], sort=False).shift(1, fill_value=False)
        part = s.loc[starts, ["date", "ticker", "position20_proxy", "position20_pct", "short_mean250"]].copy()
        part["signal"], part["direction"] = name, direction
        events.append(part)
    return pd.concat(events, ignore_index=True).sort_values(["date", "ticker", "signal"]).reset_index(drop=True)


def split_flow_events(flow: pd.DataFrame) -> pd.DataFrame:
    """Use the repository's preregistered split-flow algorithm on daily summaries."""
    from scripts.split_flow_signals import signals

    required = {"date", "ticker", "主动净流入", "大单净买", "成交额", "收盘"}
    if required - set(flow):
        raise ValueError(f"flow missing columns: {sorted(required - set(flow))}")
    rows = []
    for ticker, g in flow.sort_values(["ticker", "date"]).groupby("ticker", sort=False):
        g = g.copy()
        g.index = pd.DatetimeIndex(pd.to_datetime(g["date"]))
        sig = signals(g)
        for column, direction in (("拆单吸筹", 1), ("拆单派发", -1)):
            active = sig[column].fillna(False).astype(bool)
            starts = active & ~active.shift(1, fill_value=False)
            for date in active.index[starts]:
                rows.append({"date": pd.Timestamp(date).normalize(), "ticker": ticker,
                             "signal": column, "direction": direction})
    return pd.DataFrame(rows, columns=["date", "ticker", "signal", "direction"])


def evaluate_events(events: pd.DataFrame, opens: pd.DataFrame, members: pd.DataFrame,
                    *, split: pd.Timestamp = SPLIT, horizons: tuple[int, ...] = HORIZONS,
                    cost: float = ONE_WAY_COST) -> pd.DataFrame:
    """PIT S&P events, next-session open entry, H-session open exit and equal-weight PIT excess."""
    if events.empty:
        return pd.DataFrame(columns=["date", "ticker", "signal", "direction", "horizon", "phase",
                                     "entry", "exit", "asset_return", "pool_return", "excess"])
    sessions = pd.DatetimeIndex(opens.index)
    x = events.copy()
    x["date"] = pd.to_datetime(x["date"]).dt.normalize()
    x = x.loc[x["date"].isin(sessions)].copy()
    # Resolve the index's historical roster at each signal date; no current-list fallback.
    keep = pit_member_mask(x, members)
    x = x.loc[keep].copy()
    if x.empty:
        return pd.DataFrame(columns=["date", "ticker", "signal", "direction", "horizon", "phase",
                                     "entry", "exit", "asset_return", "pool_return", "excess"])
    col_index = pd.Index(opens.columns)
    x["si"] = sessions.get_indexer(x["date"])
    x["ti"] = col_index.get_indexer(x["ticker"].astype(str))
    x = x.loc[x["ti"].ge(0)].copy()
    prices = opens.to_numpy(dtype=float, copy=False)
    results = []
    for horizon in horizons:
        viable = x.loc[x["si"].add(horizon + 1).lt(len(sessions))].copy()
        if viable.empty:
            continue
        si, ti = viable["si"].to_numpy(int), viable["ti"].to_numpy(int)
        entry_px, exit_px = prices[si + 1, ti], prices[si + horizon + 1, ti]
        valid = np.isfinite(entry_px) & np.isfinite(exit_px) & (entry_px > 0) & (exit_px > 0)
        viable = viable.loc[valid].copy()
        if viable.empty:
            continue
        entry_px, exit_px = entry_px[valid], exit_px[valid]
        sign = viable["direction"].to_numpy(float)
        long_returns = exit_px / entry_px * (1 - cost) ** 2 - 1
        short_returns = entry_px / exit_px * (1 - cost) ** 2 - 1
        viable["asset_return"] = np.where(sign > 0, long_returns, short_returns)
        viable["entry"] = sessions[viable["si"].to_numpy(int) + 1]
        viable["exit"] = sessions[viable["si"].to_numpy(int) + horizon + 1]
        pool_by_date = {}
        for date, group in viable.groupby("date", sort=False):
            roster = members_at(members, pd.Timestamp(date))
            inds = col_index.get_indexer(list(roster))
            inds = inds[inds >= 0]
            if not len(inds):
                continue
            day = int(group["si"].iloc[0])
            a, b = prices[day + 1, inds], prices[day + horizon + 1, inds]
            good = np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)
            if good.any():
                long_bench = np.mean(b[good] / a[good] * (1 - cost) ** 2 - 1)
                short_bench = np.mean(a[good] / b[good] * (1 - cost) ** 2 - 1)
                pool_by_date[pd.Timestamp(date)] = (float(long_bench), float(short_bench))
        paired = viable["date"].map(pool_by_date)
        viable["pool_long"] = paired.map(lambda v: v[0] if isinstance(v, tuple) else np.nan)
        viable["pool_short"] = paired.map(lambda v: v[1] if isinstance(v, tuple) else np.nan)
        viable = viable.dropna(subset=["pool_long", "pool_short"])
        viable["pool_return"] = np.where(viable["direction"].to_numpy(int) > 0,
                                          viable["pool_long"], viable["pool_short"])
        viable["excess"] = viable["asset_return"] - viable["pool_return"]
        discovery, validation = split_cohorts(pd.DatetimeIndex(viable["date"]), None, split,
                                               sessions=sessions, holding_sessions=horizon)
        viable["phase"] = np.select([discovery, validation], ["发现期", "验证期"], default="跨界/不可用")
        viable["horizon"] = horizon
        results.append(viable.loc[viable["phase"].ne("跨界/不可用"),
                                  ["date", "ticker", "signal", "direction", "horizon", "phase",
                                   "entry", "exit", "asset_return", "pool_return", "excess"]])
    return pd.concat(results, ignore_index=True) if results else pd.DataFrame()


def summarize(frame: pd.DataFrame, sessions: pd.DatetimeIndex | None = None) -> dict:
    """Aggregate by event date before NW inference to avoid treating same-day names as independent."""
    if frame.empty:
        return {"n": 0, "signal_days": 0, "coverage": 0., "asset_mean": np.nan, "excess_mean": np.nan,
                "win_rate": np.nan, "excess_win_rate": np.nan, "nw_t": np.nan, "p": np.nan}
    daily = frame.groupby("date", sort=True)["excess"].mean()
    if sessions is not None and len(daily):
        calendar = pd.DatetimeIndex(sessions)
        calendar = calendar[(calendar >= daily.index.min()) & (calendar <= daily.index.max())]
        daily = daily.reindex(calendar, fill_value=0.)
    t = newey_west_t(daily, lags=max(1, int(frame["horizon"].iloc[0]))) if len(daily) >= 30 else np.nan
    p = math.erfc(abs(t) / math.sqrt(2)) if np.isfinite(t) else np.nan
    return {"n": int(len(frame)), "signal_days": int(len(daily)), "coverage": float(len(frame)),
            "asset_mean": float(frame["asset_return"].mean()), "excess_mean": float(frame["excess"].mean()),
            "win_rate": float(frame["asset_return"].gt(0).mean()),
            "excess_win_rate": float(frame["excess"].gt(0).mean()), "nw_t": float(t), "p": float(p)}

