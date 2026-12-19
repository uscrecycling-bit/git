"""Pre-registered economic review of the W3-style net-short proxy direction."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from quant_lab.backtest_utils import newey_west_t, split_cohorts
from quant_lab.darkpool_signals import members_at

COST = 0.001
HOLD = 60
SPLIT = pd.Timestamp("2021-01-04")


def cross_section_bins(frame: pd.DataFrame, column: str, bins: int) -> pd.Series:
    """Stable equal-count daily ranks; ties break by input order, never by future data."""
    pct = frame.groupby("date", sort=False)[column].rank(method="first", pct=True)
    return np.ceil(pct * bins).clip(1, bins).astype("Int64")


def add_point_in_time_groups(panel: pd.DataFrame, prices: dict, fundamentals: pd.DataFrame,
                             sessions: pd.DatetimeIndex) -> tuple[pd.DataFrame, dict]:
    """Add a conservative shares×price size proxy and trailing 20-session dollar liquidity."""
    x = panel.copy()
    share_rows = fundamentals.loc[fundamentals.field.eq("股数"), ["ticker", "filed", "value"]].copy()
    share_rows["ticker"] = share_rows.ticker.astype(str).str.upper().str.replace(".", "-", regex=False)
    share_rows["filed"] = pd.to_datetime(share_rows.filed).dt.normalize()
    share_rows["value"] = pd.to_numeric(share_rows.value, errors="coerce")
    share_rows = share_rows.dropna().loc[lambda d: d.value.gt(0)]
    # SEC filing-date-only cache: conservatively usable on the next Alpaca session.
    share_rows["available"] = [sessions[sessions.searchsorted(d, side="right")]
                               if sessions.searchsorted(d, side="right") < len(sessions) else pd.NaT
                               for d in share_rows.filed]
    share_rows = (share_rows.dropna(subset=["available"]).groupby(["ticker", "available"], as_index=False)
                  .agg(shares=("value", "sum")))
    share_map = {t: g.sort_values("available") for t, g in share_rows.groupby("ticker", sort=False)}
    px = prices["prices"] if "prices" in prices else prices
    close, volume = px["Close"], px["Volume"]
    x["mcap_proxy"] = np.nan
    x["dollar_volume20"] = np.nan
    for ticker, ids in x.groupby("ticker", sort=False).groups.items():
        if ticker not in close or ticker not in volume:
            continue
        dates = pd.DatetimeIndex(x.loc[ids, "date"])
        shares = share_map.get(ticker)
        if shares is not None and len(shares):
            pos = shares.available.searchsorted(dates, side="right") - 1
            vals = np.where(pos >= 0, shares.shares.to_numpy()[np.maximum(pos, 0)], np.nan)
            x.loc[ids, "mcap_proxy"] = vals * x.loc[ids, "close"].to_numpy()
        dollar_vol = (close[ticker] * volume[ticker]).rolling(20, min_periods=20).mean()
        x.loc[ids, "dollar_volume20"] = dollar_vol.reindex(dates).to_numpy()
    x["size_group"] = pd.Series(pd.NA, index=x.index, dtype="Int64")
    x["liquidity_group"] = pd.Series(pd.NA, index=x.index, dtype="Int64")
    for _, ids in x.groupby("date", sort=False).groups.items():
        sub = x.loc[ids]
        for col, dest in (("mcap_proxy", "size_group"), ("dollar_volume20", "liquidity_group")):
            valid = sub[col].notna() & sub[col].gt(0)
            if valid.sum() >= 3:
                x.loc[sub.index[valid], dest] = np.ceil(sub.loc[valid, col].rank(method="first", pct=True) * 3).clip(1, 3).astype(int)
    coverage = {"size_rows": int(x.mcap_proxy.notna().sum()), "rows": len(x),
                "size_pct": float(x.mcap_proxy.notna().mean()) if len(x) else 0.,
                "liquidity_pct": float(x.dollar_volume20.notna().mean()) if len(x) else 0.}
    return x, coverage


def construct_panel(finra: pd.DataFrame, prices: dict, members: pd.DataFrame,
                    fundamentals: pd.DataFrame, *, start: str = "2016-01-04") -> tuple[pd.DataFrame, dict]:
    """Build one cross-sectional observation per available PIT S&P member/session."""
    px = prices["prices"]
    opens, closes, volumes = (px[k].sort_index() for k in ("Open", "Close", "Volume"))
    sessions = pd.DatetimeIndex(opens.index)
    max_signal_date = members.index.max()
    dates = sessions[(sessions >= pd.Timestamp(start)) & (sessions <= max_signal_date)]
    rosters = {d: members_at(members, d) for d in dates}
    union = set().union(*(set(v) for v in members.members))
    f = finra.copy()
    f["date"] = pd.to_datetime(f.date).dt.normalize()
    f["ticker"] = f.ticker.astype(str).str.upper().str.replace(".", "-", regex=False)
    f = f.loc[f.ticker.isin(union) & f.date.isin(dates)].copy()
    f["short"] = pd.to_numeric(f.short, errors="coerce")
    f["total"] = pd.to_numeric(f.total, errors="coerce")
    f = f.dropna(subset=["short", "total"]).loc[lambda d: d.total.gt(0)]
    f["net_short_ratio"] = (2 * f.short - f.total) / f.total
    f = f.loc[f.net_short_ratio.between(-1, 1, inclusive="both")]
    rows = []
    price_tickers = set(closes.columns)
    for ticker, group in f.groupby("ticker", sort=False):
        if ticker not in price_tickers or ticker not in volumes:
            continue
        g = group.sort_values("date").copy()
        g["close"] = closes[ticker].reindex(pd.DatetimeIndex(g.date)).to_numpy()
        g["open"] = opens[ticker].reindex(pd.DatetimeIndex(g.date)).to_numpy()
        g["volume"] = volumes[ticker].reindex(pd.DatetimeIndex(g.date)).to_numpy()
        g = g.loc[np.isfinite(g.close) & np.isfinite(g.open) & (g.close >= 5) & (g.open > 0)]
        pit = np.fromiter((ticker in rosters.get(d, ()) for d in pd.DatetimeIndex(g.date)), bool, len(g))
        g = g.loc[pit].copy()
        if g.empty:
            continue
        g = g.sort_values("date")
        dollar = closes[ticker] * volumes[ticker]
        liq = dollar.rolling(20, min_periods=20).mean()
        g["dollar_volume20"] = liq.reindex(pd.DatetimeIndex(g.date)).to_numpy()
        rows.append(g[["date", "ticker", "net_short_ratio", "close", "open", "volume", "dollar_volume20"]])
    panel = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    if panel.empty:
        return panel, {"pit_last": str(max_signal_date.date()), "source_rows": len(f), "eligible_rows": 0}
    panel = panel.sort_values(["date", "ticker"], kind="stable").reset_index(drop=True)
    panel["quintile"] = cross_section_bins(panel, "net_short_ratio", 5)
    panel, coverage = add_point_in_time_groups(panel, prices, fundamentals, sessions)
    return panel, {"pit_last": str(max_signal_date.date()), "source_rows": len(f),
                   "eligible_rows": len(panel), "symbols": int(panel.ticker.nunique()),
                   "first": str(panel.date.min().date()), "last": str(panel.date.max().date()), **coverage}


def evaluate_panel(panel: pd.DataFrame, opens: pd.DataFrame, members: pd.DataFrame,
                   *, split: pd.Timestamp = SPLIT, horizon: int = HOLD, cost: float = COST) -> pd.DataFrame:
    """Daily factor bins with next-open entries and H-session opens as exits."""
    if panel.empty:
        return pd.DataFrame()
    sessions, columns = pd.DatetimeIndex(opens.index), pd.Index(opens.columns)
    x = panel.copy().reset_index(drop=True)
    x["si"] = sessions.get_indexer(pd.to_datetime(x.date))
    x["ti"] = columns.get_indexer(x.ticker.astype(str))
    x = x.loc[x.si.ge(0) & x.ti.ge(0) & x.si.add(horizon + 1).lt(len(sessions))].copy()
    prices = opens.to_numpy(dtype=float, copy=False)
    si, ti = x.si.to_numpy(int), x.ti.to_numpy(int)
    entry, exit_ = prices[si + 1, ti], prices[si + horizon + 1, ti]
    good = np.isfinite(entry) & np.isfinite(exit_) & (entry > 0) & (exit_ > 0)
    x = x.loc[good].copy()
    entry, exit_ = entry[good], exit_[good]
    x["long_net"] = exit_ / entry * (1 - cost) ** 2 - 1
    x["long_gross"] = exit_ / entry - 1
    # Short-leg P&L is quoted on original position notional (entry - exit) / entry,
    # with entry and cover costs; do not divide by cover value as an inverse asset return.
    x["short_net"] = 1 - exit_ / entry - 2 * cost
    x["short_gross"] = 1 - exit_ / entry
    x["entry"] = sessions[x.si.to_numpy(int) + 1]
    x["exit"] = sessions[x.si.to_numpy(int) + horizon + 1]
    bench = {}
    for date, group in x.groupby("date", sort=False):
        roster = members_at(members, pd.Timestamp(date))
        inds = columns.get_indexer(list(roster)); inds = inds[inds >= 0]
        pos = int(group.si.iloc[0])
        if len(inds):
            a, b = prices[pos + 1, inds], prices[pos + horizon + 1, inds]
            ok = np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)
            if ok.any():
                bench[pd.Timestamp(date)] = float(np.mean(b[ok] / a[ok] * (1 - cost) ** 2 - 1))
    x["benchmark"] = x.date.map(bench)
    x["excess"] = x.long_net - x.benchmark
    disc, val = split_cohorts(pd.DatetimeIndex(x.date), None, split,
                              sessions=sessions, holding_sessions=horizon)
    x["phase"] = np.select([disc, val], ["发现期", "验证期"], default="跨界/不可用")
    return x.loc[x.phase.ne("跨界/不可用")].reset_index(drop=True)


def _daily_stats(group: pd.DataFrame, sessions: pd.DatetimeIndex, *, spread: bool = False) -> dict:
    if group.empty:
        return {"n": 0, "days": 0, "mean": np.nan, "win": np.nan, "excess": np.nan,
                "nw_t": np.nan, "p": np.nan}
    col = "spread" if spread else "long_net"
    daily_observed = group.groupby("date", sort=True)[col].mean()
    seq = sessions[(sessions >= daily_observed.index.min()) & (sessions <= daily_observed.index.max())]
    daily = daily_observed.reindex(seq, fill_value=0.)
    daily_excess = group.groupby("date", sort=True)["excess"].mean() if "excess" in group else None
    test_series = daily if spread else daily_excess.reindex(seq, fill_value=0.)
    t = newey_west_t(test_series, lags=HOLD) if len(test_series) >= 30 else np.nan
    return {"n": len(group), "days": int(group.date.nunique()), "mean": float(daily_observed.mean()),
            "win": float(daily_observed.gt(0).mean()),
            "excess": float(daily_excess.mean()) if daily_excess is not None else np.nan,
            "nw_t": t, "p": math.erfc(abs(t) / math.sqrt(2)) if np.isfinite(t) else np.nan}


def quintile_table(events: pd.DataFrame, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    rows = []
    for phase in ("发现期", "验证期"):
        for q in range(1, 6):
            g = events.loc[events.phase.eq(phase) & events.quintile.eq(q)]
            s = _daily_stats(g, sessions)
            s.update({"phase": phase, "quintile": q,
                      "mean_factor": float(g.net_short_ratio.mean()) if len(g) else np.nan})
            rows.append(s)
    return pd.DataFrame(rows)


def spread_table(events: pd.DataFrame, sessions: pd.DatetimeIndex,
                 group_col: str | None = None, *, reverse: bool = False) -> pd.DataFrame:
    rows = []
    if group_col is None:
        group_specs = [("全体", events)]
    else:
        group_specs = [(f"组{level}", events.loc[events[group_col].eq(level)]) for level in (1, 2, 3)]
    for name, whole in group_specs:
        for phase in ("发现期", "验证期"):
            by = whole.loc[whole.phase.eq(phase)].groupby(["date", "quintile"], sort=False).agg(
                long=("long_net", "mean"), long_gross=("long_gross", "mean"),
                short=("short_net", "mean"), short_gross=("short_gross", "mean"),
                excess=("excess", "mean"),
                n=("ticker", "size"), factor=("net_short_ratio", "mean")).reset_index()
            if by.empty:
                rows.append({"group": name, "phase": phase, "n": 0, "days": 0})
                continue
            top = by.loc[by.quintile.eq(5)].set_index("date")
            bottom = by.loc[by.quintile.eq(1)].set_index("date")
            common = top.index.intersection(bottom.index)
            paired = pd.DataFrame(index=common)
            if reverse:
                paired["spread"] = bottom.loc[common, "long"] + top.loc[common, "short"]
                paired["gross"] = bottom.loc[common, "long_gross"] + top.loc[common, "short_gross"]
            else:
                paired["spread"] = top.loc[common, "long"] + bottom.loc[common, "short"]
                paired["gross"] = top.loc[common, "long_gross"] + bottom.loc[common, "short_gross"]
            paired["excess"] = (bottom.loc[common, "excess"] if reverse
                                else top.loc[common, "excess"])
            paired["date"] = common
            stats = _daily_stats(paired.reset_index(drop=True), sessions, spread=True)
            stats.update({"group": name, "phase": phase,
                          "n": int(top.loc[common, "n"].sum() + bottom.loc[common, "n"].sum()),
                          "q1_mean_factor": float(bottom.loc[common, "factor"].mean()) if len(common) else np.nan,
                          "q5_mean_factor": float(top.loc[common, "factor"].mean()) if len(common) else np.nan,
                          "annualized_equiv": stats["mean"] * 252 / HOLD if np.isfinite(stats["mean"]) else np.nan,
                          "gross_mean": float(paired["gross"].mean()) if len(common) else np.nan,
                          "q5_long": float(top.loc[common, "long"].mean()) if len(common) else np.nan,
                          "q5_excess": float(top.loc[common, "excess"].mean()) if len(common) else np.nan})
            rows.append(stats)
    return pd.DataFrame(rows)

