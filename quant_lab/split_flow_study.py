"""Point-in-time split-flow feature construction and cross-sectional validation."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from quant_lab.backtest_utils import newey_west_t, split_cohorts

HORIZON = 5
ONE_WAY_COST = 0.001
FACTORS = ("large_only", "split_only", "combined")


def build_factors(flow: pd.DataFrame, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """Compute five-session flows / trailing 20-session turnover, using only t data."""
    required = {"date", "ticker", "大单净买", "拆单净买", "成交额"}
    if not required.issubset(flow.columns):
        raise ValueError(f"flow missing columns: {sorted(required - set(flow.columns))}")
    x = flow.copy()
    x["date"] = pd.to_datetime(x["date"], errors="coerce").dt.tz_localize(None).dt.normalize()
    x["ticker"] = x["ticker"].astype(str).str.upper().str.replace(".", "-", regex=False)
    for col in ("大单净买", "拆单净买", "成交额"):
        x[col] = pd.to_numeric(x[col], errors="coerce")
    x = x.dropna(subset=["date", "ticker"]).sort_values(["ticker", "date"])
    x = x.drop_duplicates(["date", "ticker"], keep="last")
    cal = pd.DatetimeIndex(sessions).tz_localize(None).normalize().unique().sort_values()
    blocks = []
    for ticker, g in x.groupby("ticker", sort=True):
        g = g.set_index("date").reindex(cal)
        denom = g["成交额"].rolling(20, min_periods=20).sum().where(lambda s: s > 0)
        big5 = g["大单净买"].rolling(5, min_periods=5).sum()
        split5 = g["拆单净买"].rolling(5, min_periods=5).sum()
        block = pd.DataFrame({"date": cal, "ticker": ticker,
                              "large_only": big5.div(denom),
                              "split_only": split5.div(denom),
                              "combined": (big5 + split5).div(denom)})
        blocks.append(block)
    return pd.concat(blocks, ignore_index=True) if blocks else pd.DataFrame(
        columns=["date", "ticker", *FACTORS])


def forward_excess(open_prices: pd.DataFrame, horizon: int = HORIZON,
                   cost: float = ONE_WAY_COST) -> pd.DataFrame:
    """Signal close t; buy t+1 open and exit after `horizon` sessions at open."""
    if horizon < 1:
        raise ValueError("horizon must be positive")
    opens = open_prices.apply(pd.to_numeric, errors="coerce")
    entry = opens.shift(-1)
    exit_ = opens.shift(-(horizon + 1))
    net = exit_.div(entry).mul((1 - cost) ** 2).sub(1)
    benchmark = net.mean(axis=1, skipna=True)
    return net.sub(benchmark, axis=0)


def add_cohorts(frame: pd.DataFrame, sessions: pd.DatetimeIndex,
                split: pd.Timestamp, horizon: int = HORIZON) -> pd.DataFrame:
    """Assign disjoint discovery / validation cohorts by actual entry and exit sessions."""
    if frame.empty:
        return frame.assign(cohort=pd.Series(dtype=str))
    discovery, validation = split_cohorts(pd.DatetimeIndex(frame["date"]), None, split,
                                           sessions=pd.DatetimeIndex(sessions),
                                           holding_sessions=horizon)
    out = frame.copy()
    out["cohort"] = np.select([discovery, validation], ["discovery", "validation"],
                              default="boundary")
    return out


def _p_from_t(t: float) -> float:
    return float(math.erfc(abs(t) / math.sqrt(2))) if np.isfinite(t) else float("nan")


def summarize(panel: pd.DataFrame, cohort: str) -> dict:
    """Report daily rank IC and quintile excess-return curve with HAC inference."""
    x = panel.loc[panel["cohort"].eq(cohort)].dropna(subset=["excess", *FACTORS])
    out = {"cohort": cohort, "rows": int(len(x)), "dates": int(x.date.nunique()), "factors": {}}
    for factor in FACTORS:
        daily_ic, daily_spread, bins = [], [], {i: [] for i in range(1, 6)}
        for _, day in x.groupby("date", sort=True):
            if len(day) < 10:
                continue
            f = day[factor].to_numpy(dtype=float)
            y = day["excess"].to_numpy(dtype=float)
            if np.ptp(f) == 0 or np.ptp(y) == 0:
                continue
            daily_ic.append((day.date.iloc[0], float(np.corrcoef(rankdata(f), rankdata(y))[0, 1])))
            q = pd.qcut(day[factor].rank(method="first"), 5, labels=False) + 1
            qret = day.assign(_q=q).groupby("_q")["excess"].mean()
            for i, value in qret.items():
                bins[int(i)].append(float(value))
            if 1 in qret.index and 5 in qret.index:
                daily_spread.append((day.date.iloc[0], float(qret.loc[5] - qret.loc[1])))
        ic = pd.Series([v for _, v in daily_ic])
        spread = pd.Series([v for _, v in daily_spread])
        ic_t = newey_west_t(ic, HORIZON - 1) if len(ic) >= max(30, HORIZON) else np.nan
        spread_t = newey_west_t(spread, HORIZON - 1) if len(spread) >= max(30, HORIZON) else np.nan
        out["factors"][factor] = {
            "ic_mean": float(ic.mean()) if len(ic) else np.nan,
            "ic_t": float(ic_t), "ic_p": _p_from_t(ic_t), "ic_dates": int(len(ic)),
            "spread_mean": float(spread.mean()) if len(spread) else np.nan,
            "spread_t": float(spread_t), "spread_p": _p_from_t(spread_t),
            "spread_dates": int(len(spread)),
            "quintiles": {str(i): float(np.mean(vals)) if vals else np.nan for i, vals in bins.items()},
        }
    # Paired daily difference tests answer whether adding split flow improves the baseline.
    for metric in ("ic", "spread"):
        base_rows = out["factors"]["large_only"]
        for challenger in ("split_only", "combined"):
            row = out["factors"][challenger]
            # Means can be paired only when the date-level observations coincide. The date
            # series are reconstructed below from the same cohort and complete-case panel.
            values = {}
            for factor in ("large_only", challenger):
                series = []
                for _, day in x.groupby("date", sort=True):
                    if len(day) < 10 or day[factor].nunique() < 2 or day["excess"].nunique() < 2:
                        continue
                    if metric == "ic":
                        series.append((day.date.iloc[0], float(np.corrcoef(
                            rankdata(day[factor].to_numpy(float)), rankdata(day.excess.to_numpy(float)))[0, 1])))
                    else:
                        q = pd.qcut(day[factor].rank(method="first"), 5, labels=False) + 1
                        qr = day.assign(_q=q).groupby("_q").excess.mean()
                        if 1 in qr.index and 5 in qr.index:
                            series.append((day.date.iloc[0], float(qr.loc[5] - qr.loc[1])))
                values[factor] = pd.Series(dict(series), dtype=float)
            paired = pd.concat(values, axis=1).dropna()
            diff = paired[challenger] - paired["large_only"] if len(paired) else pd.Series(dtype=float)
            t = newey_west_t(diff, HORIZON - 1) if len(diff) >= max(30, HORIZON) else np.nan
            row[f"{metric}_increment"] = float(diff.mean()) if len(diff) else np.nan
            row[f"{metric}_increment_t"] = float(t)
            row[f"{metric}_increment_p"] = _p_from_t(t)
    return out

