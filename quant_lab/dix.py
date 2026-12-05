"""FINRA off-exchange short-sale ratio proxy, with point-in-time constituents."""
from __future__ import annotations

import numpy as np
import pandas as pd

HORIZONS = (20, 60)


def daily_ratio(tape, unadjusted_close, members, roster_as_of):
    """Weight each FINRA short-share ratio by FINRA total shares times nominal close."""
    if tape is None or tape.empty or not members:
        return None
    raw = tape.assign(Symbol=tape["Symbol"].str.replace(".", "-", regex=False))
    volume = raw.groupby("Symbol")[["ShortVolume", "TotalVolume"]].sum(min_count=1)
    volume = volume.reindex(sorted(members))
    price = unadjusted_close.reindex(volume.index)
    eligible = (price.gt(0) & np.isfinite(price) & volume["TotalVolume"].gt(0)
                & volume["ShortVolume"].ge(0) & volume["ShortVolume"].le(volume["TotalVolume"]))
    coverage = eligible.mean()
    if coverage < .70:
        return None
    total = (volume.loc[eligible, "TotalVolume"] * price.loc[eligible]).sum()
    short = (volume.loc[eligible, "ShortVolume"] * price.loc[eligible]).sum()
    return {"ratio": short / total, "stock_coverage": coverage,
            "n_stocks": int(eligible.sum()), "roster_as_of": pd.Timestamp(roster_as_of).date().isoformat()}


def trailing_percentile(history):
    return history.rolling(253, min_periods=61).apply(
        lambda x: ((x[:-1] < x[-1]).sum() + .5 * (x[:-1] == x[-1]).sum()) / np.isfinite(x[:-1]).sum(),
        raw=True,
    )


def descriptive(history, spy, cutoff):
    """Only matured outcomes from next regular open to the horizon's close."""
    cutoff = pd.Timestamp(cutoff)
    data = history.sort_index().loc[:cutoff].copy()
    if data.empty:
        return {"status": "missing"}
    data["percentile"] = trailing_percentile(data["ratio"])
    last = data.iloc[-1]
    out = {"status": "observation", "source": "FINRA CNMS + Alpaca SIP",
           "as_of": data.index[-1], **last.to_dict(), "forward_stats": {}}
    if spy.empty:
        return out
    tape = spy.sort_index().loc[:cutoff]
    for horizon in HORIZONS:
        returns = tape["Close"].shift(-horizon) / tape["Open"].shift(-1) - 1
        sample = data.join(returns.rename("return")).dropna(subset=["percentile", "return"])
        groups = (("all", sample), ("bottom_20", sample[sample["percentile"] <= .20]),
                  ("top_20", sample[sample["percentile"] >= .80]))
        out["forward_stats"][str(horizon)] = {
            name: {"n": len(part), "mean_return": part["return"].mean(),
                   "positive_share": part["return"].gt(0).mean()} for name, part in groups
        }
    return out
