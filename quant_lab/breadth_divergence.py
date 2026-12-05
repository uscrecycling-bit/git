"""Compare breadth at a fresh SPY extreme with its prior comparable extreme."""
from __future__ import annotations

import numpy as np
import pandas as pd

from quant_lab.reversal import mcclellan_breadth

LOOKBACK = 63


def measures(prices, members):
    prices = prices.reindex(index=members.index, columns=members.columns)
    prices = prices.where(np.isfinite(prices) & prices.gt(0))
    average = prices.rolling(200, min_periods=180).mean()
    valid = members & prices.notna() & average.notna()
    total = valid.sum(axis=1)
    coverage = total / members.sum(axis=1).replace(0, np.nan)
    participation = (prices.gt(average) & valid).sum(axis=1) / total.where(coverage >= .9)
    oscillator = mcclellan_breadth(prices, members)["oscillator"]
    return pd.DataFrame({"above_200d": participation, "mcclellan": oscillator, "coverage": coverage})


def latest(spy, breadth, cutoff):
    spy = spy.sort_index().loc[:pd.Timestamp(cutoff)].dropna()
    if len(spy) <= LOOKBACK:
        return {"status": "missing"}
    observed = breadth.reindex(spy.index)
    day = spy.index[-1]
    prior = spy.iloc[-LOOKBACK - 1:-1]
    price = spy.iloc[-1]
    result = {"as_of": day.isoformat()[:10], "status": "observation",
              "lookback_sessions": LOOKBACK, "current": observed.iloc[-1].to_dict(),
              "condition": "无新高新低"}
    if price > prior.max():
        base, direction = prior.idxmax(), 1
        result["condition"] = "63 日新高"
    elif price < prior.min():
        base, direction = prior.idxmin(), -1
        result["condition"] = "63 日新低"
    else:
        return result
    result["reference_date"] = base.isoformat()[:10]
    for key in ("above_200d", "mcclellan"):
        current, previous = observed.at[day, key], observed.at[base, key]
        change = current - previous
        if not np.isfinite(change):
            finding = "缺数据"
        elif abs(change) < 1e-12:
            finding = "持平"
        else:
            finding = "同步" if direction * change > 0 else "背离"
        result[key] = {"reference": previous, "change": change, "finding": finding}
    return result
