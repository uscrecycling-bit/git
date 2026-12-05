"""Barrier labels and purged walk-forward meta-labels for research signals."""
from __future__ import annotations

import numpy as np
import pandas as pd

from quant_lab.overfit import purged_splits


def triple_barrier(bars: pd.DataFrame, signals: pd.DataFrame, *, horizon=20, reward=2., cost=.001):
    """Index signals by their close date with side (+1/-1) and risk (fraction of entry)."""
    if not bars.index.is_monotonic_increasing or not bars.index.is_unique:
        raise ValueError("Bars must have unique increasing exchange sessions")
    if horizon < 1 or not np.isfinite(reward) or reward <= 0 or not 0 <= cost < 1:
        raise ValueError("Invalid barrier settings")
    fields = ["Open", "High", "Low", "Close"]
    ohlc = bars[fields].to_numpy(dtype=float)
    result = []
    for date, row in signals.iterrows():
        loc = bars.index.get_indexer([date])[0]
        entry_idx = loc + 1
        side, risk = row["side"], row["risk"]
        if loc < 0 or entry_idx >= len(bars) or side not in (-1, 1) or not np.isfinite(risk) or not 0 < risk < 1 or (side == -1 and reward*risk >= 1):
            result.append(("缺少可用入场", pd.NaT, pd.NaT, np.nan, np.nan, np.nan, np.nan))
            continue
        entry = ohlc[entry_idx, 0]
        if not np.isfinite(entry) or entry <= 0:
            result.append(("缺少可用入场", pd.NaT, pd.NaT, np.nan, np.nan, np.nan, np.nan))
            continue
        stop, target = entry * (1 - side*risk), entry * (1 + side*reward*risk)
        planned = loc + horizon
        reason, final_idx, exit_px = "未成熟", None, np.nan
        for j in range(entry_idx, min(planned+1, len(bars))):
            op, hi, lo, close = ohlc[j]
            if not np.isfinite(op) or op <= 0:
                reason = "盘路缺失"
                break
            if side * (op - stop) <= 0 or side * (op - target) >= 0:
                reason = "止损" if side * (op - stop) <= 0 else "止盈"
                final_idx, exit_px = j, op
                break
            if not (np.isfinite(hi) and np.isfinite(lo) and 0 < lo <= hi):
                reason = "盘路缺失"
                break
            worst, best = (lo, hi) if side == 1 else (hi, lo)
            if side * (worst - stop) <= 0:
                reason, final_idx, exit_px = "止损", j, stop
                break
            if side * (best - target) >= 0:
                reason, final_idx, exit_px = "止盈", j, target
                break
            if j == planned:
                if np.isfinite(close) and close > 0:
                    reason, final_idx, exit_px = "到期", j, close
                else:
                    reason = "盘路缺失"
        if final_idx is None:
            result.append((reason, bars.index[entry_idx], pd.NaT, entry, np.nan, np.nan, np.nan))
        else:
            ratio = exit_px / entry
            net = side * (ratio - 1) - cost * (1 + ratio)
            result.append((reason, bars.index[entry_idx], bars.index[final_idx], entry, exit_px, net, net / risk))
    out = pd.DataFrame(result, index=signals.index, columns=[
        "reason", "entry_date", "exit_date", "entry_price", "exit_price", "net_return", "r_multiple"])
    out["meta_label"] = out["net_return"].gt(0).astype("Int8").where(out["net_return"].notna())
    return out


def walk_forward_meta(features, target, exits, *, min_train=80, folds=6, threshold=.5):
    """Fit on dated, settled labels only. MultiIndex level 0 may be session date."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if not (features.index.equals(target.index) and features.index.equals(exits.index)):
        raise ValueError("Features, targets and exit timestamps must have identical row keys")
    if min_train < 2 or folds < 2 or not 0 < threshold < 1:
        raise ValueError("Invalid walk-forward configuration")
    signal_dates = pd.DatetimeIndex(features.index.get_level_values(0))
    dates = signal_dates.unique().sort_values()
    exit_dates = pd.DatetimeIndex(pd.to_datetime(exits))
    complete = np.isfinite(features.to_numpy(dtype=float, na_value=np.nan)).all(axis=1)
    result = np.full(len(features), np.nan)
    train_samples = np.zeros(len(features), dtype=int)
    if len(dates) >= 2:
        for tr, te in purged_splits(len(dates), k=min(folds, len(dates))):
            first = dates[te[0]]
            known = dates[tr][dates[tr] < first]
            train = signal_dates.isin(known) & (exit_dates < first) & target.isin([0, 1]).to_numpy() & complete
            test = signal_dates.isin(dates[te]) & complete
            if train.sum() < min_train or not test.any() or target.iloc[train].nunique() != 2:
                continue
            pipeline = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
            pipeline.fit(features.iloc[train], target.iloc[train].astype(int))
            result[test] = pipeline.predict_proba(features.iloc[test])[:, 1]
            train_samples[test] = train.sum()
    probability = pd.Series(result, index=features.index)
    return pd.DataFrame({"probability": probability, "take": probability.ge(threshold).astype("boolean").where(probability.notna()),
                         "train_samples": train_samples}, index=features.index)
