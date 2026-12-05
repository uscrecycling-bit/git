import numpy as np
import pandas as pd

from quant_lab.event_labels import triple_barrier, walk_forward_meta
from quant_lab.overfit import pbo_cscv


def test_barriers_start_next_open_and_stop_wins_intraday_ambiguity():
    dates = pd.bdate_range("2024-01-01", periods=5)
    bars = pd.DataFrame({"Open": [130, 100, 85, 100, 100], "High": [140, 125, 106, 104, 102],
                         "Low": [129, 89, 75, 98, 97], "Close": [132, 108, 85, 100, 98]}, index=dates)
    signals = pd.DataFrame({"side": [1, -1], "risk": [.10, .10]}, index=dates[:2])
    out = triple_barrier(bars, signals)
    assert out.loc[dates[0], "entry_price"] == 100
    assert out.loc[dates[0], "exit_price"] == 90
    assert out.loc[dates[0], "reason"] == "止损"
    assert out.loc[dates[1], "reason"] == "止损"
    assert np.isclose(out.loc[dates[1], "exit_price"], 93.5)
    opening_gap = bars.copy()
    opening_gap.loc[dates[1], ["Low", "High"]] = [95, 105]
    result = triple_barrier(opening_gap, signals.iloc[:1])
    assert result.loc[dates[0], "exit_price"] == 85  # beyond the previously set stop


def test_unmatured_and_missing_bars_stay_unlabelled():
    dates = pd.bdate_range("2024-01-01", periods=5)
    bars = pd.DataFrame(100., index=dates, columns=["Open", "High", "Low", "Close"])
    signals = pd.DataFrame({"side": [1, 1, 1], "risk": [.05, .05, np.nan]}, index=dates[[0, 3, 4]])
    assert triple_barrier(bars, signals)["meta_label"].isna().all()
    bars.loc[dates[2], "High"] = np.nan
    out = triple_barrier(bars, signals, horizon=3)
    assert out.loc[dates[0], "reason"] == "盘路缺失"


def test_meta_fit_rejects_unsettled_and_future_labels():
    dates = pd.bdate_range("2020-01-01", periods=24)
    row = np.arange(len(dates))
    features = pd.DataFrame({"funds": row % 2, "macro": np.sin(row)}, index=dates)
    y = pd.Series(row % 2, index=dates)
    exits = pd.Series(dates, index=dates)
    exits.iloc[5] = dates[6]  # this date equals the first predicted date
    a = walk_forward_meta(features, y, exits, folds=4, min_train=4)
    assert a.loc[dates[6], "train_samples"] == 5
    y.iloc[5:] = 1 - y.iloc[5:]
    b = walk_forward_meta(features, y, exits, folds=4, min_train=4)
    pd.testing.assert_series_equal(a.probability.iloc[6:12], b.probability.iloc[6:12])


def test_pbo_cs_cv_selects_consistently_best_and_counts_trials():
    rng = np.random.default_rng(17)
    common = rng.normal(0, .01, 60)
    r = np.column_stack([common+.04, common+.02, common-.02])
    exact = pbo_cscv(r, blocks=6)
    assert exact == {"pbo": 0., "splits": 20, "skipped": 0, "trials": 3}
    r[:, -1] = 0
    assert pbo_cscv(r, blocks=6)["skipped"] == 20
