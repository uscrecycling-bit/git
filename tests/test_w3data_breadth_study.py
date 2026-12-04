import numpy as np
import pandas as pd
import pytest

from examples import w3data_breadth_study as study
from quant_lab.reversal import mcclellan_breadth


def test_breadth_uses_point_in_time_members_and_does_not_mask_missing_coverage():
    dates = pd.bdate_range("2020-01-01", periods=47)
    steps = np.arange(len(dates))
    close = pd.DataFrame({"A": 100 + steps, "B": 100 - steps, "C": 100 + steps, "OUT": 100 - steps}, index=dates)
    members = pd.DataFrame({"A": True, "B": True, "C": True, "MISSING": False}, index=dates)
    members.loc[dates[40], "MISSING"] = True
    close.loc[dates[42], "A"] = np.nan
    result = mcclellan_breadth(close, members)

    assert result.loc[dates[39], "breadth"] == pytest.approx(1 / 3)
    assert result.loc[dates[39], "oscillator"] == pytest.approx(0)
    assert result.loc[dates[40], "coverage"] == pytest.approx(0.75)
    assert result.loc[dates[42:44], "oscillator"].isna().all()
    assert pd.isna(result.loc[dates[40], "oscillator"])


def test_label_uses_next_open_and_future_data_cannot_change_earlier_features():
    dates = pd.bdate_range("2019-01-01", periods=240)
    steps = np.arange(len(dates))
    o = pd.DataFrame({"SPY": 100 + 2 * steps}, index=dates, dtype=float)
    c = pd.DataFrame({"SPY": 100 + steps, "A": 100 + steps}, index=dates, dtype=float)
    members = pd.DataFrame(True, index=dates, columns=["A"])
    # The current close is irrelevant to the return label, and missing entry bars are never skipped.
    o.iloc[205, 0] = 1_000
    o.iloc[206, 0] = np.nan
    base = study.study_panel({"Open": o, "Close": c, "RawClose": c}, members)
    assert base.loc[dates[204], "label_end"] == dates[210]
    assert base.loc[dates[204], "up"] == 0.0
    assert pd.isna(base.loc[dates[205], "up"])

    changed = c.copy()
    changed.iloc[212:] *= 0.5
    updated = study.study_panel({"Open": o, "Close": changed, "RawClose": changed}, members)
    cols = ["coverage", "breadth", "oscillator", "trend"]
    pd.testing.assert_frame_equal(base.loc[:dates[211], cols], updated.loc[:dates[211], cols])


def test_holdout_is_frozen_and_training_labels_finish_before_each_fold():
    dates = pd.bdate_range("2017-01-02", "2025-02-28")
    k = np.arange(len(dates))
    panel = pd.DataFrame({"trend": k % 2, "breadth": np.sin(k), "oscillator": np.cos(k),
                          "up": (k % 3 == 0).astype(float), "label_end": dates.to_series().shift(-6),
                          "coverage": 1.0}, index=dates)
    original = study.predict(panel)
    changed = panel.copy()
    changed.loc[study.HOLDOUT:, "up"] = 1 - changed.loc[study.HOLDOUT:, "up"]
    rerun = study.predict(changed)

    assert not original.empty and original["phase"].nunique() == 2
    assert (original["last_train_exit"] < original["fit_cutoff"]).all()
    assert original.loc[study.HOLDOUT:, "fit_cutoff"].eq(pd.Timestamp(study.HOLDOUT)).all()
    pd.testing.assert_frame_equal(original.drop(columns="up"), rerun.drop(columns="up"))
