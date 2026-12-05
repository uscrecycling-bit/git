import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

from quant_lab import full_report_calibration as cal


def example():
    path = Path(__file__).resolve().parents[1] / "examples/46_full_report_calibration.py"
    spec = importlib.util.spec_from_file_location("full_calibration_example", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_money_requires_fifteen_consecutive_observed_sessions():
    dates = pd.bdate_range("2026-01-01", periods=25)
    close = pd.Series(100.0, index=dates)
    big = pd.Series(20.0, index=dates)
    assert cal.money_score(close, big).iloc[14] == 1
    big.iloc[6] = np.nan
    score = cal.money_score(close, big)
    assert score.iloc[:21].isna().all()
    assert score.iloc[21] == 1


def test_scoring_history_uses_only_past_data():
    mod = example()
    dates = pd.bdate_range("2020-01-01", periods=490)
    series = np.random.default_rng(314).lognormal(0, 0.019, len(dates)).cumprod() * 100
    c = pd.Series(series, index=dates)
    data = pd.DataFrame({"Close": c, "Open": c * 1.001, "High": c * 1.04,
                         "Low": c * 0.97, "Volume": np.arange(len(c)) + 1000})
    selected = dates[-15:-3]
    cutoff = selected[-1]
    original = mod.history_for_symbol("MOCK", data, dates, selected, c)
    changed = data.copy()
    changed.loc[changed.index > cutoff] *= 20
    second = mod.history_for_symbol("MOCK", changed, dates, selected, changed.Close)
    assert len(original) > 0
    pd.testing.assert_frame_equal(original, second)


def test_labels_use_next_open_two_costs_and_known_exit():
    mod = example()
    dates = pd.bdate_range("2020-12-17", periods=25)
    o = pd.DataFrame({"A": np.arange(100, 125, dtype=float)}, index=dates)
    c = o + 1
    o.iloc[6, 0] = np.nan
    c.iloc[5, 0] = np.nan
    result = mod.label_returns(o, c, 5)
    assert np.isclose(result.iloc[0, 0], c.iloc[4, 0] / o.iloc[1, 0] * 0.999 / 1.001 - 1)
    assert len(result) == len(dates) - 6
    d = cal.cohort_dates(dates, 5)
    assert (d.loc[d.discovery, "exit"] < cal.SPLIT).all()
    assert (d.loc[d.validation, "entry"] >= cal.SPLIT).all()
    assert (~(d.discovery | d.validation)).any()


def test_scenario_keeps_missing_money_separate_and_guards_future_and_small_samples(tmp_path):
    path = tmp_path / "calibration.json"
    valid = {"samples": 150, "dates": 65, "up": 0.6, "loss_5": 0.08, "mean_excess": 0.02}
    path.write_text(json.dumps({"as_of": "2026-01-05", "schema": 1, "source": "alpaca_sip",
                                "validation": {"1/NA/0/1": {"5": valid, "20": {**valid, "dates": 3}}}}))
    assert cal.scenario_stats(path, (1, None, 0, 1), "2026-01-05") == [(5, valid)]
    assert cal.scenario_stats(path, (1, 0, 0, 1), "2026-01-05") == []
    assert cal.scenario_stats(path, (1, None, 0, 1), "2026-01-04") == []
