"""Synthetic audit checks. Run with python -m pytest -q shared/codex_audit_checks_20261203.py."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quant_lab import backtest_utils, factors, free_data, fundamentals_pit, pro_model, six_a


def test_sparse_price_labels_must_mature_before_6a_weights_use_them():
    dates = pd.bdate_range("2024-01-02", periods=12)
    names = list("ABCDE")
    prices = {
        name: pd.DataFrame({"Close": [100, 100, 100 + i, 100]}, index=dates[[0, 1, 6, 8]])
        for i, name in enumerate(names)
    }
    changed = {
        name: frame.assign(Close=[100, 100, 104 - i, 100])
        for i, (name, frame) in enumerate(prices.items())
    }
    dense = {
        name: pd.DataFrame({"Close": 100 * (1 + i / 100) ** np.arange(len(dates))}, index=dates)
        for i, name in enumerate("FGHIJ")
    }
    scores = pd.DataFrame(np.nan, index=dates, columns=[*names, *dense])
    scores.loc[dates[:2], names] = np.tile(np.arange(5), (2, 1))
    scores.loc[dates[2:], list(dense)] = np.tile(np.arange(5), (len(dates) - 2, 1))
    tables = {"ascending": scores, "descending": -scores}

    def weights(panel):
        labels = factors.forward_returns({**panel, **dense}, 2).reindex(dates)
        return six_a.rolling_ic_weights(tables, labels, horizon=2, min_obs=1)

    # Both panels are identical through Jan 5. Their first label ends Jan 10.
    pd.testing.assert_series_equal(weights(prices).iloc[3], weights(changed).iloc[3])


def test_monthly_weights_wait_until_after_the_next_signal():
    dates = pd.date_range("2024-01-31", periods=4, freq="ME")
    scores = pd.DataFrame([range(30)] * len(dates), index=dates)
    weights = pro_model.walk_forward_weights({"ascending": scores, "descending": -scores}, scores, min_months=1)
    assert weights["ascending"].tolist() == [0.5, 0.5, 1.0, 1.0]
    assert (weights["ascending"] + weights["descending"]).eq(1.0).all()


def test_discovery_cohort_exit_must_precede_validation_boundary():
    sessions = pd.bdate_range("2020-12-28", "2021-01-07").difference([pd.Timestamp("2021-01-01")])
    signals = pd.DatetimeIndex(["2019-12-31"])
    split = pd.Timestamp("2021-01-01")
    exit_at = sessions[sessions.searchsorted(signals[0] + pd.DateOffset(months=12), side="right")]
    discovery, _ = backtest_utils.split_cohorts(signals, 12, split)
    assert not (discovery[0] and exit_at >= split), f"Discovery batch exits at {exit_at.date()}"


def test_exit_open_fallback_cannot_use_that_days_close():
    days = pd.bdate_range("2024-01-02", periods=3)
    opens = pd.DataFrame({"A": [100, 105, np.nan]}, index=days)
    closes = pd.DataFrame({"A": [100, 105, 120]}, index=days)
    assert backtest_utils.exit_prices(opens, closes, 0, 2, ["A"])["A"] == 105


def test_annual_feature_waits_for_every_component_filing():
    facts = {"facts": {"us-gaap": {}}}
    entries = [
        ("NetIncomeLoss", "2021-02-01", 5),
        ("Assets", "2021-02-01", 100),
        ("GrossProfit", "2021-03-01", 25),
    ]
    for tag, filed, value in entries:
        row = {"end": "2020-12-31", "filed": filed, "form": "10-K", "val": value}
        if tag != "Assets":
            row["start"] = "2020-01-01"
        facts["facts"]["us-gaap"][tag] = {"units": {"USD": [row]}}
    events = fundamentals_pit.annual_events(facts)
    dates = pd.DatetimeIndex(["2021-02-02"])
    panel = fundamentals_pit.asof_panel({"A": events}, "盈利能力", dates, max_age_days=365)
    assert panel.reindex(columns=["A"]).isna().all().all(), panel


def test_ml_long_short_selection_cannot_depend_on_exit_price_availability():
    script = Path(__file__).resolve().parents[1] / "examples" / "18_honest_eval.py"
    spec = importlib.util.spec_from_file_location("honest_eval_audit", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    dates = pd.DatetimeIndex(["2020-12-31"])
    scores = pd.DataFrame([range(60)], index=dates)
    labels = pd.DataFrame(0.0, index=dates, columns=scores.columns)
    labels.loc[:, 47] = 0.12  # Would be promoted only after observing a missing exit for name 59.
    labels.loc[:, 59] = np.nan
    eligible = scores.notna()
    ls, *_ = module.long_short(scores, labels, eligible, pd.Series(0.0, index=dates))
    assert ls.iloc[0] == pytest.approx(0.0)


def test_pro_simulation_pays_entry_cost_before_market_return():
    dates = pd.bdate_range("2024-01-02", periods=3)
    opens = pd.DataFrame({"A": [100, 100, 200]}, index=dates)
    targets = pd.DataFrame({"A": [1.0]}, index=dates[:1])
    costs = pd.DataFrame({"A": [10.0]}, index=dates[:1])
    returns, *_ = pro_model.simulate(opens, targets, costs)
    # With no borrowing, post-cost stock value is 1 / (1 + 10 bp), then doubles.
    assert (1 + returns).prod() == pytest.approx(2 / 1.001)


def test_explicit_alpaca_source_is_not_silently_overridden_by_unverified_cache(tmp_path, monkeypatch):
    dates = pd.DatetimeIndex(["2021-01-04"])
    cached = {"Close": pd.DataFrame({"SPY": [999.0]}, index=dates)}
    alpaca = {"Close": pd.DataFrame({"SPY": [100.0]}, index=dates)}
    path = tmp_path / "prices.pkl"
    pd.to_pickle(cached, path)
    monkeypatch.setenv("PRICE_CACHE", str(path))
    monkeypatch.setenv("PRICE_SOURCE", "alpaca")
    monkeypatch.setattr(pro_model, "_download_alpaca_spliced", lambda *args: alpaca)

    result = pro_model.download_prices(["SPY"], "2021-01-04")
    assert result["Close"].iloc[0, 0] == 100.0


def test_cot_holiday_week_waits_until_the_actual_release():
    rows = [{"report_date_as_yyyy_mm_dd": "2026-06-16", "open_interest_all": "100"}]
    actual_release = pd.Timestamp("2026-06-22")  # CFTC official 2026 release schedule
    assert free_data.cot_parse(rows)["可用日"].iloc[0] == actual_release
