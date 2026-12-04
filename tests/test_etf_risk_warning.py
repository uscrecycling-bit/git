import importlib

import numpy as np
import pandas as pd
import pytest

study = importlib.import_module("examples.34_etf_risk_warning")


def test_outcome_starts_next_open_and_requires_the_full_window():
    days = pd.bdate_range("2024-01-02", periods=6)
    opening = pd.Series([999, 100, 100, 110, 101, 100], index=days)
    low = pd.Series([1, 98, 95, 1, 100, 99], index=days, dtype=float)
    first = study.forward_outcomes(opening, low, 2, 0.05)
    assert first.loc[days[0], "return"] == pytest.approx(0.10)
    assert first.loc[days[0], "decline"] == 1.0
    assert first.loc[days[0], "exit"] == days[3]
    assert study.forward_outcomes(opening, low, 2, 0.10).loc[days[0], "decline"] == 0.0
    assert first.loc[days[-2:], ["return", "decline", "exit"]].isna().all().all()

    gap = opening.copy()
    gap.loc[days[3]] = 89
    assert study.forward_outcomes(gap, low, 2, 0.10).loc[days[0], "decline"] == 1.0

    low.loc[days[2]] = np.nan
    incomplete = study.forward_outcomes(opening, low, 2, 0.05)
    assert incomplete.loc[days[0]].isna().all()


def test_regime_control_excludes_other_market_days_and_unknown_rankings():
    days = pd.bdate_range("2024-01-02", periods=8)
    outcomes = pd.DataFrame({"return": 0.0, "decline": [1, 0, 1, 0, 0, 0, 0, 0], "exit": days}, index=days)
    count = pd.Series([1, 1, 0, 0, 0, 0, np.nan, 0], index=days)
    near_high = pd.Series([True, True, True, True, False, False, True, False], index=days)
    n_alert, n_control, alert, control, _ = study.compare(outcomes, count, near_high, 1, 20)
    assert (n_alert, n_control) == (2, 2)
    assert alert["decline"] == control["decline"] == 0.5
    assert outcomes["decline"].mean() == 0.25


def test_missing_risk_etf_quote_cannot_be_interpreted_as_no_warning():
    days = pd.bdate_range("2020-01-02", periods=70)
    symbols = ["SH", *[f"E{i}" for i in range(10)]]
    close = pd.DataFrame(100.0, index=days, columns=symbols)
    close["SH"] += np.arange(len(days))
    close.loc[days[-1], "SH"] = np.nan
    high, low = close + 2, close - 1
    high["SH"], low["SH"] = close["SH"] + 1, close["SH"] - 3
    top = study.rank_etfs({"Close": close, "High": high, "Low": low, "Volume": close * 100})
    assert top.loc[days[-2], "SH"] and top.loc[days[-2]].sum() == 10
    assert top.loc[days[-1]].isna().all()
