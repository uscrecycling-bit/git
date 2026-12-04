import importlib

import numpy as np
import pandas as pd
import pytest

study = importlib.import_module("examples.35_buffett_fear")


def test_controls_match_value_and_quality_without_reusing_or_importing_ineligible_names():
    names = ["F1", "F2", "F3", "N1", "N2", "N3", "N4", "NO_FEAT"]
    score = pd.Series([5, 8, 9, 55, 60, 65, 70, np.nan], index=names)
    value = pd.Series([0.70, 0.72, 0.92, 0.71, 0.76, 0.99, 0.67, 0.92], index=names)
    quality = pd.Series([0.70, 0.72, 0.94, 0.71, 0.78, 0.72, 0.49, 0.94], index=names)
    fear = score.le(20)
    pairs = study.match_controls(score, value, quality, fear)
    assert pairs == [("F1", "N1"), ("F2", "N2")]
    assert study.match_controls(score.iloc[::-1], value, quality, fear) == pairs


def test_missing_execution_drops_a_pair_and_fees_are_symmetric():
    pairs = [("F1", "N1"), ("F2", "N2"), ("F3", "N3")]
    # An unmatched name with a strong result cannot be substituted at evaluation time.
    r = pd.Series({"F1": 0.10, "N1": 0.10, "F2": 0.20, "N2": 0.10, "F3": 0.30, "N4": 0.90})
    pair_returns = study.paired_returns(pairs, study.net_return(r))
    assert len(pair_returns) == 2
    assert pair_returns.iloc[0]["fear"] == pair_returns.iloc[0]["control"]
    factor = (1 - study.COST) / (1 + study.COST)
    assert pair_returns.iloc[1]["fear"] - pair_returns.iloc[1]["control"] == pytest.approx(0.10 * factor)


def test_financial_snapshots_use_previous_observed_session():
    sessions = pd.DatetimeIndex(["2021-05-27", "2021-05-28", "2021-06-01", "2021-06-02"])
    result = study.fundamental_dates(sessions, sessions[[2, 3]])
    pd.testing.assert_index_equal(result, sessions[[1, 2]])
    assert pd.isna(study.fundamental_dates(sessions, sessions[:1])[0])
