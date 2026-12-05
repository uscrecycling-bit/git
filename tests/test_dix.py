import pandas as pd
import pytest

from quant_lab import dix


def test_weighted_dix_uses_nominal_finra_turnover_and_known_members():
    tape = pd.DataFrame({"Symbol": ["A", "B", "C"], "ShortVolume": [9, 1, 99], "TotalVolume": [10, 10, 100]})
    prices = pd.Series({"A": 10, "B": 30, "C": 1000})
    s = dix.daily_ratio(tape, prices, {"A", "B"}, "2026-11-01")
    assert s["ratio"] == pytest.approx((90 + 30) / (100 + 300))
    assert s["stock_coverage"] == 1 and s["roster_as_of"] == "2026-11-01"
    assert dix.daily_ratio(tape, prices.drop("B"), {"A", "B"}, "2026-11-01") is None


def test_dix_ignores_future_quotes_and_requires_mature_horizons():
    sessions = pd.bdate_range("2024-01-01", periods=160)
    observations = pd.DataFrame({"ratio": range(160)}, index=sessions)
    tape = pd.DataFrame({"Open": 100., "Close": 110.}, index=sessions)
    cutoff = sessions[100]
    original = dix.descriptive(observations, tape, cutoff)
    changed = observations.copy()
    changed.loc[sessions[101]:] = -1000
    tape.loc[sessions[101]:] = 999
    assert dix.descriptive(changed, tape, cutoff) == original
    assert original["percentile"] == 1
    assert original["forward_stats"]["20"]["top_20"]["n"] == 21
    assert original["forward_stats"]["60"]["top_20"]["n"] == 0
