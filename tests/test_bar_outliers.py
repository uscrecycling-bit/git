import pandas as pd
import pytest

from quant_lab import bar_outliers as bo

DAYS = pd.bdate_range("2026-12-14", periods=6)


def daily(low=700.0, high=807.0):
    d = pd.DataFrame({"Open": 803.0, "High": 810.0, "Low": 790.0, "Close": 800.0, "Volume": 1e6}, index=DAYS)
    d.loc[DAYS[-1], ["Low", "High"]] = [low, high]
    return d


def minutes(lows=None, highs=None):
    t = pd.date_range("2026-12-21 09:30", periods=30, freq="1min", tz="America/New_York")
    m = pd.DataFrame({"Open": 800.0, "High": 803.0, "Low": 797.0, "Close": 800.0, "VWAP": 800.0, "Volume": 1e3}, index=t)
    for i, v in (lows or {}).items():
        m.iloc[i, 2] = v
    for i, v in (highs or {}).items():
        m.iloc[i, 1] = v
    return m


EMPTY = pd.DataFrame(columns=bo.COLS)


def test_isolated_bad_low_is_replaced_by_the_clean_low():
    m = minutes({10: 700.0, 20: 782.0})
    d, new, unknown = bo.clean(daily(), "MU", EMPTY, lambda s, day: m)
    assert d["Low"].iloc[-1] == 782.0 and new[0]["字段"] == "Low" and not unknown


def test_isolated_bad_high_is_replaced():
    d, new, _ = bo.clean(daily(low=790, high=950), "X", EMPTY, lambda s, day: minutes(highs={5: 950.0, 7: 812.0}))
    assert d["High"].iloc[-1] == 812.0 and len(new) == 1


def test_real_crash_and_recovery_is_kept():
    m = minutes()
    for i, v in enumerate([780, 750, 720, 700, 715, 745, 775]):
        m.iloc[10 + i, :5] = [v + 8, v + 12, v, v + 6, v + 6]
    d, new, _ = bo.clean(daily(), "X", EMPTY, lambda s, day: m)
    assert d["Low"].iloc[-1] == 700.0 and new == []


@pytest.mark.parametrize("fetch", [lambda s, d: pd.DataFrame(), lambda s, d: (_ for _ in ()).throw(OSError())])
def test_without_minute_data_nothing_changes(fetch):
    d, new, _ = bo.clean(daily(), "X", EMPTY, fetch)
    assert d["Low"].iloc[-1] == 700.0 and new == []


def test_correction_survives_a_rewrite_and_a_split_but_not_a_fixed_source():
    _, new, _ = bo.clean(daily(), "MU", EMPTY, lambda s, day: minutes({10: 700.0, 20: 782.0}))
    table = pd.DataFrame(new)
    assert bo.apply(daily() / 10, "MU", table)["Low"].iloc[-1] == pytest.approx(78.2, abs=1e-3)
    assert bo.apply(daily(low=781.0), "MU", table)["Low"].iloc[-1] == 781.0
    assert bo.apply(daily(), "AMD", table)["Low"].iloc[-1] == 700.0


def test_ordinary_days_never_fetch_minutes():
    def boom(*a):
        raise AssertionError
    _, new, unknown = bo.clean(daily(low=785), "X", EMPTY, boom)
    assert new == [] and unknown == []


def test_table_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr(bo, "PATH", tmp_path / "c.csv")
    assert bo.load().empty
    _, new, _ = bo.clean(daily(), "MU", bo.load(), lambda s, day: minutes({10: 700.0}))
    bo.save(bo.load(), new)
    assert len(bo.save(bo.load(), new)) == 1 and bo.load()["代码"].tolist() == ["MU"]
