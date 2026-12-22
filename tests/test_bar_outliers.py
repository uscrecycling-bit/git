import pandas as pd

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


def check(d, m):
    before = d.copy()
    got = bo.suspects(d, "MU", lambda s, day: m)
    pd.testing.assert_frame_equal(d, before)          # 只提醒，绝不改价
    return got


def test_isolated_spikes_are_listed_but_not_changed():
    assert check(daily(), minutes({10: 700.0, 20: 782.0})) == ["MU 2026-12-21 Low 是孤立尖刺"]
    assert check(daily(low=790, high=950), minutes(highs={5: 950.0, 7: 812.0})) == ["MU 2026-12-21 High 是孤立尖刺"]


def test_real_crash_is_not_listed():
    m = minutes()
    for i, v in enumerate([780, 750, 720, 700, 715, 745, 775]):
        m.iloc[10 + i, :5] = [v + 8, v + 12, v, v + 6, v + 6]
    assert check(daily(), m) == [] and check(daily(), pd.DataFrame()) == []


def test_unavailable_minutes_are_reported_and_ordinary_days_never_fetch():
    def boom(*a):
        raise OSError
    assert bo.suspects(daily(), "X", boom) == ["X 2026-12-21 Low 未核实（OSError）"]
    assert bo.suspects(daily(low=785), "X", boom) == []
