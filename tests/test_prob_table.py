import numpy as np
import pandas as pd
import pytest

from quant_lab import free_data as fd
from quant_lab import prob_table as pt

IDX = pd.bdate_range("2015-01-01", periods=1000)


def data(seed=0):
    g = np.random.default_rng(seed)
    return pd.Series(g.normal(0.01, 0.045, 1000), IDX), pd.Series(0.16, IDX)


def test_table_sums_to_one_and_widens_with_vol():
    r, v = data()
    p, b = pt.table(r, v, 0.16)
    assert p.sum() == pytest.approx(1) and np.allclose(p, b)
    wide, _ = pt.table(r, v, 0.32)
    assert wide[0] > p[0] and wide[4] > p[4]


def test_table_ignores_unexpired_labels():
    r, v = data()
    r2 = r.copy()
    r2.iloc[-pt.GAP:] = -0.9
    assert np.allclose(pt.table(r, v, 0.2)[0], pt.table(r2, v, 0.2)[0])
    with pytest.raises(ValueError):
        pt.table(r.iloc[:700], v.iloc[:700], 0.2)


def test_record_never_rewrites_and_score(tmp_path):
    f, good, base = tmp_path / "x" / "log.csv", np.array([0, 0, 0, 1, 0.0]), np.array([.2] * 5)
    pt.record(f, "2026-01-05", 100, good, base)
    log = pt.record(f, "2026-01-05", 100, base, base)
    assert len(log) == 1 and log["预测_涨2-5%"].iloc[0] == 1
    assert pt.score(log, pd.Series(dtype=float, index=pd.DatetimeIndex([])))["n"] == 0
    s = pt.score(log, pd.Series([0.03], index=pd.to_datetime(["2026-01-05"])))
    assert s["n"] == 1 and s["skill"] == 1
    text = "\n".join(pt.lines(good, base, 740, s, ["2027-01-13 08:30 CPI"]))
    assert "低估" in text and "| 看多 | 涨超过 2% | 100% | 40% |" in text and "CPI" in text


def test_macro_events_sorted_and_missing():
    up = {"FOMC": {"date": "2027-01-27"}, "CPI": {"date": "2027-01-13", "time_et": "08:30"}, "非农就业": {"status": "missing"}}
    assert pt.macro_events(up, "2026-12-24") == ["2027-01-13 08:30 CPI", "2027-01-27 美联储议息（末日）", "非农就业 未读到"]
    assert pt.macro_events(up, "2026-12-01") == ["非农就业 未读到"]


def test_baa_falls_back_to_recent_cache_then_none(monkeypatch, tmp_path):
    def fail(*a, **k):
        raise TimeoutError
    monkeypatch.setattr(fd, "load_fred", fail)
    monkeypatch.setattr(fd.time, "sleep", lambda s: None)
    f = tmp_path / "baa.csv"
    assert fd.baa_spread("2007-01-01", f)[0] is None
    today = pd.Timestamp.now().normalize()
    for age, ok in ((3, True), (30, False)):
        pd.Series([1.6], index=[today - pd.Timedelta(days=age)], name="Baa利差").rename_axis("日期").to_csv(f)
        s, note = fd.baa_spread("2007-01-01", f)
        assert (s is not None) == ok and note
