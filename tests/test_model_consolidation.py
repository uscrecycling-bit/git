from pathlib import Path
import importlib.util

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location("model_consolidation", Path("examples/model_consolidation.py"))
mc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mc)


def test_next_open_and_fixed_exit_and_maturity():
    idx = pd.bdate_range("2020-12-28", periods=10)
    opens = pd.DataFrame({"A": [105.] * len(idx)}, index=idx)
    close = pd.DataFrame({"A": [110.] * len(idx)}, index=idx)
    close.iloc[3] = np.nan
    p = {"Open": opens, "Close": close}
    net, proxy = mc.return_panel(p, 3)
    assert proxy.iloc[0, 0]
    assert np.isclose(net.iloc[0, 0], (110 / 105) * .999 / 1.001 - 1)
    assert net.iloc[-3:].isna().all().all()
    assert mc.sessions_held(idx, idx[0], 3) == (1, 3)
    assert mc.sessions_held(idx, idx[-1], 3) is None
    phases = mc.phase(idx, 3)
    assert not (phases["发现"] & phases["验证"]).any()
    assert not phases["发现"].iloc[1] and not phases["验证"].iloc[1]


def test_portfolio_drawdown_marks_the_interim_low_and_cash_exposure():
    idx = pd.bdate_range("2022", periods=5)
    o = pd.DataFrame({"A": [100.] * len(idx)}, index=idx)
    c = pd.DataFrame({"A": [100, 80, 110, 100, 110.]}, index=idx)
    p = {"Open": o, "Close": c}
    select = o.notna()
    allowed = pd.Series([True, False, False, False, False], index=idx)
    half = pd.Series(.5, index=idx)
    ret, drawdown, exposure = mc.portfolio(p, select, half, allowed, 2)
    # One of two equally funded sleeves takes half exposure.
    assert np.isclose(drawdown, .25 * (80 / 100.1 - 1))
    assert np.isclose(ret, .25 * (1.1 * .999 / 1.001 - 1))
    assert 0 < exposure < .5


def test_overlap_leaves_unobservable_states_out():
    a = pd.Series([True, True, False, None])
    b = pd.Series([True, False, False, True])
    n, x, y, both, different, phi, jaccard = mc.paired_overlap(a, b)
    assert (n, x, y, both, different) == (3, 2, 1, 1, 1)
    assert np.isclose(phi, .5) and jaccard == .5
    assert np.isnan(mc.paired_overlap(pd.Series([False]), pd.Series([False]))[-1])


def test_membership_waits_one_day_and_stops_at_last_date(tmp_path):
    path = tmp_path / 'pit.csv'
    path.write_text('date,tickers\n2024-01-02,A\n2024-01-04,B\n2024-01-05,C\n', encoding='utf-8')
    idx = pd.bdate_range('2024-01-01', periods=6)
    mask = mc.point_in_time(path, idx)
    assert not mask.loc['2024-01-02'].any()
    assert mask.loc['2024-01-03', 'A'] and not mask.loc['2024-01-03', 'B']
    assert mask.loc['2024-01-04', 'A']
    assert mask.loc['2024-01-05', 'B']
    assert not mask.loc['2024-01-08'].any()
