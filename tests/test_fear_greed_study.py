import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from quant_lab import fear_greed as fg, fear_greed_study as s


def test_warmup_and_prefix_invariance():
    dates = pd.bdate_range("2016", periods=850)
    raw = pd.DataFrame({"a": np.sin(np.arange(len(dates)) / 17),
                        "b": np.cos(np.arange(len(dates)) / 19)}, index=dates)
    score = lambda d: d.mean(axis=1) * 100
    full = s.historical_scores(raw, score, ["a", "b"])
    short = s.historical_scores(raw.iloc[:800], score, ["a", "b"])
    pd.testing.assert_frame_equal(short, full.iloc[:800])
    assert full.research_score.first_valid_index() == dates[fg.WIN]
    assert full.score.first_valid_index() == dates[fg.MINP]
    raw.iloc[800, 0] = np.nan
    assert s.historical_scores(raw, score, ["a", "b"]).research_score.iloc[801:].isna().all()


def test_reversal_and_gap_are_causal():
    scores = pd.Series([34, 23, 20, 24, 25, 27, np.nan, 20, 22, 26, 26, 27])
    assert s.turn(scores).loc[4]
    assert not s.turn(scores).loc[3]
    assert not s.turn(scores).loc[9]
    ev = s.spaced(pd.Series(True, index=range(20)), gap=5)
    assert ev[ev].index.tolist() == [0, 5, 10, 15]
    d = pd.bdate_range("2026-04-01", periods=4)
    assert s.option_asof(pd.Series([.9], index=d[:1]), d).dropna().index.tolist() == [d[1]]


def test_execution_purges_boundary_and_preserves_last_close():
    dates = pd.bdate_range("2020-12-24", periods=10)
    opens = pd.Series(100.0, index=dates)
    closes = pd.Series(110.0, index=dates)
    closes.iloc[3] = np.nan
    actual = s.net_returns(opens, closes, 3)
    assert np.isclose(actual.iloc[0], 1.1 * .999 / 1.001 - 1)
    assert actual.iloc[-3:].isna().all()
    phases = s.phase_dates(dates, 3)
    assert not (phases["发现"] & phases["验证"]).any()
    assert (~(phases["发现"] | phases["验证"])).sum() >= 3


def test_short_path_fundamentals_and_market_runner(monkeypatch):
    dates = pd.bdate_range("2018", periods=1000)
    rng = np.random.default_rng(152)
    x = pd.Series(100 * np.exp(rng.normal(0, .02, len(dates)).cumsum()), index=dates)
    spec = importlib.util.spec_from_file_location("study_runner", Path("examples/52_fear_greed_study.py"))
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    full_stage = s.stage(x)
    pd.testing.assert_series_equal(full_stage.iloc[:875], s.stage(x.iloc[:875]))
    assert s.distress_events({}).empty
    financials = {"A": pd.DataFrame({"filed": [dates[800]], "盈利能力": [.2]})}
    dates_asof = dates[799:803]
    asof = s.next_session_inputs(financials, "盈利能力", dates_asof)
    assert asof.iloc[:2].isna().all().all() and asof.iloc[2, 0] == .2
    close = pd.DataFrame({"SPY": x, "A": x * 1.11, "B": x * .8})
    px = {"Open": close * .99, "Low": close * .99, "Volume": close * 1e6, "Close": close}
    members = pd.DataFrame(True, index=dates, columns=["A", "B"])
    scores = pd.DataFrame({"A": 50 + 35 * np.sin(np.arange(len(dates)) / 15),
                           "B": 50 + 30 * np.cos(np.arange(len(dates)) / 18)}, index=dates)
    r4 = runner.stock_research(px, members, scores, scores * np.nan, scores * np.nan,
                              scores * np.nan, {"A": "XLK", "B": "XLV"})
    assert "困境资料不足" in "\n".join(r4)
    market = scores.rename(columns={"A": "research_score"})
    r5 = runner.market_research(px, members, market, set())
    assert len([line for line in r5 if line.startswith("## F5")]) == 9


def test_cboe_confirmation_uses_dated_total_and_rejects_wrong_session():
    from examples.fear_greed_cboe_history import dated_ratio, event_windows

    day = '2020-03-16'
    page = '<script>{"selectedDate":"2020-03-16"}</script><td>TOTAL PUT/CALL RATIO</td><td class="ratio">1.28</td>'
    assert dated_ratio(page, day) == 1.28
    assert dated_ratio(page, '2020-03-17') is None
    assert dated_ratio(page.replace('TOTAL', 'EQUITY'), day) is None
    assert dated_ratio(page.replace('1.28', '0.00'), day) is None

    spec = importlib.util.spec_from_file_location('study_runner', Path('examples/52_fear_greed_study.py'))
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    index = pd.bdate_range('2019-10-07', periods=134)
    ratio = pd.Series(.85, index=index)
    ratio.iloc[128] = 1.5
    ratio.iloc[129] = 1.0
    flags = runner.cboe_confirm(ratio, index)
    assert not flags.iloc[129]
    assert flags.iloc[130]
    ratio.iloc[129] = np.nan
    assert pd.isna(runner.cboe_confirm(ratio, index).iloc[130])

    clock = pd.bdate_range("2019", periods=300)
    score = pd.Series(35.0, index=clock)
    score.iloc[264:266] = [20.0, 26.0]
    window = event_windows(score, s)
    assert window == set(clock[11:265].strftime("%Y-%m-%d"))
