import numpy as np
import pandas as pd

from quant_lab import split_flow_study as study


def _flow(dates):
    return pd.DataFrame({
        "date": dates,
        "ticker": "AAA",
        "大单净买": np.arange(1, len(dates) + 1, dtype=float),
        "拆单净买": np.arange(2, len(dates) + 2, dtype=float),
        "成交额": 100.0,
    })


def test_features_use_trailing_five_flow_and_twenty_session_turnover():
    sessions = pd.bdate_range("2026-01-02", periods=25)
    got = study.build_factors(_flow(sessions), sessions)
    row = got.loc[got.date.eq(sessions[19])].iloc[0]
    assert np.isclose(row.large_only, sum(range(16, 21)) / 2000)
    assert np.isclose(row.split_only, sum(range(17, 22)) / 2000)
    assert np.isclose(row.combined, (sum(range(16, 21)) + sum(range(17, 22))) / 2000)


def test_features_do_not_use_future_flow():
    sessions = pd.bdate_range("2026-01-02", periods=30)
    original = _flow(sessions)
    changed = original.copy()
    changed.loc[changed.date.gt(sessions[19]), "拆单净买"] *= -50
    a = study.build_factors(original, sessions)
    b = study.build_factors(changed, sessions)
    pd.testing.assert_frame_equal(a.loc[a.date.le(sessions[19])].reset_index(drop=True),
                                  b.loc[b.date.le(sessions[19])].reset_index(drop=True))


def test_missing_flow_dates_do_not_get_filled_or_counted_as_sessions():
    sessions = pd.bdate_range("2026-01-02", periods=25)
    x = _flow(sessions).drop(index=[10])
    got = study.build_factors(x, sessions)
    assert got.loc[got.date.eq(sessions[19]), "large_only"].isna().all()


def test_forward_excess_enters_next_open_exits_five_sessions_later_and_charges_costs():
    sessions = pd.bdate_range("2026-01-02", periods=10)
    opens = pd.DataFrame({"AAA": 100 + np.arange(10), "BBB": 100.0}, index=sessions)
    got = study.forward_excess(opens)
    gross = 106 / 101 * (1 - .001) ** 2 - 1
    benchmark = ((106 / 101 * (1 - .001) ** 2 - 1) + ((1 - .001) ** 2 - 1)) / 2
    assert np.isclose(got.loc[sessions[0], "AAA"], gross - benchmark)


def test_cohort_split_drops_boundary_rows_by_actual_trading_sessions():
    sessions = pd.bdate_range("2026-01-02", periods=30)
    frame = pd.DataFrame({"date": [sessions[5], sessions[10], sessions[15]]})
    got = study.add_cohorts(frame, sessions, sessions[16])
    assert got.cohort.tolist() == ["discovery", "boundary", "validation"]


def test_summary_exposes_all_three_candidate_factors():
    rng = np.random.default_rng(7)
    rows = []
    for date in pd.bdate_range("2026-01-02", periods=35):
        f = rng.normal(size=25)
        y = f * .01 + rng.normal(size=25) * .001
        for i in range(25):
            rows.append({"date": date, "ticker": f"T{i}", "large_only": f[i],
                         "split_only": f[i] * .8, "combined": f[i] * 1.2,
                         "excess": y[i], "cohort": "validation"})
    got = study.summarize(pd.DataFrame(rows), "validation")
    assert set(got["factors"]) == {"large_only", "split_only", "combined"}
    assert got["factors"]["combined"]["ic_dates"] == 35

