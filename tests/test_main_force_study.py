import importlib

import numpy as np
import pandas as pd

from quant_lab import main_force_study as study


def _kline(n=320):
    rng = np.random.default_rng(27)
    dates = pd.bdate_range("2025-01-02", periods=n)
    close = 100 * np.exp(np.cumsum(rng.normal(.0004, .018, n)))
    high = close * (1 + rng.uniform(.001, .025, n))
    low = close * (1 - rng.uniform(.001, .025, n))
    open_ = close * (1 + rng.normal(0, .005, n))
    volume = rng.integers(100_000, 2_000_000, n).astype(float)
    return pd.DataFrame({"date": dates, "Open": open_, "High": high, "Low": low,
                         "Close": close, "Volume": volume})


def test_historical_footprint_matches_existing_board_algorithm_at_latest_close():
    board = importlib.import_module("scripts.main_force_board")
    k = _kline()
    got = study.kline_features(k, "AAA").iloc[-1]
    expected = board.footprint(k.rename(columns={"date": "日期"}))
    assert got.score == expected["量价分"]
    d = k.Close.diff().tail(50)
    volume = k.Volume.tail(50)
    expected_ud = volume[d.gt(0)].sum() / volume[d.lt(0)].sum()
    assert got.ud_score == (1 if expected_ud >= 1.2 else -1 if expected_ud <= .8 else 0)
    assert got.cmf_score == (1 if expected["CMF"] > .05 else -1 if expected["CMF"] < -.05 else 0)
    assert got.inst_score == (1 if expected["机构日"] >= 2 else -1 if expected["机构日"] <= -2 else 0)


def test_kline_history_is_point_in_time_and_starts_after_existing_70_row_minimum():
    k = _kline(100)
    before = study.kline_features(k, "AAA")
    changed = k.copy()
    changed.loc[80:, "Close"] *= 2
    after = study.kline_features(changed, "AAA")
    pd.testing.assert_frame_equal(before.loc[before.date.le(k.date.iloc[75])].reset_index(drop=True),
                                  after.loc[after.date.le(k.date.iloc[75])].reset_index(drop=True))
    assert before.loc[:68, "score"].isna().all()
    assert np.isfinite(before.loc[69, "score"])


def test_flow_tags_need_full_lookbacks_and_reproduce_five_day_threshold():
    k = _kline(120)
    kf = study.kline_features(k, "AAA")
    dates = k.date.iloc[-25:].reset_index(drop=True)
    flow = pd.DataFrame({"date": dates, "ticker": "AAA", "收盘": k.Close.iloc[-25:].to_numpy(),
                         "大单净买": 1_000_000.0, "拆单净买": 500_000.0,
                         "主动净流入": 200_000.0, "成交额": 100_000_000.0})
    got = study.flow_features(flow, kf)
    assert got.large_only.notna().sum() == 6
    assert got.resonance_money.dropna().eq(.01).all()
    assert got.combined.dropna().eq(.00375).all()
    assert got.flow_label.dropna().ne("").any()


def test_future_flow_changes_do_not_rewrite_past_scores_or_labels():
    k = _kline(180)
    kf = study.kline_features(k, "AAA")
    dates = k.date.iloc[-60:].reset_index(drop=True)
    flow = pd.DataFrame({"date": dates, "ticker": "AAA", "收盘": k.Close.iloc[-60:].to_numpy(),
                         "大单净买": 1_000_000.0, "拆单净买": -200_000.0,
                         "主动净流入": 200_000.0, "成交额": 100_000_000.0})
    changed = flow.copy()
    changed.loc[changed.date.gt(dates.iloc[30]), "大单净买"] *= -20
    before = study.flow_features(flow, kf)
    after = study.flow_features(changed, kf)
    cols = ["date", "ticker", "flow_label", "double_confirm", "resonance_money",
            "large_only", "split_only", "combined", "active"]
    pd.testing.assert_frame_equal(before.loc[before.date.le(dates.iloc[30]), cols].reset_index(drop=True),
                                  after.loc[after.date.le(dates.iloc[30]), cols].reset_index(drop=True))


def test_return_label_uses_next_open_and_exit_after_horizon_with_two_sided_costs():
    dates = pd.bdate_range("2026-01-02", periods=10)
    frame = pd.DataFrame({"date": dates, "ticker": "AAA", "Open": 100 + np.arange(10)})
    got = study.label_returns(frame, 5)
    expected = (106 / 101) * (1 - .001) ** 2 - 1
    assert np.isclose(got.net_return.iloc[0], expected)
    assert got.net_return.iloc[-5:].isna().all()


def test_return_label_does_not_skip_a_missing_market_session_to_find_a_later_bar():
    dates = pd.bdate_range("2026-01-02", periods=12)
    frame = pd.concat([
        pd.DataFrame({"date": dates.delete(1), "ticker": "AAA",
                      "Open": np.delete(100 + np.arange(12), 1)}),
        pd.DataFrame({"date": dates, "ticker": "BBB", "Open": 100 + np.arange(12)}),
    ], ignore_index=True)
    got = study.label_returns(frame, 5)
    assert pd.isna(got.loc[got.ticker.eq("AAA") & got.date.eq(dates[0]), "net_return"]).all()


def test_equal_weight_excess_is_removed_within_each_date():
    frame = pd.DataFrame({"date": [1, 1, 2, 2], "ticker": ["A", "B", "A", "B"],
                          "net_return": [.10, .00, .04, .02]})
    got = study.attach_excess(frame)
    assert got.groupby("date").excess.mean().abs().lt(1e-12).all()


def test_cohorts_remove_actual_exit_boundary_and_group_results_report_small_samples():
    dates = pd.bdate_range("2026-01-02", periods=30)
    frame = pd.DataFrame({"date": [dates[5], dates[10], dates[15]], "ticker": ["A", "B", "C"],
                          "excess": [.01, -.01, .02]})
    got = study.cohort(frame, dates, dates[16], 5)
    assert got.cohort.tolist() == ["discovery", "boundary", "validation"]
    result = study.group_result(got, np.ones(3, dtype=bool), 5, "validation")
    assert result["n"] == 1 and np.isnan(result["nw_t"])


def test_batched_group_results_include_both_phases_and_all_score_buckets():
    dates = pd.bdate_range("2026-01-02", periods=35)
    rows = []
    for date in dates:
        for i in range(12):
            rows.append({"date": date, "cohort": "discovery" if date < dates[20] else "validation",
                         "score": i % 5 - 2, "excess": (i % 5 - 2) / 100})
    got = study.batch_group_results(pd.DataFrame(rows), ("score",), 5)
    assert got[("score", 2, "validation")]["n"] == 30
    assert got[("score", -2, "discovery")]["dates"] == 20

