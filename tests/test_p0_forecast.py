import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quant_lab import direction_forecast as df


SPEC = importlib.util.spec_from_file_location(
    "p0", Path(__file__).resolve().parents[1] / "examples" / "37_p0_forecast.py"
)
p0 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(p0)


def prices(sessions):
    rng = np.random.default_rng(37)
    return pd.Series(100 * np.exp(np.cumsum(rng.normal(.0003, .01, len(sessions)))), index=sessions)


@pytest.mark.parametrize("horizon", [1, 5, 20])
def test_label_uses_next_open_and_exact_exit(horizon):
    dates = pd.bdate_range("2024-01-01", periods=25)
    opening = pd.Series(np.arange(100., 125.), index=dates)
    label = df.labels(opening, horizon)
    assert label.loc[dates[0], "exit"] == dates[horizon + 1]
    assert label.loc[dates[0], "return"] == pytest.approx(opening.iloc[horizon + 1] / opening.iloc[1] - 1)
    assert label.iloc[-(horizon + 1):].isna().all().all()
    opening.iloc[1] = np.nan
    assert df.labels(opening, horizon).iloc[0].isna().all()


def test_availability_never_backfills_and_expires():
    days = pd.date_range("2024-01-01", periods=12)
    values = pd.DataFrame({"macro": [5.0, 6.0]}, index=days[[0, 7]])
    aligned = df.available(values, days, lag_days=2, max_age=3)
    assert aligned["macro"].iloc[:2].isna().all()
    assert aligned.loc[days[2], "macro"] == 5
    assert pd.isna(aligned.loc[days[6], "macro"])
    assert aligned.loc[days[9], "macro"] == 6


def test_breadth_uses_previous_snapshot_and_counts_unpriced_members():
    dates = pd.bdate_range("2019-01-01", periods=270)
    close = pd.DataFrame({"A": np.linspace(200, 100, len(dates)),
                          "B": np.linspace(100, 200, len(dates))}, index=dates)
    roster = pd.DataFrame({"set": [{"A"}, {"B"}, {"B", "C", "D"}, {"B"}]},
                          index=dates[[0, 220, 240, 260]])
    stats = p0.breadth_features(close, roster)
    assert stats.loc[dates[220], "广度冲洗"] == 1
    assert stats.loc[dates[221], "广度冲洗"] == 0
    assert stats.loc[dates[240], "站上200日占比"] == 1
    assert stats.loc[dates[241]:, "站上200日占比"].isna().all()
    modified = close.copy()
    modified.iloc[231:] *= 5
    pd.testing.assert_frame_equal(stats.iloc[:231], p0.breadth_features(modified, roster).iloc[:231])


def test_credit_feature_lags_observations_and_preserves_future_invariance():
    dates = pd.bdate_range("2024-01-01", periods=40)
    spread = pd.Series(np.arange(40, dtype=float), index=dates)
    out = p0.credit_features(spread, dates)
    assert out.loc[dates[10], "Baa利差"] == spread.iloc[9]
    assert out.loc[dates[25], "Baa利差变化20"] == 20
    modified = spread.copy()
    modified.loc[dates[25]:] *= 2
    pd.testing.assert_frame_equal(out.loc[:dates[25]], p0.credit_features(modified, dates).loc[:dates[25]])


def test_future_changes_leave_prior_probabilities_and_train_rate_unchanged():
    dates = pd.bdate_range("2016-01-04", periods=1000)
    original = prices(dates)
    changed = original.copy()
    cutoff = dates[700]
    changed.loc[dates[721]:] *= 5
    horizon = 20
    target = df.labels(original, horizon)
    x = p0.price_features(original)
    changed_x = p0.price_features(changed)
    pd.testing.assert_frame_equal(x.loc[:cutoff], changed_x.loc[:cutoff])
    eligible = df.train_rows(target, cutoff, horizon) & x.notna().all(axis=1)
    assert target.loc[eligible, "exit"].max() < dates[680]
    probe = dates[700:701]
    initial = df.predict_block(x, {}, target, cutoff, probe, horizon)
    after = df.predict_block(changed_x, {}, df.labels(changed, horizon), cutoff, probe, horizon)
    assert initial.iloc[0][df.MODELS[0]] == target.loc[eligible, "up"].mean()
    assert initial.iloc[0]["return"] != after.iloc[0]["return"]
    pd.testing.assert_frame_equal(initial[list(df.MODELS)], after[list(df.MODELS)])


def test_frozen_holdout_has_one_fit_and_ignores_late_feature_family():
    dates = pd.bdate_range("2018-01-01", "2025-06-01")
    close = prices(dates)
    x, target = p0.price_features(close), df.labels(close, 5)
    late = x[["相对均线50"]].where(x.index.to_series().ge("2024-01-01"), axis=0)
    out = df.walk_forward(x, {"晚到": late}, target, 5, p0.FIRST_TEST, p0.HOLDOUT)
    research = out[out["phase"].eq("研究")]
    holdout = out[out["phase"].eq("留出")]
    assert len(research) and len(holdout)
    assert target.loc[research.index, "exit"].max() < pd.Timestamp(p0.HOLDOUT)
    assert holdout["fit_cutoff"].nunique() == 1
    assert (holdout["last_train_exit"] < holdout["fit_cutoff"]).all()
    assert "晚到·叠加" not in holdout
    assert holdout.iloc[-1][list(df.MODELS)].notna().all()
    assert pd.isna(holdout.iloc[-1]["up"])


def test_ablation_matches_coverage_and_preserves_calendar_blocks():
    dates = pd.bdate_range("2018-01-01", "2025-06-01")
    close = prices(dates)
    x, target = p0.price_features(close), df.labels(close, 20)
    extra = x[["过去收益5"]].rename(columns={"过去收益5": "额外信号"})
    extra.iloc[::5] = np.nan
    out = df.predict_block(x, {"额外数据": extra}, target, dates[1000], dates[1000:1250], 20)
    columns = ["额外数据·同期价格", "额外数据·单独", "额外数据·叠加"]
    covered = extra.reindex(out.index).notna().iloc[:, 0]
    assert out.loc[covered, columns].notna().all().all()
    assert out.loc[~covered, columns].isna().all().all()
    train = df.train_rows(target, dates[1000], 20) & x.notna().all(axis=1) & extra.notna().iloc[:, 0]
    assert out.loc[covered, "额外数据·同期上行频率"].eq(target.loc[train, "up"].mean()).all()
    assert np.isfinite(df.brier_delta(pd.concat([out, out]), columns[2], columns[0], 20)).all()


def test_synthetic_output_emits_probabilities_for_all_symbols(monkeypatch, capsys):
    dates = pd.bdate_range("2017-01-01", "2025-06-01")
    close = prices(dates)
    panel = {key: pd.DataFrame({symbol: close for symbol in p0.SYMBOLS})
             for key in ("Open", "Close", "High", "Low", "Volume")}
    shared = pd.DataFrame({"广度": close.rolling(5).mean(), "信用": close.rolling(20).mean()})
    combined = {p0.MARKET_FAMILIES[-1]: shared}
    monkeypatch.setattr(p0, "make_families",
                        lambda panel, sessions, symbols: ((s, combined if s == "SPY" else {}) for s in symbols))
    p0.run(panel)
    output = capsys.readouterr().out
    for symbol in p0.SYMBOLS:
        for horizon in p0.HORIZONS:
            assert f"{symbol:5} {horizon:2}日 | " in output
    assert "日 | 数据不足" not in output
    assert output.count("| 广度+信用 数据不足") == 24
    assert "留出 广度+信用·叠加 对同期历史上涨频率" in output
    assert "校准" in output
    assert "95%区块区间" in output
