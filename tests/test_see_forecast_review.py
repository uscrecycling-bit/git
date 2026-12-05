import pandas as pd
import pytest

from simons_evolution.forecast_review import ForecastDataError, load_forecasts, matured_rows, review


def _frame(n=120, *, prob=0.55, baseline=0.5, actual=1.0):
    ix = pd.bdate_range("2024-01-01", periods=n)
    return pd.DataFrame({"预测上涨20": prob, "基准上涨20": baseline, "上涨20": actual,
                         "收益20": 0.01 if actual else -0.01}, index=ix)


def test_maturity_gate_excludes_h_plus_one_tail_and_unlabeled():
    frame = _frame(40)
    frame.iloc[-1, frame.columns.get_loc("上涨20")] = float("nan")
    mature = matured_rows(frame)
    assert len(mature) == 19  # missing label is inside the excluded future tail
    assert mature.index.max() == frame.index[18]


def test_review_reports_skill_only_on_matured_rows_and_alerts_after_minimum():
    frame = _frame(120, prob=0.45, baseline=0.5, actual=1.0)
    result = review(frame)
    assert result["matured_n"] == 99
    assert result["recent"]["n"] == 99
    assert result["recent"]["brier_skill"] < 0
    assert result["alert"]["kind"] == "forecast_skill_nonpositive"


def test_insufficient_matured_data_has_no_alert():
    result = review(_frame(30))
    assert result["status"] == "insufficient_data"
    assert result["alert"] is None


def test_loader_rejects_invalid_probability(tmp_path):
    frame = _frame(10)
    frame.iloc[0, frame.columns.get_loc("预测上涨20")] = 1.1
    path = tmp_path / "forecast.csv"
    frame.to_csv(path)
    with pytest.raises(ForecastDataError, match=r"outside \[0, 1\]"):
        load_forecasts(path)


def test_review_does_not_trigger_for_positive_skill():
    result = review(_frame(120, prob=0.8, baseline=0.5, actual=1.0))
    assert result["recent"]["brier_skill"] > 0
    assert result["alert"] is None


