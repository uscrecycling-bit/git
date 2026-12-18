from pathlib import Path

import pandas as pd

from quant_lab.popular import darkpool_short_average, darkpool_short_observations


def test_darkpool_short_labels_require_250_trading_days():
    idx = pd.bdate_range(end="2026-12-18", periods=249)
    avg, state = darkpool_short_average(pd.Series([100.0] * len(idx), index=idx))
    assert pd.isna(avg.iloc[-1])
    assert state.iloc[-1] == "数据不足"


def test_darkpool_short_above_trailing_365_day_average_is_bull():
    idx = pd.bdate_range(end="2026-12-18", periods=250)
    values = [100.0] * 249 + [200.0]
    avg, state = darkpool_short_average(pd.Series(values, index=idx))
    assert avg.iloc[-1] == pd.Series(values, index=idx).iloc[-250:].mean()
    assert state.iloc[-1] == "Bullish"


def test_darkpool_short_below_trailing_365_day_average_is_bear():
    idx = pd.bdate_range(end="2026-12-18", periods=250)
    values = [100.0] * 249 + [50.0]
    _, state = darkpool_short_average(pd.Series(values, index=idx))
    assert state.iloc[-1] == "Bearish"


def test_darkpool_short_equal_to_average_is_neutral():
    idx = pd.bdate_range(end="2026-12-18", periods=250)
    _, state = darkpool_short_average(pd.Series([100.0] * 250, index=idx))
    assert state.iloc[-1] == "Neutral"


def test_data_page_uses_volume_label_and_explains_threshold():
    page = (Path(__file__).resolve().parents[1] / "docs" / "data.html").read_text(encoding="utf-8")
    assert "暗池卖空量（百万股）" in page
    assert "高于过去 365 日均值 = 牛" in page
    assert "至少需要 250 个有效交易日" in page
    assert "旧数据为卖空占比偏离 20 日均" not in page



def test_darkpool_short_observations_reports_actual_rolling_window_count():
    idx = pd.bdate_range(end="2026-12-18", periods=260)
    values = pd.Series(range(260), index=idx, dtype=float)
    counts = darkpool_short_observations(values)
    assert counts.iloc[-1] == 260
    assert counts.iloc[-1] < 365


def test_data_page_marks_unvalidated_and_displays_actual_mean_sample_count():
    page = (Path(__file__).resolve().parents[1] / "docs" / "data.html").read_text(encoding="utf-8")
    assert "365日均样本" in page
    assert "💭 未验证" in page
    assert "不计入模型投票" in page
