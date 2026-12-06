import pandas as pd
import pytest

from simons_evolution.paper_competition import compare_paired


def test_pairs_only_same_date_and_ticker_and_deducts_round_trip_cost():
    scores = pd.DataFrame([
        {"模型": "统一模型", "日期": "2026-01-01", "代码": "AAA", "方向收益": 0.10},
        {"模型": "西蒙斯多信号", "日期": "2026-01-01", "代码": "AAA", "方向收益": 0.15},
        {"模型": "统一模型", "日期": "2026-01-01", "代码": "BBB", "方向收益": 0.02},
        {"模型": "西蒙斯多信号", "日期": "2026-01-02", "代码": "BBB", "方向收益": 0.20},
    ])
    result = compare_paired(scores, horizon=20)
    assert result["paired_observations"] == 1
    assert result["union_observations"] == 3
    assert result["paired_coverage"] == pytest.approx(1 / 3)
    assert result["mean_champion_net"] == pytest.approx(0.098)
    assert result["mean_challenger_net"] == pytest.approx(0.148)
    assert result["mean_delta_net"] == pytest.approx(0.05)
    assert result["records"][0]["date"] == "2026-01-01"


def test_no_overlap_fails_closed_without_invented_metrics():
    scores = pd.DataFrame([
        {"模型": "统一模型", "日期": "2026-01-01", "代码": "AAA", "方向收益": 0.1},
    ])
    result = compare_paired(scores, horizon=5)
    assert result["status"] == "no_paired_observations"
    assert result["paired_observations"] == 0
    assert result["mean_delta_net"] is None
    assert result["records"] == []


def test_empty_scored_frame_reports_no_pairs_and_invalid_horizon_or_schema_fails():
    assert compare_paired(pd.DataFrame(), horizon=5)["status"] == "no_paired_observations"
    with pytest.raises(ValueError):
        compare_paired(pd.DataFrame(), horizon=0)
    with pytest.raises(ValueError):
        compare_paired(pd.DataFrame({"模型": ["bad"]}), horizon=5)
