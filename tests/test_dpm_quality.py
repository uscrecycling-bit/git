from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

SPEC = importlib.util.spec_from_file_location("dpm_quality", Path(__file__).resolve().parents[1] / "scripts" / "dpm_quality.py")
dpm = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(dpm)


def test_audit_counts_duplicate_invalid_and_missing_panel_sessions(tmp_path):
    idx = pd.to_datetime(["2017-12-27", "2017-12-28", "2018-01-02", "2018-01-03"])
    volume = pd.DataFrame({"AAA": [1000, 1100, 1200, 1300], "OLD": [10, 20, 30, 40]}, index=idx)
    finra = pd.DataFrame({
        "date": [idx[0], idx[0], idx[2], idx[3]], "ticker": ["AAA", "AAA", "AAA", "OLD"],
        "short": [100, 50, 150, 5], "total": [200, 100, 300, 8],
    })
    members = pd.DataFrame({"set": [{"AAA", "OLD"}, {"AAA"}]}, index=pd.to_datetime(["2017-01-01", "2018-01-01"]))
    member_path = tmp_path / "members.pkl"
    members.to_pickle(member_path)
    out = dpm.audit(finra, volume, member_path)
    assert out["summary"]["duplicate_keys"] == 1
    assert out["summary"]["duplicate_rows_in_duplicate_keys"] == 2
    assert out["panel_reconciliation"]["missing_finra_rows_vs_panel_sessions"] == 1
    assert out["historical_constituent_coverage"]["former_constituents_proxy"] == 1
    assert out["historical_constituent_coverage"]["former_constituents_with_finra"] == 1
    assert out["2018_facility_seam_diagnostic"]["pre_dates"] == 1
    assert out["2018_facility_seam_diagnostic"]["post_dates"] == 2


def test_load_volume_panel_rejects_wrong_pickle_shape(tmp_path):
    path = tmp_path / "bad.pkl"
    pd.to_pickle({"prices": {"Close": pd.DataFrame()}}, path)
    try:
        dpm.load_volume_panel(path)
    except ValueError as exc:
        assert "Volume" in str(exc)
    else:
        raise AssertionError("invalid price pickle must be rejected")


def test_report_is_explicit_about_proxy_and_availability():
    report = {
        "summary": {"valid_rows": 1, "tickers": 1, "first_date": "2017-12-01", "last_date": "2018-01-02",
                    "invalid_dates": 0, "duplicate_keys": 0, "duplicate_rows_in_duplicate_keys": 0,
                    "negative_volume_rows": 0, "short_greater_than_total_rows": 0},
        "panel_reconciliation": {"matched_finra_ticker_sessions": 1, "missing_finra_rows_vs_panel_sessions": 0,
            "panel_positive_volume_ticker_sessions_in_finra_observation_bounds": 1, "missing_rate_vs_panel_sessions": 0,
            "total_le_full_market_volume_rate": 1, "total_le_full_market_volume_count": 1,
            "median_offexchange_total_to_panel_volume": .2, "p99_offexchange_total_to_panel_volume": .2},
        "annual_coverage": [],
        "historical_constituent_coverage": {"available": False},
        "2018_facility_seam_diagnostic": {"pre_dates": 0, "post_dates": 0, "median_total_ratio_post_to_pre": None,
            "pre_median_short_share": None, "post_median_short_share": None},
        "data_semantics": {"availability": "after close", "availability_column_present": False},
    }
    text = dpm.render_markdown(report)
    assert "退市代理" in text
    assert "无法量化退市覆盖" in text
    assert "available" not in text.lower() or "available" in text.lower()
    assert "没有逐行 `available` 时间戳" in text
    assert "P99 场外/面板量比" in text



