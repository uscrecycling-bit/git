import json

import pandas as pd
import pytest

from ssd.data_access import list_datasets, read_dataset
from ssd.quality import audit


def _repo(tmp_path):
    (tmp_path / "data" / "kline").mkdir(parents=True)
    (tmp_path / "data" / "prices_manifest.json").write_text(json.dumps({"files": {
        "alpaca": {"tickers": 2, "first_session": "2024-01-02", "last_session": "2024-01-03"}}}), encoding="utf-8")
    return tmp_path


def test_catalog_references_existing_store_without_copy(tmp_path):
    root = _repo(tmp_path)
    specs = list_datasets(root)
    assert {x.name for x in specs} >= {"daily_ohlcv", "price_panel_release"}
    assert all(x.access == "read_only" for x in specs)
    assert not (root / "ssd_db").exists()


def test_read_only_facade_reads_existing_csv(tmp_path):
    root = _repo(tmp_path)
    pd.DataFrame({"Date": ["2024-01-02"], "Close": [10]}).to_csv(root / "data/kline/ABC.csv", index=False)
    assert read_dataset("data/kline/ABC.csv", root=root).iloc[0]["Close"] == 10


@pytest.mark.parametrize("path", ["README.md", "../outside.csv", "data/../README.md"])
def test_read_interface_refuses_outside_canonical_data(tmp_path, path):
    root = _repo(tmp_path)
    (root / "README.md").write_text("x", encoding="utf-8")
    with pytest.raises(ValueError):
        read_dataset(path, root=root)


def test_quality_reports_duplicate_dates_and_bad_ohlc_without_repair(tmp_path):
    root = _repo(tmp_path)
    csv = root / "data/kline/ABC.csv"
    pd.DataFrame({"Date": ["2024-01-02", "2024-01-02"], "Open": [10, 10], "High": [9, 11],
                  "Low": [8, 8], "Close": [9, 10], "Volume": [10, -1]}).to_csv(csv, index=False)
    before = csv.read_bytes()
    report = audit(root)
    assert report["status"] == "error"
    assert any("duplicate_timestamps" in e for e in report["errors"])
    assert any("invalid_ohlc_order" in e for e in report["errors"])
    assert any("negative_volume" in e for e in report["errors"])
    assert csv.read_bytes() == before


def test_quality_accepts_existing_chinese_date_column(tmp_path):
    root = _repo(tmp_path)
    pd.DataFrame({"日期": ["2024-01-02"], "Open": [10], "High": [11], "Low": [9],
                  "Close": [10.5], "Volume": [100]}).to_csv(root / "data/kline/ABC.csv", index=False)
    assert audit(root)["status"] == "ok"


def test_manifest_invalid_coverage_is_flagged(tmp_path):
    root = _repo(tmp_path)
    (root / "data/prices_manifest.json").write_text(json.dumps({"files": {
        "bad": {"tickers": 0, "first_session": "2025-01-01", "last_session": "2024-01-01"}}}), encoding="utf-8")
    assert audit(root)["status"] == "error"

