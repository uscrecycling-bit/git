import datetime as dt
import importlib.util
from pathlib import Path

import pandas as pd
import pytest

from quant_lab import finnhub


def test_eps_archive_records_capture_timestamp_and_skips_actual(monkeypatch, tmp_path):
    api = finnhub.Client("placeholder")
    monkeypatch.setattr(api, "get", lambda *args, **kwargs: {"earningsCalendar": [
        {"symbol": "AAPL", "date": "2026-12-10", "epsActual": 3, "epsEstimate": 2,
         "year": 2026, "quarter": 4},
        {"symbol": "AAPL", "date": "2026-12-15", "epsEstimate": 1.2, "year": 2027, "quarter": 1}]})
    result = api.next_earnings("AAPL", dt.date(2026, 12, 5))
    now = pd.Timestamp("2026-12-05 17:23", tz="America/New_York")
    finnhub.archive_eps(tmp_path, now, {"AAPL": result})
    row = pd.read_csv(tmp_path / "data/finnhub/eps_estimates/2026-12-05.csv").iloc[0]
    assert row.fiscal_year == 2027 and row.fiscal_quarter == 1
    assert row.observed_at == now.isoformat()
    assert row.eps_estimate == pytest.approx(1.2)


def test_revision_rejects_future_snapshot_and_quarter_roll():
    path = Path(__file__).resolve().parents[1] / "examples/48_finnhub_revisions.py"
    spec = importlib.util.spec_from_file_location("finnhub_revisions", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    h = pd.DataFrame({"observed_at": pd.to_datetime(["2026-11-01T15:00Z", "2026-11-01T16:00Z",
                                                    "2026-12-01T15:00Z", "2026-12-01T22:00Z"]),
                      "fiscal_year": [2027] * 4, "fiscal_quarter": [1, 2, 1, 1],
                      "eps_estimate": [2.0, 300.0, 2.5, 400.0]})
    assert mod.revision(h, pd.Timestamp("2026-12-01T21:00Z"), "eps_estimate") == pytest.approx(.25)
