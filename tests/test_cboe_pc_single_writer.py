import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import options_free
import cboe_history
import extra_data


def test_cboe_history_is_only_a_delegating_entry_point(monkeypatch):
    calls = []
    monkeypatch.setattr(options_free, "pc_archive", lambda: calls.append(("archive",)))
    monkeypatch.setattr(options_free, "pc_backfill", lambda start, end: calls.append(("backfill", start, end)))
    assert cboe_history.main(["--start", "2026-12-01", "--end", "2026-12-04", "--archive"]) == 0
    assert calls == [("archive",), ("backfill", "2026-12-01", "2026-12-04")]
    text = (ROOT / "scripts" / "cboe_history.py").read_text(encoding="utf-8")
    assert ".to_csv(" not in text and ".write_text(" not in text


def test_extra_data_put_call_delegates_to_the_single_writer(monkeypatch, tmp_path):
    monkeypatch.setattr(extra_data, "MACRO", tmp_path)
    calls = []

    def fake_backfill(start, end):
        calls.append((start, end))
        pd.DataFrame({"日期": ["2026-12-04"], "总P/C": [.91], "股票P/C": [.64]}).to_csv(
            tmp_path / "cboe_pc.csv", index=False
        )

    monkeypatch.setattr(options_free, "pc_backfill", fake_backfill)
    result = extra_data.cboe_pc(days=5)
    assert len(calls) == 1 and calls[0][1] is None
    assert "总 0.91" in result[0]
    assert "股票 0.64" in result[0]
