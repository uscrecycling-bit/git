"""After-close reconcile merges missing large orders and never shrinks files."""
from __future__ import annotations

import json
from pathlib import Path

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from after_close_reconcile import (  # noqa: E402
    classify_option_trades,
    dark_direction,
    merge_missing,
    option_direction,
    quote_before,
    quote_index,
    reconcile_day,
    session_bounds,
    summarize,
)
from quant_lab.live_record_io import append_day_records, iter_day_records
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT

DAY = "2026-12-31"
# 2026-12-31 09:45:40 ET = 14:45:40 UTC
NS = 1_798_728_340_000_000_000  # 2026-12-31 09:45:40 ET


class FakeAdapter:
    name = "fake"

    def option_contracts_for_underlyings(self, underlyings, day):
        return ["GOOGL270219C00315000"]

    def historical_trades(self, symbols, start, end, *, kind="option"):
        if kind == "option":
            return [{
                "symbol": "GOOGL270219C00315000",
                "p": 5.65,
                "s": 22100,
                "t": NS,
                "i": "alpaca-googl-1",
                "x": "C",
            }]
        return [{
            "symbol": "GOOGL",
            "p": 200.0,
            "s": 6000,
            "t": NS,
            "i": "dark-1",
            "x": "D",
        }]

    def historical_quotes(self, symbols, start, end, *, kind="option"):
        return []  # no quote → direction must be ?


def test_direction_401_thresholds_and_missing_quote():
    assert option_direction("C", 5.65, 5.00, 5.70) == "BULL"  # near ask
    assert option_direction("C", 5.05, 5.00, 5.70) == "BEAR"
    assert option_direction("C", 5.35, 5.00, 5.70) == "NEUT"
    assert option_direction("P", 5.65, 5.00, 5.70) == "BEAR"
    assert dark_direction(10.0, 9.0, 11.0) == "NEUT"
    assert PRODUCTION_WEIGHT == 0.0


def test_quote_must_be_within_1_5s_before_trade():
    idx = quote_index([{"symbol": "X", "bp": 1.0, "ap": 1.2, "t": NS - 1_600_000_000}])
    assert quote_before(idx, "X", NS) is None
    idx = quote_index([{"symbol": "X", "bp": 1.0, "ap": 1.2, "t": NS - 1_000_000_000}])
    assert quote_before(idx, "X", NS) == (1.0, 1.2, NS - 1_000_000_000)
    idx = quote_index([{"symbol": "X", "bp": 1.0, "ap": 1.2, "t": NS + 1}])
    assert quote_before(idx, "X", NS) is None


def test_merge_only_appends_missing_and_does_not_drop_existing(tmp_path):
    folder = tmp_path / "ocim01"
    existing = {
        "symbol": "GOOGL270219C00315000",
        "execution_ts": NS - 10,
        "price": 5.0,
        "size": 100,
        "premium": 50_000,
        "trade_id": "old-1",
    }
    append_day_records(folder, DAY, [existing])
    before = list(iter_day_records(folder, DAY))
    added = merge_missing(folder, DAY, [{
        "symbol": "GOOGL270219C00315000",
        "execution_ts": NS,
        "price": 5.65,
        "size": 22100,
        "premium": 12_486_500,
        "trade_id": "alpaca-googl-1",
        "direction": "?",
    }], dry_run=False)
    after = list(iter_day_records(folder, DAY))
    assert added == 1
    assert len(after) == len(before) + 1
    assert any(r.get("trade_id") == "old-1" for r in after)
    # second merge is a no-op
    assert merge_missing(folder, DAY, [{
        "symbol": "GOOGL270219C00315000",
        "execution_ts": NS,
        "price": 5.65,
        "size": 22100,
        "trade_id": "alpaca-googl-1",
    }], dry_run=False) == 0
    assert len(list(iter_day_records(folder, DAY))) == len(after)


def test_reconcile_marks_missing_quote_as_unknown_and_states_share(tmp_path):
    report = reconcile_day(DAY, tmp_path, ["GOOGL"], adapter=FakeAdapter(), dry_run=False)
    assert report["option_merged"] == 1
    assert report["dark_merged"] == 1
    assert report["option_summary"]["unknown_share"] == 1.0
    rows = list(iter_day_records(tmp_path / "ocim01", DAY))
    assert rows[0]["direction"] == "?"
    reports = list((tmp_path / "reconcile").glob(f"{DAY}.*.json"))
    assert reports
    saved = json.loads(reports[0].read_text())
    assert saved["note"].startswith("?'")
    reconcile_day(DAY, tmp_path, ["GOOGL"], adapter=FakeAdapter(), dry_run=False)
    assert len(list((tmp_path / "reconcile").glob(f"{DAY}.*.json"))) == 2
    summary = summarize([{"direction": "BULL", "premium": 10}, {"direction": "?", "premium": 99}])
    assert summary["totals_excluding_unknown"]["BULL"] == 10
    assert summary["unknown_n"] == 1


def test_dark_session_starts_prior_evening_20():
    start, end, dark_start, dark_end = session_bounds(DAY)
    assert dark_start.hour == 20 and dark_start.day == 30
    assert dark_end.hour == 20 and dark_end.day == 31


def test_lone_combo_leg_is_not_labeled_bull_or_bear():
    rows = classify_option_trades([{
        "symbol": "GOOGL270219C00315000",
        "p": 5.65,
        "s": 22100,
        "t": NS,
        "i": "ml-1",
        "c": "f",
    }], {})
    assert rows
    assert rows[0]["direction"] in {"?", "NEUT"}
    assert rows[0]["direction"] not in {"BULL", "BEAR"}


def test_straddle_combo_is_neut_when_paired():
    quotes = {
        "GOOGL270219C00315000": [(NS - 100_000_000, 5.0, 5.7)],
        "GOOGL270219P00315000": [(NS - 100_000_000, 4.0, 4.6)],
    }
    rows = classify_option_trades([
        {"symbol": "GOOGL270219C00315000", "p": 5.65, "s": 2000, "t": NS, "i": "c1", "c": "f"},
        {"symbol": "GOOGL270219P00315000", "p": 4.55, "s": 2000, "t": NS, "i": "p1", "c": "f"},
    ], quotes)
    assert {r["direction"] for r in rows} == {"NEUT"}
