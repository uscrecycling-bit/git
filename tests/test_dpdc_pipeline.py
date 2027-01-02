"""DPDC processing, fusion gates, and offline evaluation. Synthetic only."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

from research.dpdc import PRODUCTION_WEIGHT  # noqa: E402
from research.dpdc.evaluate import evaluate, time_split  # noqa: E402
from research.dpdc.fixtures import ns_at, synthetic_session  # noqa: E402
from research.dpdc.pipeline import classify_tape  # noqa: E402
from research.dpdc.process import execution_time, match_execution_quote  # noqa: E402
from scripts.dpdc_offline import run_synthetic  # noqa: E402


def _run():
    tape = synthetic_session()
    return classify_tape(tape["prints"], {tape["symbol"]: tape["quotes"]}, {tape["symbol"]: tape["trades"]})


def test_weight_stays_zero():
    assert PRODUCTION_WEIGHT == 0.0
    got = _run()
    assert got["weight"] == 0.0
    assert all(r["weight"] == 0.0 for r in got["rows"])


def test_report_time_quote_is_not_used_for_execution():
    tape = synthetic_session()
    # Execution 15:40:00.100 sees ask 99.74. The 15:40:05 quote is a different book.
    matched = match_execution_quote(tape["quotes"], ns_at("15:40:00.100"))
    assert float(matched["ask"]) == 99.74
    later = match_execution_quote(tape["quotes"], ns_at("15:40:05.100"))
    assert float(later["ask"]) == 101.04
    got = _run()
    late = next(r for r in got["rows"] if r["fusion_reason"] and abs((r["price"] or 0) - 99.74) < 1e-9 and r["delayed"])
    assert late["ask"] == 99.74
    assert late["fusion"] == "BUY"


def test_late_report_without_execution_time_is_unknown():
    clock = execution_time({
        "trade_time_basis": "report",
        "report_only": True,
        "conditions": ["Z"],
        "report_ns": ns_at("15:40:05.000"),
    })
    assert clock["match_allowed"] is False
    got = _run()
    unknown_late = [r for r in got["rows"] if r["time_basis"] == "report"]
    assert unknown_late
    assert all(r["fusion"] == "UNKNOWN" for r in unknown_late)
    assert all(r["lee_ready"] == "UNKNOWN" for r in unknown_late)


def test_special_cancel_and_duplicate_are_special():
    got = _run()
    specials = [r for r in got["rows"] if r["fusion"] == "SPECIAL"]
    reasons = {r["fusion_reason"] for r in specials}
    assert "special_condition" in reasons
    assert "cancel_correct" in reasons
    assert "duplicate" in reasons


def test_midpoint_is_mid_and_not_forced_by_tick():
    got = _run()
    mid = next(r for r in got["rows"] if r["price"] == 100.30 and r["execution_ns"] == ns_at("11:41:00.100"))
    assert mid["fusion"] == "MID"
    # Lee-Ready may use the tick at the midpoint; fusion still refuses to force a side.
    assert mid["fusion"] != mid["lee_ready"] or mid["lee_ready"] == "MID"


def test_on_exchange_print_is_excluded():
    got = _run()
    assert got["skipped_on_exchange"] == 1
    assert all(r["exchange"] == "D" for r in got["rows"])


def test_each_row_has_five_class_labels_and_grade():
    got = _run()
    allowed = {"BUY", "SELL", "MID", "SPECIAL", "UNKNOWN"}
    for r in got["rows"]:
        for key in ("lee_ready", "tick", "emo", "clnv", "fi", "bjzz", "fusion"):
            assert r[key] in allowed
        assert r["grade"] in {"A", "B", "C", "D", "U"}
        assert r["fusion_reason"]
        assert r["bvc"] is None


def test_time_split_is_out_of_sample_and_accuracy_is_not_claimed():
    got = _run()
    ins, oos = time_split(got["rows"], train_frac=0.7)
    assert ins and oos
    assert max(r["execution_ns"] or 0 for r in ins) <= min(r["execution_ns"] or 10**30 for r in oos)
    report = evaluate(got["rows"])
    assert report["true_labels"] is False
    for bucket in report["buckets"].values():
        for tab in bucket["algorithms"].values():
            assert tab["accuracy_dollar"] is None
            assert "not accuracy" in tab["accuracy_note"]
    circular = evaluate(got["rows"], true_key="quote_rule")
    note = circular["buckets"]["all"]["algorithms"]["lee_ready"]["accuracy_note"]
    assert "circular" in note


def test_large_buckets_exist_in_fixture_evaluation():
    got = _run()
    report = evaluate(got["rows"])
    # OOS is the later 30%, which includes the afternoon blocks.
    assert report["buckets"][">=$1M"]["n"] >= 1
    assert report["buckets"][">=$5M"]["n"] >= 1
    assert report["buckets"][">=$10M"]["n"] >= 1


def test_synthetic_report_states_not_accuracy():
    _, md = run_synthetic()
    assert "不是准确率" in md
    assert "PRODUCTION_WEIGHT = 0.0" in md
    assert ">=$10M" in md
    assert "BVC 不给单笔贴" in md
