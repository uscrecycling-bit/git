import math
from pathlib import Path

from research.math_verify import append_evidence, lookahead, missing_or_extreme, multiple_tests, run_numeric

ROOT = Path(__file__).resolve().parents[1]


def test_closed_forms_match_and_infinite_es_is_not_a_number():
    rows = {item["check"]: item for item in run_numeric()}
    assert rows["hawkes-branching-ratio"]["status"] == "ok"
    assert rows["hawkes-log-mark"]["status"] == "ok"
    assert rows["evt-var-es"]["status"] == "ok"
    assert rows["evt-infinite-es"]["status"] == "ok"
    assert rows["evt-infinite-es"]["observed"] is None
    assert abs(rows["shannon-fair-coin"]["observed"] - math.log(2)) < 1e-12
    assert all(item["trading_valid"] is False and item["production_weight"] == 0.0 for item in rows.values())
    assert all(item["unit_pass_is_trading_validity"] is False for item in rows.values())


def test_lookahead_missing_and_extreme_are_recorded_not_filled():
    late = lookahead(["2026-12-24", "2026-12-26"], "2026-12-25")
    assert late["status"] == "failed" and late["observed"] == ["2026-12-26"]
    clean = lookahead(["2026-12-24"], "2026-12-25")
    assert clean["status"] == "ok"
    blank = missing_or_extreme([1.0, float("nan"), 3.0])
    assert blank["status"] == "non_finite" and blank["observed"] is None
    assert missing_or_extreme([])["status"] == "missing_input"
    assert missing_or_extreme([float("inf")])["status"] == "non_finite"


def test_multiple_testing_matches_independent_formula_and_is_not_a_trade():
    p_values = [0.001, 0.04, 0.2, 0.3]
    got = multiple_tests(p_values)
    assert got["status"] == "ok" and got["trading_valid"] is False
    assert got["observed"]["bonferroni_threshold"] == 0.05 / 4
    assert got["observed"]["bonferroni_reject"] == [True, False, False, False]
    assert got["observed"]["by_reject"][0] is True
    assert multiple_tests([0.04] * 20)["observed"]["bonferroni_reject"] == [False] * 20


def test_evidence_appends_failures_and_skips_duplicates(tmp_path):
    path = tmp_path / "evidence.jsonl"
    rows = run_numeric() + [lookahead(["2026-12-26"], "2026-12-25"), missing_or_extreme([float("nan")])]
    first = append_evidence(path, rows)
    second = append_evidence(path, rows)
    saved = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert first["inserted"] == len(rows) and second["skipped"] == len(rows)
    assert len(saved) == len(rows)
    assert any('"status": "failed"' in line for line in saved)
    assert all('"trading_valid": false' in line for line in saved)
    assert ROOT.joinpath("research/math_verify.py").is_file()
