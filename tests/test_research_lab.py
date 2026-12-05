from __future__ import annotations

import pytest

from quant_lab.research_lab import (
    LabValidationError,
    build_agent_leaderboard,
    validate_data_context,
)


def data_context():
    return {
        "dataset_id": "data-prices",
        "source": "Alpaca SIP",
        "as_of": "2026-12-04",
        "manifest_sha256": "a" * 64,
        "point_in_time": True,
        "coverage": {"start": "2005-01-03", "end": "2026-12-04", "symbols": 3000},
    }


def benchmark(name, metric="net_excess_return", direction="higher"):
    return {"benchmark_id": name, "panel_id": "core-v1", "status": "registered", "primary_metric": metric,
            "direction": direction, "min_validation_n": 30}


def experiment(agent, bench, value, *, n=40, reviewed="passed", status="complete", exp_id=None):
    return {
        "experiment_id": exp_id or f"{agent}-{bench}", "agent_id": agent,
        "benchmark_id": bench, "status": status, "independent_review": reviewed,
        "validation": {"primary_metric": "net_excess_return", "value": value, "n": n,
                       "start": "2024-01-01", "end": "2025-12-31"},
    }


def test_data_context_rejects_missing_provenance_and_invalid_coverage():
    validate_data_context(data_context())
    bad = data_context()
    bad["manifest_sha256"] = "not-a-checksum"
    with pytest.raises(LabValidationError, match="SHA-256"):
        validate_data_context(bad)
    bad = data_context()
    bad["coverage"]["start"] = "2027-01-01"
    with pytest.raises(LabValidationError, match="start"):
        validate_data_context(bad)


def test_leaderboard_compares_only_same_reviewed_sample_qualified_benchmarks():
    benchmarks = [benchmark(f"b{i}") for i in range(1, 4)]
    rows = []
    for b in benchmarks:
        rows.extend([experiment("codex", b["benchmark_id"], 0.2),
                     experiment("muse", b["benchmark_id"], 0.1)])
    panel = build_agent_leaderboard(rows, benchmarks)[0]
    result = {r["agent_id"]: r for r in panel["agents"]}
    assert panel["status"] == "ranked"
    assert result["codex"] == {"agent_id": "codex", "status": "ranked", "score": 100.0, "comparable_benchmarks": 3}
    assert result["muse"]["score"] == 0.0


def test_leaderboard_uses_preregistered_metric_direction():
    benchmarks = [benchmark(f"b{i}", metric="loss", direction="lower") for i in range(1, 4)]
    rows = []
    for b in benchmarks:
        rows.extend([experiment("codex", b["benchmark_id"], 0.1),
                     experiment("muse", b["benchmark_id"], 0.2)])
        rows[-2]["validation"]["primary_metric"] = "loss"
        rows[-1]["validation"]["primary_metric"] = "loss"
    result = {r["agent_id"]: r for r in build_agent_leaderboard(rows, benchmarks)[0]["agents"]}
    assert result["codex"]["score"] == 100
    assert result["muse"]["score"] == 0


def test_panel_requires_complete_results_for_every_registered_benchmark():
    benchmarks = [benchmark(f"b{i}") for i in range(1, 5)]
    rows = []
    for b in benchmarks:
        rows.append(experiment("codex", b["benchmark_id"], 0.2))
        if b["benchmark_id"] != "b4":
            rows.append(experiment("muse", b["benchmark_id"], 0.1))
    panel = build_agent_leaderboard(rows, benchmarks)[0]
    assert panel["status"] == "unrated"
    assert all(a["status"] == "unrated" for a in panel["agents"])


def test_unreviewed_duplicate_or_single_agent_records_never_create_a_rank():
    benchmarks = [benchmark(f"b{i}") for i in range(1, 4)]
    rows = []
    for b in benchmarks:
        rows.extend([experiment("codex", b["benchmark_id"], 0.2),
                     experiment("muse", b["benchmark_id"], 0.1)])
    rows[0]["independent_review"] = "pending"
    rows.extend([experiment("codex", "b2", 0.9, exp_id="duplicate-codex-b2")])
    result = {r["agent_id"]: r for r in build_agent_leaderboard(rows, benchmarks)[0]["agents"]}
    assert result["codex"]["status"] == "unrated"
    assert result["muse"]["status"] == "unrated"

