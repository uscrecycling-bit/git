"""Contracts for the repository's shared, non-production research lab."""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

AGENT_IDS = frozenset({"claude", "codex", "muse", "chatgpt", "gemini"})
RECORD_STATUSES = frozenset({"preregistered", "running", "complete", "blocked", "failed"})
REVIEW_STATUSES = frozenset({"pending", "passed", "failed"})
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
MIN_RANKED_BENCHMARKS = 3


class LabValidationError(ValueError):
    """Raised when a registry or experiment cannot be safely compared."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise LabValidationError(message)


def validate_data_context(context: dict[str, Any]) -> None:
    """Validate provenance metadata; this function never loads/copies market data."""
    required = {"dataset_id", "source", "as_of", "manifest_sha256", "point_in_time", "coverage"}
    _require(required <= context.keys(), f"data context missing {sorted(required - context.keys())}")
    _require(bool(str(context["dataset_id"]).strip()), "dataset_id must be non-empty")
    _require(bool(str(context["source"]).strip()), "source must be non-empty")
    _require(bool(str(context["as_of"]).strip()), "as_of must be non-empty")
    _require(bool(SHA256_RE.fullmatch(str(context["manifest_sha256"]))), "manifest_sha256 must be lowercase SHA-256")
    _require(isinstance(context["point_in_time"], bool), "point_in_time must be boolean")
    coverage = context["coverage"]
    _require(isinstance(coverage, dict) and {"start", "end", "symbols"} <= coverage.keys(),
             "coverage requires start, end and symbols")
    _require(coverage["start"] <= coverage["end"], "coverage start must not be after end")
    _require(isinstance(coverage["symbols"], int) and coverage["symbols"] >= 0,
             "coverage.symbols must be a non-negative integer")


def validate_agent_registry(registry: dict[str, Any]) -> None:
    agents = registry.get("agents")
    _require(isinstance(agents, list), "agents must be a list")
    ids = [a.get("agent_id") for a in agents if isinstance(a, dict)]
    _require(set(ids) == AGENT_IDS and len(ids) == len(AGENT_IDS), "registry must contain each supported agent exactly once")
    for agent in agents:
        _require(agent.get("adapter") == "repository_pr", f"{agent['agent_id']}: only repository_pr adapter is enabled")
        _require(agent.get("external_api_enabled") is False, f"{agent['agent_id']}: external API must remain disabled")
        _require(agent.get("enabled") is True, f"{agent['agent_id']}: repository research participation must be enabled")


def validate_benchmarks(registry: dict[str, Any]) -> None:
    benchmarks = registry.get("benchmarks")
    _require(isinstance(benchmarks, list), "benchmarks must be a list")
    ids: set[str] = set()
    for benchmark in benchmarks:
        _require(isinstance(benchmark, dict), "each benchmark must be an object")
        bid = benchmark.get("benchmark_id")
        _require(isinstance(bid, str) and bid and bid not in ids, "benchmark_id must be unique and non-empty")
        ids.add(bid)
        _require(benchmark.get("status") in {"registered", "retired"}, f"{bid}: invalid status")
        _require(benchmark.get("primary_metric"), f"{bid}: primary_metric required")
        _require(benchmark.get("direction") in {"higher", "lower"}, f"{bid}: direction must be explicit")
        _require(isinstance(benchmark.get("min_validation_n"), int) and benchmark["min_validation_n"] >= 30,
                 f"{bid}: minimum validation sample must be at least 30")


def validate_experiment(record: dict[str, Any], benchmark_by_id: dict[str, dict[str, Any]]) -> None:
    required = {"schema_version", "experiment_id", "task_id", "agent_id", "benchmark_id", "status",
                "preregistration_sha256", "code_commit", "data", "independent_review", "validation"}
    _require(required <= record.keys(), f"experiment missing {sorted(required - record.keys())}")
    _require(record["schema_version"] == "1.0", "unsupported experiment schema_version")
    _require(record["agent_id"] in AGENT_IDS, "unknown agent_id")
    _require(record["status"] in RECORD_STATUSES, "invalid experiment status")
    _require(bool(SHA256_RE.fullmatch(str(record["preregistration_sha256"]))), "invalid preregistration SHA-256")
    _require(bool(re.fullmatch(r"[0-9a-f]{7,40}", str(record["code_commit"]))), "code_commit must be a git SHA")
    _require(record["benchmark_id"] in benchmark_by_id, "benchmark is not registered")
    validate_data_context(record["data"])
    _require(record["independent_review"] in REVIEW_STATUSES, "invalid independent_review status")
    validation = record["validation"]
    if record["status"] == "complete":
        _require(isinstance(validation, dict), "completed experiments require validation results")
        benchmark = benchmark_by_id[record["benchmark_id"]]
        _require(validation.get("primary_metric") == benchmark["primary_metric"], "result metric differs from preregistered benchmark")
        value = validation.get("value")
        _require(isinstance(value, (int, float)) and math.isfinite(value), "validation value must be finite")
        n = validation.get("n")
        _require(isinstance(n, int) and n >= 0, "validation n must be a non-negative integer")
        _require(bool(validation.get("start")) and bool(validation.get("end")), "validation period dates required")
        _require(validation["start"] <= validation["end"], "validation start must not be after end")
    else:
        _require(validation is None, "non-complete experiments must not publish validation results")


def build_agent_leaderboard(experiments: list[dict[str, Any]],
                            benchmarks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rank agents only within preregistered comparable benchmarks.

    A benchmark contributes only if at least two agents have completed, independently
    reviewed results meeting its sample floor. Duplicate agent/benchmark entries are
    excluded as ambiguous rather than selecting a best run.
    """
    bmap = {b["benchmark_id"]: b for b in benchmarks if b.get("status") == "registered"}
    counts = Counter((e.get("agent_id"), e.get("benchmark_id")) for e in experiments)
    eligible: dict[str, list[tuple[str, float]]] = {}
    for exp in experiments:
        key = (exp.get("agent_id"), exp.get("benchmark_id"))
        benchmark = bmap.get(exp.get("benchmark_id"))
        result = exp.get("validation") or {}
        if (counts[key] != 1 or benchmark is None or exp.get("status") != "complete"
                or exp.get("independent_review") != "passed"
                or result.get("primary_metric") != benchmark.get("primary_metric")
                or not isinstance(result.get("n"), int)
                or result["n"] < benchmark["min_validation_n"]
                or not isinstance(result.get("value"), (int, float))
                or not math.isfinite(result["value"])):
            continue
        eligible.setdefault(exp["benchmark_id"], []).append((exp["agent_id"], float(result["value"])))

    points: dict[str, list[float]] = {}
    for benchmark_id, rows in eligible.items():
        if len({agent for agent, _ in rows}) < 2:
            continue
        benchmark = bmap[benchmark_id]
        ordered = sorted(rows, key=lambda row: row[1], reverse=benchmark["direction"] == "higher")
        n = len(ordered)
        i = 0
        while i < n:
            j = i + 1
            while j < n and ordered[j][1] == ordered[i][1]:
                j += 1
            percentile = 100.0 if n == 1 else 100.0 * (1.0 - ((i + j - 1) / 2) / (n - 1))
            for agent, _ in ordered[i:j]:
                points.setdefault(agent, []).append(percentile)
            i = j

    return [
        {"agent_id": agent,
         "status": "ranked" if len(points.get(agent, [])) >= MIN_RANKED_BENCHMARKS else "unrated",
         "score": round(sum(points[agent]) / len(points[agent]), 2) if len(points.get(agent, [])) >= MIN_RANKED_BENCHMARKS else None,
         "comparable_benchmarks": len(points.get(agent, []))}
        for agent in sorted(AGENT_IDS)
    ]

