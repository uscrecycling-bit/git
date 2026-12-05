"""Validate shared research-lab registries and render the Agent research leaderboard."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quant_lab.research_lab import (  # noqa: E402
    LabValidationError,
    build_agent_leaderboard,
    validate_agent_registry,
    validate_benchmarks,
    validate_experiment,
)

LAB = ROOT / "shared" / "research_lab"


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def validate_lab() -> tuple[list[dict], list[dict]]:
    agents = load_json(LAB / "agents.json")
    benchmarks = load_json(LAB / "benchmarks.json")
    validate_agent_registry(agents)
    validate_benchmarks(benchmarks)
    by_id = {b["benchmark_id"]: b for b in benchmarks["benchmarks"]}
    experiments = []
    for path in sorted((LAB / "experiments").glob("*.json")):
        record = load_json(path)
        validate_experiment(record, by_id)
        experiments.append(record)
    return benchmarks["benchmarks"], experiments


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("validate", "leaderboard"))
    parser.add_argument("--output", type=Path, help="write leaderboard JSON to this path")
    args = parser.parse_args()
    try:
        benchmarks, experiments = validate_lab()
    except (LabValidationError, OSError, json.JSONDecodeError) as exc:
        print(f"Research Lab validation failed: {exc}", file=sys.stderr)
        return 1
    print(f"Research Lab registry valid: {len(benchmarks)} benchmarks, {len(experiments)} experiment records")
    if args.command == "leaderboard":
        result = {
            "schema_version": "1.0",
            "generated_from": "shared/research_lab/experiments/",
            "minimum_comparable_benchmarks_per_agent": 3,
            "agents": build_agent_leaderboard(experiments, benchmarks),
            "note": "Agent research ranking compares only reviewed, sample-qualified results on identical registered benchmarks; it is not a model-performance or investment ranking.",
        }
        text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
        if args.output:
            args.output.write_text(text, encoding="utf-8")
        else:
            print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

