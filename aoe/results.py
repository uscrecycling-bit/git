"""Experiment result collection using the PR #47 validator and registries."""
from __future__ import annotations

import json
import re
from pathlib import Path


def validate_result(record: dict, *, root: str | Path = ".") -> dict:
    root = Path(root)
    try:
        from quant_lab.research_lab import validate_experiment
    except ImportError as exc:
        raise RuntimeError("result validation requires the Research Lab contract from PR #47") from exc
    benchmarks = json.loads((root / "shared/research_lab/benchmarks.json").read_text(encoding="utf-8"))["benchmarks"]
    benchmark_by_id = {b["benchmark_id"]: b for b in benchmarks}
    validate_experiment(record, benchmark_by_id)
    return record


def save_result(record: dict, *, root: str | Path = ".") -> Path:
    root = Path(root)
    validate_result(record, root=root)
    if record["independent_review"] != "pending":
        raise ValueError("newly collected experiment must remain pending independent review")
    exp_id = record["experiment_id"]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", exp_id):
        raise ValueError("unsafe experiment_id for a repository file")
    directory = root / "shared/research_lab/experiments"
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / f"{exp_id}.json"
    if destination.exists():
        raise FileExistsError(f"experiment record is immutable: {destination.name}")
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(destination)
    return destination


def save_review(experiment_id: str, *, reviewer_agent: str, status: str, note: str,
                root: str | Path = ".") -> tuple[Path, Path]:
    """Record a separate independent review and update only its review gate."""
    root = Path(root)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", experiment_id):
        raise ValueError("unsafe experiment_id")
    experiments = root / "shared/research_lab/experiments"
    path = experiments / f"{experiment_id}.json"
    if not path.is_file():
        raise FileNotFoundError(path)
    record = json.loads(path.read_text(encoding="utf-8"))
    if reviewer_agent == record.get("agent_id"):
        raise ValueError("independent reviewer must differ from the experiment agent")
    if status not in {"passed", "failed"} or not note.strip():
        raise ValueError("review requires passed/failed status and a non-empty note")
    registry = json.loads((root / "shared/research_lab/agents.json").read_text(encoding="utf-8"))
    if reviewer_agent not in {a["agent_id"] for a in registry.get("agents", [])}:
        raise ValueError("reviewer must be an Agent in the shared registry")
    review = {"schema_version": "1.0", "experiment_id": experiment_id,
              "reviewer_agent": reviewer_agent, "status": status, "note": note.strip()[:1000]}
    review_dir = root / "shared/research_lab/reviews"
    review_dir.mkdir(parents=True, exist_ok=True)
    review_path = review_dir / f"{experiment_id}-{reviewer_agent}.json"
    if review_path.exists():
        existing = json.loads(review_path.read_text(encoding="utf-8"))
        if existing != review:
            raise FileExistsError("review record is immutable; create a superseding experiment version")
    else:
        review_tmp = review_path.with_suffix(".json.tmp")
        review_tmp.write_text(json.dumps(review, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        review_tmp.replace(review_path)
    record["independent_review"] = status
    validate_result(record, root=root)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path, review_path


def has_passing_independent_review(record: dict, *, root: str | Path = ".") -> bool:
    root = Path(root)
    experiment_id = record.get("experiment_id", "")
    reviews = root / "shared/research_lab/reviews"
    if not reviews.is_dir():
        return False
    for path in reviews.glob(f"{experiment_id}-*.json"):
        try:
            review = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if (review.get("experiment_id") == experiment_id and review.get("status") == "passed"
                and review.get("reviewer_agent") != record.get("agent_id")):
            return True
    return False

