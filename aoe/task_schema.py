"""Task validation and stable idempotency keys for the AOE issue queue."""
from __future__ import annotations

import hashlib
import json
import re


CAPABILITIES = {"architecture", "quant_research", "strategy_research", "code", "data_engineering",
                "testing", "independent_review", "system_review", "documentation"}


def validate_task(task: dict) -> dict:
    required = {"schema_version", "task_id", "title", "kind", "priority", "required_capabilities",
                "created_by", "depends_on", "preregistration_ref", "expected_artifacts", "budget"}
    missing = required - task.keys()
    if missing:
        raise ValueError(f"task missing fields: {sorted(missing)}")
    if task["schema_version"] != "1.0":
        raise ValueError("unsupported task schema_version")
    if not re.fullmatch(r"[a-f0-9]{16,64}", task["task_id"]):
        raise ValueError("task_id must be 16–64 lowercase hex characters")
    if not isinstance(task["title"], str) or not task["title"].strip() or len(task["title"]) > 160:
        raise ValueError("title must contain 1–160 characters")
    if not isinstance(task["kind"], str) or not task["kind"].strip() or len(task["kind"]) > 60:
        raise ValueError("kind must contain 1–60 characters")
    if type(task["priority"]) is not int or task["priority"] not in range(1, 6):
        raise ValueError("priority must be an integer from 1 (highest) to 5")
    if task["created_by"] not in {"see", "user", "claude", "codex", "muse", "chatgpt", "gemini"}:
        raise ValueError("unknown created_by")
    caps = task["required_capabilities"]
    if not isinstance(caps, list) or not caps or not all(isinstance(c, str) for c in caps) or not set(caps) <= CAPABILITIES:
        raise ValueError("required_capabilities contains an invalid capability")
    if (not isinstance(task["depends_on"], list) or not all(isinstance(x, str) for x in task["depends_on"])
            or len(task["depends_on"]) != len(set(task["depends_on"])) or task["task_id"] in task["depends_on"]):
        raise ValueError("depends_on must be a list of task ids")
    if not isinstance(task["expected_artifacts"], list) or not task["expected_artifacts"] or not all(isinstance(x, str) and x.strip() for x in task["expected_artifacts"]):
        raise ValueError("expected_artifacts must be a non-empty list")
    budget = task["budget"]
    if (not isinstance(budget, dict) or budget.get("external_api_usd") != 0
            or type(budget.get("max_attempts")) is not int or budget["max_attempts"] not in range(1, 6)):
        raise ValueError("task budget must keep external_api_usd=0 and max_attempts between 1 and 5")
    if task["preregistration_ref"] != "not_required" and not str(task["preregistration_ref"]).startswith("shared/待检验.md#"):
        raise ValueError("research tasks must reference shared/待检验.md#... or not_required")
    return task


def from_forecast_alert(alert: dict) -> dict:
    """Turn the existing SEE diagnostic into a human-review task, not a trade."""
    if alert.get("kind") != "forecast_skill_nonpositive" or alert.get("window_n", 0) < 60:
        raise ValueError("alert does not meet the registered SEE diagnostic trigger")
    if alert.get("brier_skill", 1) > 0:
        raise ValueError("positive Brier skill must not trigger a drift task")
    core = {"schema_version": "1.0", "title": "Review SPY 20-session forecast calibration and drift",
            "kind": "forecast_error_review", "priority": 2,
            "required_capabilities": ["quant_research", "independent_review"],
            "created_by": "see", "exclude_agents": [], "independent_review_required": True,
            "depends_on": [], "preregistration_ref": "not_required",
            "expected_artifacts": ["reproducible calibration report", "data and leakage review"],
            "budget": {"external_api_usd": 0, "max_attempts": 3},
            "description": {"kind": alert["kind"], "matured_n": int(alert["window_n"]),
                            "brier_skill": float(alert["brier_skill"]), "diagnostic_only": True}}
    core["task_id"] = stable_task_id(core)
    return validate_task(core)


def from_see_issue(issue: dict) -> dict | None:
    """Convert the existing SEE forecast-review issue into a routed AOE task."""
    title = issue.get("title", "")
    if not title.startswith("[SEE]") or "forecast skill" not in title.casefold():
        return None
    body = issue.get("body") or ""
    count = re.search(r"样本数[:：]\s*(\d+)", body)
    skill = re.search(r"技能分[:：]\s*([+-]?\d+(?:\.\d+)?)", body)
    if not count or not skill:
        raise ValueError("SEE issue is missing structured sample/skill metrics")
    task = from_forecast_alert({"kind": "forecast_skill_nonpositive", "window_n": int(count.group(1)),
                                "brier_skill": float(skill.group(1))})
    task["exclude_agents"] = ["codex"]
    task["issue_source"] = {"issue_number": issue.get("number"), "url": issue.get("html_url")}
    return task


def stable_task_id(task_without_id: dict) -> str:
    normalized = json.dumps(task_without_id, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:24]

