"""Persistent, fail-closed automatic trial, promotion-ready, and rollback lifecycle."""
from __future__ import annotations

import json
import math
import hashlib
import re
from pathlib import Path
from typing import Any

_DIGEST = re.compile(r"^[0-9a-f]{64}$")


def _weights(value: Any, label: str) -> dict[str, float]:
    if not isinstance(value, dict) or not value:
        raise ValueError(f"{label} must be a nonempty weight mapping")
    out: dict[str, float] = {}
    for name, weight in value.items():
        if not isinstance(name, str) or not name or isinstance(weight, bool) or not isinstance(weight, (int, float)):
            raise ValueError(f"{label} contains an invalid factor weight")
        if not math.isfinite(float(weight)) or float(weight) < 0:
            raise ValueError(f"{label} contains a non-finite or negative weight")
        out[name] = float(weight)
    if not math.isclose(sum(out.values()), 1.0, rel_tol=0.0, abs_tol=1e-8):
        raise ValueError(f"{label} must sum to 1")
    return out


def initial_state(champion_weights: dict[str, float] | None = None) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "phase": "champion",
        "champion": {"candidate_id": "production", "weights": _weights(champion_weights or {"价值因子": 1.0}, "champion weights")},
        "trial": None,
        "history": [],
        "last_trial_month": None,
        "last_action": "initialized",
    }


def advance(state: dict[str, Any], policy: dict[str, Any], *,
            report: dict[str, Any] | None = None,
            month_result: dict[str, Any] | None = None) -> tuple[dict[str, Any], str]:
    """Apply one eligible start report or one evidence-backed trial month.

    Month results must come from the candidate-specific paper trial evaluator;
    this module never interprets the generic research comparator as trial data.
    """
    if not isinstance(state, dict) or not isinstance(policy, dict):
        raise ValueError("state and policy must be JSON objects")
    current = json.loads(json.dumps(state, ensure_ascii=False))
    if policy.get("enabled") is not True:
        return current, "disabled"
    if current.get("schema_version") != 1 or current.get("phase") not in {
        "champion", "trial", "promotion_ready", "rollback_ready", "promoted"
    }:
        raise ValueError("unsupported or malformed lifecycle state")
    if not isinstance(current.get("champion"), dict) or not isinstance(current.get("champion", {}).get("weights"), dict):
        raise ValueError("lifecycle state is missing Champion weights")
    if not isinstance(current.get("history"), list):
        raise ValueError("lifecycle history must be a list")
    current.setdefault("last_trial_month", None)

    if current["phase"] in {"champion", "promoted"} and report and report.get("status") == "eligible_for_trial_pr" and report.get("eligible") is True:
        candidate_id = report.get("candidate_id")
        weights = _weights(report.get("proposed_weights"), "candidate weights")
        if not isinstance(candidate_id, str) or not candidate_id.strip():
            raise ValueError("eligible report needs candidate_id")
        if weights == current["champion"]["weights"]:
            return current, "blocked_identical_candidate"
        months_required = int(policy.get("试用转正需要月数", 3))
        bad_limit = int(policy.get("回滚触发连续差月数", 2))
        if months_required < 1 or bad_limit < 1:
            raise ValueError("trial and rollback month limits must be positive")
        current["trial"] = {
            "candidate_id": candidate_id, "weights": weights,
            "started": report.get("report_date"), "good_months": 0,
            "bad_months": 0, "months": [], "months_required": months_required,
            "bad_limit": bad_limit,
        }
        current["phase"] = "trial"
        current["last_action"] = "trial_started"
        current["history"].append({"action": "trial_started", "candidate_id": candidate_id,
                                   "report_date": report.get("report_date")})
        return current, "trial_started"

    if current["phase"] != "trial" or month_result is None:
        return current, "no_transition"
    if not isinstance(month_result, dict):
        raise ValueError("trial result must be a JSON object")
    trial = current["trial"]
    if not isinstance(trial, dict):
        raise ValueError("trial phase is missing its candidate state")
    if month_result.get("candidate_id") != trial.get("candidate_id"):
        raise ValueError("trial result candidate_id does not match active candidate")
    month = month_result.get("month")
    if not isinstance(month, str) or not re.fullmatch(r"\d{4}-\d{2}", month):
        raise ValueError("trial result month must use YYYY-MM")
    digest = month_result.get("evidence_sha256")
    if not isinstance(digest, str) or not _DIGEST.fullmatch(digest):
        raise ValueError("trial result requires a lowercase SHA-256 evidence hash")
    result = month_result.get("result")
    if not isinstance(result, str) or result not in {"pass", "bad"}:
        raise ValueError("trial result must be pass or bad")
    previous = current.get("last_trial_month")
    if previous and month <= previous:
        raise ValueError("trial months must be strictly increasing and cannot be replayed")

    trial["months"].append({"month": month, "result": result, "evidence_sha256": digest})
    current["last_trial_month"] = month
    if result == "pass":
        trial["good_months"] += 1
        trial["bad_months"] = 0
    else:
        trial["good_months"] = 0
        trial["bad_months"] += 1
    current["history"].append({"action": f"trial_month_{result}", "candidate_id": trial["candidate_id"],
                               "month": month, "evidence_sha256": digest})
    if trial["bad_months"] >= trial["bad_limit"]:
        current["phase"] = "rollback_ready"
        current["last_action"] = "rollback_ready"
        current["rollback_weights"] = current["champion"]["weights"]
        current["history"].append({"action": "rollback_ready", "candidate_id": trial["candidate_id"],
                                   "month": month})
        return current, "rollback_ready"
    if trial["good_months"] >= trial["months_required"]:
        current["phase"] = "promotion_ready"
        current["last_action"] = "promotion_ready"
        current["promotion"] = {"candidate_id": trial["candidate_id"], "weights": trial["weights"],
                                "months": [item["month"] for item in trial["months"]]}
        current["history"].append({"action": "promotion_ready", "candidate_id": trial["candidate_id"],
                                   "month": month})
        return current, "promotion_ready"
    current["last_action"] = f"trial_month_{result}"
    return current, current["last_action"]


def apply_promotion(state: dict[str, Any], *, version: str) -> dict[str, Any]:
    """Record a successful, separately controlled weights-file application."""
    if state.get("phase") != "promotion_ready" or not isinstance(state.get("promotion"), dict):
        raise ValueError("no promotion is ready")
    if not isinstance(version, str) or not version.strip():
        raise ValueError("applied weights version is required")
    next_state = json.loads(json.dumps(state, ensure_ascii=False))
    promotion = next_state["promotion"]
    next_state["champion"] = {"candidate_id": promotion["candidate_id"],
                              "weights": _weights(promotion["weights"], "promoted weights"),
                              "version": version}
    next_state["phase"] = "promoted"
    next_state["last_action"] = "promoted"
    next_state["history"].append({"action": "promoted", "candidate_id": promotion["candidate_id"],
                                  "version": version})
    next_state["trial"] = None
    next_state.pop("promotion", None)
    return next_state


def save_state(path: str | Path, state: dict[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(json.dumps(state, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(target)

def apply_rollback(state: dict[str, Any], *, version: str) -> dict[str, Any]:
    """Record the controlled restoration of the saved Champion weights."""
    if state.get("phase") != "rollback_ready" or "rollback_weights" not in state:
        raise ValueError("no rollback is ready")
    if not isinstance(version, str) or not version.strip():
        raise ValueError("restored weights version is required")
    next_state = json.loads(json.dumps(state, ensure_ascii=False))
    candidate_id = next_state.get("trial", {}).get("candidate_id")
    next_state["champion"] = {**next_state["champion"], "version": version}
    next_state["phase"] = "champion"
    next_state["last_action"] = "rolled_back"
    next_state["history"].append({"action": "rolled_back", "candidate_id": candidate_id,
                                  "version": version})
    next_state["trial"] = None
    next_state.pop("rollback_weights", None)
    return next_state

def load_month_result(path: str | Path, *, repository_root: str | Path) -> dict[str, Any] | None:
    """Load a monthly result only when its declared evidence file hashes exactly."""
    result_path = Path(path)
    if not result_path.is_file():
        return None
    result = json.loads(result_path.read_text(encoding="utf-8"))
    if not isinstance(result, dict):
        raise ValueError("trial result must be a JSON object")
    relative = result.get("evidence_path")
    if not isinstance(relative, str) or not relative:
        raise ValueError("trial result must identify its evidence_path")
    root = Path(repository_root).resolve()
    evidence = (root / relative).resolve()
    if root not in evidence.parents:
        raise ValueError("trial evidence must remain inside the repository")
    if not evidence.is_file():
        raise ValueError("trial evidence file is missing")
    actual = hashlib.sha256(evidence.read_bytes()).hexdigest()
    if result.get("evidence_sha256") != actual:
        raise ValueError("trial evidence SHA-256 does not match")
    return result
