"""Versioned application of approved score weights; never changes trading rules."""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

IMPLEMENTED_FACTORS = {"价值因子"}


def validate_weights(weights: Any, *, approved_factors: list[str]) -> dict[str, float]:
    if not isinstance(weights, dict) or not weights:
        raise ValueError("weights must be a nonempty object")
    if not isinstance(approved_factors, list) or any(not isinstance(x, str) for x in approved_factors):
        raise ValueError("approved factor list is invalid")
    if set(weights) - set(approved_factors):
        raise ValueError("weights include a factor outside the approved registry")
    if set(weights) - IMPLEMENTED_FACTORS:
        raise ValueError("weights include a factor not implemented by SQM scoring")
    clean = {}
    for name, value in weights.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"invalid weight for {name}")
        if not 0 <= float(value) <= 1:
            raise ValueError(f"weight for {name} must be in [0, 1]")
        clean[name] = float(value)
    if not math.isclose(sum(clean.values()), 1.0, rel_tol=0.0, abs_tol=1e-8):
        raise ValueError("weights must sum to 1")
    return clean


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def _version_number(version: str) -> int:
    try:
        return int(version.removeprefix("v"))
    except ValueError:
        return 0


def apply_pending_transition(*, state_path: Path, policy_path: Path, weights_path: Path,
                             registry_path: Path, history_dir: Path) -> str:
    """Apply only a state-machine promotion/rollback explicitly marked ready."""
    if not state_path.is_file():
        return "no_state"
    policy = _read(policy_path)
    if policy.get("enabled") is not True:
        return "disabled"
    state = _read(state_path)
    phase = state.get("phase")
    if phase not in {"promotion_ready", "rollback_ready"}:
        return "no_transition"
    if not weights_path.is_file() or not registry_path.is_file():
        raise ValueError("production weight file and version registry are required")
    current = validate_weights(_read(weights_path), approved_factors=policy.get("当前可晋级因子", []))
    registry = _read(registry_path)
    versions = registry.get("versions")
    current_version = registry.get("current_version")
    if not isinstance(versions, list) or not isinstance(current_version, str):
        raise ValueError("weight registry is malformed")
    registered = next((row for row in versions if row.get("version") == current_version), None)
    if not registered or registered.get("weights") != current:
        raise ValueError("current weights do not match the registered Champion version")

    if phase == "promotion_ready":
        promotion = state.get("promotion")
        if not isinstance(promotion, dict):
            raise ValueError("promotion_ready state has no promotion payload")
        candidate_id = promotion.get("candidate_id")
        target = validate_weights(promotion.get("weights"), approved_factors=policy.get("当前可晋级因子", []))
        action = "promoted"
    else:
        candidate_id = state.get("trial", {}).get("candidate_id")
        target = validate_weights(state.get("rollback_weights"), approved_factors=policy.get("当前可晋级因子", []))
        action = "rolled_back"
    max_change = float(policy.get("单次权重最大变化", 0.5))
    if any(abs(target.get(k, 0.0) - current.get(k, 0.0)) > max_change + 1e-12
           for k in set(target) | set(current)):
        raise ValueError("weight transition exceeds the configured per-factor change limit")

    if target == current and phase == "promotion_ready":
        raise ValueError("promotion weights are identical to the current Champion")
    if target == current:
        version = current_version
    else:
        number = max((_version_number(str(row.get("version", ""))) for row in versions), default=0) + 1
        version = f"v{number:04d}"
        item = {"version": version, "weights": target, "action": action,
                "candidate_id": candidate_id, "previous_version": current_version,
                "created_at": datetime.now(timezone.utc).isoformat()}
        history_dir.mkdir(parents=True, exist_ok=True)
        history_path = history_dir / f"{version}.json"
        if history_path.exists():
            raise ValueError(f"immutable history version already exists: {version}")
        _atomic_json(history_path, item)
        _atomic_json(weights_path, target)
        registry["versions"].append(item)
        registry["current_version"] = version
        _atomic_json(registry_path, registry)

    if phase == "promotion_ready":
        state["champion"] = {"candidate_id": candidate_id, "weights": target, "version": version}
        state["phase"] = "promoted"
        state["last_action"] = "promoted"
        state.setdefault("history", []).append({"action": "promoted", "candidate_id": candidate_id,
                                                "version": version})
        state["trial"] = None
        state.pop("promotion", None)
    else:
        state["champion"] = {**state["champion"], "weights": target, "version": version}
        state["phase"] = "champion"
        state["last_action"] = "rolled_back"
        state.setdefault("history", []).append({"action": "rolled_back", "candidate_id": candidate_id,
                                                "version": version})
        state["trial"] = None
        state.pop("rollback_weights", None)
    _atomic_json(state_path, state)
    return action
