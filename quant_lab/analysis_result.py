"""Shared sqrc.analysis_result.v1 envelope. Observation results never carry a probability."""
from __future__ import annotations

import hashlib
import json

SCHEMA = "sqrc.analysis_result.v1"
FIELDS = (
    "schema",
    "domain",
    "instrument_id",
    "signal_time",
    "snapshot_ids",
    "algorithm_id",
    "algorithm_version",
    "parameters_hash",
    "status",
    "direction",
    "score",
    "probability",
    "confidence",
    "evidence",
    "valid_until",
    "invalidation",
    "coverage",
    "missing",
    "vote_weight",
)


def parameters_hash(payload: dict) -> str:
    blob = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def build_analysis_result(
    *,
    domain: str,
    instrument_id: str | None,
    signal_time: str | None,
    snapshot_ids: list,
    algorithm_id: str,
    algorithm_version: str,
    parameters: dict,
    direction: str | None,
    evidence: list,
    coverage: dict,
    missing: list,
    invalidation: str,
) -> dict:
    result = {
        "schema": SCHEMA,
        "domain": domain,
        "instrument_id": instrument_id,
        "signal_time": signal_time,
        "snapshot_ids": list(snapshot_ids),
        "algorithm_id": algorithm_id,
        "algorithm_version": algorithm_version,
        "parameters_hash": parameters_hash(parameters),
        "status": "observation",
        "direction": direction,
        "score": None,
        "probability": None,
        "confidence": None,
        "evidence": evidence,
        "valid_until": None,
        "invalidation": invalidation,
        "coverage": coverage,
        "missing": missing,
        "vote_weight": 0,
    }
    missing_fields = [name for name in FIELDS if name not in result]
    if missing_fields:
        raise ValueError("analysis result missing " + ",".join(missing_fields))
    return result
