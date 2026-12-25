"""G-MATH 五个模块共用的结果信封。不重写各模块的公式。

PRODUCTION_WEIGHT 固定为 0。缺数据、非有限数、未合并的模块都明确标状态，不补造数字。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date

PRODUCTION_WEIGHT = 0.0
CALIBRATION_STATUS = "UNCALIBRATED"
SCHEMA_VERSION = "sqrc.math.envelope.v1"
STATUSES = ("ok", "missing_input", "non_finite", "degenerate", "not_merged", "failed")


@dataclass(frozen=True)
class MathEnvelope:
    schema_version: str
    module_id: str
    algorithm_id: str
    module_version: str
    as_of: str | None
    status: str
    production_weight: float
    calibration_status: str
    payload: dict
    failure_conditions: tuple[str, ...]
    detail: str


def _clean(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    return value


def _has_non_finite(value) -> bool:
    if isinstance(value, float):
        return not math.isfinite(value)
    if isinstance(value, dict):
        return any(_has_non_finite(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_has_non_finite(item) for item in value)
    return False


def envelope(
    *,
    module_id: str,
    algorithm_id: str,
    module_version: str,
    as_of: str | None,
    status: str,
    payload: dict | None = None,
    failure_conditions: tuple[str, ...] = (),
    detail: str = "",
    today: date | None = None,
) -> MathEnvelope:
    if status not in STATUSES:
        raise ValueError(f"未知状态：{status}")
    if as_of:
        stamp = date.fromisoformat(as_of)
        if today is not None and stamp > today:
            raise ValueError("数据时点晚于允许日期")
    body = dict(payload or {})
    actual = "non_finite" if status == "ok" and _has_non_finite(body) else status
    if actual == "non_finite":
        body = _clean(body)
    return MathEnvelope(
        schema_version=SCHEMA_VERSION,
        module_id=module_id,
        algorithm_id=algorithm_id,
        module_version=module_version,
        as_of=as_of,
        status=actual,
        production_weight=PRODUCTION_WEIGHT,
        calibration_status=CALIBRATION_STATUS,
        payload=body,
        failure_conditions=failure_conditions,
        detail=detail,
    )
