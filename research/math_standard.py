"""把各数学分支的结果收成同一种输出。

不复制 GB04、GB05、GB06 的公式。那些分支还没进 main，这里用它们实际的字段形状做适配。
注册表里的 merged / not_merged 表示代码在不在，不是运行状态。
权重固定为 0。交易有效永远为假。不做历史回测。
"""
from __future__ import annotations

import math
from datetime import date

PRODUCTION_WEIGHT = 0.0
SCHEMA_VERSION = "sqrc.math.standard.v1"
STATUSES = ("ok", "missing_input", "non_finite", "degenerate", "not_merged", "failed")
# 2026-12-25 对照未合并分支的结果字段。commit 是各分支上功能提交，不是 main。
AUDIT = (
    {"branch": "grok-build/gb01-math-contract", "commit": "efe765e56",
     "shape": "MathEnvelope", "result_has_as_of": True, "status_kind": "runtime"},
    {"branch": "grok-build/gb03-math-registry", "commit": "1f4168d27",
     "shape": "registry", "result_has_as_of": False, "status_kind": "presence"},
    {"branch": "grok-build/gb04-institutional-probability", "commit": "4e9910fa1",
     "shape": "InstitutionalProbability", "result_has_as_of": False, "status_kind": "runtime"},
    {"branch": "grok-build/gb05-cmi-transport", "commit": "94f19c9b8",
     "shape": "InformationTransport", "result_has_as_of": False, "status_kind": "runtime"},
    {"branch": "grok-build/gb06-extreme-regime", "commit": "1d3a45c8d",
     "shape": "ExtremeRegime", "result_has_as_of": False, "status_kind": "runtime"},
    {"branch": "grok-build/gb07-research-gate", "commit": "7a8733211",
     "shape": "quality-dict", "result_has_as_of": False, "status_kind": "runtime"},
)


def _get(result, name, default=None):
    if isinstance(result, dict):
        return result.get(name, default)
    return getattr(result, name, default)


def _finite(value):
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, dict):
        return all(_finite(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return all(_finite(item) for item in value)
    return True


def _clean(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    return value


def normalize(result, *, module_id: str, as_of: str | None, today: date | None = None) -> dict:
    if as_of:
        stamp = date.fromisoformat(as_of)
        if today is not None and stamp > today:
            raise ValueError("数据时点晚于允许日期")
    status = _get(result, "status")
    problems = []
    if status not in STATUSES:
        problems.append(f"状态不在运行枚举里：{status}")
        status = "failed"
    weight = _get(result, "production_weight", 0.0)
    if weight != 0.0:
        problems.append("权重不是 0")
        status = "failed"
    payload = _get(result, "payload")
    if payload is None:
        payload = {}
        for name in (
            "baseline", "probability", "spectral_radius", "cmi", "mutual_information",
            "wasserstein_1", "evt_var", "evt_es", "xi", "empirical_lambda_u",
        ):
            if _get(result, name, None) is not None or hasattr(result, name):
                value = _get(result, name, None)
                if value is not None:
                    payload[name] = value
    if not _finite(payload):
        payload = _clean(payload)
        if status == "ok":
            status = "non_finite"
        problems.append("结果里有非有限数")
    failures = tuple(_get(result, "failure_conditions", ()) or ())
    return {
        "schema_version": SCHEMA_VERSION,
        "module_id": module_id,
        "as_of": as_of,
        "status": status,
        "production_weight": PRODUCTION_WEIGHT,
        "calibration_status": "UNCALIBRATED",
        "payload": payload,
        "failure_conditions": tuple(problems) + tuple(failures),
        "trading_valid": False,
        "historical_backtest": False,
    }
