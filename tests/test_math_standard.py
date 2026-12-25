from datetime import date
from types import SimpleNamespace

import pytest

from research.math_standard import AUDIT, normalize


def test_branch_results_share_one_output_and_keep_the_caller_clock():
    hawkes = SimpleNamespace(
        status="ok", production_weight=0.0, baseline=0.4, probability=0.4,
        spectral_radius=0.2, failure_conditions=(),
    )
    out = normalize(hawkes, module_id="GB04", as_of="2026-12-24", today=date(2026, 12, 25))
    assert out["as_of"] == "2026-12-24"
    assert out["payload"]["probability"] == 0.4
    assert out["trading_valid"] is False and out["production_weight"] == 0.0
    assert out["schema_version"] == "sqrc.math.standard.v1"


def test_registry_presence_is_not_a_runtime_status():
    out = normalize({"status": "merged", "production_weight": 0.0}, module_id="G-MATH01", as_of="2026-12-24")
    assert out["status"] == "failed"
    assert any("运行枚举" in item for item in out["failure_conditions"])


def test_future_clock_nonzero_weight_and_non_finite_are_rejected():
    with pytest.raises(ValueError):
        normalize(SimpleNamespace(status="ok", production_weight=0.0), module_id="GB06", as_of="2026-12-26", today=date(2026, 12, 25))
    heavy = normalize(SimpleNamespace(status="ok", production_weight=1.0), module_id="GB04", as_of="2026-12-24")
    assert heavy["status"] == "failed" and heavy["production_weight"] == 0.0
    dirty = normalize(
        SimpleNamespace(status="ok", production_weight=0.0, evt_es=float("inf"), failure_conditions=("infinite",)),
        module_id="GB06", as_of="2026-12-24",
    )
    assert dirty["status"] == "non_finite"
    assert dirty["payload"]["evt_es"] is None
    assert "infinite" in dirty["failure_conditions"]


def test_audit_records_which_results_omit_as_of():
    by_branch = {item["branch"]: item for item in AUDIT}
    assert by_branch["grok-build/gb01-math-contract"]["result_has_as_of"] is True
    assert by_branch["grok-build/gb04-institutional-probability"]["result_has_as_of"] is False
    assert by_branch["grok-build/gb03-math-registry"]["status_kind"] == "presence"
    assert len(AUDIT) == 6
