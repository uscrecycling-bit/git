from datetime import date

import pytest

from research.math_contract import envelope
from research.math_gateway import (
    call_absent, call_cmi, call_evt, call_univariate_hawkes,
)

TODAY = date(2026, 12, 25)


def test_envelope_rejects_a_future_date_and_a_nonzero_weight_is_impossible():
    with pytest.raises(ValueError):
        envelope(module_id="G-MATH01", algorithm_id="hawkes", module_version="0",
                 as_of="2026-12-26", status="ok", today=TODAY)
    result = envelope(module_id="G-MATH01", algorithm_id="hawkes", module_version="0",
                      as_of="2026-12-25", status="ok", payload={"score": float("nan")}, today=TODAY)
    assert result.status == "non_finite" and result.payload["score"] is None
    assert result.production_weight == 0.0
    missing = envelope(module_id="G-MATH02", algorithm_id="bsm", module_version="0",
                       as_of=None, status="not_merged", detail="不在 main")
    assert missing.payload == {} and missing.status == "not_merged"


def test_hawkes_envelope_uses_the_merged_module_and_refuses_bad_time():
    quiet = call_univariate_hawkes(
        [0, 1, 2, 3, 4], [100, 100, 100, 100, 100], 0.5, 0.2, 1.0, as_of="2026-12-25", today=TODAY)
    assert quiet.status == "ok" and quiet.production_weight == 0.0
    assert quiet.module_version == "1.0.0-research"
    assert quiet.payload["is_stationary"] is True
    hot = call_univariate_hawkes(
        [0, 1, 2, 3, 4], [100, 100, 100, 100, 100], 0.5, 2.0, 1.0, as_of="2026-12-25", today=TODAY)
    assert hot.status == "degenerate" and hot.payload["is_stationary"] is False
    assert "supercritical_branching_ratio_ge_1" in hot.failure_conditions
    assert call_univariate_hawkes([], [], 0.5, 0.2, 1.0, as_of="2026-12-25", today=TODAY).status == "missing_input"
    backwards = call_univariate_hawkes([2, 1], [100, 100], 0.5, 0.2, 1.0, as_of="2026-12-25", today=TODAY)
    assert backwards.status == "failed" and backwards.payload == {}


def test_evt_and_cmi_keep_non_finite_results_out_of_the_payload():
    short = call_evt([0.01, 0.02, 0.01], as_of="2026-12-25", today=TODAY)
    assert short.status == "degenerate" and short.payload["var"] is None
    broken = call_evt([0.01, float("inf")], as_of="2026-12-25", today=TODAY)
    assert broken.status == "failed" and "var" not in broken.payload
    thin = call_cmi([1, 2, 3], [1, 2, 3], as_of="2026-12-25", today=TODAY)
    assert thin.status == "degenerate" and thin.payload["module_status"] == "INSUFFICIENT_SAMPLES"
    assert call_cmi([], [1.0], as_of="2026-12-25", today=TODAY).status == "missing_input"


def test_unmerged_modules_are_not_imported():
    for module_id in ("G-MATH02", "G-MATH05"):
        result = call_absent(module_id, as_of="2026-12-25", today=TODAY)
        assert result.status == "not_merged" and result.payload == {}
        assert result.production_weight == 0.0
    with pytest.raises(ValueError):
        call_evt([0.01, 0.02, 0.03, 0.04], as_of="2026-12-26", today=TODAY)
