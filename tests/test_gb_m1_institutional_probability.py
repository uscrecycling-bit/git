from datetime import date

import pytest

from research.g_math01_institutional_flow import BivariateHawkesParams, OrderFlowEvent
from research.gb_m1_institutional_probability import PRODUCTION_WEIGHT, evaluate

TODAY = date(2026, 12, 25)


def _buys(n=8):
    return [OrderFlowEvent(float(i), 1, 100.0) for i in range(n)]


def test_zero_option_flow_returns_the_bayesian_baseline():
    result = evaluate(_buys(), option_imbalance=0.0, as_of="2026-12-25", today=TODAY)
    assert result.status == "ok"
    assert result.probability == pytest.approx(result.baseline)
    assert result.production_weight == PRODUCTION_WEIGHT == 0.0
    assert result.calibration_status == "UNCALIBRATED"


def test_opposite_option_flow_withholds_the_probability():
    result = evaluate(_buys(), option_imbalance=-0.8, as_of="2026-12-25", today=TODAY)
    assert result.status == "degenerate"
    assert result.probability is None
    assert result.baseline is not None
    assert "option_flow_disagrees_with_tape" in result.failure_conditions


def test_supercritical_hawkes_and_bad_inputs_do_not_invent_a_probability():
    hot = BivariateHawkesParams(
        mu=(0.2, 0.2), alpha=((1.2, 0.0), (0.0, 1.2)), beta=((1.0, 1.0), (1.0, 1.0)),
    )
    blown = evaluate(_buys(), option_imbalance=0.2, as_of="2026-12-25", today=TODAY, hawkes_params=hot)
    assert blown.status == "degenerate" and blown.probability is None
    assert evaluate([], option_imbalance=0.2, as_of="2026-12-25", today=TODAY).status == "missing_input"
    assert evaluate(_buys(), option_imbalance=None, as_of="2026-12-25", today=TODAY).status == "missing_input"
    assert evaluate(_buys(), option_imbalance=float("nan"), as_of="2026-12-25", today=TODAY).status == "non_finite"
    backwards = [OrderFlowEvent(2.0, 1, 100.0), OrderFlowEvent(1.0, 1, 100.0)]
    assert evaluate(backwards, option_imbalance=0.2, as_of="2026-12-25", today=TODAY).status == "failed"
    with pytest.raises(ValueError):
        evaluate(_buys(), option_imbalance=0.0, as_of="2026-12-26", today=TODAY)
