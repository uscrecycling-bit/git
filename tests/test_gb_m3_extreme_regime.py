from datetime import date

import numpy as np
import pytest

from research.gb_m3_extreme_regime import evaluate

TODAY = date(2026, 12, 25)


def _gpd(n, xi, beta, seed):
    rng = np.random.default_rng(seed)
    u = rng.uniform(1e-12, 1.0 - 1e-12, size=n)
    return (beta / xi) * (np.power(1.0 - u, -xi) - 1.0)


def test_infinite_mean_tail_withholds_es_and_warns():
    losses = _gpd(400, xi=1.3, beta=0.5, seed=3)
    result = evaluate(losses, as_of="2026-12-25", today=TODAY)
    assert result.early_warning is True
    assert result.evt_es is None
    assert result.gaussian_var is not None and math_finite(result.gaussian_var)
    assert result.production_weight == 0.0
    assert "xi_ge_1_es_not_finite" in result.failure_conditions


def test_short_or_broken_samples_do_not_invent_a_warning():
    short = evaluate([0.01] * 8, as_of="2026-12-25", today=TODAY)
    assert short.status == "degenerate" and short.early_warning is False and short.evt_var is None
    assert evaluate(None, as_of="2026-12-25", today=TODAY).status == "missing_input"
    broken = evaluate([0.01, float("inf"), 0.02], as_of="2026-12-25", today=TODAY)
    assert broken.status == "non_finite" and broken.evt_var is None
    with pytest.raises(ValueError):
        evaluate(_gpd(30, 0.2, 0.1, 1), as_of="2026-12-26", today=TODAY)


def test_upper_tail_coexceedance_beats_the_gaussian_copula_baseline():
    left = np.arange(80, dtype=float)
    right = left.copy()
    right[:70] = right[:70][::-1]
    losses = np.linspace(0.01, 0.03, 80)
    result = evaluate(losses, paired=(left, right), as_of="2026-12-25", today=TODAY)
    assert result.gaussian_lambda_u == 0.0
    assert result.empirical_lambda_u == 1.0
    assert result.early_warning is True
    assert "empirical_tail_exceeds_gaussian_copula" in result.failure_conditions


def math_finite(value):
    return value == value and value not in (float("inf"), float("-inf"))
