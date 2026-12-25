import sys
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from research.gb_m2_information_transport import evaluate

TODAY = date(2026, 12, 25)
ROOT_NAME = "research.g_math05_optimal_transport"


def test_unmerged_transport_does_not_invent_a_distance():
    rng = np.random.default_rng(0)
    x = rng.normal(size=40)
    y = x + 0.1
    result = evaluate(x, y, as_of="2026-12-25", today=TODAY)
    assert result.status == "not_merged"
    assert result.wasserstein_1 is None
    assert result.cmi is not None and result.cmi > 0.0
    assert result.production_weight == 0.0
    assert "g_math05_not_merged" in result.failure_conditions
    source = (Path(__file__).resolve().parents[1] / "research" / "gb_m2_information_transport.py").read_text(encoding="utf-8")
    assert "def sinkhorn" not in source and "def wasserstein_1d_exact" not in source


def test_a_present_transport_module_is_used_and_bad_samples_stay_empty(monkeypatch):
    monkeypatch.setitem(sys.modules, ROOT_NAME, SimpleNamespace(wasserstein_1d_exact=lambda a, b: SimpleNamespace(w1=0.25)))
    x = np.linspace(-1.0, 1.0, 30)
    result = evaluate(x, x, as_of="2026-12-25", today=TODAY)
    assert result.status == "ok" and result.wasserstein_1 == 0.25
    short = evaluate([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], as_of="2026-12-25", today=TODAY)
    assert short.status == "degenerate" and short.wasserstein_1 is None
    broken = evaluate([1.0, float("nan")], [1.0, 2.0], as_of="2026-12-25", today=TODAY)
    assert broken.status == "non_finite" and broken.cmi is None
    with pytest.raises(ValueError):
        evaluate(x, x, as_of="2026-12-26", today=TODAY)
