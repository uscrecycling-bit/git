from datetime import date
from types import SimpleNamespace

import pytest

from research.math_research_gate import auto_test, quality, register, run_backtest, scorecard


def test_quality_rejects_a_nonzero_weight_and_a_hidden_infinity():
    good = SimpleNamespace(status="ok", production_weight=0.0, payload={"score": 0.2})
    assert quality(good)["通过"] is True
    heavy = SimpleNamespace(status="ok", production_weight=1.0, payload={})
    assert quality(heavy)["通过"] is False
    broken = SimpleNamespace(status="ok", production_weight=0.0, payload={"score": float("inf")})
    assert "非有限数" in "".join(quality(broken)["问题"])


def test_register_queues_a_hypothesis_and_leaves_the_forward_score_blank(tmp_path):
    result = SimpleNamespace(status="not_merged", production_weight=0.0, payload={})
    first = register("GB07", "只登记，不回测", tmp_path, result, as_of="2026-12-25")
    second = register("GB07", "重复不再加", tmp_path, result, as_of="2026-12-25")
    assert first["登记"] is True and second["登记"] is False
    text = (tmp_path / "hypotheses.csv").read_text(encoding="utf-8")
    assert "待检验" in text and "收益" not in text
    rows = scorecard(tmp_path)
    assert rows and all(row["前瞻成绩"] == "" for row in rows)
    assert "历史回测" in rows[0]["说明"]
    with pytest.raises(PermissionError):
        run_backtest()
    with pytest.raises(ValueError):
        register("GB07B", "写上收益二字", tmp_path, result, as_of="2026-12-25")


def test_auto_test_uses_synthetic_samples_only():
    report = auto_test(as_of="2026-12-25", today=date(2026, 12, 25))
    assert report["通过"] == report["检查"] == 3
    assert report["历史回测"] is False and report["production_weight"] == 0.0
    with pytest.raises(ValueError):
        auto_test(as_of="2026-12-26", today=date(2026, 12, 25))
