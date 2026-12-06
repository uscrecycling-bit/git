import json

import pandas as pd
import pytest

from quant_lab.unified_model.scoring import load_weights, score_candidates


def test_default_weight_preserves_existing_official_scores(tmp_path):
    policy = tmp_path / "auto_upgrade.json"
    policy.write_text(json.dumps({"当前可晋级因子": ["价值因子"]}), encoding="utf-8")
    missing = tmp_path / "weights.json"
    assert load_weights(missing, policy) == {"价值因子": 1.0}
    out = score_candidates(pd.Index(["AAA", "BBB"]), {"AAA"}, weights={"价值因子": 1.0})
    assert out.tolist() == [100.0, 0.0]


def test_scores_apply_only_the_supported_approved_factor(tmp_path):
    policy = tmp_path / "auto_upgrade.json"
    policy.write_text(json.dumps({"当前可晋级因子": ["价值因子"]}), encoding="utf-8")
    out = score_candidates(pd.Index(["AAA", "BBB"]), {"AAA"}, weights={"价值因子": 1.0}, policy_path=policy)
    assert out.tolist() == [100.0, 0.0]


@pytest.mark.parametrize("weights", [
    {"动量": 1.0},
    {"价值因子": 0.5},
    {"价值因子": 1.1},
    {"价值因子": True},
])
def test_invalid_or_unimplemented_weight_compositions_fail_closed(tmp_path, weights):
    path = tmp_path / "weights.json"
    policy = tmp_path / "auto_upgrade.json"
    path.write_text(json.dumps(weights), encoding="utf-8")
    policy.write_text(json.dumps({"当前可晋级因子": ["价值因子", "动量"]}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_weights(path, policy)


def test_corrupt_weight_file_falls_back(tmp_path, monkeypatch):
    import pandas as pd
    import pytest

    from quant_lab.unified_model import scoring

    bad = tmp_path / "weights.json"
    bad.write_text('{"价值因子": 0.3}', encoding="utf-8")  # 不等于 1
    monkeypatch.setattr(scoring, "ROOT", tmp_path)
    (tmp_path / "data" / "simons").mkdir(parents=True)
    (tmp_path / "data" / "simons" / "weights.json").write_text('{"价值因子": 0.3}', encoding="utf-8")
    with pytest.warns(UserWarning):
        s = scoring.score_candidates(pd.Index(["A", "B"]), {"A"})
    assert s["A"] == 100.0 and s["B"] == 0.0
