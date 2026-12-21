from quant_lab.large_trade_replay import run_synthetic_evaluation


def test_replay_validation_beats_tick_rule_baseline_without_lookahead():
    report = run_synthetic_evaluation()
    assert report["secrets_read"] is False
    assert report["orders"] is False and report["discord"] is False
    assert report["no_sqm_weight_change"] is True
    for cohort in ("discovery", "validation"):
        detector = report[cohort]["detector"]
        assert detector["recall"] == 1
        assert detector["false_direction"] == 0
        assert detector["false_positive"] == 0
    comparison = report["detector_vs_baseline"]
    assert comparison["baseline_false_direction"] > comparison["detector_false_direction"]
    assert report["validation"]["detector"]["recall"] >= report["validation"]["baseline"]["recall"]
    assert report["no_lookahead_quote"] is True
    assert report["no_lookahead_percentile"] is True
    assert report["option_bias_claimed"] is False
    assert report["option_structure_hint"] == "possible_combo_or_hedge"
    assert any(item["case"] == "coincidental_adjacent_prints" for item in report["known_failure_cases"])
    assert report["coverage"]["institutional_flow_claim"] is False
