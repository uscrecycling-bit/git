import pandas as pd

from aoe.task_schema import validate_task
from simons_evolution.error_learning import analyze_errors, build_error_tasks


def _frame(n=200):
    ix = pd.bdate_range("2020-01-01", periods=n)
    rows = []
    for i in range(n):
        stress = i % 2 == 0
        rows.append({
            "预测上涨20": 0.40 if stress else 0.90,
            "基准上涨20": 0.50,
            "预测大跌20": 0.45 if stress else 0.10,
            "预测波动20": 0.25 if stress else 0.12,
            "上涨20": 1.0,
            "收益20": 0.01,
            "industry_pit": "technology" if i % 3 else "healthcare",
            "size_bucket_pit": "large" if i % 4 else "small",
        })
    return pd.DataFrame(rows, index=ix)


def test_error_analysis_uses_only_matured_rows_and_finds_persistent_forecast_state():
    frame = _frame()
    frame.iloc[-21:, frame.columns.get_loc("上涨20")] = 0.0
    analysis = analyze_errors(frame)

    assert analysis["matured_n"] == len(frame) - 21
    assert analysis["dimensions_missing"] == []
    assert {"industry", "stock_characteristics"} <= set(analysis["dimensions_available"])
    candidate = next(item for item in analysis["hypotheses"]
                     if item["dimension"] == "forecast_market_state" and item["group"] == "stress_forecast")
    assert candidate["diagnostic"]["early_n"] >= 20
    assert candidate["diagnostic"]["late_n"] >= 20
    assert candidate["diagnostic"]["early_excess"] > 0
    assert candidate["diagnostic"]["late_excess"] > 0
    assert all(row["group"] != "correction_forecast" or row["n"] == 0
               for row in analysis["groups"])


def test_missing_industry_and_characteristics_are_reported_not_imputed():
    frame = _frame().drop(columns=["industry_pit", "size_bucket_pit"])
    analysis = analyze_errors(frame)

    assert analysis["dimensions_missing"] == ["industry", "stock_characteristics"]
    tasks = build_error_tasks(analysis)
    coverage = next(task for task in tasks if task["kind"] == "forecast_data_coverage")
    assert coverage["description"]["missing_dimensions"] == ["industry", "stock_characteristics"]
    assert coverage["budget"]["external_api_usd"] == 0
    assert coverage["preregistration_ref"] == "shared/待检验.md#see-成熟预测错误分层"
    assert validate_task(coverage) is coverage


def test_generated_hypothesis_task_is_stable_and_diagnostic_only():
    frame = _frame()
    analysis = analyze_errors(frame)
    tasks = build_error_tasks(analysis)
    task = next(task for task in tasks if task["kind"] == "forecast_error_hypothesis")

    changed = {**analysis["hypotheses"][0], "diagnostic": {
        "n": 999, "early_n": 300, "late_n": 699,
        "early_excess": 0.2, "late_excess": 0.3,
    }}
    second = build_error_tasks({**analysis, "hypotheses": [changed]})
    same_claim = next(item for item in second if item["kind"] == "forecast_error_hypothesis")

    assert task["task_id"] == same_claim["task_id"]
    assert task["budget"]["external_api_usd"] == 0
    assert task["description"]["diagnostic_only"] is True
    assert task["description"]["do_not_change_weights"] is True
    assert "block-aware" in " ".join(task["expected_artifacts"])


def test_unmatured_or_insufficient_predictions_do_not_create_tasks():
    analysis = analyze_errors(_frame(50))
    assert analysis["matured_n"] == 29
    assert analysis["hypotheses"] == []
    assert build_error_tasks(analysis) == []


def test_qualifying_error_hypothesis_uses_shared_aoe_queue_with_zero_budget():
    from simons_evolution.task_queue import queue_error_tasks

    class FakeQueue:
        def __init__(self):
            self.tasks = []

        def enqueue(self, task, registry, capabilities):
            self.tasks.append(task)
            return {"status": "queued_waiting_for_agent", "task_id": task["task_id"]}

    registry = {"agents": []}
    capabilities = {"agents": {}}
    fake = FakeQueue()
    analysis = analyze_errors(_frame().drop(columns=["industry_pit", "size_bucket_pit"]))
    result = queue_error_tasks(
        analysis,
        issue_queue=fake,
        agent_loader=lambda _root: (registry, capabilities),
    )

    assert len(result) == len(fake.tasks)
    assert any(task["kind"] == "forecast_error_hypothesis" for task in fake.tasks)
    assert any(task["kind"] == "forecast_data_coverage" for task in fake.tasks)
    assert all(task["budget"]["external_api_usd"] == 0 for task in fake.tasks)
