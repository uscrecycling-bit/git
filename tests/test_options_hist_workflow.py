from pathlib import Path


WORKFLOW = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "options-hist.yml"


def test_options_history_finishes_within_job_budget_and_commits_partial_progress():
    text = WORKFLOW.read_text(encoding="utf-8")
    assert "timeout-minutes: 210" in text
    assert 'OPTIONS_BUDGET_MIN: "180"' in text
    assert "- name: 提交\n        if: always()" in text


def test_full_option_scan_isolated_from_incremental_history_job():
    text = WORKFLOW.read_text(encoding="utf-8")
    assert "  full:\n    needs: hist" in text
    assert "timeout-minutes: 130" in text
    assert "timeout 120m python scripts/options_full.py" in text


def test_options_history_has_no_competing_six_hour_or_workflow_run_trigger():
    text = WORKFLOW.read_text(encoding="utf-8")
    assert 'cron: "17 */6 * * *"' not in text
    assert "workflow_run:" not in text
