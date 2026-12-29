import importlib.util
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("guard", ROOT / "scripts/option_sides_guard.py")
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)


def et(text: str) -> datetime:
    return datetime.fromisoformat(text).replace(tzinfo=ET)


def run(**kwargs):
    base = {
        "id": 1,
        "status": "completed",
        "conclusion": "success",
        "created_at": "2026-12-29T13:03:04Z",
        "updated_at": "2026-12-29T13:10:00Z",
        "html_url": "https://github.com/uscrecycling-bit/git/actions/runs/1",
    }
    base.update(kwargs)
    return base


def test_running_does_not_dispatch():
    now = et("2026-12-29T09:30:00")
    decision = guard.decide(now, [run(status="in_progress", conclusion=None)])
    assert decision["action"] == "skip"
    assert decision["reason"] == "already_running"


def test_queued_or_waiting_counts_as_running():
    now = et("2026-12-29T08:30:00")
    for status in ("queued", "waiting"):
        decision = guard.decide(now, [run(status=status, conclusion=None)])
        assert decision["action"] == "skip"
        assert decision["reason"] == "already_running"


def test_none_running_dispatches():
    now = et("2026-12-29T08:30:00")
    decision = guard.decide(now, [])
    assert decision["action"] == "dispatch"
    assert decision["window"] == "preopen"

    now2 = et("2026-12-29T10:00:00")
    stopped = run(status="completed", conclusion="failure", updated_at="2026-12-29T14:50:00Z")
    decision2 = guard.decide(now2, [stopped])
    assert decision2["action"] == "dispatch"
    assert decision2["window"] == "intraday"
    assert decision2["previous"]["conclusion"] == "failure"


def test_outside_window_exits():
    now = et("2026-12-29T08:10:00")
    decision = guard.decide(now, [], event="schedule")
    assert decision["action"] == "exit"
    assert decision["reason"] == "outside_window"

    late = guard.decide(et("2026-12-29T16:20:00"), [], event="schedule")
    assert late["action"] == "exit"
    assert late["reason"] == "outside_window"


def test_holiday_and_weekend_exit():
    christmas = guard.decide(et("2026-12-25T10:00:00"), [])
    assert christmas["action"] == "exit"
    assert christmas["reason"] == "holiday_or_weekend"

    saturday = guard.decide(et("2026-12-26T10:00:00"), [])
    assert saturday["action"] == "exit"
    assert saturday["reason"] == "holiday_or_weekend"


def test_finished_after_close_does_not_restart():
    now = et("2026-12-29T16:10:00")
    done = run(
        status="completed",
        conclusion="success",
        created_at="2026-12-29T13:03:04Z",
        updated_at="2026-12-29T21:05:00Z",  # 16:05 ET
    )
    decision = guard.decide(now, [done])
    assert decision["action"] == "skip"
    assert decision["reason"] == "finished_after_close"


def test_success_before_close_still_restarts_if_stopped():
    now = et("2026-12-29T14:00:00")
    done = run(
        status="completed",
        conclusion="success",
        updated_at="2026-12-29T17:00:00Z",  # 12:00 ET
    )
    decision = guard.decide(now, [done])
    assert decision["action"] == "dispatch"


def test_dispatch_bypasses_clock_window_on_trading_day():
    decision = guard.decide(et("2026-12-29T07:00:00"), [], event="workflow_dispatch")
    assert decision["action"] == "dispatch"


def test_messages_are_short_chinese_and_include_url():
    prev = run(conclusion="cancelled", html_url="https://github.com/uscrecycling-bit/git/actions/runs/9")
    new = run(id=10, status="in_progress", html_url="https://github.com/uscrecycling-bit/git/actions/runs/10")
    pre = guard.build_message(
        {"window": "preopen", "previous": None},
        repo="uscrecycling-bit/git",
        confirmed=True,
        new_run=new,
    )
    intra = guard.build_message(
        {"window": "intraday", "previous": prev},
        repo="uscrecycling-bit/git",
        confirmed=True,
        new_run=new,
    )
    assert "已启动并确认" in pre and new["html_url"] in pre
    assert "盘中停了" in intra and "cancelled" in intra and prev["html_url"] in intra
    assert "不构成投资建议" not in pre


def test_dry_run_main_does_not_need_token(monkeypatch, capsys):
    monkeypatch.setenv("DRY_RUN", "1")
    monkeypatch.setenv("GITHUB_EVENT_NAME", "schedule")
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("GH_TOKEN", raising=False)
    code = guard.main(now=et("2026-12-29T08:30:00"), runs=[])
    assert code == 0
    out = capsys.readouterr().out
    assert "dispatch" in out
    assert "DRY_RUN=1" in out


def test_main_skips_when_running(monkeypatch):
    monkeypatch.delenv("DRY_RUN", raising=False)
    called = {"dispatch": 0}

    def boom(*_a, **_k):
        called["dispatch"] += 1
        raise AssertionError("should not dispatch")

    monkeypatch.setattr(guard, "dispatch_recorder", boom)
    code = guard.main(
        now=et("2026-12-29T09:40:00"),
        runs=[run(status="in_progress", conclusion=None)],
    )
    assert code == 0
    assert called["dispatch"] == 0


def test_missing_discord_secret_fails_loudly(monkeypatch, tmp_path):
    monkeypatch.delenv("DRY_RUN", raising=False)
    monkeypatch.setenv("GITHUB_TOKEN", "token")
    monkeypatch.delenv("DISCORD_WEBHOOK_URL", raising=False)
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    try:
        guard.main(now=et("2026-12-29T08:30:00"), runs=[])
        raise AssertionError("expected SystemExit")
    except SystemExit as exc:
        assert exc.code == 2
    text = summary.read_text(encoding="utf-8")
    assert "DISCORD_WEBHOOK_URL" in text
    assert "1578609842476552385" in text
