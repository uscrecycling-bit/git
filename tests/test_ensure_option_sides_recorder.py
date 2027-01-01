import importlib.util
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "ensure_recorder", ROOT / "scripts/ensure_option_sides_recorder.py"
)
rec = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(rec)
WORKFLOW = (ROOT / ".github/workflows/alpaca-live-auto.yml").read_text(encoding="utf-8")
REPO = "uscrecycling-bit/git"


def et(text: str) -> datetime:
    return datetime.fromisoformat(text).replace(tzinfo=ET)


class FakeHttp:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def __call__(self, method, path, token, body=None, timeout=30):
        self.calls.append((method, path, body))
        if not self.replies:
            raise AssertionError(f"unexpected {method} {path}")
        item = self.replies.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def test_new_year_holiday_and_weekend_are_closed():
    assert rec.session_open(et("2027-01-01T10:00:00")) is False
    assert rec.session_open(et("2027-01-02T10:00:00")) is False
    assert rec.session_open(et("2026-12-31T10:00:00")) is True


def test_holiday_does_not_call_github():
    http = FakeHttp([])
    reason = rec.ensure_recorder(
        repo=REPO, token="t", now=et("2027-01-01T10:00:00"), http=http, sleeper=lambda s: None
    )
    assert reason == "non_trading_day"
    assert http.calls == []


def test_disabled_workflow_is_noop_and_does_not_dispatch():
    http = FakeHttp([(200, {"state": "disabled_manually"})])
    reason = rec.ensure_recorder(
        repo=REPO, token="t", now=et("2026-12-31T10:00:00"), http=http, sleeper=lambda s: None
    )
    assert reason == "workflow_disabled"
    assert [c[0] for c in http.calls] == ["GET"]
    assert all("/dispatches" not in c[1] for c in http.calls)


def test_enabled_and_idle_dispatches():
    http = FakeHttp([
        (200, {"state": "active"}),
        (200, {"workflow_runs": [{"status": "completed"}]}),
        (204, None),
    ])
    reason = rec.ensure_recorder(
        repo=REPO, token="t", now=et("2026-12-31T10:00:00"), http=http, sleeper=lambda s: None
    )
    assert reason == "dispatched"
    assert http.calls[-1][0] == "POST"
    assert http.calls[-1][1].endswith("/dispatches")


def test_already_running_does_not_dispatch():
    http = FakeHttp([
        (200, {"state": "active"}),
        (200, {"workflow_runs": [{"status": "in_progress"}]}),
    ])
    reason = rec.ensure_recorder(
        repo=REPO, token="t", now=et("2026-12-31T10:00:00"), http=http, sleeper=lambda s: None
    )
    assert reason == "already_running"
    assert all(c[0] != "POST" for c in http.calls)


def test_dispatch_422_disabled_is_noop():
    http = FakeHttp([
        (200, {"state": "active"}),
        (200, {"workflow_runs": []}),
        (422, {"message": "Cannot trigger a 'workflow_dispatch' on a disabled workflow"}),
    ])
    reason = rec.ensure_recorder(
        repo=REPO, token="t", now=et("2026-12-31T10:00:00"), http=http, sleeper=lambda s: None
    )
    assert reason == "workflow_disabled"


def test_transient_api_errors_retry_then_do_not_raise():
    sleeps = []
    http = FakeHttp([(503, {"message": "unavailable"})] * rec.ATTEMPTS)
    reason = rec.ensure_recorder(
        repo=REPO,
        token="t",
        now=et("2026-12-31T10:00:00"),
        http=http,
        sleeper=sleeps.append,
    )
    assert reason == "api_unavailable"
    assert len(http.calls) == rec.ATTEMPTS
    assert sleeps == [1, 2, 4]


def test_main_always_exits_zero_on_api_failure(monkeypatch, capsys):
    monkeypatch.setenv("GITHUB_REPOSITORY", REPO)
    monkeypatch.setenv("GH_TOKEN", "t")
    monkeypatch.setenv("RECORDER_NOW", "2026-12-31T10:00:00")
    monkeypatch.setattr(rec, "github_request", lambda *a, **k: (0, {"message": "URLError"}))
    monkeypatch.setattr(rec.time, "sleep", lambda s: None)
    assert rec.main([]) == 0
    assert "不可达" in capsys.readouterr().out


def test_session_flag_writes_github_output(tmp_path, monkeypatch, capsys):
    out = tmp_path / "out.txt"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    monkeypatch.setenv("RECORDER_NOW", "2027-01-01T10:00:00")
    assert rec.main(["--session"]) == 0
    assert out.read_text(encoding="utf-8") == "open=false\n"
    assert "非交易日" in capsys.readouterr().out


def test_workflow_keeps_monitor_jobs_and_skips_closed_sessions():
    assert "scripts/ensure_option_sides_recorder.py" in WORKFLOW
    assert "gh api -X POST" not in WORKFLOW
    assert "needs.session.outputs.open == 'true'" in WORKFLOW
    assert "python scripts/alpaca_live_auto.py" in WORKFLOW
    assert "option-sides.yml/dispatches" not in WORKFLOW
    disabled = (ROOT / ".github/workflows/option-sides.yml").read_text(encoding="utf-8")
    assert "workflow_dispatch:" in disabled
