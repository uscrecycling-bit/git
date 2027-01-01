"""Keep option-sides.yml recording only when that workflow is enabled.

alpaca-live-auto.yml calls this before the盘中监控 jobs. The owner may disable
option-sides.yml on purpose; dispatching a disabled workflow returns HTTP 422
and must not fail the monitoring run.

Weekends and NYSE holidays are a no-op. Transient GitHub API errors are retried
and then logged; this script still exits 0 so the rest of alpaca-live-auto can run.
Does not print tokens or re-enable any workflow.
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from typing import Any, Callable
from zoneinfo import ZoneInfo

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]

from option_sides_guard import is_trading_day  # noqa: E402

ET = ZoneInfo("America/New_York")
WORKFLOW_FILE = "option-sides.yml"
DISPATCH_REF = "main"
CLOSE_HHMM = 1600
ACTIVE_RUN_STATUSES = frozenset({"queued", "in_progress", "waiting", "pending", "requested"})
RETRYABLE_HTTP = frozenset({408, 429, 500, 502, 503, 504})
ATTEMPTS = 4
HttpFn = Callable[..., tuple[int, Any]]


def parse_now(raw: str | None = None) -> datetime:
    if raw:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=ET)
        return dt.astimezone(ET)
    return datetime.now(ET)


def session_open(now: datetime) -> bool:
    return is_trading_day(now.date())


def after_close(now: datetime) -> bool:
    return now.hour * 100 + now.minute >= CLOSE_HHMM


def github_request(
    method: str,
    path: str,
    token: str,
    body: dict | None = None,
    timeout: int = 30,
) -> tuple[int, Any]:
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(
        f"https://api.github.com{path}",
        data=data,
        method=method,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "alpaca-live-auto-recorder",
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            payload = json.loads(raw.decode()) if raw else None
            return resp.status, payload
    except urllib.error.HTTPError as exc:
        raw = exc.read()
        try:
            payload = json.loads(raw.decode()) if raw else {"message": exc.reason}
        except json.JSONDecodeError:
            payload = {"message": str(exc.reason)}
        return exc.code, payload
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return 0, {"message": type(exc).__name__}


def _retryable(status: int) -> bool:
    return status == 0 or status in RETRYABLE_HTTP


def call_with_retry(
    http: HttpFn,
    method: str,
    path: str,
    token: str,
    body: dict | None = None,
    attempts: int = ATTEMPTS,
    sleeper: Callable[[float], None] = time.sleep,
) -> tuple[int, Any]:
    last_status, last_payload = 0, {"message": "no attempt"}
    for i in range(attempts):
        last_status, last_payload = http(method, path, token, body)
        if not _retryable(last_status):
            return last_status, last_payload
        if i + 1 < attempts:
            sleeper(2 ** i)
    return last_status, last_payload


def workflow_disabled(payload: Any, status: int) -> bool:
    if status == 404:
        return True
    if not isinstance(payload, dict):
        return False
    state = str(payload.get("state") or "")
    return state.startswith("disabled") or state == "deleted"


def disabled_dispatch(status: int, payload: Any) -> bool:
    if status != 422:
        return False
    message = ""
    if isinstance(payload, dict):
        message = str(payload.get("message") or "")
    return "disabled workflow" in message.lower()


def active_run_count(payload: Any) -> int:
    runs = payload.get("workflow_runs") if isinstance(payload, dict) else None
    if not isinstance(runs, list):
        return 0
    return sum(1 for run in runs if isinstance(run, dict) and run.get("status") in ACTIVE_RUN_STATUSES)


def ensure_recorder(
    *,
    repo: str,
    token: str,
    now: datetime,
    http: HttpFn | None = None,
    sleeper: Callable[[float], None] = time.sleep,
) -> str:
    """Return a short reason. Never raises for API or disabled-workflow cases."""
    http = github_request if http is None else http
    if not session_open(now):
        return "non_trading_day"
    if after_close(now):
        return "after_close"
    if not token:
        return "missing_token"

    wf = f"/repos/{repo}/actions/workflows/{WORKFLOW_FILE}"
    status, payload = call_with_retry(http, "GET", wf, token, sleeper=sleeper)
    if _retryable(status):
        return "api_unavailable"
    if status != 200:
        return "workflow_unreadable"
    if workflow_disabled(payload, status):
        return "workflow_disabled"

    status, payload = call_with_retry(
        http, "GET", f"{wf}/runs?per_page=10", token, sleeper=sleeper
    )
    if _retryable(status):
        return "api_unavailable"
    if status != 200:
        return "runs_unreadable"
    if active_run_count(payload) > 0:
        return "already_running"

    status, payload = call_with_retry(
        http,
        "POST",
        f"{wf}/dispatches",
        token,
        {"ref": DISPATCH_REF},
        sleeper=sleeper,
    )
    if status in (200, 204):
        return "dispatched"
    if disabled_dispatch(status, payload) or workflow_disabled(payload, status):
        return "workflow_disabled"
    if _retryable(status):
        return "api_unavailable"
    return "dispatch_skipped"


def write_session_output(now: datetime) -> bool:
    opened = session_open(now)
    flag = "true" if opened else "false"
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a", encoding="utf-8") as fh:
            fh.write(f"open={flag}\n")
    print("交易日" if opened else "非交易日，跳过")
    return opened


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    now = parse_now(os.environ.get("RECORDER_NOW") or None)
    if "--session" in argv:
        write_session_output(now)
        return 0

    repo = os.environ.get("GITHUB_REPOSITORY", "uscrecycling-bit/git")
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN") or ""
    reason = ensure_recorder(repo=repo, token=token, now=now)
    messages = {
        "non_trading_day": "非交易日，不补启动录制",
        "after_close": "已过 16:00，不补启动录制",
        "missing_token": "没有 GitHub token，跳过补启动",
        "api_unavailable": "GitHub API 暂时不可达，已重试，不让整次监控失败",
        "workflow_unreadable": "读不到录制工作流状态，跳过补启动",
        "workflow_disabled": "期权录制工作流已停用，不补启动",
        "runs_unreadable": "读不到录制运行记录，跳过补启动",
        "already_running": "录制已在跑或排队",
        "dispatched": "已补启动录制",
        "dispatch_skipped": "补启动未成功，监控继续",
    }
    print(messages.get(reason, reason))
    return 0


if __name__ == "__main__":
    sys.exit(main())
