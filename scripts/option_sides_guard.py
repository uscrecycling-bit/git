"""守护「期权大单方向录制」（option-sides.yml）。

交易日美东盘前 08:30 / 09:00 / 09:20，以及 09:30–16:15 每 10 分钟：
今天没有在跑或排队的录制就启动一次，约 2 分钟后确认，再发 Discord。
已经在跑：什么都不做、不发消息。收盘后当天已成功结束：不重启。

环境变量：
  GITHUB_TOKEN / GH_TOKEN   读运行、dispatch（需要 actions:write）
  GITHUB_REPOSITORY         owner/repo
  DISCORD_WEBHOOK_URL       现有 Discord webhook（不打印）
  DRY_RUN=1                 只打印决定，不 dispatch、不发 Discord
  GUARD_NOW                 可选，ISO 时间，测试或补跑用
  CONFIRM_WAIT_SEC          确认前等待秒数，默认 120
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from typing import Any, Callable
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
WORKFLOW_FILE = "option-sides.yml"
WORKFLOW_NAME = "期权大单方向录制"
DISPATCH_REF = "main"
# 与 option-sides.yml 的 workflow_dispatch 默认值一致：真正录制，tries=0
DISPATCH_INPUTS = {"check": "false", "tries": "0"}

# 只发到这个频道；#新闻 频道一律拒绝
DISCORD_CHANNEL_ID = "1578609842476552385"
DISCORD_NEWS_CHANNEL_ID = "1586234932664074263"
DISCORD_SECRET_NAME = "DISCORD_WEBHOOK_URL"

ACTIVE_STATUSES = frozenset({"queued", "in_progress", "waiting", "pending", "requested"})

# 与 scripts/ssd_data_audit.py、apps/sqrc_data_mcp/schemas.py 同一份 NYSE 全日休市表
NYSE_HOLIDAYS = frozenset({
    "2024-01-01", "2024-01-15", "2024-02-19", "2024-03-29", "2024-05-27",
    "2024-06-19", "2024-07-04", "2024-09-02", "2024-11-28", "2024-12-25",
    "2025-01-01", "2025-01-09", "2025-01-20", "2025-02-17", "2025-04-18",
    "2025-05-26", "2025-06-19", "2025-07-04", "2025-09-01", "2025-11-27",
    "2025-12-25",
    "2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25",
    "2026-06-19", "2026-07-03", "2026-09-07", "2026-11-26", "2026-12-25",
    "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31",
    "2027-06-18", "2027-07-05", "2027-09-06", "2027-11-25", "2027-12-24",
})

# GitHub 定时会晚到：盘前 08:25–09:29 视为盘前检查；窗口外安静退出
PREOPEN_START = (8, 25)
INTRADAY_START = (9, 30)
INTRADAY_END = (16, 15)

HttpFn = Callable[..., tuple[int, Any]]


def parse_now(raw: str | None = None) -> datetime:
    if raw:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=ET)
        return dt.astimezone(ET)
    return datetime.now(ET)


def is_trading_day(day) -> bool:
    return day.weekday() < 5 and day.isoformat() not in NYSE_HOLIDAYS


def _hm(now: datetime) -> tuple[int, int]:
    return now.hour, now.minute


def window_kind(now: datetime) -> str | None:
    """返回 preopen / intraday；不在检查窗口则 None。"""
    hm = _hm(now)
    if PREOPEN_START <= hm < INTRADAY_START:
        return "preopen"
    if INTRADAY_START <= hm <= INTRADAY_END:
        return "intraday"
    return None


def parse_github_time(value: str | None) -> datetime | None:
    if not value:
        return None
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(ET)


def run_created_et_date(run: dict) -> str | None:
    created = parse_github_time(run.get("created_at"))
    return created.date().isoformat() if created else None


def is_active(run: dict) -> bool:
    return (run.get("status") or "") in ACTIVE_STATUSES


def today_runs(runs: list[dict], today: str) -> list[dict]:
    return [r for r in runs if run_created_et_date(r) == today]


def finished_successfully_after_close(runs: list[dict], today: str) -> dict | None:
    """当天有一次成功结束，且结束时刻不早于美东 16:00，视为收盘后正常收工。"""
    close = datetime.fromisoformat(f"{today}T16:00:00").replace(tzinfo=ET)
    latest = None
    latest_done = None
    for run in today_runs(runs, today):
        if run.get("status") != "completed" or run.get("conclusion") != "success":
            continue
        done = parse_github_time(run.get("updated_at") or run.get("run_started_at"))
        if done is None or done < close:
            continue
        if latest_done is None or done > latest_done:
            latest, latest_done = run, done
    return latest


def previous_today_run(runs: list[dict], today: str) -> dict | None:
    items = today_runs(runs, today)
    if not items:
        return None
    return max(items, key=lambda r: r.get("created_at") or "")


def decide(
    now: datetime,
    runs: list[dict],
    *,
    event: str = "schedule",
) -> dict[str, Any]:
    """纯决策：不访问网络。action 为 exit / skip / dispatch。"""
    now = now.astimezone(ET)
    today = now.date().isoformat()
    base = {
        "today": today,
        "now_et": now.isoformat(timespec="seconds"),
        "window": None,
        "run": None,
        "previous": previous_today_run(runs, today),
    }
    if not is_trading_day(now.date()):
        return {**base, "action": "exit", "reason": "holiday_or_weekend"}
    window = window_kind(now)
    if window is None and event != "workflow_dispatch":
        return {**base, "action": "exit", "reason": "outside_window"}
    if window is None:
        # 手动触发：仍按当前时刻归类，方便通知措辞；盘前盘后都允许检查
        hm = _hm(now)
        window = "preopen" if hm < INTRADAY_START else "intraday"
    base["window"] = window

    active = [r for r in runs if is_active(r)]
    today_active = [r for r in today_runs(runs, today) if is_active(r)]
    running = today_active or active
    if running:
        chosen = max(running, key=lambda r: r.get("created_at") or "")
        return {**base, "action": "skip", "reason": "already_running", "run": chosen}

    closed_ok = finished_successfully_after_close(runs, today)
    if closed_ok is not None:
        return {**base, "action": "skip", "reason": "finished_after_close", "run": closed_ok}

    return {**base, "action": "dispatch", "reason": "not_running"}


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
            "User-Agent": "option-sides-guard",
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
            payload = {"message": exc.reason}
        return exc.code, payload


def list_workflow_runs(repo: str, token: str, http: HttpFn = github_request) -> list[dict]:
    runs: list[dict] = []
    page = 1
    while page <= 3:
        status, payload = http(
            "GET",
            f"/repos/{repo}/actions/workflows/{WORKFLOW_FILE}/runs?per_page=50&page={page}",
            token,
        )
        if status != 200 or not isinstance(payload, dict):
            raise RuntimeError(f"读取 {WORKFLOW_FILE} 运行失败 HTTP {status}")
        batch = payload.get("workflow_runs") or []
        runs.extend(batch)
        if len(batch) < 50:
            break
        page += 1
    return runs


def dispatch_recorder(repo: str, token: str, http: HttpFn = github_request) -> None:
    status, payload = http(
        "POST",
        f"/repos/{repo}/actions/workflows/{WORKFLOW_FILE}/dispatches",
        token,
        {"ref": DISPATCH_REF, "inputs": DISPATCH_INPUTS},
    )
    if status not in (200, 204):
        msg = payload.get("message") if isinstance(payload, dict) else payload
        raise RuntimeError(f"启动 {WORKFLOW_FILE} 失败 HTTP {status} {msg}")


def find_new_active_run(
    runs: list[dict],
    today: str,
    dispatched_at: datetime,
) -> dict | None:
    slack = dispatched_at.astimezone(timezone.utc) - timedelta(seconds=30)
    candidates = []
    for run in today_runs(runs, today):
        if not is_active(run):
            continue
        created = parse_github_time(run.get("created_at"))
        if created is None:
            continue
        if created.astimezone(timezone.utc) >= slack:
            candidates.append(run)
    if not candidates:
        # 确认时只要今天有活跃运行即可（可能 GitHub 时间戳略早）
        active = [r for r in today_runs(runs, today) if is_active(r)]
        return max(active, key=lambda r: r.get("created_at") or "") if active else None
    return max(candidates, key=lambda r: r.get("created_at") or "")


def webhook_channel_id(url: str) -> str:
    req = urllib.request.Request(url, method="GET", headers={"User-Agent": "option-sides-guard"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        payload = json.loads(resp.read().decode())
    return str(payload.get("channel_id") or "")


def post_discord(url: str, content: str) -> None:
    body = json.dumps({
        "content": content[:1900],
        "username": "SQRC 录制守护",
        "allowed_mentions": {"parse": []},
    }).encode()
    req = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={"Content-Type": "application/json", "User-Agent": "option-sides-guard"},
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        resp.read()


def run_url(run: dict | None, repo: str) -> str:
    if run and run.get("html_url"):
        return str(run["html_url"])
    if run and run.get("id"):
        return f"https://github.com/{repo}/actions/runs/{run['id']}"
    return f"https://github.com/{repo}/actions/workflows/{WORKFLOW_FILE}"


def build_message(
    decision: dict,
    *,
    repo: str,
    confirmed: bool,
    new_run: dict | None,
) -> str:
    window = decision.get("window")
    prev = decision.get("previous")
    url = run_url(new_run, repo)
    if window == "preopen":
        if confirmed:
            return f"期权大单方向录制今天没在运行，已启动并确认。\n{url}"
        return f"期权大单方向录制今天没在运行，已尝试启动，但 2 分钟后仍未确认在跑。\n{url}"
    prev_txt = "无今日记录"
    if prev:
        prev_txt = f"{prev.get('conclusion') or prev.get('status') or '未知'} {run_url(prev, repo)}"
    if confirmed:
        return (
            f"期权大单方向录制盘中停了（上次：{prev_txt}），已重新启动并确认。\n{url}"
        )
    return (
        f"期权大单方向录制盘中停了（上次：{prev_txt}），已尝试重启，但 2 分钟后仍未确认在跑。\n{url}"
    )


def write_summary(text: str) -> None:
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if not path:
        return
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(text.rstrip() + "\n")


def require_discord_url() -> str:
    url = (os.environ.get(DISCORD_SECRET_NAME) or "").strip()
    if url:
        return url
    msg = (
        f"缺少 GitHub Secret `{DISCORD_SECRET_NAME}`。"
        f"请在仓库 Settings → Secrets 添加该 webhook，目标频道必须是 {DISCORD_CHANNEL_ID}，"
        f"不要用 #新闻 {DISCORD_NEWS_CHANNEL_ID}。"
    )
    print(msg, flush=True)
    write_summary(f"## 期权录制守护失败\n\n{msg}")
    raise SystemExit(2)


def ensure_discord_channel(url: str) -> None:
    try:
        channel = webhook_channel_id(url)
    except Exception as exc:
        print(f"无法核对 Discord webhook 频道：{type(exc).__name__}", flush=True)
        write_summary("## 期权录制守护失败\n\n无法核对 Discord webhook 所属频道，未发送。")
        raise SystemExit(2) from exc
    if channel == DISCORD_NEWS_CHANNEL_ID or channel != DISCORD_CHANNEL_ID:
        msg = (
            f"Discord webhook 频道是 {channel or '未知'}，"
            f"只允许 {DISCORD_CHANNEL_ID}，禁止发到 #新闻 {DISCORD_NEWS_CHANNEL_ID}。"
        )
        print(msg, flush=True)
        write_summary(f"## 期权录制守护失败\n\n{msg}")
        raise SystemExit(2)


def env_token() -> str:
    return (os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or "").strip()


def main(
    argv: list[str] | None = None,
    *,
    http: HttpFn | None = None,
    sleeper: Callable[[float], None] = time.sleep,
    now: datetime | None = None,
    runs: list[dict] | None = None,
) -> int:
    dry = os.environ.get("DRY_RUN", "").strip() in {"1", "true", "yes"}
    event = os.environ.get("GITHUB_EVENT_NAME", "schedule")
    repo = os.environ.get("GITHUB_REPOSITORY", "uscrecycling-bit/git")
    token = env_token()
    http = http or github_request
    now = now or parse_now(os.environ.get("GUARD_NOW"))

    if runs is None:
        if not token and not dry:
            print("缺少 GITHUB_TOKEN，无法检查录制状态", flush=True)
            return 1
        if token:
            runs = list_workflow_runs(repo, token, http=http)
        else:
            runs = []

    decision = decide(now, runs, event=event)
    print(
        f"决定={decision['action']} 原因={decision['reason']} "
        f"窗口={decision['window']} 美东={decision['now_et']}",
        flush=True,
    )

    if decision["action"] == "exit":
        return 0
    if decision["action"] == "skip":
        return 0

    if dry:
        print("DRY_RUN=1：将启动 option-sides.yml，但不真正 dispatch / 发 Discord", flush=True)
        write_summary("DRY_RUN：需要启动录制，未实际 dispatch。")
        return 0

    if not token:
        print("缺少 GITHUB_TOKEN，无法启动录制", flush=True)
        return 1

    discord_url = require_discord_url()
    ensure_discord_channel(discord_url)

    dispatched_at = datetime.now(timezone.utc)
    dispatch_recorder(repo, token, http=http)
    print("已 dispatch option-sides.yml（ref=main，默认 inputs）", flush=True)

    wait_sec = int(os.environ.get("CONFIRM_WAIT_SEC", "120"))
    if wait_sec > 0:
        sleeper(wait_sec)

    confirmed = False
    new_run = None
    try:
        latest = list_workflow_runs(repo, token, http=http)
        new_run = find_new_active_run(latest, decision["today"], dispatched_at)
        confirmed = new_run is not None
    except Exception as exc:
        print(f"确认运行失败 {type(exc).__name__}", flush=True)

    msg = build_message(decision, repo=repo, confirmed=confirmed, new_run=new_run)
    print(msg, flush=True)
    try:
        post_discord(discord_url, msg)
    except Exception as exc:
        print(f"Discord 发送失败 {type(exc).__name__}", flush=True)
        write_summary(f"## 期权录制守护\n\n{msg}\n\nDiscord 发送失败。")
        return 1

    write_summary(f"## 期权录制守护\n\n{msg}")
    return 0 if confirmed else 1


if __name__ == "__main__":
    sys.exit(main())
