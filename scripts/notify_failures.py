"""工作流里被 `|| echo "X出错"` 吞掉的步骤，汇总后发 Discord（用户 2026-12-11：共振榜停更 6 天没人发现）。

用法：失败时 `echo "X" >> "$RUNNER_TEMP/failed.txt"`，最后一步 `python scripts/notify_failures.py <工作流名>`。
没有失败就什么都不发。webhook 只从环境变量读，不打印。"""
from __future__ import annotations

import os
import sys
from pathlib import Path


def message(workflow: str, failed: list[str], run_url: str = "") -> str:
    names = "、".join(dict.fromkeys(f for f in failed if f))
    tail = f"\n日志：{run_url}" if run_url else ""
    return f"⚠️ {workflow}：{len(dict.fromkeys(failed))} 个步骤出错（{names}），报告可能没更新。{tail}"


def main() -> int:
    wf = sys.argv[1] if len(sys.argv) > 1 else os.getenv("GITHUB_WORKFLOW", "工作流")
    f = Path(os.getenv("RUNNER_TEMP", "/tmp")) / "failed.txt"
    failed = [x.strip() for x in f.read_text(encoding="utf-8").splitlines()] if f.exists() else []
    failed = [x for x in failed if x]
    if not failed:
        print("没有出错的步骤")
        return 0
    srv, repo, rid = os.getenv("GITHUB_SERVER_URL", ""), os.getenv("GITHUB_REPOSITORY", ""), os.getenv("GITHUB_RUN_ID", "")
    msg = message(wf, failed, f"{srv}/{repo}/actions/runs/{rid}" if repo and rid else "")
    print(msg)
    hook = os.getenv("DISCORD_WEBHOOK_URL")
    if hook:
        import requests
        try:
            requests.post(hook, json={"content": msg[:1900]}, timeout=20)
        except Exception as e:  # 通知失败不影响工作流
            print("Discord 通知失败：", type(e).__name__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
