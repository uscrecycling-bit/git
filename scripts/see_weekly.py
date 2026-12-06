"""SEE 周报：把 AOE 队列里还没处理的 Issue 汇总成一页，附一段可以直接粘贴给 Codex 的指令。

每周六由 .github/workflows/see_weekly.yml 运行，输出 shared/SEE周报.md。
只读 GitHub Issues（AOE 用 enhancement 标签、由 github-actions[bot] 开的），不调用任何 Agent、不改模型。
"""
import json
import os
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "shared" / "SEE周报.md"


def fetch_issues(repo: str, token: str) -> list[dict]:
    url = f"https://api.github.com/repos/{repo}/issues?state=open&labels=enhancement&per_page=100"
    req = urllib.request.Request(url, headers={"Accept": "application/vnd.github+json",
                                               **({"Authorization": f"Bearer {token}"} if token else {})})
    with urllib.request.urlopen(req, timeout=30) as resp:
        items = json.load(resp)
    owner = repo.split("/")[0]  # 和 AOE 一致：只收机器人或仓库主人（含代用户操作的 Claude 会话）开的
    return [i for i in items if "pull_request" not in i
            and i.get("user", {}).get("login") in {"github-actions[bot]", owner}]


def render(issues: list[dict], repo: str, today: str) -> str:
    L = [f"# SEE 周报 · {today}", "",
         "SEE 每天复盘预测、发现问题后开 Issue（AOE 队列）。这里汇总**还没处理**的，方便一次交给 Codex。",
         "只是待研究的假设：研究结果一律先“观察”，改正式模型（SQM）要用户批准。不构成投资建议。", ""]
    if not issues:
        L += ["**本周没有待处理的 SEE 任务。**", ""]
        return "\n".join(L)
    L += [f"**待处理 {len(issues)} 个：**", ""]
    for i in sorted(issues, key=lambda x: x["number"]):
        L.append(f"- [#{i['number']}]({i['html_url']}) {i['title']}（{i['created_at'][:10]}）")
    nums = "、".join(f"#{i['number']}" for i in sorted(issues, key=lambda x: x["number"]))
    L += ["", "## 粘贴给 Codex", "", "```",
          f"读 shared/SEE周报.md，按顺序处理 {repo} 的 SEE Issue：{nums}。",
          "每个按 shared/统一训练方案.md 检验（不重叠或区块方法、Newey–West t、p<0.01），",
          "结论写进 Issue 和 backtests/，需要改代码的开 PR；不改正式模型和票数，等 Claude 审核、用户批准。",
          "```", ""]
    return "\n".join(L)


def main() -> int:
    repo = os.getenv("GITHUB_REPOSITORY", "uscrecycling-bit/git")
    try:
        issues = fetch_issues(repo, os.getenv("GITHUB_TOKEN", ""))
    except Exception as e:  # noqa: BLE001
        print(f"读取 Issue 失败：{e}", file=sys.stderr)
        return 1
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    OUT.write_text(render(issues, repo, today), encoding="utf-8")
    print(f"SEE 周报：待处理 {len(issues)} 个 → {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
