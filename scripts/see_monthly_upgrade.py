"""Report the monthly, fail-closed SEE model-upgrade decision."""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from simons_evolution.auto_upgrade import UpgradeEvaluationError, build_report, load_json
from simons_evolution.upgrade_lifecycle import advance, initial_state, load_month_result, save_state



def is_first_saturday(now: datetime | None = None) -> bool:
    local = (now or datetime.now(ZoneInfo("America/New_York"))).astimezone(ZoneInfo("America/New_York"))
    return local.weekday() == 5 and local.day <= 7


def load_switch(path: Path) -> bool:
    policy = json.loads(path.read_text(encoding="utf-8"))
    return isinstance(policy, dict) and policy.get("enabled") is True


def render_markdown(report: dict) -> str:
    status = report["status"]
    lines = [f"# SEE 月度冠军 / 挑战者检查 · {report['report_date']}", "",
             f"**状态：`{status}`**", ""]
    if report.get("snapshot"):
        snap = report["snapshot"]
        lines += [f"- 数据源：{snap.get('source', '未注明')}",
                  f"- 数据区间：{snap.get('first_session', '?')} 至 {snap.get('last_session', '?')}",
                  f"- 数据快照 SHA-256：`{snap.get('sha256_unzipped', '缺失')}`"]
    if report.get("research_date"):
        lines.append(f"- 因子权重计算日：{report['research_date']}")
    lines += ["", "## 结果", ""]
    for reason in report.get("reasons", []):
        lines.append(f"- {reason}")
    if report.get("champion") and report.get("challenger"):
        lines += ["", "| 指标 | Champion | Challenger |", "|---|---:|---:|"]
        for key, label in (("rank_ic", "Rank IC"), ("excess_return", "超额收益"),
                           ("newey_west_t", "Newey–West t"),
                           ("deflated_sharpe_probability", "打折夏普概率"),
                           ("max_drawdown", "最大回撤"), ("turnover", "换手")):
            lines.append(f"| {label} | {report['champion'][key]:.4f} | {report['challenger'][key]:.4f} |")
    if report.get("lifecycle_action"):
        lines.append(f"- 试用状态动作：{report['lifecycle_action']}")
    lines += ["", "不下单。目前只生成审计报告（正式权重接口和候选专属试用成绩尚待接通）。",
              "候选晋级需相同 Alpaca 快照、发现期与验证期隔离、次日开盘成交、单边 0.10% 成本、独立复查；"
              "通过后按用户选择 B 全自动执行试用 / 转正 / 回滚，总开关 data/simons/auto_upgrade.json。", ""]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schedule-check", action="store_true", help="Write GitHub Actions run output for first Saturday only")
    parser.add_argument("--force", action="store_true", help="Run outside the monthly schedule")
    parser.add_argument("--policy", type=Path, default=ROOT / "data/simons/auto_upgrade.json")
    parser.add_argument("--research", type=Path)
    parser.add_argument("--competition", type=Path, default=ROOT / "out/champion_challenger.json")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--state", type=Path, default=ROOT / "data/simons/upgrade_state.json")
    parser.add_argument("--trial-result", type=Path, default=ROOT / "data/simons/trial_monthly_result.json")
    args = parser.parse_args()
    if args.schedule_check:
        run = load_switch(args.policy) and (args.force or is_first_saturday())
        target = os.environ.get("GITHUB_OUTPUT")
        if target:
            with Path(target).open("a", encoding="utf-8") as handle:
                handle.write(f"run={'true' if run else 'false'}\n")
        else:
            print(f"run={'true' if run else 'false'}")
        return 0
    if args.research is None or args.output is None:
        parser.error("--research and --output are required unless --schedule-check is used")
    failed = False
    try:
        report = build_report(args.policy, args.research, args.competition)
    except UpgradeEvaluationError as exc:  # 格式错误也先写报告，再让步骤失败（Claude 审核 #70 第 4 条）
        report, failed = {"schema_version": "1.0", "status": "invalid_competition_record", "eligible": False, "reasons": [str(exc)]}, True
    report["report_date"] = datetime.now(ZoneInfo("America/New_York")).date().isoformat()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    args.output.with_suffix(".md").write_text(render_markdown(report), encoding="utf-8")
    if not failed:
        policy = load_json(args.policy)
        if args.state.is_file():
            state = load_json(args.state)
        else:
            weights_path = ROOT / "data/simons/weights.json"
            weights = load_json(weights_path) if weights_path.is_file() else {"价值因子": 1.0}
            state = initial_state(weights)
        trial_result = load_month_result(args.trial_result, repository_root=ROOT)
        state, action = advance(state, policy, report=report, month_result=trial_result)
        report["lifecycle_action"] = action
        save_state(args.state, state)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        args.output.with_suffix(".md").write_text(render_markdown(report), encoding="utf-8")
    print(f"SEE 月度升级检查：{report['status']} → lifecycle={report.get('lifecycle_action', 'unchanged')}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
