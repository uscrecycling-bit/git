"""CLI entrypoint for KP2 high-throughput synthetic data-stream stress tests (Issue #408).

Examples:
    # Benchmark current main (proves main stalls/fails under KP2 criteria)
    python3 scripts/kp2_stress_test.py --target current_main --profile benchmark

    # Verify calibration clean O(1) fixture passes all 7 KP2 criteria
    python3 scripts/kp2_stress_test.py --target calibration_clean --profile benchmark

    # Benchmark Grok Bot's PR #411 KP1 standalone recorder (passes --root, --feed stdin, --ready-file)
    python3 scripts/kp2_stress_test.py --target kp1 --kp1-cmd "python3 scripts/kp1_recorder.py" --profile benchmark

Safety & governance (Issue #408):
- Module: SQRC-OIE O01 · PRODUCTION_WEIGHT = 0.0
- Writes test shards ONLY inside temporary directories (`tempfile.TemporaryDirectory`);
  never touches real `data/live_window/` recording files.
- 100% synthetic trades + quotes (no network, no API keys, no real market prints).
"""
from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quant_lab.kp2_stress import KP2_VERSION, MODULE_ID, PRODUCTION_WEIGHT  # noqa: E402
from quant_lab.kp2_stress.runner import PROFILES, render_kp2_markdown, run_kp2_suite  # noqa: E402

assert PRODUCTION_WEIGHT == 0.0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="KP2 新看盘系统大数据流压力测试（只用合成数据，只写临时目录，SQRC-OIE O01）"
    )
    ap.add_argument(
        "--target",
        choices=("current_main", "kp1", "calibration_clean"),
        default="current_main",
        help="压测对象：current_main（当前 main 看盘基准）、kp1（Grok KP1 独立录制器）、calibration_clean（自检校准桩）",
    )
    ap.add_argument(
        "--profile",
        choices=tuple(PROFILES.keys()),
        default="benchmark",
        help="档位：ci（快速回归）、benchmark（含 5 万笔满载与完整 7 项压测）、spec（完整 30m/15m/60s/6.5h 满时长）",
    )
    ap.add_argument(
        "--kp1-cmd",
        default="",
        help="当 --target kp1 时的独立录制器启动命令（例如 'python3 scripts/kp1_recorder.py --stdin'）",
    )
    ap.add_argument("--repo-root", type=Path, default=ROOT, help="代码库根目录")
    ap.add_argument("--out-json", type=Path, default=None, help="可选：写入 JSON 成绩路径")
    ap.add_argument("--out-md", type=Path, default=None, help="可选：写入 Markdown 成绩报告路径")
    ap.add_argument("--no-compress-race", action="store_true", help="跳过附加 live_record_io 并发压缩竞态复现")
    args = ap.parse_args(argv)

    kp1_cmd = shlex.split(args.kp1_cmd) if args.kp1_cmd.strip() else None
    report = run_kp2_suite(
        target=args.target,
        profile_name=args.profile,
        repo_root=args.repo_root,
        kp1_cmd=kp1_cmd,
        include_compress_race=not args.no_compress_race,
    )
    md = render_kp2_markdown(report)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md, encoding="utf-8", newline="\n")

    print(
        f"KP2 [{KP2_VERSION} / {MODULE_ID}] target={report['target']} profile={report['profile']} "
        f"verdict={report['overall_verdict_zh']} ({report['passed_count']}/{report['total_tests']})"
    )
    for t in report["tests"]:
        mark = "PASS" if t["passed"] else "FAIL"
        print(f"  [{mark}] {t['test_id']} ({t['name_zh']}): {t['verdict_zh']} | {'; '.join(t['failure_reasons']) or 'OK'}")
    return 0 if report["overall_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
