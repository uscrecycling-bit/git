"""跑原创合成样本的大单回放，把指标打到标准输出。

不连网络，不读密钥，不下单，不写 Discord。阈值只用于研究观察。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quant_lab.large_trade_replay import run_synthetic_evaluation


def main():
    report = run_synthetic_evaluation()
    json.dump(report, sys.stdout, ensure_ascii=False, indent=2)
    sys.stdout.write("\n")
    validation = report["validation"]["detector"]
    if validation["recall"] != 1 or validation["false_direction"] != 0 or not report["no_lookahead_quote"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
