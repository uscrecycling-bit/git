"""K2：用仓库里的 FINRA 日文件和日 K 做暗池仓位回测。不联网。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quant_lab.dp_position_study import run  # noqa: E402


def main() -> int:
    result = run(ROOT / "data/finra_short", ROOT / "data/kline")
    path = ROOT / "reports/eval/暗池仓位信号-2026-12.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(result["report"], encoding="utf-8")
    print(f"[K2] {result['status']} missing={result.get('missing')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
