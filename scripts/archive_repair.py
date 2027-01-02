"""审计并回补私库最近几个交易日的期权 / 暗池大单明细。

python scripts/archive_repair.py <私库目录>
环境变量：ARCHIVE_AUDIT_DAYS（默认 5）、ARCHIVE_BACKFILL_CAP（默认 80）、
ARCHIVE_ALERT_AFTER（默认 3）。交易日 09:20–16:20 ET 只审计、不回补。
日志只写日期和笔数。不构成投资建议。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from quant_lab.archive_repair import run_repair  # noqa: E402
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT  # noqa: E402

assert PRODUCTION_WEIGHT == 0.0


def main(argv: list[str]) -> int:
    if not argv:
        print("用法：python scripts/archive_repair.py <私库目录>")
        return 2
    run_repair(Path(argv[0]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
