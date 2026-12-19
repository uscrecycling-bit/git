"""每周存一份 Kenneth French 日度因子（FF5 + 动量）到 data/macro/ff_factors.csv，供业绩归因离线使用。

来源：Kenneth R. French Data Library（免费公开，月度更新，带约 1–2 个月滞后）。单位：小数日收益。
取数失败时保留旧文件、退出码 1。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quant_lab import fama_french  # noqa: E402

OUT = ROOT / "data" / "macro" / "ff_factors.csv"


def main() -> int:
    df = fama_french.load_all()
    if df.empty or len(df) < 1000:
        print(f"French 因子行数异常（{len(df)}），保留旧文件")
        return 1
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.index.name = "date"
    df.round(6).to_csv(OUT, date_format="%Y-%m-%d")
    print(f"French 因子 {len(df)} 行，{df.index.min():%Y-%m-%d}–{df.index.max():%Y-%m-%d} → {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
