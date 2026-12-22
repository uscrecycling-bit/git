"""每周存一份 Kenneth French 日度因子（FF5 + 动量）和 12 行业组合到 data/macro/，供业绩归因离线使用。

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
OUT_IND = ROOT / "data" / "macro" / "ff_industry_12.csv"


def _save(df, path: Path, min_rows: int, label: str) -> None:
    if df.empty or len(df) < min_rows:
        raise ValueError(f"{label} 行数异常（{len(df)}），保留旧文件")
    path.parent.mkdir(parents=True, exist_ok=True)
    out = df.copy()
    out.index.name = "date"
    out.round(6).to_csv(path, date_format="%Y-%m-%d")
    print(f"{label} {len(out)} 行，{out.index.min():%Y-%m-%d}–{out.index.max():%Y-%m-%d} → {path.relative_to(ROOT)}")


def main() -> int:
    try:
        _save(fama_french.load_all(), OUT, 1000, "French 因子")
        _save(fama_french.load_industry_12(), OUT_IND, 1000, "French 12 行业")
    except Exception as exc:  # noqa: BLE001
        print(f"French 下载失败：{exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
