"""数据中心：宏观长历史（FRED，2005 年起，免费、不需要密钥）→ data/macro/fred_long.csv（用户 2026-12-05）。

给幸运模型和 SQM 闸门回测用：原来的 data/macro/dollar_rates.csv 只有 2024 年起，太短。
注意时点：FRED 序列是当前修订值；日频市场数据（利率、美元、VIX、信用利差）基本不修订；
周频的美联储资产 / TGA 按“周三数据、周四发布”，用的时候要往后挪 1 天（列名注明）。M2 是月度、会修订、发布滞后约 4 周，回测时要按发布滞后对齐。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "data" / "macro" / "fred_long.csv"
SERIES = {
    "DGS10": "10年美债",
    "DGS2": "2年美债",
    "T10Y2Y": "10Y减2Y利差",
    "DTWEXBGS": "美元广义指数",
    "VIXCLS": "VIX",
    "BAMLH0A0HYM2": "高收益债利差",
    "DFF": "联邦基金利率",
    "WALCL": "美联储资产_周三_次日发布",
    "WTREGEN": "TGA_周三_次日发布",
    "RRPONTSYD": "逆回购",
    "M2SL": "M2_月度_滞后约4周发布",
}


def main() -> int:
    from quant_lab.data import load_fred

    cols = {}
    for sid, name in SERIES.items():
        try:
            cols[name] = load_fred(sid, "2005-01-01")
            print(f"[宏观] {sid} {name}：{cols[name].dropna().index.min().date()} → {cols[name].dropna().index.max().date()}")
        except Exception as e:  # noqa: BLE001
            print(f"[宏观] {sid} 失败：{type(e).__name__}")
    if not cols:
        return 1
    x = pd.DataFrame(cols).sort_index()
    x.index.name = "日期"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    x.round(4).to_csv(OUT, date_format="%Y-%m-%d")
    print(f"[宏观] {len(x)} 行 × {x.shape[1]} 列 → {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
