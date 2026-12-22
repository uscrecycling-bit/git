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

    prev = None
    if OUT.is_file():
        try:
            prev = pd.read_csv(OUT, index_col=0, parse_dates=True).sort_index()
        except Exception:  # noqa: BLE001
            prev = None

    cols = {}
    fetched = 0
    for sid, name in SERIES.items():
        try:
            s = load_fred(sid, "2005-01-01")
            if s is None or s.dropna().empty:
                raise RuntimeError("返回空序列")
            cols[name] = s
            fetched += 1
            print(f"[宏观] {sid} {name}：{s.dropna().index.min().date()} → {s.dropna().index.max().date()}")
        except Exception as e:  # noqa: BLE001
            if prev is not None and name in prev.columns:
                old = pd.to_numeric(prev[name], errors="coerce").dropna()
                if not old.empty:
                    cols[name] = old
                    print(f"[宏观] {sid} 失败（{type(e).__name__}），保留旧列 {name}（至 {old.index.max().date()}）")
                    continue
            print(f"[宏观] {sid} 失败：{type(e).__name__}")
    if fetched == 0 or not cols:
        return 1
    x = pd.DataFrame(cols).sort_index()
    x.index.name = "日期"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    x.round(4).to_csv(OUT, date_format="%Y-%m-%d")
    label = OUT.relative_to(ROOT) if OUT.is_relative_to(ROOT) else OUT
    print(f"[宏观] {len(x)} 行 × {x.shape[1]} 列（本次更新 {fetched}/{len(SERIES)}） → {label}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
