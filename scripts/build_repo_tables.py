"""把仓库里按股票分散存的派生数据合成数据库表，发布到 Release `data-prices`，写进清单，所有 AI 一行就能读：

  options_daily.parquet   期权每日汇总（data/options_hist）：看涨 / 看跌成交、PC、ATM IV、偏度…
  options_feat.parquet    期权特征（data/options_feat）
  flow_daily.parquet      主力资金 + 暗池大单（data/flow）：主动净流入、大单、场外占比、场外大宗、大宗均价…
  darkpool_levels.parquet 暗池大单价位（data/darkpool/levels.csv）

每张表都是长表：date, ticker, 其余列。只有派生汇总，没有逐笔和原始期权链。
用法：python scripts/build_repo_tables.py <输出目录>
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLES = {"options_daily.parquet": "data/options_hist", "options_feat.parquet": "data/options_feat",
          "flow_daily.parquet": "data/flow"}


def stack(folder: Path) -> pd.DataFrame:
    parts = []
    for f in sorted(folder.glob("*.csv")):
        try:
            x = pd.read_csv(f)
        except Exception:  # noqa: BLE001
            continue
        if x.empty:
            continue
        dcol = next((c for c in ("日期", "date", "Date") if c in x.columns), x.columns[0])
        x = x.rename(columns={dcol: "date"})
        x["date"] = pd.to_datetime(x["date"], errors="coerce")
        x.insert(1, "ticker", f.stem)
        parts.append(x.dropna(subset=["date"]))
    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts, ignore_index=True)
    for c in out.columns[2:]:
        if out[c].dtype == "float64":
            out[c] = out[c].astype("float32")
    return out.sort_values(["date", "ticker"]).reset_index(drop=True)


def main(argv: list[str]) -> int:
    out = Path(argv[0] if argv else "out")
    out.mkdir(parents=True, exist_ok=True)
    for name, folder in TABLES.items():
        t = stack(ROOT / folder)
        if len(t):
            t.to_parquet(out / name, index=False, compression="zstd")
            print(f"[数据库表] {name}：{t['ticker'].nunique()} 只，{t['date'].min().date()} ~ {t['date'].max().date()}，{len(t)} 行")
    lv = ROOT / "data/darkpool/levels.csv"
    if lv.exists():
        x = pd.read_csv(lv).rename(columns={"日期": "date", "代码": "ticker"})
        x["date"] = pd.to_datetime(x["date"])
        x.to_parquet(out / "darkpool_levels.parquet", index=False, compression="zstd")
        print(f"[数据库表] darkpool_levels.parquet：{x['ticker'].nunique()} 只")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
