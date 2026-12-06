"""暗池仓位（Stockgrid 口径）全市场计算，接在暗池数据中心（build_darkpool.py）之后——用户 2026-12-06：“暗池数据太重要了”“接通”。

输入：finra_short.parquet（date, ticker, short, total）+ 可选 stock_features.parquet（取收盘价换算美元）。
输出：<out>/darkpool_position.parquet（近 400 个交易日，逐日每只）→ Release；data/darkpool_position/latest.csv（每只最新一天）→ 仓库。
算法见 quant_lab/dp_position.py。用法：python scripts/dp_position_build.py <out> <finra_short.parquet> [stock_features.parquet]
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quant_lab import dp_position as dpp  # noqa: E402

DAYS = 400
COLS = ["date", "ticker", "收盘", "short", "total", "卖空占比", "净卖空", "净卖空$", "暗池仓位", "暗池仓位$", "卖空均值", "W3方向", "净卖空方向"]


def main(argv: list[str]) -> int:
    out, fp = Path(argv[0]), Path(argv[1])
    if not fp.exists():
        print("[暗池仓位] 没有 finra_short.parquet")
        return 0
    fs = pd.read_parquet(fp)
    fs["date"] = pd.to_datetime(fs["date"])
    days = sorted(fs["date"].unique())[-(DAYS + 260):]   # 多留 260 天给 250 日均值热身
    fs = fs[fs["date"].isin(days)]
    close = None
    if len(argv) > 2 and Path(argv[2]).exists():
        close = pd.read_parquet(argv[2], columns=["date", "ticker", "收盘"])
    dp = dpp.compute(fs, close)
    dp = dp[dp["date"].isin(days[-DAYS:])]
    out.mkdir(parents=True, exist_ok=True)
    dp.to_parquet(out / "darkpool_position.parquet", index=False, compression="zstd")
    last = dpp.latest(dp)
    d = ROOT / "data" / "darkpool_position"
    d.mkdir(parents=True, exist_ok=True)
    last[[c for c in COLS if c in last]].round({c: 4 for c in COLS if c not in ("date", "ticker", "W3方向", "净卖空方向")}).to_csv(d / "latest.csv", index=False)
    print(f"[暗池仓位] {last['ticker'].nunique()} 只，最新 {last['date'].max():%Y-%m-%d}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
