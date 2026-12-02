"""示例 1：复现并修正 Megapro 的 RSI 低买高卖回测。

运行：python examples/01_rsi_backtest.py
需要联网（yfinance）。也可以加参数 --csv 你的文件.csv 读本地数据。
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant_lab import backtest, data, strategies  # noqa: E402

pd.set_option("display.float_format", lambda x: f"{x:,.4f}")

ap = argparse.ArgumentParser()
ap.add_argument("--ticker", default="SPY")
ap.add_argument("--start", default="2018-10-01")  # 多取一段做指标预热
ap.add_argument("--end", default="2022-01-01")
ap.add_argument("--test-start", default="2019-01-01")
ap.add_argument("--csv")
args = ap.parse_args()

px = data.load_csv(args.csv) if args.csv else data.load_yfinance(args.ticker, args.start, args.end)

for name, sig in {
    "RSI 低买高卖": strategies.rsi_mean_reversion(px),
    "200 日均线趋势": strategies.trend_filter(px),
}.items():
    test = px.loc[args.test_start:]
    res = backtest.run(test, sig.loc[args.test_start:], cost_bps=5)
    print(f"\n===== {name} | {args.csv or args.ticker} {args.test_start} ~ {args.end} =====")
    print(res.stats)
    print("\n交易明细：")
    print(res.trades.to_string(index=False) if len(res.trades) else "（无交易）")
