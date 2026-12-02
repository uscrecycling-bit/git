"""示例 2：多因子选股。计算因子 → IC 检验 → 等权合成 → 每月选前 5 只。

运行：python examples/02_multifactor.py
需要联网（yfinance）。
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant_lab import backtest, data, factors  # noqa: E402

pd.set_option("display.float_format", lambda x: f"{x:,.4f}")

# 股票池：行业 ETF，便于学习（个股池会有幸存者偏差，见 README）
TICKERS = ["XLK", "XLF", "XLV", "XLE", "XLI", "XLY", "XLP", "XLU", "XLB", "XLRE", "XLC",
           "SMH", "IBB", "ITB", "KRE", "XOP", "GDX", "TLT", "GLD", "IWM"]
START, END = "2015-01-01", "2025-12-31"
SPLIT = "2021-01-01"  # 之前是样本内（用来挑因子），之后是样本外（只看不改）

universe = {}
for tk in TICKERS:
    try:
        universe[tk] = data.load_yfinance(tk, START, END)
    except Exception as e:  # 某只下载失败就跳过
        print(f"跳过 {tk}: {e}")

f = factors.compute(universe)
fwd = factors.forward_returns(universe, horizon=21)

print("===== 样本内 IC 检验（未来 21 天收益）=====")
print(factors.ic_report({k: v.loc[:SPLIT] for k, v in f.items()}, fwd.loc[:SPLIT]))

score = factors.composite(f)
weights = factors.top_n_portfolio(score, n=5)
ret = factors.portfolio_returns(universe, weights)
bench = pd.DataFrame({tk: px["Open"] for tk, px in universe.items()})
bench_ret = (bench.shift(-1) / bench - 1).mean(axis=1).dropna()  # 等权持有全部

for label, sl in {"样本内": slice(None, SPLIT), "样本外": slice(SPLIT, None)}.items():
    print(f"\n===== {label} =====")
    print(pd.DataFrame({
        "多因子前5": backtest._stats(ret.loc[sl], 0.0),
        "等权全部": backtest._stats(bench_ret.loc[sl], 0.0),
    }))
