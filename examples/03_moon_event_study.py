"""示例 3：用正确的事件研究方法，重新检验"月相影响股价"。

运行：python examples/03_moon_event_study.py
需要联网（yfinance）。
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant_lab import data, event_study as es  # noqa: E402

pd.set_option("display.float_format", lambda x: f"{x:,.4f}")

px = data.load_yfinance("SPY", "2000-01-01", "2025-12-31")
close = px["Close"]

for phase in ("full", "new"):
    events = es.moon_events(close.index[0], close.index[-1], phase)
    table = es.event_study(close, events, window=10)
    test = es.placebo_test(close, events, window=10, n_trials=500)
    name = "满月" if phase == "full" else "新月"
    print(f"\n===== {name}：{int(table['事件数'].iloc[0])} 次 =====")
    print(table.iloc[::5])  # 每 5 天显示一行
    print("安慰剂检验：", {k: round(float(v), 4) for k, v in test.items()})
    print("结论：", "p < 0.05，可能有效（还需样本外验证）" if test["p值"] < 0.05 else "和随机日期没有显著差别")
