"""示例 5：完整 6A 模型。

六个 A：
  选股  FA 基本面（盈利收益率 + 护城河 + 成长） TA 动量  MA 量比  EA 季节性
  择时  SA 情绪（VIX）  PA 政策（利率、期限利差），加上大盘 200 日均线

运行前：
    pip install -r requirements.txt
    export SEC_USER_AGENT="你的名字 你的邮箱"     # 不设置就跳过基本面
    python examples/05_six_a_model.py

输出：样本内外表现、各因子 IC、因子权重变化、最新选股。
提醒：股票池是今天挑的，有幸存者偏差，结果会偏好看。
"""
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant_lab import backtest, data, factors, sec_edgar, six_a, tmg  # noqa: E402

pd.set_option("display.float_format", lambda x: f"{x:,.4f}")
pd.set_option("display.width", 140)

WATCHLIST = Path(__file__).resolve().parents[1] / "watchlist.txt"
TICKERS = [t for t in (l.split("#")[0].strip().upper() for l in WATCHLIST.read_text().splitlines())
           if t and t not in ("SPY", "QQQ")]
THEMES = {"NVDA": ["AI"], "MSFT": ["AI", "SaaS"], "GOOGL": ["AI"], "META": ["AI"], "AMZN": ["AI", "SaaS"],
          "CRM": ["SaaS"], "ADBE": ["SaaS"], "NOW": ["SaaS"]}
CHOSEN = ["AI", "SaaS"]
START, END, SPLIT = "2014-01-01", "2025-12-31", "2021-01-01"

# ---------- 1. 数据 ----------
prices = {}
for tk in TICKERS:
    try:
        prices[tk] = data.load_yfinance(tk, START, END)
    except Exception as e:
        print(f"跳过 {tk}: {e}")

annual, metrics = {}, {}
if os.environ.get("SEC_USER_AGENT"):
    for tk in prices:
        try:
            annual[tk] = sec_edgar.annual_fundamentals(sec_edgar.fetch_company_facts(tk))
            metrics[tk] = tmg.fundamental_metrics(annual[tk])
        except Exception as e:
            print(f"{tk} 财报获取失败: {e}")
else:
    print("没有设置 SEC_USER_AGENT，跳过基本面（FA）")

index_close = data.load_close("SPY", START, END)
vix = data.load_close("^VIX", START, END)
try:
    dgs10, dgs2 = data.load_fred("DGS10", START), data.load_fred("DGS2", START)
except Exception as e:
    print(f"FRED 获取失败，跳过政策因子: {e}")
    dgs10 = dgs2 = None

dates = pd.DatetimeIndex(sorted(set().union(*[p.index for p in prices.values()])))
tmg_total = tmg.tmg_scores(metrics, dates, THEMES, CHOSEN)["TMG"] if metrics else None

# ---------- 2. 建模 ----------
cfg = six_a.SixAConfig(top_n=5, horizon=21, adaptive_weights=True, use_timing=True)
res = six_a.build(prices, cfg, annual_by_ticker=annual, tmg_score=tmg_total,
                  index_close=index_close, vix=vix, dgs10=dgs10, dgs2=dgs2)

# ---------- 3. 检验每个 A ----------
fwd = factors.forward_returns(prices, 21).reindex(dates)
print("\n===== 样本内 IC（每个选股因子）=====")
print(factors.ic_report({k: v.loc[:SPLIT] for k, v in res.factors.items()}, fwd.loc[:SPLIT]))

print("\n===== 因子权重（每年年底）=====")
print(res.weights.resample("YE").last())

print("\n===== 平均总仓位（择时：SA + PA + 趋势）=====")
print(res.exposure.resample("YE").mean().rename("平均仓位"))

# ---------- 4. 回测对比 ----------
no_timing = six_a.build(prices, six_a.SixAConfig(top_n=5, use_timing=False),
                        annual_by_ticker=annual, tmg_score=tmg_total)
opens = pd.DataFrame({tk: p["Open"] for tk, p in prices.items()})
bench = (opens.shift(-1) / opens - 1).mean(axis=1).dropna()
spy = index_close.pct_change().dropna()

for label, sl in {"样本内": slice(None, SPLIT), "样本外": slice(SPLIT, None)}.items():
    print(f"\n===== {label} =====")
    print(pd.DataFrame({
        "6A（含择时）": backtest._stats(res.returns.loc[sl], 0.0),
        "6A（不择时）": backtest._stats(no_timing.returns.loc[sl], 0.0),
        "等权全部": backtest._stats(bench.loc[sl], 0.0),
        "SPY": backtest._stats(spy.loc[sl], 0.0),
    }))

# ---------- 5. 最新选股 ----------
picks = six_a.latest_picks(res)
print(f"\n===== 最新选股 {picks.attrs['日期']} | 总仓位 {picks.attrs['总仓位']:.0%} =====")
print("因子权重：", picks.attrs["因子权重"])
print(picks.head(10).to_string(index=False))
