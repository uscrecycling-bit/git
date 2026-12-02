"""示例 4：建立 TMG + 技术面的"6A 简化版"模型，并回测。

步骤：
1. 从 SEC 下载每家公司的年报数据（免费）
2. 算护城河 M、成长 G，加上你自己定的主题 T，合成 TMG 分数
3. 算技术面分数（动量）
4. TMG 和技术面各占一半，合成总分
5. 每月末选总分最高的 5 只，等权持有，和"等权持有全部"比较

运行前：
    export SEC_USER_AGENT="你的名字 你的邮箱"
    python examples/04_tmg_6a_model.py

注意：这个股票池是"今天"挑出来的大公司，有幸存者偏差，回测结果会偏好。
认真研究时请换成带退市股票的数据（如 Norgate）。
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant_lab import backtest, data, factors, sec_edgar, tmg  # noqa: E402

pd.set_option("display.float_format", lambda x: f"{x:,.4f}")

# 股票池和主题标签：这一部分就是"主题 T"，由你自己判断
THEMES = {
    "NVDA": ["AI"], "MSFT": ["AI", "SaaS"], "GOOGL": ["AI"], "META": ["AI"], "AMZN": ["AI", "SaaS"],
    "CRM": ["SaaS"], "ADBE": ["SaaS"], "NOW": ["SaaS"], "ISRG": ["机器人", "老龄化"],
    "ROK": ["机器人"], "ENPH": ["清洁能源"], "FSLR": ["清洁能源"], "UNH": ["老龄化"],
    "ABT": ["老龄化"], "KO": [], "PG": [], "WMT": [], "XOM": [], "JPM": [], "HD": [],
}
CHOSEN = ["AI", "SaaS"]  # 你看好的主题
START, END, SPLIT = "2016-01-01", "2025-12-31", "2021-01-01"

prices, metrics = {}, {}
for tk in THEMES:
    try:
        prices[tk] = data.load_yfinance(tk, START, END)
        annual = sec_edgar.annual_fundamentals(sec_edgar.fetch_company_facts(tk))
        metrics[tk] = tmg.fundamental_metrics(annual)
        print(f"{tk}: {len(annual)} 个财年")
    except Exception as e:
        print(f"跳过 {tk}: {e}")
        prices.pop(tk, None)
        metrics.pop(tk, None)

dates = pd.DatetimeIndex(sorted(set().union(*[p.index for p in prices.values()])))
parts = tmg.tmg_scores(metrics, dates, themes=THEMES, chosen_themes=CHOSEN)
technical = factors.compute(prices)["TA_动量"].reindex(dates)
score = tmg.six_a_score(parts["TMG"], technical, w_tmg=0.5)

# 第一步：先检验每个分数有没有预测力（只看样本内）
fwd = factors.forward_returns(prices, horizon=21).reindex(dates)
check = {"T": parts["T"], "M": parts["M"], "G": parts["G"], "TMG": parts["TMG"], "动量": technical, "6A总分": score}
print("\n===== 样本内 IC =====")
print(factors.ic_report({k: v.loc[:SPLIT] for k, v in check.items()}, fwd.loc[:SPLIT]))

# 第二步：组合回测
weights = factors.top_n_portfolio(score, n=5)
ret = factors.portfolio_returns(prices, weights)
opens = pd.DataFrame({tk: p["Open"] for tk, p in prices.items()})
bench = (opens.shift(-1) / opens - 1).mean(axis=1).dropna()

for label, sl in {"样本内": slice(None, SPLIT), "样本外": slice(SPLIT, None)}.items():
    print(f"\n===== {label} =====")
    print(pd.DataFrame({"6A前5": backtest._stats(ret.loc[sl], 0.0),
                        "等权全部": backtest._stats(bench.loc[sl], 0.0)}))

print("\n最新一期选股：", list(weights.iloc[-1][weights.iloc[-1] > 0].index))
