"""真人经验快速事件检验（Alpaca 日线 data/kline；VIX 来自 FRED，t 日收盘可得）。
收盘信号 → 次日开盘入场 → 持有 N 日后的收盘，单边 0.10% 成本；同一规则 N 日内只计一次（不重叠）；NW 用不重叠样本的普通 t 近似。"""
import sys
import numpy as np
import pandas as pd

ROOT = sys.argv[1] if len(sys.argv) > 1 else str(__import__("pathlib").Path(__file__).resolve().parents[1])
def k(t): return pd.read_csv(f"{ROOT}/data/kline/{t}.csv", index_col=0, parse_dates=True)
vix = pd.read_csv(f"{ROOT}/data/macro/fred_long.csv", parse_dates=["日期"]).set_index("日期")["VIX"].dropna()
COST = 0.002

def fwd(b, sig, n):
    o, c = b["Open"], b["Close"]
    idx = list(b.index); out = []; last = -10**9
    for d in sig[sig].index:
        i = idx.index(d)
        if i - last < n or i + 1 + n > len(idx) - 1:
            continue
        out.append(c.iloc[i + n] / o.iloc[i + 1] - 1 - COST); last = i
    return np.array(out)

def base(b, n):
    o, c = b["Open"].values, b["Close"].values
    r = [c[i + n] / o[i + 1] - 1 - COST for i in range(0, len(b) - n - 1, n)]
    return np.array(r)

def show(name, x, bb):
    if len(x) < 3:
        print(f"{name}: 样本 {len(x)}，太少"); return
    t = x.mean() / (x.std(ddof=1) / np.sqrt(len(x))) if x.std(ddof=1) > 0 else np.nan
    print(f"{name}: 样本 {len(x)}，平均 {x.mean():+.2%}，胜率 {(x > 0).mean():.0%}，t {t:.2f}｜基准 平均 {bb.mean():+.2%}，胜率 {(bb > 0).mean():.0%}")

for t in ["QQQ", "SPY"]:
    b = k(t); v = vix.reindex(b.index).ffill(); r = b["Close"].pct_change()
    ma200 = b["Close"].rolling(200).mean()
    print(f"\n== {t}（{b.index[0].date()}–{b.index[-1].date()}）")
    for n in (20, 60):
        bb = base(b, n)
        # 真人A：恐慌日左侧布局（指数单日跌 ≥3% 且 VIX ≥30）
        show(f"A 恐慌日买入 {n}日", fwd(b, (r <= -0.03) & (v >= 30), n), bb)
        # 真人A：不追大涨日（单日涨 ≥3% 的次日买）
        show(f"A 大涨日次日追买 {n}日", fwd(b, r >= 0.03, n), bb)
        # 真人C：确认条件（收盘站上 200 日线且 VIX<20，首次满足）
        ok = (b["Close"] > ma200) & (v < 20)
        show(f"C 站上200日+VIX<20 首日 {n}日", fwd(b, ok & ~ok.shift(1, fill_value=False), n), bb)
        # 真人B：恐慌中定投（VIX ≥30 的日子每 20 日买一次）
        show(f"B 恐慌期定投 {n}日", fwd(b, v >= 30, n), bb)
