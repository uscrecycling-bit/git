"""#75 负 Gamma 之后波动是不是更大（用户 2026-12-30 同意）。规则先登记、后看结果，跑完不改。

信号：t 日 SqueezeMetrics GEX < 0（大盘，美元）。只在内存里用，不保存对方数据。GEX 收盘后公布，次日开盘前可用。
结果（都从 t+1 开盘起，SPY 日线，Alpaca 派生）：
  主：未来 5 天波动 = sqrt(mean(r²))，第一天用 开盘→收盘，后四天用 收盘→收盘
  次：未来 1 天波动 = t+1 的 |ln(高/低)|
判断（主结果，全部满足才算“有用”）：
  回归 ln(未来波动) = a + b·负Gamma + c·ln(VIX) + d·ln(过去5天波动) + e·ln(过去22天波动)
  1) 全期 b > 0 且双侧 p < 0.01（Newey–West）；2) 2016–2020 和 2021–2026 两段 b 都 > 0 且 p < 0.05；
  3) 样本外（2021 年起，每天只用以前已到期的数据重估）加上负 Gamma 后，平方误差更小且差值 p < 0.05；
  4) 两段各至少 60 个负 Gamma 日，不够就写“样本不足”。
GEX 高低连续值、1 天结果、只比平均数，都只作参考，不改变结论。0 票，PRODUCTION_WEIGHT = 0.0。
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
SPLIT = pd.Timestamp("2021-01-01")


def ols_nw(y, X, lags):
    XtX = np.linalg.inv(X.T @ X)
    b = XtX @ X.T @ y
    u = (y - X @ b)[:, None] * X
    S = u.T @ u
    for k in range(1, lags + 1):
        G = u[k:].T @ u[:-k]
        S += (1 - k / (lags + 1)) * (G + G.T)
    se = np.sqrt(np.diag(XtX @ S @ XtX) * len(y) / (len(y) - X.shape[1]))
    return b, b / se


def pval(t):
    return math.erfc(abs(t) / math.sqrt(2))


def frame(gex: pd.Series, spy: pd.DataFrame, vix: pd.Series) -> pd.DataFrame:
    d = spy[["Open", "High", "Low", "Close"]].copy()
    r = np.log(d.Close).diff()
    o = np.log(d.Close / d.Open)
    d["v5"] = np.sqrt((o.shift(-1) ** 2 + sum(r.shift(-k) ** 2 for k in range(2, 6))) / 5)
    d["v1"] = np.log(d.High / d.Low).shift(-1)
    d["p5"] = np.sqrt((r ** 2).rolling(5).mean())
    d["p22"] = np.sqrt((r ** 2).rolling(22).mean())
    d["vix"] = vix.reindex(d.index)
    d["gex"] = gex.reindex(d.index)
    d["r5"] = np.log(d.Close.shift(-5) / d.Open.shift(-1))
    return d


def design(d, extra):
    base = [np.ones(len(d)), np.log(d.vix), np.log(d.p5), np.log(d.p22)]
    return np.column_stack(base + extra)


def report(d: pd.DataFrame, y: str, lags: int) -> dict:
    d = d.dropna(subset=["gex", "vix", "p5", "p22", y])
    d = d[(d[y] > 0) & (d.p5 > 0)]
    d = d.assign(neg=(d.gex < 0).astype(float), ly=np.log(d[y]))
    out = {}
    for name, s in (("全期", d), ("2016–2020", d[d.index < SPLIT].iloc[:-5]), ("2021–2026", d[d.index >= SPLIT])):
        n = int(s.neg.sum())
        a, b = s[s.neg == 1], s[s.neg == 0]
        raw, traw = ols_nw(s.ly.values, np.column_stack([np.ones(len(s)), s.neg]), lags)
        b1, t1 = ols_nw(s.ly.values, design(s, [s.neg.values]), lags)
        z = (s.gex - s.gex.mean()) / s.gex.std()
        b2, t2 = ols_nw(s.ly.values, design(s, [z.values]), lags)
        out[name] = {"n": len(s), "neg": n, "b": b1[-1], "t": t1[-1], "p": pval(t1[-1])}
        print(f"  {name}：{len(s)} 天，负 Gamma {n} 天（{n / len(s):.1%}），{s.index.min():%Y-%m-%d} ~ {s.index.max():%Y-%m-%d}")
        print(f"    平均波动 负 {a[y].mean():.3%} / 正 {b[y].mean():.3%}；中位 {a[y].median():.3%} / {b[y].median():.3%}；VIX 均值 {a.vix.mean():.1f} / {b.vix.mean():.1f}")
        print(f"    不控制 VIX：波动 ×{math.exp(raw[1]):.2f}（t {traw[1]:.2f}）")
        print(f"    控制 VIX 和过去波动：×{math.exp(b1[-1]):.2f}（t {t1[-1]:.2f}，p {pval(t1[-1]):.4f}）；连续 GEX 每高 1 个标准差 ×{math.exp(b2[-1]):.2f}（t {t2[-1]:.2f}）")
    # 样本外：预测 t 日时，只用结果已经走完的行
    gap = 5 if y == "v5" else 1
    e0, e1, idx = [], [], []
    X0, X1, Y = design(d, []), design(d, [d.neg.values]), d.ly.values
    for i in range(len(d)):
        if d.index[i] < SPLIT:
            continue
        j = i - gap
        c0 = np.linalg.lstsq(X0[:j], Y[:j], rcond=None)[0]
        c1 = np.linalg.lstsq(X1[:j], Y[:j], rcond=None)[0]
        e0.append((Y[i] - X0[i] @ c0) ** 2); e1.append((Y[i] - X1[i] @ c1) ** 2); idx.append(d.neg.iloc[i])
    e0, e1 = np.array(e0), np.array(e1)
    _, t = ols_nw(e0 - e1, np.ones((len(e0), 1)), lags)
    out["oos"] = {"gain": 1 - e1.mean() / e0.mean(), "t": t[0], "p": pval(t[0])}
    print(f"  样本外 {len(e0)} 天：加上负 Gamma 误差减少 {out['oos']['gain']:.2%}（t {t[0]:.2f}，p {out['oos']['p']:.4f}）")
    return out


def verdict(o: dict) -> str:
    a, b, c = o["全期"], o["2016–2020"], o["2021–2026"]
    if min(b["neg"], c["neg"]) < 60:
        return "样本不足"
    ok = a["b"] > 0 and a["p"] < .01 and all(x["b"] > 0 and x["p"] < .05 for x in (b, c)) and o["oos"]["gain"] > 0 and o["oos"]["p"] < .05
    return "有用（比只看 VIX 和过去波动更好）" if ok else "没有通过"


def main():
    from options_free import load_sm_gex
    spy = pd.read_csv(ROOT / "data/kline/SPY.csv", parse_dates=["日期"]).set_index("日期")
    v = pd.read_csv(ROOT / "data/macro/vix_family_long.csv")
    dc = v.columns[0]
    vc = next(c for c in v.columns if c.upper() in ("VIX", "VIX_CLOSE", "VIX收盘"))
    vix = pd.Series(pd.to_numeric(v[vc], errors="coerce").values, index=pd.to_datetime(v[dc]))
    d = frame(load_sm_gex()["gex"], spy, vix)
    print("#75 负 Gamma 之后波动是不是更大")
    print("主结果：未来 5 天波动"); o = report(d, "v5", 10)
    print("次结果（参考）：未来 1 天高低幅度"); report(d, "v1", 5)
    s = d.dropna(subset=["gex", "r5"]); g = s.gex < 0
    _, t = ols_nw(s.r5.values, np.column_stack([np.ones(len(s)), g.astype(float)]), 10)
    print(f"方向（参考）：未来 5 天平均涨跌 负 {s.r5[g].mean():.2%} / 正 {s.r5[~g].mean():.2%}（差值 t {t[1]:.2f}）")
    last = d.gex.dropna()
    print(f"最近：{last.index[-1]:%Y-%m-%d} GEX {'负' if last.iloc[-1] < 0 else '正'}")
    print("结论：", verdict(o), "｜观察，0 票，PRODUCTION_WEIGHT = 0.0")


if __name__ == "__main__":
    main()
