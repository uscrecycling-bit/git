"""VCP（波动收缩形态，Minervini）突破检验：S&P 500 成分股，2016 至今。

机械化定义（每天收盘后判断，只用当时已知数据）：
  1. 趋势模板：收盘 > 50 日线 > 150 日线 > 200 日线；200 日线比 1 个月前高；
     收盘 ≥ 52 周低点 × 1.3；收盘 ≥ 52 周高点 × 0.75
  2. 波动收缩：最近 60 天分三段（60–40、40–20、20–0 天前），每段振幅（最高−最低）/最高 依次变小，
     最后一段振幅 < 10%
  3. 量能萎缩：前一天的 10 日均量 < 50 日均量 × 0.75
  4. 突破：收盘 > 前 20 天最高价（枢轴点），且当天成交量 ≥ 50 日均量 × 1.5
同一只股票 20 天内只算第一次。

对照组：
  A. 普通放量突破：只要第 4 条（突破前 20 日高点 + 放量），不要求 1–3
  B. 趋势模板 + 突破：满足 1 和 4，不要求收缩和缩量
看 VCP 有没有在“普通突破”之上带来额外的好处。

结果：之后 5 / 21 / 63 天相对全市场等权平均的超额收益；以及 Minervini 式交易：
  次日开盘买入，止损 −8%，目标 +20%，最多持有 63 天，先碰到哪个算哪个。
注意：当前成分股名单有幸存者偏差（对“突破后继续涨”的结论偏乐观）。不构成投资建议。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quant_lab import pro_model as pm  # noqa: E402


def signals(c: pd.DataFrame, h: pd.DataFrame, l: pd.DataFrame, v: pd.DataFrame) -> dict[str, pd.DataFrame]:
    ma50, ma150, ma200 = (c.rolling(n, min_periods=int(n * .8)).mean() for n in (50, 150, 200))
    lo52, hi52 = l.rolling(252, min_periods=200).min(), h.rolling(252, min_periods=200).max()
    trend = (c > ma50) & (ma50 > ma150) & (ma150 > ma200) & (ma200 > ma200.shift(21)) & (c >= lo52 * 1.3) & (c >= hi52 * 0.75)

    def depth(a, b):  # a..b 天前这一段的振幅
        hh = h.shift(b).rolling(a - b, min_periods=int((a - b) * .8)).max()
        ll = l.shift(b).rolling(a - b, min_periods=int((a - b) * .8)).min()
        return (hh - ll) / hh

    d1, d2, d3 = depth(61, 41), depth(41, 21), depth(21, 1)
    contract = (d1 > d2) & (d2 > d3) & (d3 < 0.10)
    v50 = v.rolling(50, min_periods=40).mean()
    dry = (v.rolling(10, min_periods=8).mean() < v50 * 0.75).shift(1, fill_value=False)
    pivot = h.shift(1).rolling(20, min_periods=15).max()
    brk = (c > pivot) & (v >= v50.shift(1) * 1.5)
    return {"VCP 突破": trend & contract & dry & brk, "趋势模板+突破": trend & brk, "普通放量突破": brk}


def dedupe(sig: pd.DataFrame, gap: int = 20) -> pd.DataFrame:
    out = pd.DataFrame(False, index=sig.index, columns=sig.columns)
    arr = sig.to_numpy()
    res = out.to_numpy()
    for j in range(arr.shape[1]):
        last = -10**9
        for i in np.flatnonzero(arr[:, j]):
            if i - last >= gap:
                res[i, j] = True
                last = i
    return pd.DataFrame(res, index=sig.index, columns=sig.columns)


def trade_outcome(o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray, i: int, stop=.08, tgt=.20, hold=63):
    if i + 1 >= len(o) or not np.isfinite(o[i + 1]):
        return np.nan, ""
    e = o[i + 1]
    for k in range(i + 1, min(i + 1 + hold, len(o))):
        if l[k] <= e * (1 - stop):
            return -stop, "止损"
        if h[k] >= e * (1 + tgt):
            return tgt, "止盈"
    k = min(i + hold, len(c) - 1)
    return c[k] / e - 1, "到期"


def main():
    uni = pm.load_universe()
    px = pm.download_prices(uni["yf"].tolist(), "2015-01-01")
    C, H, L, V, O = px["Close"], px["High"], px["Low"], px["Volume"].reindex_like(px["Close"]), px["Open"]
    sigs = {k: dedupe(s.fillna(False)) for k, s in signals(C, H, L, V).items()}
    start = pd.Timestamp("2016-01-01")
    rows, trades = [], {}
    for h_ in (5, 21, 63):
        fwd = C.shift(-1 - h_) / C.shift(-1) - 1
        ex = fwd.sub(fwd.mean(axis=1), axis=0)
        for name, s in sigs.items():
            vals = ex.where(s).loc[start:].stack().dropna()
            m = vals.groupby(vals.index.get_level_values(0).to_period("M")).mean()
            t = m.mean() / (m.std(ddof=1) / np.sqrt(len(m))) if len(m) > 2 else np.nan
            rows.append({"组": name, "持有": f"{h_}日", "次数": len(vals), "平均超额": vals.mean(), "跑赢比例": (vals > 0).mean(), "月度t": t})
    for name, s in sigs.items():
        res = []
        for tk in s.columns:
            idx = np.flatnonzero(s[tk].to_numpy() & (s.index >= start))
            if not len(idx):
                continue
            o, h, l, c = (x[tk].to_numpy(float) for x in (O, H, L, C))
            for i in idx:
                r, how = trade_outcome(o, h, l, c, i)
                if np.isfinite(r):
                    res.append((s.index[i], tk, r, how))
        trades[name] = pd.DataFrame(res, columns=["日期", "代码", "收益", "结果"])

    R = pd.DataFrame(rows)
    print(f"VCP 突破检验：{C.shape[1]} 只 S&P 500 成分股，{start.date()} ~ {C.index[-1].date()}\n")
    print("一、突破后相对全市场的超额收益（次日收盘起算）")
    print("  组别            持有    次数   平均超额  跑赢比例  月度t")
    for _, r in R.iterrows():
        print(f"  {r['组']:<12} {r['持有']:>5} {r['次数']:7d} {r['平均超额']*100:+8.2f}% {r['跑赢比例']*100:7.0f}% {r['月度t']:7.2f}")
    print("\n二、Minervini 式交易（次日开盘买，−8% 止损，+20% 止盈，最多 63 天）")
    print("  组别            次数   止盈比例  止损比例  到期比例  平均每笔   期望(每笔)")
    for name, t in trades.items():
        if t.empty:
            continue
        vc = t["结果"].value_counts(normalize=True)
        print(f"  {name:<12} {len(t):6d}   {vc.get('止盈', 0)*100:6.0f}%   {vc.get('止损', 0)*100:6.0f}%   {vc.get('到期', 0)*100:6.0f}%  "
              f"{t['收益'].mean()*100:+7.2f}%")
    v = trades.get("VCP 突破")
    if v is not None and len(v):
        v["年"] = v["日期"].dt.year
        print("\n  VCP 按年份：" + "；".join(f"{y} {len(g)}笔 {g['收益'].mean()*100:+.1f}%" for y, g in v.groupby("年")))
        recent = v.sort_values("日期").tail(12)
        print("  最近的 VCP 突破：" + "，".join(f"{r['代码']} {r['日期'].date()}" for _, r in recent.iterrows()))
    today = {k: list(s.columns[s.iloc[-1].to_numpy()]) for k, s in sigs.items()}
    print(f"\n三、最新交易日（{C.index[-1].date()}）触发 VCP 突破：{', '.join(today['VCP 突破']) or '无'}")
    print("\n说明：月度 t 把同月多笔合并，减少高估；|t| > 2 才算显著。成分股为当前名单，有幸存者偏差。不构成投资建议。")


if __name__ == "__main__":
    main()
