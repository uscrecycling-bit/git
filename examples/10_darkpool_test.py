"""暗池信号检验：FINRA 每日场外卖空占比，到底能不能预测涨跌？

数据：FINRA Reg SHO 每日卖空量（CNMS 合并文件，免费官方数据），2021 年起。
信号（DIX 思路：场外“卖空”多为做市商卖给买方客户 → 占比高 ≈ 客户在买）：
  - 个股：5 日平均卖空占比 − 60 日平均（偏离越大越“偏多”）
  - 指数：S&P 500 成分股按成交额加权的卖空占比（≈ 个人版 DIX）
检验：
  1. 横截面：每周把 S&P 500 成分股按信号排名，和之后 5 / 21 个交易日收益做秩相关（IC），算 t 值；
     再看信号最高 1/5 和最低 1/5 的收益差。
  2. 时间序列：指数版 DIX 的高低，和 SPY 之后 5 / 21 天收益的关系（分 5 档）。
注意：成分股为今天名单（幸存者偏差）；不构成投资建议。
"""
from __future__ import annotations

import io
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quant_lab import pro_model as pm  # noqa: E402

START = "2021-01-01"
UA = {"User-Agent": "Mozilla/5.0 (research; quant-lab)"}


def fetch(day: pd.Timestamp, keep: set[str]) -> pd.DataFrame | None:
    url = f"https://cdn.finra.org/equity/regsho/daily/CNMSshvol{day:%Y%m%d}.txt"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
            txt = r.read().decode()
    except Exception:  # noqa: BLE001
        return None
    df = pd.read_csv(io.StringIO(txt), sep="|")
    df = df[df["Symbol"].isin(keep)]
    if df.empty:
        return None
    return pd.DataFrame({"Date": day, "Symbol": df["Symbol"].values,
                         "Short": pd.to_numeric(df["ShortVolume"], errors="coerce").values,
                         "Total": pd.to_numeric(df["TotalVolume"], errors="coerce").values})


def ic_series(signal: pd.DataFrame, fwd: pd.DataFrame, dates) -> pd.Series:
    out = {}
    for d in dates:
        a, b = signal.loc[d], fwd.loc[d]
        m = a.notna() & b.notna()
        if m.sum() > 50:
            out[d] = a[m].rank().corr(b[m].rank())
    return pd.Series(out)


def tstat(s: pd.Series) -> float:
    s = s.dropna()
    return float(s.mean() / (s.std(ddof=1) / np.sqrt(len(s)))) if len(s) > 5 and s.std() > 0 else np.nan


def main():
    uni = pm.load_universe()
    # FINRA 用点号写法（BRK.B），雅虎用横线（BRK-B）
    fin2yf = {t.replace("-", "."): t for t in uni["yf"]}
    keep = set(fin2yf) | {"SPY"}
    days = [d for d in pd.bdate_range(START, pd.Timestamp.today().normalize())]
    with ThreadPoolExecutor(16) as ex:
        parts = [p for p in ex.map(lambda d: fetch(d, keep), days) if p is not None]
    raw = pd.concat(parts, ignore_index=True)
    raw["Symbol"] = raw["Symbol"].map(lambda s: fin2yf.get(s, s))
    short = raw.pivot_table(index="Date", columns="Symbol", values="Short", aggfunc="sum")
    total = raw.pivot_table(index="Date", columns="Symbol", values="Total", aggfunc="sum")
    ratio = (short / total.replace(0, np.nan)).sort_index()
    print(f"FINRA 文件：{len(parts)} 个交易日（{ratio.index[0].date()} ~ {ratio.index[-1].date()}），{ratio.shape[1]} 只")

    px = pm.download_prices(list(ratio.columns), (pd.Timestamp(START) - pd.Timedelta(days=10)).strftime("%Y-%m-%d"))
    close = px["Close"].reindex(ratio.index).ffill(limit=3)
    cols = ratio.columns.intersection(close.columns)
    ratio, close = ratio[cols], close[cols]

    sig = ratio.rolling(5, min_periods=4).mean() - ratio.rolling(60, min_periods=40).mean()
    # 信号当天收盘后才知道（FINRA 晚上发布），从下一天收盘开始算收益
    fwd = {h: close.shift(-1 - h) / close.shift(-1) - 1 for h in (5, 21)}
    weekly = sig.index[sig.index.dayofweek == 4]
    weekly = [d for d in weekly if sig.loc[d].notna().sum() > 100]

    print("\n" + "=" * 66)
    print("一、个股横截面：暗池偏离信号 vs 之后收益（每周一次）")
    print("=" * 66)
    print("  持有期   周数   平均IC    t值    最高1/5−最低1/5（每期平均）  判断")
    for h, f in fwd.items():
        ic = ic_series(sig, f, weekly)
        spreads = []
        for d in weekly:
            a, b = sig.loc[d], f.loc[d]
            m = a.notna() & b.notna()
            if m.sum() > 100:
                q = pd.qcut(a[m].rank(method="first"), 5, labels=False)
                spreads.append(b[m][q == 4].mean() - b[m][q == 0].mean())
        sp = pd.Series(spreads)
        t = tstat(ic)
        verdict = "✅ 显著，方向符合“偏多”" if t > 2 else ("❌ 显著但方向相反" if t < -2 else "无效")
        print(f"  {h:>3}日   {len(ic):5d}  {ic.mean():+.4f}  {t:6.2f}   {sp.mean()*100:+.2f}%（t={tstat(sp):.2f}）          {verdict}")

    print("\n" + "=" * 66)
    print("二、指数版 DIX（成分股成交额加权卖空占比）vs SPY 之后收益")
    print("=" * 66)
    dollar = total[cols] * close
    dix = (short[cols] * close).sum(axis=1) / dollar.sum(axis=1)
    dix = dix[dollar.notna().sum(axis=1) > 300]
    spy = pm.download_prices(["SPY"], (pd.Timestamp(START) - pd.Timedelta(days=10)).strftime("%Y-%m-%d"))["Close"]["SPY"].reindex(dix.index).ffill()
    print(f"  DIX 现在 {dix.iloc[-1]*100:.1f}%，样本均值 {dix.mean()*100:.1f}%，样本范围 {dix.min()*100:.1f}%–{dix.max()*100:.1f}%")
    for h in (5, 21):
        f = spy.shift(-1 - h) / spy.shift(-1) - 1
        df = pd.DataFrame({"dix": dix, "f": f}).dropna()
        df["q"] = pd.qcut(df["dix"], 5, labels=["最低", "低", "中", "高", "最高"])
        g = df.groupby("q", observed=True)["f"].agg(["mean", "count", lambda x: (x > 0).mean()])
        # 重叠样本：用不重叠的每 h 天取一个点算 t
        nov = df.iloc[::h]
        hi, lo = nov[nov["q"] == "最高"]["f"], nov[nov["q"] == "最低"]["f"]
        se = np.sqrt(hi.var() / len(hi) + lo.var() / len(lo)) if len(hi) > 2 and len(lo) > 2 else np.nan
        t = (hi.mean() - lo.mean()) / se if se else np.nan
        print(f"\n  SPY 之后 {h} 日：")
        for q, r in g.iterrows():
            print(f"    DIX {q:<3}  平均 {r['mean']*100:+.2f}%  上涨概率 {r.iloc[2]*100:.0f}%  （{int(r['count'])} 天）")
        print(f"    最高档 − 最低档 = {(hi.mean()-lo.mean())*100:+.2f}%，不重叠样本 t = {t:.2f}")

    print("\n说明：IC = 信号排名和之后收益排名的相关系数；|t| > 2 才算显著。")
    print("样本只有 2021 年起约 5 年，指数层面的独立样本很少，结论要谨慎。不构成投资建议。")


if __name__ == "__main__":
    main()
