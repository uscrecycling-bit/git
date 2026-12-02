"""大盘反转检验：现在的反弹是不是真正见底？

1. 指数层面：低点、二次探底、O'Neil 跟进日
2. 成分股广度（S&P 500）：站上均线比例、新高新低、90% 日、Zweig 广度冲刺
3. 历史类比：过去 30 多年里"跌了这么多、又反弹了这么多"之后，1/3/6 个月表现如何，
   并和随机抽同样多个日子比较（自助法），看是不是运气。

只描述和检验，不构成投资建议。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant_lab import pro_model as pm  # noqa: E402
from quant_lab import reversal as rv  # noqa: E402

INDICES = ["SPY", "QQQ", "IWM", "DIA"]


def pct(x):
    return "—" if pd.isna(x) else f"{x*100:+.1f}%"


def bootstrap_p(all_fwd: pd.Series, k: int, observed: float, n: int = 5000, seed: int = 0) -> float:
    """随机抽 k 个日子算平均收益，比观察到的事件平均还高的比例（单边 p 值）。"""
    rng = np.random.default_rng(seed)
    vals = all_fwd.dropna().values
    if k == 0 or len(vals) < k:
        return float("nan")
    sims = rng.choice(vals, size=(n, k), replace=True).mean(axis=1)
    return float((sims >= observed).mean())


def main():
    import yfinance as yf

    print("=" * 64)
    print("一、指数：低点、二次探底、跟进日")
    print("=" * 64)
    hist = {}
    for tk in INDICES:
        df = yf.Ticker(tk).history(period="max", auto_adjust=True)
        df.index = df.index.tz_localize(None)
        hist[tk] = df
        c, v = df["Close"], df["Volume"]
        d, low = rv.recent_low(c, 60)
        hi = c.iloc[-260:].max()
        rt = rv.low_retest(c, d)
        ftd = rv.follow_through_day(c, v, d)
        days = len(c.loc[d:]) - 1
        print(f"\n{tk}  收盘 {c.iloc[-1]:.2f}（{c.index[-1].date()}）")
        print(f"  近 60 天最低收盘 {low:.2f}（{d.date()}），比 52 周最高收盘 {hi:.2f} 低 {pct(low/hi-1)}")
        print(f"  低点后 {days} 个交易日，已反弹 {pct(rt['距低点'])}；跌破低点：{'是' if rt['跌破低点'] else '否'}")
        if ftd is not None:
            n = len(c.loc[d:ftd])
            print(f"  跟进日：{ftd.date()}（低点后第 {n} 天，涨 {pct(c.pct_change().loc[ftd])}，放量）")
        else:
            print("  跟进日：还没有出现（规则：低点后第 4 天起，单日涨 ≥1.25% 且成交量高于前一天）")

    print("\n" + "=" * 64)
    print("二、S&P 500 成分股广度")
    print("=" * 64)
    uni = pm.load_universe()
    px = pm.download_prices(uni["yf"].tolist(), start=(pd.Timestamp.today() - pd.Timedelta(days=550)).strftime("%Y-%m-%d"))
    close, vol = px["Close"], px["Volume"]
    close = close.loc[:, close.notna().sum() > 200]
    br = rv.breadth_series(close, vol)
    spy_low = rv.recent_low(hist["SPY"]["Close"], 60)[0]
    snap_days = [spy_low] + [br.index[-1]]
    cols = ["站上20日线%", "站上50日线%", "站上200日线%", "52周新高", "52周新低", "上涨占比"]
    look = br.loc[br.index.isin(snap_days) | (br.index >= br.index[-6]), cols]
    print(f"  成分股数：{close.shape[1]}（当前名单，含幸存者偏差）")
    print("  日期          " + "  ".join(f"{c:>8}" for c in cols))
    for d, r in look.iterrows():
        tag = " ← SPY 低点" if d == spy_low else ""
        print(f"  {d.date()}  " + "  ".join(
            f"{r[c]:8.0f}" if c in ("52周新高", "52周新低") else (f"{r[c]*100:7.0f}%" if c == "上涨占比" else f"{r[c]:7.0f}%")
            for c in cols) + tag)
    ad = br["涨跌线"]
    print(f"  涨跌线（上涨家数−下跌家数累计）：近 10 天变化 {ad.iloc[-1]-ad.iloc[-11]:+.0f}，自 SPY 低点起 {ad.iloc[-1]-ad.loc[spy_low]:+.0f}")

    uv = rv.up_volume_days(br, br.index[-60])
    print("\n  近 60 天的 90% 日（上涨/下跌股成交量占 ≥90%）：")
    if len(uv):
        for d, r in uv.iterrows():
            print(f"    {d.date()}  {r['方向']}  上涨成交占比 {r['上涨成交占比']*100:.0f}%")
    else:
        print("    没有")
    print("  参考：连续下跌 90% 日之后出现上涨 90% 日，常被看作抛售衰竭；两个上涨 90% 日更强。")

    zt = rv.zweig_thrust(br)
    zdates = zt[zt].index
    ema = br["上涨占比"].ewm(span=10, adjust=False).mean()
    print(f"\n  Zweig 广度冲刺：上涨占比 10 日均值现在 {ema.iloc[-1]:.3f}，近 30 天最低 {ema.iloc[-30:].min():.3f}"
          f"（触发条件：10 天内从 <0.40 升到 >0.615）")
    print("  近 1 年触发日期：" + (", ".join(str(d.date()) for d in zdates[zdates >= br.index[-252]]) or "没有"))

    print("\n" + "=" * 64)
    print("三、历史类比：跌了这么多、又反弹这么多之后")
    print("=" * 64)
    for tk in INDICES:
        c = hist[tk]["Close"]
        d, low = rv.recent_low(c, 60)
        hi = c.loc[:d].iloc[-252:].max()
        dd_now = low / hi - 1
        reb_now = c.iloc[-1] / low - 1
        dd_th = max(0.05, round(-dd_now * 0.8, 2))
        reb_th = max(0.03, round(reb_now * 0.8, 2))
        ev, summ = rv.analog_study(c, drawdown=dd_th, rebound=reb_th)
        print(f"\n{tk}（数据自 {c.index[0].date()}）：这次回撤 {pct(dd_now)}，反弹 {pct(reb_now)}")
        print(f"  条件：低点比一年高点低 ≥{dd_th*100:.0f}%，且已从低点反弹 ≥{reb_th*100:.0f}%（15 天内的低点）；同一段行情只算一次")
        print("  持有期  次数  事件平均  中位数  上涨概率  最差     全部日子平均  全部上涨概率  随机抽样p值")
        for _, r in summ.iterrows():
            h = int(r["持有期"].rstrip("日"))
            fwd = c.shift(-h) / c - 1
            p = bootstrap_p(fwd, int(r["事件次数"]), r["事件平均"]) if r["事件次数"] else float("nan")
            print(f"  {r['持有期']:>5}  {int(r['事件次数']):>4}  {pct(r['事件平均']):>8}  {pct(r['事件中位数']):>7}"
                  f"  {r['事件上涨概率']*100 if pd.notna(r['事件上涨概率']) else float('nan'):6.0f}%  {pct(r['事件最差']):>7}"
                  f"  {pct(r['全部日子平均']):>11}  {r['全部上涨概率']*100:10.0f}%  {p:9.2f}")
        if len(ev):
            last = ev.tail(8)
            print("  最近几次：" + "；".join(f"{r['日期'].date()} 后3月 {pct(r['63日后'])}" for _, r in last.iterrows()))

    print("\n说明：p 值是随机抽同样多个日子、平均收益不低于事件平均的比例；< 0.05 才算比随便哪天买更好。")
    print("事件次数少（十几次）时结论很不稳定。只描述历史，不构成投资建议。")


if __name__ == "__main__":
    main()
