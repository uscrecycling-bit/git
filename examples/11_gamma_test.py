"""Gamma / 期权墙检验：用真实历史期权链（philippdubach/options-data，免费，2008–2025）。

每只股票、每天，用 45 天内到期的期权：
  call wall = 现价上方看涨未平仓量（OI）最大的行权价
  put wall  = 现价下方看跌 OI 最大的行权价
  净 GEX    = Σ gamma × OI × 100 × 现价² × 1%（看涨记正、看跌记负；常见的“做市商持有客户卖出的看涨、
             卖给客户看跌”假设），再除以 20 日平均成交额做标准化，便于跨股票比较
用前一天收盘后的数据，检验之后的走势（不偷看）：

1. 期权墙挡不挡得住：价格从下方靠近 call wall（1% 以内）后 5 天内突破 1% 的比例，
   对比把墙平移 ±3% / ±5% 的假价位；put wall 同理（从上方靠近、跌破）。
2. Gamma 正负与波动：按净 GEX 在该股票自身历史中的分位分 5 档，比较之后 5 天实际波动 / 之前 20 天实际波动。
   传统说法：GEX 为负 → 做市商追涨杀跌 → 波动放大。
3. Gamma 与收益：同样分 5 档，看之后 5 / 21 天收益。

数据许可：作者称“供教育和研究用”，未注明来源和许可证；这里只用于研究，不再分发原始数据。
不构成投资建议。
"""
from __future__ import annotations

import os
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://static.philippdubach.com/data/options"
TICKERS = os.environ.get("GAMMA_TICKERS", "spy qqq aapl msft nvda tsla amzn meta googl amd nflx avgo jpm iwm").split()
START = os.environ.get("GAMMA_START", "2016-01-01")
MAX_DTE = 45
SHIFTS = (-0.05, -0.03, 0.03, 0.05)


def download(t: str, kind: str, dest: Path) -> Path:
    p = dest / f"{t}_{kind}.parquet"
    if not p.exists():
        req = urllib.request.Request(f"{BASE}/{t}/{kind}.parquet", headers={"User-Agent": "Mozilla/5.0 (research)"})
        with urllib.request.urlopen(req, timeout=600) as r, open(p, "wb") as f:
            while chunk := r.read(1 << 22):
                f.write(chunk)
    return p


def per_ticker(t: str, tmp: Path) -> pd.DataFrame | None:
    import duckdb

    op = download(t, "options", tmp)
    up = download(t, "underlying", tmp)
    con = duckdb.connect()
    agg = con.execute(f"""
        SELECT date, type, strike, SUM(open_interest) AS oi, SUM(gamma * open_interest) AS g
        FROM read_parquet('{op}')
        WHERE date >= DATE '{START}' AND expiration > date AND expiration <= date + INTERVAL {MAX_DTE} DAY
              AND open_interest > 0
        GROUP BY date, type, strike
    """).df()
    und = con.execute(f"SELECT date, close, adjusted_close, volume FROM read_parquet('{up}') WHERE date >= DATE '{START}' ORDER BY date").df()
    con.close()
    op.unlink(missing_ok=True)
    if agg.empty or und.empty:
        return None
    agg["date"] = pd.to_datetime(agg["date"])
    und["date"] = pd.to_datetime(und["date"])
    und = und.set_index("date").sort_index()
    spot = und["close"]
    rows = []
    for d, g in agg.groupby("date"):
        if d not in spot.index:
            continue
        s = float(spot.loc[d])
        g = g[(g["strike"] > 0.5 * s) & (g["strike"] < 1.5 * s)]
        c, p = g[g["type"] == "call"], g[g["type"] == "put"]
        ca, pb = c[c["strike"] > s], p[p["strike"] < s]
        gex = (c["g"].sum() - p["g"].sum()) * 100 * s * s * 0.01
        rows.append({"date": d, "call_wall": ca.loc[ca["oi"].idxmax(), "strike"] if len(ca) else np.nan,
                     "put_wall": pb.loc[pb["oi"].idxmax(), "strike"] if len(pb) else np.nan,
                     "gex": gex, "call_oi": c["oi"].sum(), "put_oi": p["oi"].sum()})
    w = pd.DataFrame(rows).set_index("date").sort_index()
    df = und.join(w, how="left")
    df["ticker"] = t.upper()
    dv = (df["close"] * df["volume"]).rolling(20, min_periods=10).mean()
    df["gex_n"] = df["gex"] / dv
    return df


def wall_events(df: pd.DataFrame, col: str, side: str, horizon: int = 5, look: int = 5) -> tuple[int, int, int, int]:
    c = df["close"]
    prev_max = c.shift(1).rolling(look).max()
    prev_min = c.shift(1).rolling(look).min()
    fut_max = c[::-1].rolling(horizon).max()[::-1].shift(-1)
    fut_min = c[::-1].rolling(horizon).min()[::-1].shift(-1)
    base = df[col].shift(1)  # 昨天收盘后已知的墙

    def count(L):
        ok = L.notna() & fut_max.notna()
        if side == "res":
            ev = ok & (c >= L * 0.99) & (c < L) & (prev_max < L * 0.99)
            hit = fut_max > L * 1.01
        else:
            ev = ok & (c > L) & (c <= L * 1.01) & (prev_min > L * 1.01)
            hit = fut_min < L * 0.99
        return int(ev.sum()), int((ev & hit).sum())

    n, b = count(base)
    pn = pb = 0
    for s in SHIFTS:
        x, y = count(base * (1 + s))
        pn += x
        pb += y
    return n, b, pn, pb


def main():
    tmp = Path(os.environ.get("RUNNER_TEMP", "/tmp")) / "opt"
    tmp.mkdir(parents=True, exist_ok=True)
    frames = []
    for t in TICKERS:
        try:
            df = per_ticker(t, tmp)
            if df is not None:
                frames.append(df)
                print(f"  {t.upper()}: {df['gex'].notna().sum()} 天期权数据（{df.index[0].date()} ~ {df.index[-1].date()}）", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"  {t.upper()} 失败：{e}", flush=True)
    if not frames:
        print("没有数据")
        return

    print("\n" + "=" * 70)
    print("一、期权墙挡不挡得住（靠近后 5 天内突破 1% 的比例；真墙 vs 平移 ±3%/±5% 的假墙）")
    print("=" * 70)
    tot = {"res": [0, 0, 0, 0], "sup": [0, 0, 0, 0]}
    per = []
    for df in frames:
        for col, side in (("call_wall", "res"), ("put_wall", "sup")):
            n, b, pn, pb = wall_events(df, col, side)
            tot[side] = [a + x for a, x in zip(tot[side], (n, b, pn, pb))]
            if n >= 5 and pn >= 5:
                per.append({"t": df["ticker"].iloc[0], "side": side, "d": b / n - pb / pn})
    perd = pd.DataFrame(per)
    for side, name in (("res", "call wall 当阻力"), ("sup", "put wall 当支撑")):
        n, b, pn, pb = tot[side]
        d = perd[perd["side"] == side]["d"]
        t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 2 else np.nan
        verdict = "✅ 真墙更挡得住" if t < -2 else ("❌ 真墙反而更容易被突破" if t > 2 else "无显著差别")
        print(f"  {name}：测试 {n} 次，真墙突破率 {b/n*100:.1f}%，假墙 {pb/pn*100:.1f}%，"
              f"差 {(b/n-pb/pn)*100:+.1f} 个百分点；跨 {len(d)} 只股票配对 t = {t:.2f}  {verdict}")

    print("\n" + "=" * 70)
    print("二、净 GEX 分档 vs 之后波动（之后 5 天实际波动 ÷ 之前 20 天实际波动）")
    print("=" * 70)
    allp = []
    for df in frames:
        r = df["adjusted_close"].pct_change()
        x = pd.DataFrame(index=df.index)
        x["q"] = df["gex_n"].shift(0).rank(pct=True)  # 当天收盘后已知
        x["vol_ratio"] = r[::-1].rolling(5).std()[::-1].shift(-1) / r.rolling(20).std()
        x["f5"] = df["adjusted_close"].shift(-6) / df["adjusted_close"].shift(-1) - 1
        x["f21"] = df["adjusted_close"].shift(-22) / df["adjusted_close"].shift(-1) - 1
        x["neg"] = df["gex"] < 0
        x["ticker"] = df["ticker"]
        allp.append(x.dropna(subset=["q"]))
    P = pd.concat(allp)
    P["档"] = pd.cut(P["q"], [0, .2, .4, .6, .8, 1.0], labels=["最负/最低", "低", "中", "高", "最高"], include_lowest=True)
    g = P.groupby("档", observed=True).agg(天数=("vol_ratio", "size"), 波动比=("vol_ratio", "mean"),
                                           之后5日=("f5", "mean"), 之后21日=("f21", "mean"))
    for k, r in g.iterrows():
        print(f"  GEX {k:<6}  {int(r['天数']):6d} 天   波动比 {r['波动比']:.3f}   之后5日 {r['之后5日']*100:+.2f}%   之后21日 {r['之后21日']*100:+.2f}%")
    # 按股票配对：最低档 − 最高档
    pairs = P.groupby("ticker").apply(lambda d: pd.Series({
        "dv": d[d["q"] <= .2]["vol_ratio"].mean() - d[d["q"] > .8]["vol_ratio"].mean(),
        "d5": d[d["q"] <= .2]["f5"].mean() - d[d["q"] > .8]["f5"].mean()}), include_groups=False)

    def tt(s):
        s = s.dropna()
        return s.mean() / (s.std(ddof=1) / np.sqrt(len(s))) if len(s) > 2 else np.nan

    print(f"\n  最低档 − 最高档（逐只股票配对，{len(pairs)} 只）：波动比 {pairs['dv'].mean():+.3f}（t = {tt(pairs['dv']):.2f}），"
          f"之后5日收益 {pairs['d5'].mean()*100:+.2f}%（t = {tt(pairs['d5']):.2f}）")
    neg = P.groupby("neg")["vol_ratio"].mean()
    print(f"  净 GEX 为负的日子：波动比 {neg.get(True, np.nan):.3f}；为正：{neg.get(False, np.nan):.3f}；"
          f"负 GEX 天数占比 {P['neg'].mean()*100:.0f}%")

    out = ROOT / "backtests" / "results"
    g.to_csv(out / "gamma_test_quintiles.csv", encoding="utf-8-sig")
    print("\n说明：波动比 > 1 表示之后比之前更波动；配对 t 值 |t| > 2 才算显著。")
    print("GEX 用的是常见的做市商持仓假设，真实持仓未知；OI 为当日数据，可能含次日才公布的部分，结论要谨慎。不构成投资建议。")


if __name__ == "__main__":
    main()
