"""主力资金榜（用户 2026-12-11：“重点分析主力资料”“也要用技术分析”）。

每天收盘后读 data/flow/*.csv（Alpaca 逐笔派生的大单 / 拆单 / 主动净流入）和 data/kline/*.csv，
把“主力在买 / 在卖”和技术位置放在一起看：
- 吸筹：股价 5 日下跌，但大单 5 日净买 → 主力逢低接
- 拉升：股价上涨 + 大单净买 + 站上 50 日线 → 资金确认趋势
- 派发：股价上涨，但大单 5 日净卖 → 主力逢高出
- 出逃：股价下跌 + 大单净卖 + 跌破 50 日线
输出 shared/主力资金榜.md、data/main_force_board.csv。💭 观察（0 票），不构成投资建议。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FLOW, KLINE = ROOT / "data/flow", ROOT / "data/kline"
MIN_TURNOVER = 50e6  # 20 日均成交额低于 5000 万美元不排名


def rsi(c: pd.Series, n: int = 14) -> float:
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n).mean()
    r = 100 - 100 / (1 + up / dn)
    return float(r.iloc[-1]) if len(r) else np.nan


def technical(k: pd.DataFrame) -> dict:
    """技术位置：均线、阶段、RSI、离 60 日低点。k 至少要有 Close / High / Low。"""
    c = pd.to_numeric(k["Close"], errors="coerce").dropna()
    if len(c) < 60:
        return {}
    m20, m50 = c.rolling(20).mean().iloc[-1], c.rolling(50).mean().iloc[-1]
    m200 = c.rolling(200).mean().iloc[-1] if len(c) >= 200 else np.nan
    m200_prev = c.rolling(200).mean().iloc[-21] if len(c) >= 220 else np.nan
    px = c.iloc[-1]
    if px > m50 and (np.isnan(m200) or (m50 > m200 and m200 >= m200_prev)):
        stage = "②上升"
    elif px < m50 and not np.isnan(m200) and m50 < m200 and px < m200:
        stage = "④下跌"
    elif px > m20 and px < m50:
        stage = "①筑底/转强" if c.tail(60).min() < c.tail(20).min() else "反弹"
    else:
        stage = "③震荡"
    lo60 = pd.to_numeric(k["Low"], errors="coerce").tail(60).min()
    return {"阶段": stage, "上20日": bool(px > m20), "上50日": bool(px > m50),
            "上200日": bool(px > m200) if not np.isnan(m200) else None,
            "RSI": round(rsi(c), 0), "离60日低%": round(100 * (px / lo60 - 1), 1),
            "50日线": round(float(m50), 2)}


def flow_stats(f: pd.DataFrame) -> dict:
    """主力资金：大单净买 1 / 5 / 20 日（金额、占成交额）、连续净买天数、拆单。"""
    t20 = f.tail(20)
    turn = float(pd.to_numeric(t20["成交额"], errors="coerce").mean())
    big = pd.to_numeric(f["大单净买"], errors="coerce").fillna(0)
    streak = 0
    for v in big.iloc[::-1]:
        if (v > 0) == (big.iloc[-1] > 0) and v != 0:
            streak += 1
        else:
            break
    split = pd.to_numeric(f.get("拆单净买", pd.Series(dtype=float)), errors="coerce").fillna(0)
    c = pd.to_numeric(f["收盘"], errors="coerce")
    return {"收盘": float(c.iloc[-1]), "5日涨跌%": round(100 * (c.iloc[-1] / c.iloc[-6] - 1), 1) if len(c) > 5 else np.nan,
            "大单1日$M": big.iloc[-1] / 1e6, "大单5日$M": big.tail(5).sum() / 1e6, "大单20日$M": big.tail(20).sum() / 1e6,
            "大单5日占成交%": 100 * big.tail(5).sum() / (turn * 5) if turn else np.nan,
            "拆单5日$M": split.tail(5).sum() / 1e6,
            "主动5日$M": pd.to_numeric(f["主动净流入"], errors="coerce").tail(5).sum() / 1e6,
            "连续": int(streak if big.iloc[-1] > 0 else -streak), "日均成交$M": turn / 1e6}


MIN_SHARE = 0.3  # 大单 5 日净买 / 5 日成交额 绝对值低于 0.3% 视为中性（噪音）


def classify(r: dict) -> str:
    big5, chg5, up50 = r.get("大单5日$M", 0), r.get("5日涨跌%", 0), r.get("上50日")
    if abs(r.get("大单5日占成交%", 0) or 0) < MIN_SHARE:
        return "➖ 中性"
    if big5 > 0 and chg5 < 0:
        return "🟢 吸筹"
    if big5 > 0 and chg5 >= 0:
        return "✅ 拉升" if up50 else "🟡 资金先行"
    if big5 < 0 and chg5 > 0:
        return "🟠 派发"
    return "🔴 出逃" if up50 is False else "⚠️ 流出"


def build(day: str | None = None) -> tuple[pd.DataFrame, str]:
    sec = pd.read_csv(ROOT / "data/sector_map.csv") if (ROOT / "data/sector_map.csv").exists() else pd.DataFrame()
    secmap = dict(zip(sec.iloc[:, 0], sec.iloc[:, 1])) if len(sec.columns) >= 2 else {}
    frames = {}
    for p in FLOW.glob("*.csv"):
        try:
            f = pd.read_csv(p)
        except Exception:
            continue
        if len(f) >= 25 and "大单净买" in f:
            frames[p.stem] = f
    if not frames:
        return pd.DataFrame(), ""
    last = pd.Series({t: f["日期"].iloc[-1] for t, f in frames.items()})
    if not day:
        vc = last.value_counts()
        day = vc.index[0] if vc.iloc[0] >= 50 else last.max()
    rows = []
    for t, f in frames.items():
        f = f[f["日期"] <= day]
        if len(f) < 25 or f["日期"].iloc[-1] != day:
            continue
        r = {"代码": t, "行业": secmap.get(t, ""), **flow_stats(f)}
        kp = KLINE / f"{t}.csv"
        if kp.exists():
            k = pd.read_csv(kp)
            k = k[k["日期"] <= day]
            r.update(technical(k))
        r["判断"] = classify(r)
        rows.append(r)
    return pd.DataFrame(rows), day


def daily_totals(n: int = 10) -> pd.DataFrame:
    rows = []
    for p in FLOW.glob("*.csv"):
        try:
            f = pd.read_csv(p, usecols=["日期", "大单净买", "主动净流入"]).tail(n + 5)
        except Exception:
            continue
        rows.append(f)
    if not rows:
        return pd.DataFrame()
    a = pd.concat(rows)
    g = a.groupby("日期").agg(只数=("大单净买", "size"), 大单=("大单净买", "sum"), 主动=("主动净流入", "sum"),
                             净买占比=("大单净买", lambda s: (s > 0).mean()))
    return g.tail(n)


def _m(v: float) -> str:
    return f"{v/100:+.1f} 亿" if abs(v) >= 100 else f"{v:+.0f} 百万"


def _row(r) -> str:
    ma = "".join(["20" if r.get("上20日") else "·", "/50" if r.get("上50日") else "/·", "/200" if r.get("上200日") else "/·"])
    return (f"| {r['代码']} | {r['判断']} | {r['收盘']:.2f} | {r['5日涨跌%']:+.1f}% | {_m(r['大单5日$M'])} | "
            f"{r['大单5日占成交%']:+.1f}% | {r['连续']:+d} | {_m(r['拆单5日$M'])} | {r.get('阶段', '')} | {ma} | {r.get('RSI', np.nan):.0f} |")


HEAD = ("| 代码 | 判断 | 收盘 | 5日 | 大单5日净买 | 占成交额 | 连续天数 | 拆单5日 | 阶段 | 站上均线 | RSI |\n"
        "|---|---|---:|---:|---:|---:|---:|---:|---|---|---:|")


def render(df: pd.DataFrame, day: str, totals: pd.DataFrame, focus: list[str], universe: int = 670) -> str:
    big1, big5 = df["大单1日$M"].sum(), df["大单5日$M"].sum()
    share = (df["大单1日$M"] > 0).mean() * 100
    liq = df[df["日均成交$M"] * 1e6 >= MIN_TURNOVER]
    n_acc = (liq["判断"] == "🟢 吸筹").sum()
    n_up = (liq["判断"] == "✅ 拉升").sum()
    n_out = liq["判断"].isin(["🔴 出逃", "⚠️ 流出"]).sum()
    tone = ("主力整体在买" if big5 > 0 and share >= 55 else "主力整体在卖" if big5 < 0 and share < 45 else "主力分化、换仓")
    L = [f"# 主力资金榜 · {day} 收盘（{len(df)} 只，覆盖 {100*len(df)/universe:.0f}%）", "",
         f"**结论：{tone}。** 当天大单合计 {_m(big1)}，{share:.0f}% 的股票大单净买；5 日合计 {_m(big5)}。"
         f"流动性够的 {len(liq)} 只里：🟢 吸筹 {n_acc}、✅ 拉升 {n_up}、🔴⚠️ 流出 {n_out}。", "",
         "读法：**吸筹** = 价跌、主力 5 日净买（逢低接）；**拉升** = 价涨、主力买、站上 50 日线（资金确认趋势）；"
         "**资金先行** = 主力在买但还没站上 50 日线；**中性** = 主力 5 日净买卖不到成交额的 0.3%；**派发** = 价涨、主力在卖；**出逃** = 价跌、主力卖、在 50 日线下。"
         "大单 = 单笔金额大的主动成交；拆单 = 疑似算法拆开的大单。💭 观察，未回测。", ""]
    if len(totals):
        L += ["## 全市场 10 天", "", "| 日期 | 只数 | 大单净买 | 主动净流入 | 大单净买的股票占比 |", "|---|---:|---:|---:|---:|"]
        for d, x in totals.iterrows():
            L.append(f"| {d} | {int(x['只数'])} | {_m(x['大单']/1e6)} | {_m(x['主动']/1e6)} | {100*x['净买占比']:.0f}% |")
        L.append("")
    if "行业" in df and df["行业"].astype(bool).any():
        s = df[df["行业"].astype(bool)].groupby("行业")[["大单1日$M", "大单5日$M"]].sum().sort_values("大单5日$M", ascending=False)
        L += ["## 行业（大单净买）", "", "| 行业 | 当天 | 5 日 |", "|---|---:|---:|"]
        L += [f"| {i} | {_m(x['大单1日$M'])} | {_m(x['大单5日$M'])} |" for i, x in s.iterrows()]
        L.append("")
    f = df[df["代码"].isin(focus)].sort_values("大单5日$M", ascending=False)
    if len(f):
        L += ["## 重点关注", "", HEAD] + [_row(r) for _, r in f.iterrows()] + [""]
    for title, sub in [("## 🟢 吸筹 / ✅ 拉升：主力 5 日净买最多（按占成交额）", liq[liq["大单5日$M"] > 0].nlargest(15, "大单5日占成交%")),
                       ("## 💰 主力 5 日净买金额最多", liq.nlargest(10, "大单5日$M")),
                       ("## 🔴 主力 5 日净卖最多（按占成交额）", liq[liq["大单5日$M"] < 0].nsmallest(15, "大单5日占成交%")),
                       ("## 🔁 连续 ≥3 天大单净买", liq[liq["连续"] >= 3].sort_values(["连续", "大单5日$M"], ascending=False).head(15))]:
        if len(sub):
            L += [title, "", HEAD] + [_row(r) for _, r in sub.iterrows()] + [""]
    L.append("数据：Alpaca 逐笔派生（`data/flow/`）+ 日 K（`data/kline/`）。不构成投资建议。")
    return "\n".join(L) + "\n"


def main() -> int:
    df, day = build(sys.argv[1] if len(sys.argv) > 1 else None)
    if df.empty:
        print("没有主力资金数据")
        return 0
    focus = [x for x in (ROOT / "focus.txt").read_text(encoding="utf-8").split() if x.isupper()] if (ROOT / "focus.txt").exists() else []
    md = render(df, day, daily_totals(), focus)
    (ROOT / "shared/主力资金榜.md").write_text(md, encoding="utf-8")
    df.round(2).to_csv(ROOT / "data/main_force_board.csv", index=False)
    print(md[:600])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
