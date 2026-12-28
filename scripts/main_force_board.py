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


def footprint(k: pd.DataFrame) -> dict:
    """技术版主力（量价推算，日 K 就能算，全市场覆盖）：
    - 量比 U/D（欧奈尔累积 / 派发）：近 50 日上涨日成交量 ÷ 下跌日成交量，≥1.2 累积、≤0.8 派发；
    - CMF（蔡金资金流 20 日）：>+0.05 资金流入、<−0.05 流出；
    - OBV 背离：20 日价格跌但 OBV 升 = 底背离（暗中吸筹），价格涨但 OBV 降 = 顶背离；
    - 机构日：近 10 日放量（≥1.5 倍 50 日均量）的上涨日 − 下跌日。
    合成量价分 −4…+4。"""
    c, h, l, v = (pd.to_numeric(k[x], errors="coerce") for x in ("Close", "High", "Low", "Volume"))
    if len(c.dropna()) < 70:
        return {}
    d = c.diff()
    t50 = slice(-50, None)
    upv, dnv = v[t50][d[t50] > 0].sum(), v[t50][d[t50] < 0].sum()
    ud = float(upv / dnv) if dnv > 0 else np.nan
    rng = (h - l).replace(0, np.nan)
    mfv = ((c - l) - (h - c)) / rng * v
    cmf = float(mfv.tail(20).sum() / v.tail(20).sum()) if v.tail(20).sum() > 0 else np.nan
    obv = (np.sign(d).fillna(0) * v).cumsum()
    obv_chg = float((obv.iloc[-1] - obv.iloc[-21]) / v.tail(20).sum()) if v.tail(20).sum() > 0 else np.nan
    px_chg = float(c.iloc[-1] / c.iloc[-21] - 1)
    vm = v.rolling(50).mean()
    big = (v >= 1.5 * vm).tail(10)
    inst = int(((d > 0) & big).tail(10).sum() - ((d < 0) & big).tail(10).sum())
    score = 0
    score += 1 if ud >= 1.2 else -1 if ud <= 0.8 else 0
    score += 1 if cmf > 0.05 else -1 if cmf < -0.05 else 0
    div = ""
    if px_chg < 0 and obv_chg > 0.05:
        div, score = "底背离", score + 1
    elif px_chg > 0 and obv_chg < -0.05:
        div, score = "顶背离", score - 1
    score += 1 if inst >= 2 else -1 if inst <= -2 else 0
    label = "🟢 量价吸筹" if score >= 2 else "🔴 量价派发" if score <= -2 else "➖"
    turn = float((c * v).tail(20).mean())
    return {"量比UD": round(ud, 2), "CMF": round(cmf, 3), "OBV背离": div, "机构日": inst, "量价分": score, "量价": label,
            "K线成交$M": turn / 1e6}


def flow_stats(f: pd.DataFrame, *, sessions=None) -> dict:
    """主力资金：大单净买 1 / 5 / 20 / 60 日（全部 + 去掉期权到期日 两种口径）、连续净买天数、拆单。"""
    from quant_lab.opex_calendar import flow_windows_dual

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
    dual = flow_windows_dual(f, windows=(1, 5, 20, 60), sessions=sessions)
    d_all, d_ex = dual["all"], dual["ex_opex"]

    def _to_m(v: float) -> float:
        return v / 1e6 if np.isfinite(v) else np.nan

    def _to_pct(v: float) -> float:
        return 100 * v if np.isfinite(v) else np.nan

    return {"收盘": float(c.iloc[-1]), "5日涨跌%": round(100 * (c.iloc[-1] / c.iloc[-6] - 1), 1) if len(c) > 5 else np.nan,
            "大单1日$M": big.iloc[-1] / 1e6, "大单5日$M": big.tail(5).sum() / 1e6, "大单20日$M": big.tail(20).sum() / 1e6,
            "大单60日$M": _to_m(d_all[60]["big"]),
            "大单1日_去到期日$M": _to_m(d_ex[1]["big"]),
            "大单5日_去到期日$M": _to_m(d_ex[5]["big"]),
            "大单20日_去到期日$M": _to_m(d_ex[20]["big"]),
            "大单60日_去到期日$M": _to_m(d_ex[60]["big"]),
            "大单5日占成交%": 100 * big.tail(5).sum() / (turn * 5) if turn else np.nan,
            "大单5日占成交_去到期日%": _to_pct(d_ex[5]["ratio"]),
            "大单20日占成交%": _to_pct(d_all[20]["ratio"]),
            "大单20日占成交_去到期日%": _to_pct(d_ex[20]["ratio"]),
            "大单60日占成交%": _to_pct(d_all[60]["ratio"]),
            "大单60日占成交_去到期日%": _to_pct(d_ex[60]["ratio"]),
            "当日到期日": bool(dual["is_opex_day"]),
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
    from quant_lab.opex_calendar import load_trading_calendar

    cal = load_trading_calendar(ROOT)
    rows = []
    for t, f in frames.items():
        f = f[f["日期"] <= day]
        if len(f) < 25 or f["日期"].iloc[-1] != day:
            continue
        r = {"代码": t, "行业": secmap.get(t, ""), **flow_stats(f, sessions=cal)}
        kp = KLINE / f"{t}.csv"
        if kp.exists():
            k = pd.read_csv(kp)
            k = k[k["日期"] <= day]
            r.update(technical(k))
            r.update(footprint(k))
        r["判断"] = classify(r)
        r["双确认"] = ("✅ 买" if r["判断"] in ("🟢 吸筹", "✅ 拉升", "🟡 资金先行") and r.get("量价分", 0) >= 2
                     else "⚠️ 卖" if r["判断"] in ("🔴 出逃", "🟠 派发", "⚠️ 流出") and r.get("量价分", 0) <= -2 else "")
        rows.append(r)
    return pd.DataFrame(rows), day


def kline_scan(day: str) -> pd.DataFrame:
    """全市场技术版主力（日 K 有的都算），补逐笔数据覆盖不到的股票。"""
    rows = []
    for p in KLINE.glob("*.csv"):
        try:
            k = pd.read_csv(p)
        except Exception:
            continue
        k = k[k["日期"] <= day]
        if len(k) < 220 or k["日期"].iloc[-1] != day:
            continue
        r = {"代码": p.stem, "收盘": float(k["Close"].iloc[-1]),
             "5日涨跌%": round(100 * (k["Close"].iloc[-1] / k["Close"].iloc[-6] - 1), 1)}
        r.update(technical(k)); r.update(footprint(k))
        rows.append(r)
    return pd.DataFrame(rows)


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
    if v is None or not np.isfinite(v):
        return "—"
    return f"{v/100:+.1f} 亿" if abs(v) >= 100 else f"{v:+.0f} 百万"


def _row(r) -> str:
    ma = "".join(["20" if r.get("上20日") else "·", "/50" if r.get("上50日") else "/·", "/200" if r.get("上200日") else "/·"])
    ex5 = _m(r.get("大单5日_去到期日$M", np.nan))
    return (f"| {r['代码']} | {r['判断']} | {r['收盘']:.2f} | {r['5日涨跌%']:+.1f}% | {_m(r['大单5日$M'])} / {ex5} | "
            f"{r['大单5日占成交%']:+.1f}% | {r['连续']:+d} | {_m(r['拆单5日$M'])} | {r.get('阶段', '')} | {ma} | {r.get('RSI', np.nan):.0f} | "
            f"{r.get('量价', '')} {r.get('OBV背离', '') or ''} | {r.get('双确认', '')} |")


HEAD = ("| 代码 | 逐笔判断 | 收盘 | 5日 | 大单5日（全部/去到期） | 占成交额 | 连续天数 | 拆单5日 | 阶段 | 站上均线 | RSI | 量价（技术版主力） | 双确认 |\n"
        "|---|---|---:|---:|---:|---:|---:|---:|---|---|---:|---|---|")
KHEAD = ("| 代码 | 量价 | 量价分 | 收盘 | 5日 | 量比 U/D | CMF | OBV | 机构日 | 阶段 | 站上均线 | RSI |\n"
         "|---|---|---:|---:|---:|---:|---:|---|---:|---|---|---:|")


def _krow(r) -> str:
    ma = "".join(["20" if r.get("上20日") else "·", "/50" if r.get("上50日") else "/·", "/200" if r.get("上200日") else "/·"])
    return (f"| {r['代码']} | {r['量价']} | {r['量价分']:+d} | {r['收盘']:.2f} | {r['5日涨跌%']:+.1f}% | {r['量比UD']:.2f} | "
            f"{r['CMF']:+.2f} | {r['OBV背离'] or '—'} | {r['机构日']:+d} | {r.get('阶段', '')} | {ma} | {r.get('RSI', np.nan):.0f} |")


def render(df: pd.DataFrame, day: str, totals: pd.DataFrame, focus: list[str], universe: int = 670,
           kdf: pd.DataFrame | None = None) -> str:
    from quant_lab.opex_calendar import is_monthly_opex

    big1, big5 = df["大单1日$M"].sum(), df["大单5日$M"].sum()
    big5_ex = df["大单5日_去到期日$M"].sum() if "大单5日_去到期日$M" in df.columns else np.nan
    share = (df["大单1日$M"] > 0).mean() * 100
    liq = df[df["日均成交$M"] * 1e6 >= MIN_TURNOVER]
    n_acc = (liq["判断"] == "🟢 吸筹").sum()
    n_up = (liq["判断"] == "✅ 拉升").sum()
    n_out = liq["判断"].isin(["🔴 出逃", "⚠️ 流出"]).sum()
    tone = ("主力整体在买" if big5 > 0 and share >= 55 else "主力整体在卖" if big5 < 0 and share < 45 else "主力分化、换仓")
    L = [f"# 主力资金榜 · {day} 收盘（{len(df)} 只，覆盖 {100*len(df)/universe:.0f}%）", "",
         f"**结论：{tone}。** 当天大单合计 {_m(big1)}，{share:.0f}% 的股票大单净买；5 日合计 {_m(big5)}（去掉月度期权到期日：{_m(big5_ex)}）。"
         f"流动性够的 {len(liq)} 只里：🟢 吸筹 {n_acc}、✅ 拉升 {n_up}、🔴⚠️ 流出 {n_out}。", "",
         "读法：**吸筹** = 价跌、主力 5 日净买（逢低接）；**拉升** = 价涨、主力买、站上 50 日线（资金确认趋势）；"
         "**资金先行** = 主力在买但还没站上 50 日线；**中性** = 主力 5 日净买卖不到成交额的 0.3%；**派发** = 价涨、主力在卖；**出逃** = 价跌、主力卖、在 50 日线下。"
         "大单 = 单笔金额大的主动成交；拆单 = 疑似算法拆开的大单；**去到期口径**剔除每月第三个周五（休市取当周最后交易日）的期权到期日大单。"
         "**量价（技术版主力）**：量比 U/D（50 日涨日量 ÷ 跌日量）、CMF 资金流、OBV 背离、近 10 日放量机构日，合成 −4…+4，≥+2 量价吸筹、≤−2 量价派发。"
         "**双确认** = 逐笔资金和量价同向。💭 观察，未回测（Codex 任务 41 / 42）。", ""]
    dc = df[df.get("双确认", pd.Series(dtype=str)).astype(str).str.len() > 0] if "双确认" in df else pd.DataFrame()
    if len(dc):
        L += ["## ⭐ 双确认（逐笔资金 + 量价同向，最值得看）", "", HEAD] + [_row(r) for _, r in dc.sort_values("大单5日占成交%", ascending=False).iterrows()] + [""]
    if len(totals):
        opex_flags = is_monthly_opex(totals.index)
        opex_flags.index = totals.index
        L += ["## 全市场 10 天", "", "| 日期 | 只数 | 大单净买 | 主动净流入 | 大单净买的股票占比 |", "|---|---:|---:|---:|---:|"]
        for d, x in totals.iterrows():
            tag = "（到期日）" if bool(opex_flags.loc[d]) else ""
            L.append(f"| {d}{tag} | {int(x['只数'])} | {_m(x['大单']/1e6)} | {_m(x['主动']/1e6)} | {100*x['净买占比']:.0f}% |")
        L.append("")
    if "行业" in df and df["行业"].astype(bool).any():
        s = df[df["行业"].astype(bool)].groupby("行业")[["大单1日$M", "大单5日$M"]].sum().sort_values("大单5日$M", ascending=False)
        L += ["## 行业（大单净买）", "", "| 行业 | 当天 | 5 日 |", "|---|---:|---:|"]
        L += [f"| {i} | {_m(x['大单1日$M'])} | {_m(x['大单5日$M'])} |" for i, x in s.iterrows()]
        L.append("")
    f = df[df["代码"].isin(focus)].sort_values("大单5日$M", ascending=False)
    if len(f):
        L += ["## 重点关注", "", HEAD] + [_row(r) for _, r in f.iterrows()] + [""]
        if {"大单1日_去到期日$M", "大单20日_去到期日$M", "大单60日_去到期日$M"}.issubset(f.columns):
            L += ["### 重点关注 · 1/5/20/60 日大单净买（全部 vs 去掉期权到期日，💭 观察）", "",
                  "| 代码 | 1日(全/去到期) | 5日(全/去到期) | 20日(全/去到期) | 60日(全/去到期) |",
                  "|---|---:|---:|---:|---:|"]
            for _, r in f.iterrows():
                L.append(
                    f"| {r['代码']} | {_m(r['大单1日$M'])} / {_m(r['大单1日_去到期日$M'])} | "
                    f"{_m(r['大单5日$M'])} / {_m(r['大单5日_去到期日$M'])} | "
                    f"{_m(r['大单20日$M'])} / {_m(r['大单20日_去到期日$M'])} | "
                    f"{_m(r.get('大单60日$M', np.nan))} / {_m(r['大单60日_去到期日$M'])} |"
                )
            L.append("")
    for title, sub in [("## 🟢 吸筹 / ✅ 拉升：主力 5 日净买最多（按占成交额）", liq[liq["大单5日$M"] > 0].nlargest(15, "大单5日占成交%")),
                       ("## 💰 主力 5 日净买金额最多", liq.nlargest(10, "大单5日$M")),
                       ("## 🔴 主力 5 日净卖最多（按占成交额）", liq[liq["大单5日$M"] < 0].nsmallest(15, "大单5日占成交%")),
                       ("## 🔁 连续 ≥3 天大单净买", liq[liq["连续"] >= 3].sort_values(["连续", "大单5日$M"], ascending=False).head(15))]:
        if len(sub):
            L += [title, "", HEAD] + [_row(r) for _, r in sub.iterrows()] + [""]
    if kdf is not None and len(kdf):
        kl = kdf[kdf["K线成交$M"] * 1e6 >= MIN_TURNOVER]
        na, nd = (kl["量价分"] >= 2).sum(), (kl["量价分"] <= -2).sum()
        L += [f"## 📊 全市场技术版主力（日 K 量价，{len(kl)} 只，补逐笔覆盖不到的）", "",
              f"量价吸筹 {na} 只、量价派发 {nd} 只（吸筹占比 {100*na/max(na+nd,1):.0f}%）。", "",
              "### 🟢 量价吸筹最强（且在 200 日线上方或刚底背离）", "", KHEAD]
        top = kl[(kl["量价分"] >= 2) & ((kl["上200日"] == True) | (kl["OBV背离"] == "底背离"))]  # noqa: E712
        L += [_krow(r) for _, r in top.sort_values(["量价分", "CMF"], ascending=False).head(20).iterrows()] + [""]
        L += ["### 🔴 量价派发最强", "", KHEAD]
        L += [_krow(r) for _, r in kl[kl["量价分"] <= -2].sort_values(["量价分", "CMF"]).head(15).iterrows()] + [""]
    L.append("数据：Alpaca 逐笔派生（`data/flow/`）+ 日 K（`data/kline/`）。不构成投资建议。")
    return "\n".join(L) + "\n"


def main() -> int:
    df, day = build(sys.argv[1] if len(sys.argv) > 1 else None)
    if df.empty:
        print("没有主力资金数据")
        return 0
    focus = [x for x in (ROOT / "focus.txt").read_text(encoding="utf-8").split() if x.isupper()] if (ROOT / "focus.txt").exists() else []
    kdf = kline_scan(day)
    md = render(df, day, daily_totals(), focus, kdf=kdf)
    if len(kdf):
        kdf.round(3).to_csv(ROOT / "data/main_force_kline.csv", index=False)
    (ROOT / "shared/主力资金榜.md").write_text(md, encoding="utf-8")
    df.round(2).to_csv(ROOT / "data/main_force_board.csv", index=False)
    print(md[:600])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
