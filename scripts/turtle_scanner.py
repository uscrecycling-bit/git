"""海龟交易 Scanner：每天收盘后扫描 Watchlist，输出新入场 / 加仓 / 离场 / 持有 / 接近突破。

python scripts/turtle_scanner.py [--top 500]
Watchlist = focus.txt（重点股）+ 流动性前 N 只（默认 500）。
输出：shared/海龟信号.md、data/turtle_scan.csv；新入场写入 data/signals/海龟.csv（观察 0 票，模型成绩单自动打分）。
大盘过滤：Risk Off 时标注“不开新仓”，仓位建议减半（data/risk_on_off.csv）；财报 5 天内标注（共振榜财报列）。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quant_lab import turtle as tt  # noqa: E402

KL = ROOT / "data" / "kline"
OUT_MD = ROOT / "shared" / "海龟信号.md"
OUT_CSV = ROOT / "data" / "turtle_scan.csv"
SIG = ROOT / "data" / "signals" / "海龟.csv"
ACCOUNT = 100_000
RISK = 0.01


def read_list(name: str) -> list[str]:
    p = ROOT / name
    if not p.exists():
        return []
    return [t.strip().upper() for line in p.read_text().splitlines()
            for t in line.split("#")[0].replace(",", " ").split() if t.strip()]


def watchlist(top: int) -> tuple[list[str], set[str]]:
    focus = read_list("focus.txt")
    liq = pd.read_csv(ROOT / "data" / "universe_liquid.csv")["代码"].head(top).tolist()
    seen, out = set(), []
    for t in read_list("turtle_watchlist.txt") + focus + liq:
        if t not in seen and (KL / f"{t}.csv").exists():
            seen.add(t)
            out.append(t)
    return out, set(focus)


def market_state() -> str:
    p = ROOT / "data" / "risk_on_off.csv"
    if not p.exists():
        return ""
    s = pd.read_csv(p)["state"].dropna()
    return str(s.iloc[-1]) if len(s) else ""


def earnings_soon() -> set[str]:
    p = ROOT / "data" / "resonance_board.csv"
    if not p.exists():
        return set()
    b = pd.read_csv(p, usecols=lambda c: c in ("代码", "财报"))
    if "财报" not in b:
        return set()
    return set(b.loc[b["财报"].notna() & (b["财报"].astype(str).str.strip() != ""), "代码"])


def scan(tickers, focus, state, earn):
    rows = []
    for t in tickers:
        d = pd.read_csv(KL / f"{t}.csv", index_col=0, parse_dates=True)
        d = d[~d.index.duplicated(keep="last")].sort_index()
        if len(d) < 80:
            continue
        for sysname in ("S1", "S2"):
            r = tt.replay(d, sysname)
            near = (r["close"] / r["entry_high"] - 1) if r["entry_high"] else np.nan
            n = r["N"]
            unit = int(ACCOUNT * RISK * (0.5 if state == "Risk Off" else 1) / n) if n and n > 0 else 0
            tr = r["trades"]
            rows.append({
                "代码": t, "系统": sysname, "日期": r["date"].date().isoformat(), "收盘": round(r["close"], 2),
                "事件": r["event"], "持仓Unit": r["units"], "均价": round(r["avg"], 2) if pd.notna(r["avg"]) else np.nan,
                "止损": round(r["stop"], 2) if pd.notna(r["stop"]) else np.nan,
                "突破价": round(r["entry_high"], 2), "距突破": round(near, 4), "离场线": round(r["exit_low"], 2),
                "N": round(n, 2), "N占价": round(n / r["close"], 4), "1Unit股数": unit,
                "历史笔数": len(tr), "历史胜率": round((tr["ret"] > 0).mean(), 3) if len(tr) else np.nan,
                "历史R": round(tr["R"].mean(), 2) if len(tr) else np.nan,
                "重点股": t in focus, "财报5天内": t in earn,
            })
    return pd.DataFrame(rows)


def render(df: pd.DataFrame, state: str) -> str:
    day = df["日期"].max()
    gate = {"Risk On": "🟢 Risk On：正常开仓", "中性": "🟡 中性：可开仓，不加大", "Risk Off": "🔴 Risk Off：不开新仓，仓位减半"}.get(state, "")
    cols = ["代码", "系统", "收盘", "突破价", "止损", "N", "N占价", "1Unit股数", "历史胜率", "历史R"]

    def table(x, extra=()):
        c = list(cols) + list(extra)
        if x.empty:
            return ["（无）"]
        x = x.copy()
        x["N占价"] = (x["N占价"] * 100).round(1).astype(str) + "%"
        x["历史胜率"] = (x["历史胜率"] * 100).round(0).astype("Int64").astype(str) + "%"
        x["代码"] = np.where(x["重点股"], "⭐" + x["代码"], x["代码"])
        x["代码"] = np.where(x["财报5天内"], x["代码"] + "📅", x["代码"])
        lines = ["| " + " | ".join(c) + " |", "|" + "---|" * len(c)]
        for _, r in x[c].iterrows():
            lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |")
        return lines

    wl = read_list("turtle_watchlist.txt")
    w = df[df["代码"].isin(wl)].copy()
    if len(w):
        def status(r):
            if r["事件"]:
                return r["事件"]
            if r["持仓Unit"] > 0:
                return f"持有 {r['持仓Unit']} Unit"
            return f"空仓（距突破 {r['距突破']:+.1%}）"
        w["状态"] = w.apply(status, axis=1)
        w["代码"] = pd.Categorical(w["代码"], wl, ordered=True)
        w = w.sort_values(["代码", "系统"])
        wl_lines = ["| 代码 | 系统 | 收盘 | 状态 | 突破价 | 离场线 | 止损 | N | 1Unit股数 |", "|---|---|---|---|---|---|---|---|---|"]
        for _, r in w.iterrows():
            stop = "" if pd.isna(r["止损"]) else r["止损"]
            wl_lines.append(f"| {r['代码']}{'📅' if r['财报5天内'] else ''} | {r['系统']} | {r['收盘']} | {r['状态']} | {r['突破价']} | {r['离场线']} | {stop} | {r['N']} | {r['1Unit股数']} |")
    new = df[df["事件"] == "入场"]
    both = set(new[new["系统"] == "S1"]["代码"]) & set(new[new["系统"] == "S2"]["代码"])
    out = [f"# 海龟交易信号（{day} 收盘）", "",
           "Trend Following（右侧）· 收盘确认突破 → 次日开盘入场 · 1 Unit = 账户 1% ÷ N（按 10 万美元示例）· 💭 观察 0 票", "",
           f"**大盘闸门：{gate}**　·　⭐ 重点股　📅 财报 5 天内（不开新仓）", "",
           "## 🐢 我的 Watchlist（turtle_watchlist.txt）", ""] + (wl_lines if len(w) else ["（turtle_watchlist.txt 为空）"]) + ["",
           f"## 🆕 今日新入场（{new['代码'].nunique()} 只；S1+S2 同时触发：{', '.join(sorted(both)) or '无'}）", ""]
    out += table(new.sort_values(["系统", "N占价"], ascending=[False, True]))
    for title, ev in (("➕ 加仓（+0.5N）", "加仓"), ("🔴 离场 / 止损（明天开盘卖出）", ("离场", "止损"))):
        x = df[df["事件"].isin(ev if isinstance(ev, tuple) else (ev,))]
        out += ["", f"## {title}（{len(x)}）", ""] + table(x, ("事件", "持仓Unit"))
    near = df[(df["持仓Unit"] == 0) & (df["事件"] == "") & df["距突破"].between(-0.02, 0)]
    out += ["", f"## 👀 接近突破（距突破价 2% 内，{len(near)}）", ""] + table(near.sort_values("距突破", ascending=False).head(40), ("距突破",))
    hold = df[(df["持仓Unit"] > 0) & ~df["事件"].isin(["入场", "离场", "止损"]) & df["重点股"]]
    out += ["", f"## 📌 重点股持仓中（{len(hold)}）", ""] + table(hold, ("持仓Unit", "均价"))
    out += ["", "历史胜率 / 历史R = 该股票该系统 2016 年以来按同样规则回放的结果（R = 盈亏 ÷ 2N）。",
            "回测（流动性前 500 只、2016–2026）：每笔期望为正，但相对大盘超额未达 p<0.01，详见调研报告。", "", "不构成投资建议。", ""]
    return "\n".join(out)


def log_signals(df: pd.DataFrame) -> int:
    new = df[(df["事件"] == "入场")]
    if new.empty:
        return 0
    g = new.groupby("代码").agg(日期=("日期", "first"), 系统=("系统", lambda s: "+".join(sorted(s))), 止损=("止损", "min"))
    rows = pd.DataFrame({"日期": g["日期"], "代码": g.index, "方向": "多",
                         "强度": np.where(g["系统"] == "S1+S2", 70, np.where(g["系统"] == "S2", 60, 50)),
                         "止损": g["止损"], "模型": "海龟", "状态": "观察"})
    if SIG.exists() and SIG.stat().st_size:
        old = pd.read_csv(SIG, dtype={"日期": str})
        rows = pd.concat([old, rows], ignore_index=True).drop_duplicates(["日期", "代码"], keep="last")
    rows.to_csv(SIG, index=False)
    return len(g)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=500)
    a = ap.parse_args()
    tickers, focus = watchlist(a.top)
    state = market_state()
    df = scan(tickers, focus, state, earnings_soon())
    df.to_csv(OUT_CSV, index=False)
    OUT_MD.write_text(render(df, state), encoding="utf-8")
    n = log_signals(df)
    print(f"海龟：扫描 {len(tickers)} 只，新入场 {n} 只，大盘 {state}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
