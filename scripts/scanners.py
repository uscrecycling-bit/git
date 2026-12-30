"""每日扫描：Gamma Squeeze 突破 + Martin Luk 买入信号 + VCP 突破 → shared/扫描信号.md、reports/scanner/日期.md，并推送 Discord（如已设置）。

只给自己发信号，不自动下单。信号都是"观察"级别：规则未经我们自己的回测验证。不构成投资建议。
用法：python scripts/scanners.py [gamma|luk|all]
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quant_lab import alpaca_data as ad  # noqa: E402
from quant_lab import pro_model as pm  # noqa: E402
from quant_lab import scanners as sc  # noqa: E402

WATCH = ROOT / "shared" / "关注股.txt"
SUMMARY = ROOT / "backtests" / "results" / "24_setups_summary.csv"
VERSION = {"突破": "原版 ADR≥5%", "EP跳空": "原版 ADR≥5%", "回踩收回": "原版 ADR≥5%", "VCP突破": "Minervini"}


def regime_today(px) -> dict:
    """环境层：趋势（SPY vs 200 日线）、波动（VIX 档位）、期限（VIX/VIX3M）、广度（领涨股数量）。"""
    from quant_lab import regime as rg
    from quant_lab.data import load_fred

    stocks = {k: v.drop(columns=[x for x in ("SPY", "QQQ") if x in v.columns]) for k, v in px.items()}
    leaders = sc.luk_signals(stocks)["leader"].sum(axis=1)
    spy = px["Close"]["SPY"].dropna()
    try:
        vix, vix3m = load_fred("VIXCLS", "2024-01-01"), load_fred("VXVCLS", "2024-01-01")
    except Exception as e:  # noqa: BLE001
        print(f"FRED 取数失败：{e}")
        return {}
    lab = rg.label(spy, vix, vix3m, leaders).iloc[-1]
    return {k: lab[k] for k in ("趋势", "波动", "期限", "广度") if k in lab}


def expectancy(setup: str, reg: dict) -> tuple[float | None, str]:
    """查回测表：这个形态在当前每个环境维度下的历史期望R；取各维度平均作为"当前环境期望"。"""
    if not SUMMARY.exists() or not reg:
        return None, ""
    t = pd.read_csv(SUMMARY)
    if "维度" not in t:
        return None, ""
    t = t[(t["版本"] == VERSION.get(setup)) & (t["形态"] == setup)]
    parts, vals = [], []
    for dim, v in reg.items():
        r = t[(t["维度"] == dim) & (t["取值"] == v)]
        if len(r) and r["笔数"].iloc[0] >= 15:
            e = float(r["期望R"].iloc[0])
            vals.append(e)
            parts.append(f"{v} {e:+.2f}R")
    if not vals:
        return None, ""
    return float(np.mean(vals)), "，".join(parts)


def regime_lines(reg: dict) -> list[str]:
    if not reg:
        return []
    L = ["## 〇、今天的市场环境（环境层）", ""]
    try:
        from quant_lab import allocation as al
        L += [al.line(al.today()), ""]
    except Exception as e:  # noqa: BLE001
        L += [f"总仓位取不到：{str(e)[:80]}", ""]
    L += [
         f"趋势 **{reg.get('趋势')}** · 波动 **{reg.get('波动')}** · 期限 **{reg.get('期限')}** · 广度 **{reg.get('广度')}**", "",
         "各形态在当前环境下的历史期望（2016 起 S&P 500 回测；>0 才值得做，样本内结论，仅供参考）：", ""]
    for name in ("VCP突破", "突破", "EP跳空", "回踩收回"):
        e, why = expectancy(name, reg)
        if e is not None:
            L.append(f"- {'✅' if e > 0 else '⚠️'} {name}：平均 {e:+.2f}R（{why}）")
    return L + [""]


def prices(tickers: list[str], days: int = 420) -> dict[str, pd.DataFrame]:
    start = (pd.Timestamp.today() - pd.Timedelta(days=days)).strftime("%Y-%m-%d")
    px = pm.download_prices(tickers, start)
    return {k: px[k] for k in ("Open", "High", "Low", "Close", "Volume")}


def yahoo_chain(tk: str, max_exp: int = 8) -> pd.DataFrame:
    import yfinance as yf

    T = yf.Ticker(tk)
    today = pd.Timestamp.today().normalize()
    parts = []
    for exp in T.options[:max_exp]:
        dte = (pd.Timestamp(exp) - today).days
        if dte > 45:
            break
        ch = T.option_chain(exp)
        for kind, df in (("call", ch.calls), ("put", ch.puts)):
            d = df[["strike", "openInterest", "volume", "impliedVolatility"]].copy()
            d["type"], d["dte"] = kind, max(dte, 0)
            parts.append(d)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def gamma_section(watch: list[str], px) -> tuple[list[str], list[str], pd.DataFrame]:
    c, v = px["Close"], px["Volume"]
    vr = v.iloc[-1] / v.iloc[-51:-1].mean()
    rows, alerts = [], []
    for tk in watch:
        if tk not in c.columns or c[tk].dropna().size < 60:
            continue
        spot, prev = float(c[tk].dropna().iloc[-1]), float(c[tk].dropna().iloc[-2])
        try:
            m = sc.gamma_metrics(yahoo_chain(tk), spot, prev)
        except Exception as e:  # noqa: BLE001
            m = {"问题": f"期权取数失败：{e}"}
        ret = spot / prev - 1
        score, why = sc.gamma_score(m, ret, float(vr.get(tk, np.nan)))
        rows.append({"代码": tk, "收盘": spot, "涨跌": ret, "量比": vr.get(tk), "得分": score, **m, "理由": "；".join(why)})
    df = pd.DataFrame(rows)
    lines = ["## 一、Gamma Squeeze 扫描（关注股）", "",
             "4 个条件各 1 分：①突破 call 墙 ②净 GEX 为负 ③价外 call 放量 ④放量上涨 ≥3%。**≥3 分且含①④ = 突破信号**。",
             "数据：雅虎免费期权链（当日 OI/成交量，45 天内到期）；GEX 按常见假设（做市商短 call、长 put）估算，仅供参考。",
             "雅虎的 OI 夜里会清零，所以这个扫描在**收盘前后（美东约 15:37）**随盘中监测运行。", ""]
    if df.empty:
        return lines + ["无数据。", ""], alerts, df
    df = df.sort_values(["得分", "涨跌"], ascending=False)
    hit = df[(df["得分"] >= 3) & df["理由"].str.contains("突破 call 墙") & df["理由"].str.contains("放量上涨")]
    if len(hit):
        lines.append("**🚀 今日突破：**")
        for _, r in hit.iterrows():
            lines.append(f"- **{r['代码']}** {r['收盘']:.2f}（{r['涨跌']:+.1%}）得分 {r['得分']}：{r['理由']}；下一道 call 墙 {r.get('call墙', np.nan):g}")
            alerts.append(f"🚀 Gamma 突破 {r['代码']} {r['收盘']:.2f}（{r['涨跌']:+.1%}）：{r['理由']}")
            SIGROWS.setdefault("GammaSqueeze", []).append({"代码": r["代码"], "方向": "多", "强度": 50 + 10 * int(r["得分"]), "止损": "", "状态": "观察"})
    else:
        lines.append("今日没有股票同时满足「突破 call 墙 + 放量上涨」。")
    lines += ["", "| 代码 | 收盘 | 涨跌 | 分 | call墙 | put墙 | 翻转位 | GEX | C/P量比 | 理由 |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for _, r in df.head(15).iterrows():
        f = lambda x, p="{:g}": (p.format(x) if pd.notna(x) else "—")  # noqa: E731
        lines.append(f"| {r['代码']} | {r['收盘']:.2f} | {r['涨跌']:+.1%} | {r['得分']} | {f(r.get('call墙'))} | {f(r.get('put墙'))} | "
                     f"{f(r.get('翻转位'))} | {f(r.get('GEX', np.nan) / 1e6 if pd.notna(r.get('GEX', np.nan)) else np.nan, '{:+.0f}M')} | "
                     f"{f(r.get('认购认沽量比'), '{:.1f}')} | {r['理由'] or r.get('问题', '')} |")
    return lines + [""], alerts, df


def luk_section(watch: list[str], px) -> tuple[list[str], list[str], pd.DataFrame]:
    spy = px["Close"]["SPY"].dropna() if "SPY" in px["Close"] else None
    stocks = {k: v.drop(columns=[x for x in ("SPY", "QQQ") if x in v.columns]) for k, v in px.items()}
    sig, mk = sc.luk_scan(stocks, spy)
    lines = ["## 二、Martin Luk 买入信号（关注股 + S&P 500）", "",
             f"市场：领涨股 {mk['领涨股数']} 只（20 天前 {mk['20天前领涨股数']}）"
             f"{'↑ 扩张，环境偏好' if (mk['20天前领涨股数'] or 0) < mk['领涨股数'] else '↓ 收缩，降低仓位'}；"
             f"SPY {'在' if mk['SPY>21EMA'] else '不在'} 21EMA 上方，{'在' if mk['SPY>50日均线'] else '不在'} 50 日线上方。", "",
             "规则：ADR ≥5%、3/6 个月涨幅前 10%、收盘 > EMA21 > EMA50。形态：突破（20 日新高+收敛+放量）/ EP 跳空 ≥8% / 回踩 9 或 21 EMA 后收回。",
             "止损 = 当天最低价；仓位按每笔亏 0.5% 账户算；跟 9 EMA 止盈。收盘版信号，盘中开盘区间突破需要自己看盘确认。", ""]
    alerts = []
    if sig.empty:
        return lines + ["今日无触发。", ""], alerts, sig
    sig["关注"] = sig["代码"].isin(watch)
    sig = sig.sort_values(["关注", "RS分位"], ascending=False)
    lines += ["| 代码 | 形态 | 收盘 | 止损 | 止损幅度 | 仓位 | 9EMA | ADR | 3月涨幅 | 量比 | 备注 |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for _, r in sig.iterrows():
        star = "⭐" if r["关注"] else ""
        e, _ = expectancy(r["形态"], REG)
        env = "" if e is None else (f"环境期望 {e:+.2f}R" if e > 0 else f"⚠️环境不利 {e:+.2f}R")
        lines.append(f"| {star}{r['代码']} | {r['形态']} | {r['收盘']:.2f} | {r['止损(当日低)']:.2f} | {r['止损幅度']:.1%} | "
                     f"{r['建议仓位(0.5%风险)']:.0%} | {r['9EMA']:.2f} | {r['ADR']:.1%} | {r['3月涨幅']:+.0%} | {r['量比']:.1f} | {'；'.join(x for x in (env, r['备注']) if x)} |")
        SIGROWS.setdefault("MartinLuk", []).append({"代码": r["代码"], "方向": "多", "强度": 55,
                                                   "止损": round(float(r["止损(当日低)"]), 2), "状态": "无效" if r["形态"] != "EP跳空" else "观察"})
        if e is None or e > 0:  # 环境不利的信号只记录、不推送
            alerts.append(f"📈 Luk {r['形态']} {star}{r['代码']} {r['收盘']:.2f}，止损 {r['止损(当日低)']:.2f}（{r['止损幅度']:.1%}）{env}")
    return lines + ["", "⭐ = 关注股。"], alerts, sig


def vcp_section(watch: list[str], px) -> tuple[list[str], list[str]]:
    stocks = {k: v.drop(columns=[x for x in ("SPY", "QQQ") if x in v.columns]) for k, v in px.items()}
    V = sc.vcp_signals(stocks)
    d = V["c"].index[-1]
    hit = V["VCP突破"].loc[d]
    hit = hit[hit.fillna(False)].index.tolist()
    lines = ["## 三、VCP 突破（Minervini，关注股 + S&P 500）", "",
             "规则：趋势模板（收盘>50>150>200 日线、200 日线向上、距 52 周高 ≤25%、强度前 30%）＋ 60 天内三段振幅依次收窄、最后一段 ≤12%",
             "＋ 突破前 10 天缩量 ＋ 收盘突破前 20 天最高价且量 ≥1.4×。止损 = 近 5 天低点（最多 8%），跟 21EMA 出场。", ""]
    alerts = []
    if not hit:
        return lines + ["今日无触发。", ""], alerts
    e, _ = expectancy("VCP突破", REG)
    env = "" if e is None else (f"当前环境历史期望 {e:+.2f}R" if e > 0 else f"⚠️ 当前环境历史期望 {e:+.2f}R，环境不利")
    if env:
        lines.append(env + "\n")
    rows = []
    lines += ["| 代码 | 收盘 | 止损 | 止损幅度 | 最后一段振幅 | 量比 | 强度分位 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for t in sorted(hit, key=lambda x: (x not in watch, x)):
        cp, sp = V["c"].at[d, t], V["stop"].at[d, t]
        star = "⭐" if t in watch else ""
        lines.append(f"| {star}{t} | {cp:.2f} | {sp:.2f} | {cp / sp - 1:.1%} | {V['d3'].at[d, t]:.1%} | {V['vr'].at[d, t]:.1f} | {V['rs'].at[d, t]:.0%} |")
        rows.append({"代码": t, "形态": "VCP突破", "收盘": cp, "止损": sp, "日期": f"{d:%Y-%m-%d}"})
        SIGROWS.setdefault("VCP", []).append({"代码": t, "方向": "多", "强度": 55, "止损": round(float(sp), 2), "状态": "观察"})
        if e is None or e > 0:
            alerts.append(f"🔺 VCP 突破 {star}{t} {cp:.2f}，止损 {sp:.2f} {env}")
    p = ROOT / "data" / "scanner"
    p.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(p / f"vcp_{d:%Y%m%d}.csv", index=False)
    return lines + [""], alerts


REG: dict = {}
SIGROWS: dict = {}  # 统一信号格式（统一训练方案第五节）


def main(which: str = "all"):
    watch = sc.read_watchlist(WATCH)
    uni = pm.load_universe()["yf"].tolist() if which in ("all", "luk") else []
    tickers = list(dict.fromkeys(watch + uni + ["SPY"]))
    px = prices(tickers)
    day = px["Close"].index[-1]
    out = [f"# 每日扫描信号 · {day:%Y-%m-%d}", "",
           "> 只给自己发信号，不自动下单。规则来自公开资料，**尚未回测验证**，属于观察信号。不构成投资建议。", ""]
    alerts = []
    global REG
    if which in ("all", "luk"):
        REG = regime_today(px)
        out += regime_lines(REG)
    if which in ("all", "gamma"):
        l, a, _ = gamma_section(watch, px)
        out += l
        alerts += a
    if which in ("all", "luk"):
        l, a, sig = luk_section(watch, px)
        out += l
        alerts += a
        l, a = vcp_section(watch, px)
        out += l
        alerts += a
        if len(sig):
            p = ROOT / "data" / "scanner"
            p.mkdir(parents=True, exist_ok=True)
            sig.assign(日期=f"{day:%Y-%m-%d}").to_csv(p / f"luk_{day:%Y%m%d}.csv", index=False)  # 留档，日后统计真实胜率
    text = "\n".join(out) + "\n"
    from quant_lab import signals as sg
    for model, rows in SIGROWS.items():
        sg.write(model, rows, day)
    name = {"gamma": "扫描_Gamma", "luk": "扫描_MartinLuk"}.get(which, "扫描信号")
    (ROOT / "shared" / f"{name}.md").write_text(text, encoding="utf-8")
    rep = ROOT / "reports" / "scanner"
    rep.mkdir(parents=True, exist_ok=True)
    (rep / f"{day:%Y-%m-%d}_{which}.md").write_text(text, encoding="utf-8")
    print(text)
    if os.getenv("DISCORD_WEBHOOK_URL") and alerts:        # 没有信号就不发
        from quant_lab import notify

        msg = f"**每日扫描 {day:%m-%d}**\n" + "\n".join(alerts[:20])
        try:
            notify.send_discord(msg, dry_run=False)
        except Exception as e:  # noqa: BLE001
            print(f"Discord 推送失败：{e}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
