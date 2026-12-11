"""模型纸面组合（只是模拟，不下单）。

规则（shared/模型组合.md 有完整说明；以下纪律由 size_order() 在成交前执行，Muse 审核 P1/P2）：
- 起始 100 万美元纸面资金；收盘决定 → 次日开盘成交；单边成本 0.10%。
- 单笔风险 ≤ 1% 总资金，单只 ≤ 10%；SPY 在 200 日线下方时总仓位 ≤ 50%。
- 收盘跌破止损 → 次日开盘卖出；条件单（触发价）收盘站上才在次日开盘买入。
- 当月累计亏损 6% → 暂停新开仓；与已有持仓近 120 日相关 >0.7 → 股数减半。
- 次日开盘价已在止损下方 → 订单作废（不穿止损买入）。

数据：data/paper_portfolio/订单.csv（计划，人工或 Claude 写）→ 本脚本每天收盘后：
成交、检查止损、按收盘价算净值，写 持仓.csv / 净值.csv / shared/模型组合.md。
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
K = ROOT / "data" / "kline"
D = ROOT / "data" / "paper_portfolio"
START = 1_000_000.0
COST = 0.001


def bars(t: str) -> pd.DataFrame:
    return pd.read_csv(K / f"{t}.csv", index_col=0, parse_dates=True)


def next_open(t: str, day: pd.Timestamp):
    b = bars(t)
    after = b[b.index > day]
    return (after.index[0], float(after["Open"].iloc[0])) if len(after) else (None, None)


RISK = 0.01        # 单笔风险 ≤ 总资金 1%
MAX_POS = 0.10     # 单只 ≤ 10%
CAP_BELOW200 = 0.50  # SPY 在 200 日线下方 → 总仓位 ≤ 50%
MONTH_STOP = -0.06   # 当月累计亏损 6% → 暂停新开仓
CORR_HI = 0.70       # 与已有持仓近 120 日相关 > 0.7 → 股数减半


def book(trades: pd.DataFrame, d: pd.Timestamp) -> tuple[float, float, dict]:
    """截至 d 收盘：现金、持仓市值、各代码股数（只用 d 及以前的成交和收盘价）。"""
    cash, held = START, {}
    for _, tr in trades[pd.to_datetime(trades["日期"]) <= d].iterrows():
        sgn = -1 if tr["动作"] == "买" else 1
        cash += sgn * float(tr["股数"]) * float(tr["价格"])
        held[tr["代码"]] = held.get(tr["代码"], 0) - sgn * int(tr["股数"])
    val = 0.0
    for t, n in held.items():
        if n:
            b = bars(t)
            val += n * float(b["Close"][b.index <= d].iloc[-1])
    return cash, val, {t: n for t, n in held.items() if n}


def size_order(t: str, want: int, px: float, stop: float, d: pd.Timestamp, trades: pd.DataFrame, spy: pd.DataFrame) -> tuple[int, str]:
    """按纪律把计划股数裁到合规（d = 信号日收盘，px = 次日开盘价）。返回（股数, 说明）。股数 0 = 不买。"""
    if px <= stop:
        return 0, f"开盘 {px:.2f} 已在止损 {stop} 下方，作废"
    cash, val, held = book(trades, d)
    nav = cash + val
    why = []
    # 当月亏损 6% 暂停
    nv = pd.read_csv(D / "净值.csv") if (D / "净值.csv").exists() and (D / "净值.csv").stat().st_size > 5 else pd.DataFrame()
    if len(nv):
        nv["日期"] = pd.to_datetime(nv["日期"])
        prev = nv[nv["日期"] < d.replace(day=1)]
        m0 = float(prev["净值"].iloc[-1]) if len(prev) else START
        if nav / m0 - 1 <= MONTH_STOP:
            return 0, f"当月亏损 {nav / m0 - 1:.1%} ≥6%，暂停新开仓"
    n = want
    n_risk = int(nav * RISK // (px - stop))
    if n > n_risk:
        n, _ = n_risk, why.append(f"单笔风险 1% → {n_risk} 股")
    n_pos = int(nav * MAX_POS // px)
    if n > n_pos:
        n, _ = n_pos, why.append(f"单只 10% → {n_pos} 股")
    sc = spy["Close"][spy.index <= d]
    cap = CAP_BELOW200 if len(sc) >= 200 and sc.iloc[-1] < sc.tail(200).mean() else 1.0
    room = max(0, int((nav * cap - val) // px))
    if n > room:
        n, _ = room, why.append(f"总仓位上限 {cap:.0%} → {room} 股")
    others = [h for h in held if h != t]
    if others and n > 0:
        rets = pd.DataFrame({x: bars(x)["Close"][lambda s: s.index <= d].pct_change() for x in others + [t]}).tail(120)
        c = rets.corr()[t].drop(t)
        if (c > CORR_HI).any():
            n //= 2
            why.append(f"与 {c.idxmax()} 相关 {c.max():.2f} → 减半")
    if n * px > cash:
        n = int(cash // (px * (1 + COST)))
        why.append(f"现金不足 → {n} 股")
    return max(n, 0), "；".join(why)


MAX_N = 5  # 模拟盘最多同时 5 只（用户 2026-12-06：“自己选三到五只股票去交易，看看效果”）


def atr14(t: str, d: pd.Timestamp) -> float:
    b = bars(t)[lambda x: x.index <= d]
    tr = pd.concat([b["High"] - b["Low"], (b["High"] - b["Close"].shift()).abs(), (b["Low"] - b["Close"].shift()).abs()], axis=1).max(axis=1)
    return float(tr.ewm(alpha=1 / 14, adjust=False).mean().iloc[-1])


def auto_pick(orders: pd.DataFrame, day: pd.Timestamp) -> pd.DataFrame:
    """西蒙斯量化模型自动选股：今日清单 🟢 可以买（SQM ✅ + ②上升 + 技术 ≥3，按趋势分）补满 MAX_N 只。
    止损 = 共振榜止损价与“收盘 − 1 倍 ATR”取低者，最多 8%（风控：止损 ≥1 ATR）。与已有 / 已选相关 >0.7 跳过。
    已持有的若 SQM 转为 🟠/🔴（顶部 / 派发）→ 标记“SQM卖出”，次日开盘卖。"""
    bp = ROOT / "data/resonance_board.csv"
    if not bp.is_file():
        return orders
    r = pd.read_csv(bp)
    if ((orders["计划日期"] == f"{day:%Y-%m-%d}") & orders["理由"].str.startswith("SQM 自动选股")).any():  # 当天已选过
        return orders
    sell = set(r.loc[r["统一结论"].astype(str).str.match("🟠|🔴"), "代码"])
    for i, o in orders.iterrows():
        if o["状态"] == "持有" and o["代码"] in sell:
            orders.at[i, "状态"] = "SQM卖出"
            orders.at[i, "理由"] = f"{o['理由']}｜{day:%Y-%m-%d} SQM 顶部 / 派发信号"
            orders.at[i, "卖出日"] = f"{day:%Y-%m-%d}"
    active = orders[orders["状态"].isin(["待成交", "持有"])]
    slots = MAX_N - len(active)
    if slots <= 0:
        return orders
    c = r[r["统一结论"].astype(str).str.startswith("✅") & (r["阶段"] == "②上升") & (r["技术"] >= 3)].sort_values("趋势分", ascending=False)
    chosen = list(active["代码"])
    n0 = max([int(x[1:]) for x in orders["订单号"] if str(x).startswith("P") and str(x)[1:].isdigit()] or [0])
    for _, x in c.iterrows():
        t = x["代码"]
        if slots <= 0:
            break
        if t in chosen:
            continue
        try:
            rets = pd.DataFrame({k: bars(k)["Close"][lambda s: s.index <= day].pct_change() for k in chosen + [t]}).tail(120)
            if chosen and (rets.corr()[t].drop(t) > 0.7).any():
                continue
            a = atr14(t, day)
        except Exception:
            continue
        px = float(x["收盘"])
        stop = min(float(x["止损价"]), px - a)
        stop = round(max(stop, px * 0.92), 2)
        n0 += 1
        est = int(min(START * RISK / (px - stop), START * MAX_POS / px))  # 估算；成交时 size_order 按当时净值、闸门、相关性再裁
        orders.loc[len(orders)] = {"订单号": f"P{n0:03d}", "计划日期": f"{day:%Y-%m-%d}", "代码": t, "股数": str(est), "参考价": f"{px:.2f}",
                                   "触发价": "", "止损": f"{stop}", "状态": "待成交",
                                   "理由": f"SQM 自动选股：✅价值因子 + ②上升 + 技术{int(x['技术']):+d}，趋势分 {x['趋势分']:.0f}；止损=min(支撑止损, 收盘−1ATR {a:.2f})，最多 8%；股数按单笔 1% 风险与单只 10% 估算，成交时再按纪律裁"}
        chosen.append(t)
        slots -= 1
    return orders


def run() -> None:
    orders = pd.read_csv(D / "订单.csv", dtype=str).fillna("")
    if "卖出日" not in orders.columns:
        orders["卖出日"] = ""
    orders = auto_pick(orders, bars("SPY").index[-1])
    trades_p = D / "成交.csv"
    trades = pd.read_csv(trades_p, dtype={"日期": str}) if trades_p.exists() else pd.DataFrame(
        columns=["日期", "代码", "动作", "股数", "价格", "原因"])
    done = set(zip(trades["代码"], trades["动作"], trades["原因"]))
    spy = bars("SPY")
    last = spy.index[-1]

    # 1) 订单：买入（直接或触发）、止损卖出
    for i, o in orders.iterrows():
        t, day = o["代码"], pd.Timestamp(o["计划日期"])
        key_buy = (t, "买", o["订单号"])
        if o["状态"] == "待成交" and key_buy not in done:
            b = bars(t)
            sig_day = day
            if o["触发价"]:
                hit = b[(b.index >= day) & (b["Close"] > float(o["触发价"]))]
                if hit.empty:
                    continue
                sig_day = hit.index[0]
            dt, px = next_open(t, sig_day)
            if dt is None:
                continue
            n, why = size_order(t, int(o["股数"]), px, float(o["止损"]), sig_day, trades, spy)
            if n <= 0:
                orders.at[i, "状态"] = "已作废"
                orders.at[i, "理由"] = f"{o['理由']}｜{why}"
                done.add(key_buy)
                continue
            if n != int(o["股数"]):
                orders.at[i, "理由"] = f"{o['理由']}｜纪律调整 {o['股数']}→{n}：{why}"
                orders.at[i, "股数"] = str(n)
            trades.loc[len(trades)] = [dt.strftime("%Y-%m-%d"), t, "买", n, round(px * (1 + COST), 4), o["订单号"]]
            orders.at[i, "状态"] = "持有"
            done.add(key_buy)
        if orders.at[i, "状态"] in ("持有", "SQM卖出"):
            b = bars(t)
            bought = trades[(trades["代码"] == t) & (trades["原因"] == o["订单号"]) & (trades["动作"] == "买")]
            since = pd.Timestamp(bought["日期"].iloc[0])
            buy_px = float(bought["价格"].iloc[0])
            sold = trades[(trades["原因"].str.startswith(o["订单号"])) & (trades["动作"] == "卖")]
            left = int(o["股数"]) - int(sold["股数"].sum())
            # 欧奈尔：盈利 20% 先卖一半（只卖一次）
            tp_key = o["订单号"] + "止盈"
            if left > 1 and tp_key not in set(trades["原因"]):
                hit = b[(b.index >= since) & (b["Close"] >= buy_px * 1.20)]
                if not hit.empty:
                    dt, px = next_open(t, hit.index[0])
                    if dt is not None:
                        n = left // 2  # left > 1 保证 n ≥ 1（Muse 审核 P3：不记 0 股卖出）
                        trades.loc[len(trades)] = [dt.strftime("%Y-%m-%d"), t, "卖", n, round(px * (1 - COST), 4), tp_key]
                        left -= n
            if orders.at[i, "状态"] == "SQM卖出" and left > 0:
                dt, px = next_open(t, pd.Timestamp(o["卖出日"]))
                if dt is not None:
                    trades.loc[len(trades)] = [dt.strftime("%Y-%m-%d"), t, "卖", left, round(px * (1 - COST), 4), o["订单号"] + "SQM"]
                    orders.at[i, "状态"] = "已卖出"
                continue
            br = b[(b.index >= since) & (b["Close"] < float(o["止损"]))]
            if left > 0 and not br.empty:
                dt, px = next_open(t, br.index[0])
                if dt is not None:
                    trades.loc[len(trades)] = [dt.strftime("%Y-%m-%d"), t, "卖", left, round(px * (1 - COST), 4), o["订单号"]]
                    orders.at[i, "状态"] = "已止损"

    # 2) 每日净值（从第一笔成交开始）
    trades = trades.sort_values("日期")
    days = spy.index[spy.index >= pd.Timestamp(trades["日期"].min())] if len(trades) else []
    nav, rows = START, []
    for d in days:
        cash, val = START, 0.0
        for _, tr in trades[pd.to_datetime(trades["日期"]) <= d].iterrows():
            cash += (-1 if tr["动作"] == "买" else 1) * tr["股数"] * tr["价格"]
        held = {}
        for _, tr in trades[pd.to_datetime(trades["日期"]) <= d].iterrows():
            held[tr["代码"]] = held.get(tr["代码"], 0) + (tr["股数"] if tr["动作"] == "买" else -tr["股数"])
        for t, n in held.items():
            if n:
                b = bars(t)
                val += n * float(b["Close"][b.index <= d].iloc[-1])
        nav = cash + val
        rows.append({"日期": d.strftime("%Y-%m-%d"), "净值": round(nav, 2), "现金": round(cash, 2), "持仓市值": round(val, 2),
                     "SPY": float(spy["Close"].loc[d])})
    navdf = pd.DataFrame(rows)

    orders.to_csv(D / "订单.csv", index=False)
    trades.to_csv(trades_p, index=False)
    navdf.to_csv(D / "净值.csv", index=False)
    report(orders, trades, navdf, spy)


def report(orders, trades, navdf, spy) -> None:
    last = spy.index[-1]
    m200 = spy["Close"].tail(200).mean()
    L = [f"# 模型纸面组合 · {last:%Y-%m-%d} 收盘", "",
         "💭 纸面模拟，不下单、不构成投资建议。规则见本文末尾；订单在 `data/paper_portfolio/订单.csv`。", ""]
    if len(navdf):
        n0, n1 = START, navdf["净值"].iloc[-1]
        s0 = spy["Close"][spy.index < pd.Timestamp(navdf["日期"].iloc[0])].iloc[-1]
        L += [f"**净值** {n1:,.0f}（{n1 / n0 - 1:+.2%}）｜同期 SPY {navdf['SPY'].iloc[-1] / s0 - 1:+.2%}｜"
              f"仓位 {navdf['持仓市值'].iloc[-1] / n1:.0%}｜现金 {navdf['现金'].iloc[-1] / n1:.0%}", ""]
    else:
        L += ["**净值** 1,000,000（尚未成交：订单在下一个交易日开盘成交）", ""]
    L += [f"**大盘**：SPY {spy['Close'].iloc[-1]:.2f}，200 日线 {m200:.2f}（{'上方' if spy['Close'].iloc[-1] > m200 else '下方 → 总仓位 ≤50%'}）", "",
          "| 订单 | 代码 | 状态 | 股数 | 参考价 | 触发价 | 止损 | 理由 | 现价 | 盈亏 | R 倍数 |", "|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|"]
    for _, o in orders.iterrows():
        px = float(bars(o["代码"])["Close"].iloc[-1])
        b = trades[(trades["原因"] == o["订单号"]) & (trades["动作"] == "买")]
        held = len(b) and o["状态"] == "持有"
        bp = float(b["价格"].iloc[0]) if len(b) else float(o["参考价"])
        pnl = f"{px / bp - 1:+.1%}" if held else "—"
        rm = f"{(px - bp) / (bp - float(o['止损'])):+.1f}R" if held and bp > float(o["止损"]) else "—"
        L.append(f"| {o['订单号']} | {o['代码']} | {o['状态']} | {o['股数']} | {o['参考价']} | {o['触发价'] or '—'} | {o['止损']} | {o['理由']} | {px:.2f} | {pnl} | {rm} |")
    # 马科维茨 / 索普：相关性高的仓位是同一个赌注。近 120 日收益相关性 >0.7 → 只留一个或都减半
    live = [o["代码"] for _, o in orders.iterrows() if o["状态"] in ("待成交", "持有")]
    if len(live) >= 2:
        rets = pd.DataFrame({t: bars(t)["Close"].pct_change() for t in dict.fromkeys(live)}).tail(120)
        cm = rets.corr()
        pairs = [(a, b, cm.loc[a, b]) for i, a in enumerate(cm.index) for b in cm.index[i + 1:]]
        hi = [f"{a}–{b} {c:.2f}" for a, b, c in sorted(pairs, key=lambda x: -x[2]) if c > 0.7]
        ev = cm.values
        n_eff = len(cm) ** 2 / ev.sum()  # 等权下的“有效独立赌注数”
        L += ["", f"**相关性检查（马科维茨 / 索普，近 120 日）**：有效独立赌注约 {n_eff:.1f} 个（共 {len(cm)} 个仓位）。"
              + (f"相关性 >0.7：{'、'.join(hi)} → 相当于同一个赌注，只留一个或都减半。" if hi else "没有相关性 >0.7 的仓位。"),
              "", "| | " + " | ".join(cm.columns) + " |", "|---|" + "---:|" * len(cm.columns)]
        L += [f"| {a} | " + " | ".join(f"{cm.loc[a, b]:.2f}" for b in cm.columns) + " |" for a in cm.index]
    L += ["", "## 规则", "",
          "- 选股（2026-12-06 起全自动）：西蒙斯量化模型每天从今日清单 🟢 可以买（SQM ✅ + ②上升 + 技术 ≥3，按趋势分）补满最多 5 只；与已有持仓相关 >0.7 跳过。",
          "- 卖出：跌破止损（支撑止损与收盘−1ATR 取低，最多 8%）、盈利 20% 先卖一半、SQM 出现顶部 / 派发信号 → 次日开盘卖。",
          "- 仓位：单笔风险 ≤1%，单只 ≤10%；SPY 在 200 日线下方总仓位 ≤50%；当月亏 6% 停止开新仓。",
          "- 止损：支撑下方 1–1.5 倍 ATR，最多 8%；收盘跌破 → 次日开盘卖。不摊平；盈利后才加码。",
          "- 止盈（欧奈尔）：收盘盈利 ≥20% → 次日开盘先卖一半，剩下的用止损保护。",
          "- 分散（马科维茨 / 索普）：两个仓位近 120 日相关性 >0.7 视为同一个赌注，只留一个或各减半。",
          "- R 倍数（Van Tharp）：盈亏 ÷ 初始风险（买价 − 止损）；目标是平均每笔 >0.5R。",
          "- 成交：收盘决定、次日开盘成交、单边 0.10%。每周六复盘调仓（Claude 写订单）。"]
    (ROOT / "shared" / "模型组合.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    run()
