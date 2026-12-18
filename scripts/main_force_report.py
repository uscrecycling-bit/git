"""主力资金建仓区（Alpaca 全市场逐笔）。

用法：python scripts/main_force_report.py TSLA [天数=15]

对最近 N 个交易日的每一笔常规时段成交：
  - tick rule 判断主动买 / 主动卖；场内（非 D）单笔 ≥ 20 万美元算大单，≥ 100 万美元算特大单
  - 场外（交易所代码 D，含暗池）单笔 ≥ 1 万股算大宗，只计金额和均价（方向不可靠）
按 1% 宽的价区汇总：大单净买入、特大单净买入、场外大宗金额，找出"主力净买入 + 大宗集中"的价区。
另算区间内大单买入的成交均价（主力买入成本）和逐日明细。

这只是对成交的描述，没有回测过预测力，属于观察。不构成投资建议。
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
from quant_lab import sip_sessions as sip  # noqa: E402

BIG, HUGE, BLOCK = 200_000, 1_000_000, 10_000
MID, SPLIT_N = 50_000, 5


def day_stats(ticker: str, day: pd.Timestamp, step: float, *, bounds=None):
    if bounds is None:
        bounds = sip.completed_sessions(sip.session_schedule(day, day)).get(day)
    if bounds is None:
        return None
    t = sip.session_trades(ticker, bounds)
    if t.empty:
        return None
    eligible = t[t["direction_eligible"]]
    on, off = eligible[~eligible["off_exchange"]], t[t["off_exchange"]]
    big, huge = on[on["dollars"] >= BIG], on[on["dollars"] >= HUGE]
    blocks = off[off["size"] >= BLOCK]
    lvl = lambda s: (np.floor(s / step) * step).round(2)  # noqa: E731
    bins = pd.DataFrame({
        "大单净买": (big["side"] * big["dollars"]).groupby(lvl(big["price"])).sum(),
        "特大单净买": (huge["side"] * huge["dollars"]).groupby(lvl(huge["price"])).sum(),
        "场外大宗": blocks["dollars"].groupby(lvl(blocks["price"])).sum(),
        "总成交": t["dollars"].groupby(lvl(t["price"])).sum(),
    }).fillna(0.0)
    bb = big[big["side"] > 0]
    bs = big[big["side"] < 0]
    # 拆单（用户 2026-12-06：“主力资金有些分开买入，也要注意”）：大单 = 单笔 ≥20 万抓不到算法拆单，另记两项
    #   中单净买：单笔 5 万–20 万美元；拆单净买：同一分钟里同样股数（≥100 股）出现 ≥5 笔的成交（算法 / 冰山单的足迹），按方向加总
    mid = on[(on["dollars"] >= MID) & (on["dollars"] < BIG)]
    small = on[(on["dollars"] < BIG) & (on["size"] >= 100)]
    key = [small.index.floor("1min"), small["size"]]
    algo = small[small.groupby(key)["size"].transform("size") >= SPLIT_N] if len(small) else small
    condition_dollars = ad.excluded_condition_turnover(t)
    total_dollars = float(t["dollars"].sum())
    row = {
        "日期": day.date(), "收盘": float(t["price"].iloc[-1]),
        "VWAP": float((t["price"] * t["size"]).sum() / t["size"].sum()),
        "成交额": total_dollars,
        "收盘竞价额": float(t.loc[t["closing_auction"], "dollars"].sum()),
        **{f"条件剔除额_{code}": value for code, value in condition_dollars.items()},
        **{f"条件剔除占比_{code}": value / total_dollars if total_dollars else np.nan
           for code, value in condition_dollars.items()},
        "主动净流入": float((on["side"] * on["dollars"]).sum()),
        "大单净买": float((big["side"] * big["dollars"]).sum()),
        "特大单净买": float((huge["side"] * huge["dollars"]).sum()),
        "场外占比": float(off["dollars"].sum() / t["dollars"].sum()),
        "场外大宗": float(blocks["dollars"].sum()),
        "大宗均价": float((blocks["price"] * blocks["size"]).sum() / blocks["size"].sum()) if len(blocks) else np.nan,
        "大单买额": float(bb["dollars"].sum()), "大单买股": float(bb["size"].sum()),
        "大单卖额": float(bs["dollars"].sum()), "大单卖股": float(bs["size"].sum()),
        "中单净买": float((mid["side"] * mid["dollars"]).sum()),
        "拆单净买": float((algo["side"] * algo["dollars"]).sum()),
        "拆单额": float(algo["dollars"].sum()),
    }
    return row, bins


def main(ticker: str, days: int = 15):
    ticker = ticker.upper()
    if not ad.has_keys():
        print("需要 Alpaca 钥匙（APCA_API_KEY_ID / APCA_API_SECRET_KEY）")
        return
    today = pd.Timestamp.now(tz=ad.NY).date()
    start = pd.Timestamp(today) - pd.Timedelta(days=days * 2 + 10)
    schedule = sip.completed_sessions(sip.session_schedule(start, today))
    dd = ad.daily(ticker, str(start.date()))
    if not schedule or dd.empty:
        raise SystemExit("缺少完整交易日或 Alpaca SIP 日线")
    dlist = sorted(dd.index.intersection(schedule))[-days:]
    if not dlist:
        raise SystemExit("没有可核实的完整 SIP 交易日")
    spot = float(dd.loc[dlist[-1], "Close"])
    step = round(spot * 0.01, 2)
    res, missing = [], []
    for d in dlist:
        try:
            result = day_stats(ticker, d, step, bounds=schedule[d])
        except Exception as exc:
            missing.append(f"{d.date()} {sip.fetch_error(exc)}")
            continue
        if result is None:
            missing.append(f"{d.date()} 没有可用逐笔")
        else:
            res.append(result)
    if not res:
        raise SystemExit("缺少 Alpaca SIP 逐笔数据\n" + "\n".join(missing))
    D = pd.DataFrame([r[0] for r in res]).set_index("日期")
    B = pd.concat([r[1] for r in res]).groupby(level=0).sum().sort_index()
    B.index.name = "价区下沿"

    buy_cost = D["大单买额"].sum() / D["大单买股"].sum()
    sell_cost = D["大单卖额"].sum() / D["大单卖股"].sum()
    blk = D.dropna(subset=["大宗均价"])
    blk_cost = (blk["大宗均价"] * blk["场外大宗"]).sum() / blk["场外大宗"].sum() if len(blk) else np.nan

    L = [f"===== {ticker} 主力资金建仓区 | 最近 {len(D)} 个交易日 {D.index[0]} ~ {D.index[-1]} | 现价 {spot:.2f} =====", "",
         f"数据覆盖 {len(res)}/{len(dlist)} 个已完成交易日。"
         + (" 缺失 " + "，".join(missing) if missing else ""), "",
         "一、区间合计",
         f"  成交额 {D['成交额'].sum()/1e9:.1f} 十亿美元；主动净流入 {D['主动净流入'].sum()/1e6:+.0f} 百万",
         f"  大单（≥20 万）净买入 {D['大单净买'].sum()/1e6:+.0f} 百万；特大单（≥100 万）净买入 {D['特大单净买'].sum()/1e6:+.0f} 百万",
         f"  大单买入均价 {buy_cost:.2f}，大单卖出均价 {sell_cost:.2f}；场外大宗 {D['场外大宗'].sum()/1e6:.0f} 百万，均价 {blk_cost:.2f}",
         f"  现价相对大单买入均价 {spot/buy_cost-1:+.1%}", "",
         "二、逐日（金额：百万美元）",
         "  日期          收盘     VWAP   主动净流入  大单净买  特大单净买  场外占比  场外大宗  大宗均价"]
    for d, r in D.iterrows():
        L.append(f"  {d}  {r['收盘']:7.2f}  {r['VWAP']:7.2f}  {r['主动净流入']/1e6:+9.0f}  {r['大单净买']/1e6:+8.0f}  {r['特大单净买']/1e6:+9.0f}"
                 f"   {r['场外占比']:6.0%}  {r['场外大宗']/1e6:7.0f}   {r['大宗均价']:7.2f}")
    cum = D["大单净买"].cumsum()
    L.append(f"  大单净买累计：{' → '.join(f'{v/1e6:+.0f}' for v in cum.iloc[::max(1, len(cum)//6)])}（百万）")

    act = B[B["总成交"] > B["总成交"].sum() * 0.01].copy()
    act["区间"] = [f"{p:.1f}–{p+step:.1f}" for p in act.index]
    L += ["", f"三、按价区（每格 {step:.2f}，约 1%；只列成交占比 ≥1% 的价区；金额：百万美元）",
          "  价区                 总成交   大单净买  特大单净买  场外大宗   判断"]
    for p, r in act.iterrows():
        tag = []
        if r["大单净买"] > 0 and r["场外大宗"] >= act["场外大宗"].median():
            tag.append("净买入+大宗集中")
        elif r["大单净买"] > 0:
            tag.append("净买入")
        elif r["大单净买"] < 0:
            tag.append("净卖出")
        mark = " ←现价" if p <= spot < p + step else ""
        L.append(f"  {r['区间']:<18} {r['总成交']/1e6:8.0f}  {r['大单净买']/1e6:+8.0f}  {r['特大单净买']/1e6:+9.0f}  {r['场外大宗']/1e6:8.0f}   {'、'.join(tag)}{mark}")
    top_buy = act.sort_values("大单净买", ascending=False).head(3)
    top_blk = act.sort_values("场外大宗", ascending=False).head(3)
    L += ["", "四、结论（描述，不是预测）",
          "  大单净买入最多的价区：" + "，".join(f"{r['区间']}（{r['大单净买']/1e6:+.0f}）" for _, r in top_buy.iterrows()),
          "  场外大宗最集中的价区：" + "，".join(f"{r['区间']}（{r['场外大宗']/1e6:.0f}）" for _, r in top_blk.iterrows()),
          "  说明：主动方向用 tick rule 推断，会有误判；场外大宗看不出买卖方向，只说明大户在那个价位大量换手。",
          "  这些信号还没有经过回测，属于观察。不构成投资建议。"]
    text = "\n".join(L)
    print(text)
    dest = Path(os.environ.get("RESULT_DIR_STOCK", ROOT / "backtests" / "results"))
    dest.mkdir(parents=True, exist_ok=True)
    (dest / f"mainforce_{ticker}.txt").write_text(text, encoding="utf-8")

    D.to_csv(dest / f"mainforce_{ticker}_daily.csv", encoding="utf-8-sig")  # 只含逐日汇总，不含原始逐笔
    try:
        chart_daily(ticker, D, dest / f"mainforce_{ticker}.png")
        chart_levels(ticker, act, step, spot, buy_cost, len(D), dest / f"mainforce_levels_{ticker}.png")
    except Exception as e:  # noqa: BLE001
        print(f"画图失败：{e}")


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["WenQuanYi Micro Hei", "WenQuanYi Zen Hei", "Noto Sans CJK SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def chart_daily(ticker, D, path):
    """主图：上=股价；下=每天大单买入（向上绿柱）和卖出（向下红柱），黑点=净额。"""
    plt = _plt()
    x = [str(i)[5:] for i in D.index]
    buy, sell = D["大单买额"] / 1e6, -D["大单卖额"] / 1e6
    net = D["大单净买"] / 1e6
    fig, (a, b) = plt.subplots(2, 1, figsize=(9, 8.5), sharex=True, gridspec_kw={"height_ratios": [1, 1.2]})
    a.plot(x, D["收盘"], marker="o", color="#264653", lw=2)
    for i in (0, int(np.argmin(D["收盘"].values)), int(np.argmax(D["收盘"].values)), len(x) - 1):
        a.annotate(f"{D['收盘'].iloc[i]:.0f}", (x[i], D["收盘"].iloc[i]), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=10, fontweight="bold")
    a.set_title("① 股价（收盘）", fontsize=13, loc="left")
    a.grid(alpha=.3)
    b.bar(x, buy, color="#2a9d8f", label="大单买入（向上）")
    b.bar(x, sell, color="#e76f51", label="大单卖出（向下）")
    b.axhline(0, color="#333", lw=1)
    b.scatter(x, net, color="black", zorder=3, s=30, label="净额 = 买入 − 卖出")
    for i, v in enumerate(net):
        b.annotate(f"{v:+.0f}", (x[i], v), textcoords="offset points", xytext=(0, 7 if v >= 0 else -13), ha="center", fontsize=8)
    b.set_title("② 每天大单（≥20 万美元）买入和卖出，单位：百万美元", fontsize=12, loc="left")
    b.legend(loc="lower left", fontsize=9)
    b.grid(alpha=.3, axis="y")
    plt.setp(b.get_xticklabels(), rotation=45)
    fig.suptitle(f"{ticker} 主力资金：买入在上、卖出在下（{x[0]}–{x[-1]}，{len(x)} 天累计净额 {net.sum():+.0f}）", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def chart_levels(ticker, act, step, spot, buy_cost, ndays, path):
    """价区图：横轴价格，大单净买向上、净卖向下；灰柱 = 场外大宗。"""
    plt = _plt()
    fig, (a, b) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    xs = act.index + step / 2
    v = act["大单净买"] / 1e6
    a.bar(xs, v, width=step * 0.85, color=np.where(v >= 0, "#2a9d8f", "#e76f51"))
    a.axhline(0, color="#333", lw=1)
    a.set_title("① 各价位大单净买入（向上=买多，向下=卖多，百万美元）", fontsize=12, loc="left")
    b.bar(xs, act["场外大宗"] / 1e6, width=step * 0.85, color="#8d99ae")
    b.set_title("② 各价位场外大宗成交额（大户换手，看不出方向）", fontsize=12, loc="left")
    for ax in (a, b):
        ax.axvline(spot, color="#264653", ls="--", lw=1.2)
        ax.axvline(buy_cost, color="#b08900", ls=":", lw=1.5)
        ax.grid(alpha=.3, axis="y")
    a.text(spot, a.get_ylim()[1] * 0.9, f" 现价 {spot:.0f}", fontsize=9)
    a.text(buy_cost, a.get_ylim()[1] * 0.75, f" 大单买入均价 {buy_cost:.0f}", fontsize=9, color="#b08900")
    b.set_xlabel("价格")
    fig.suptitle(f"{ticker} 主力资金价位分布（最近 {ndays} 个交易日）", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "TSLA", int(sys.argv[2]) if len(sys.argv) > 2 else 15)

