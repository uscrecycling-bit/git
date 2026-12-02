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

BIG, HUGE, BLOCK = 200_000, 1_000_000, 10_000


def day_stats(ticker: str, day: pd.Timestamp, step: float):
    t = ad.classify(ad.trades(ticker, day + pd.Timedelta(hours=9, minutes=30), day + pd.Timedelta(hours=16)))
    if t.empty:
        return None
    on, off = t[~t["off_exchange"]], t[t["off_exchange"]]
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
    row = {
        "日期": day.date(), "收盘": float(t["price"].iloc[-1]),
        "VWAP": float((t["price"] * t["size"]).sum() / t["size"].sum()),
        "成交额": float(t["dollars"].sum()),
        "主动净流入": float((on["side"] * on["dollars"]).sum()),
        "大单净买": float((big["side"] * big["dollars"]).sum()),
        "特大单净买": float((huge["side"] * huge["dollars"]).sum()),
        "场外占比": float(off["dollars"].sum() / t["dollars"].sum()),
        "场外大宗": float(blocks["dollars"].sum()),
        "大宗均价": float((blocks["price"] * blocks["size"]).sum() / blocks["size"].sum()) if len(blocks) else np.nan,
        "大单买额": float(bb["dollars"].sum()), "大单买股": float(bb["size"].sum()),
        "大单卖额": float(bs["dollars"].sum()), "大单卖股": float(bs["size"].sum()),
    }
    return row, bins


def main(ticker: str, days: int = 15):
    ticker = ticker.upper()
    if not ad.has_keys():
        print("需要 Alpaca 钥匙（APCA_API_KEY_ID / APCA_API_SECRET_KEY）")
        return
    dd = ad.daily(ticker, (pd.Timestamp.today() - pd.Timedelta(days=days * 2 + 10)).strftime("%Y-%m-%d"))
    dlist = list(dd.index[-days:])
    spot = float(dd["Close"].iloc[-1])
    step = round(spot * 0.01, 2)
    res = []
    for d in dlist:  # 逐日顺序取，配合限速，避免 429
        r = day_stats(ticker, d, step)
        if r:
            res.append(r)
        print(f"  {d.date()} 完成", flush=True)
    D = pd.DataFrame([r[0] for r in res]).set_index("日期")
    B = pd.concat([r[1] for r in res]).groupby(level=0).sum().sort_index()
    B.index.name = "价区下沿"

    buy_cost = D["大单买额"].sum() / D["大单买股"].sum()
    sell_cost = D["大单卖额"].sum() / D["大单卖股"].sum()
    blk = D.dropna(subset=["大宗均价"])
    blk_cost = (blk["大宗均价"] * blk["场外大宗"]).sum() / blk["场外大宗"].sum() if len(blk) else np.nan

    L = [f"===== {ticker} 主力资金建仓区 | 最近 {len(D)} 个交易日 {D.index[0]} ~ {D.index[-1]} | 现价 {spot:.2f} =====", "",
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

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.rcParams["font.sans-serif"] = ["WenQuanYi Micro Hei", "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 7), sharey=True)
        y = act.index + step / 2
        a1.barh(y, act["大单净买"] / 1e6, height=step * 0.85, color=np.where(act["大单净买"] >= 0, "#2a9d8f", "#e76f51"))
        a1.set_title("大单净买入（百万美元）")
        a1.axvline(0, color="#555", lw=0.8)
        a2.barh(y, act["场外大宗"] / 1e6, height=step * 0.85, color="#8d99ae")
        a2.set_title("场外大宗成交额（百万美元）")
        for a in (a1, a2):
            a.axhline(spot, color="#264653", ls="--", lw=1)
            a.axhline(buy_cost, color="#e9c46a", ls=":", lw=1.5)
        a1.text(a1.get_xlim()[0], spot, f" 现价 {spot:.1f}", va="bottom", fontsize=9)
        a1.text(a1.get_xlim()[0], buy_cost, f" 大单买入均价 {buy_cost:.1f}", va="top", fontsize=9, color="#b08900")
        a1.set_ylabel("价格")
        fig.suptitle(f"{ticker} 主力资金价区分布（最近 {len(D)} 个交易日，Alpaca 全市场逐笔）")
        fig.tight_layout()
        fig.savefig(dest / f"mainforce_{ticker}.png", dpi=110)
    except Exception as e:  # noqa: BLE001
        print(f"画图失败：{e}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "TSLA", int(sys.argv[2]) if len(sys.argv) > 2 else 15)
