"""机构阻力位 / 支撑位 + 各价位资金流向。

用法：python scripts/levels_report.py NVDA
输出：levels_<代码>.txt 和 levels_<代码>.png（结果目录由 RESULT_DIR_STOCK 指定）
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from quant_lab import levels as lv  # noqa: E402


def stars(score: float) -> str:
    return "★" * int(min(5, max(1, round(score))))


def money_by_price(d: pd.DataFrame, bin_pct: float = 0.02) -> pd.DataFrame:
    """把成交额按收盘价分区，分成上涨日/下跌日，看每个价区是买盘多还是卖盘多。"""
    step = d["Close"].iloc[-1] * bin_pct
    dollar = d["Close"] * d["Volume"]
    up = d["Close"] > d["Close"].shift(1)
    zone = (d["Close"] // step) * step
    g = pd.DataFrame({"区间下沿": zone, "上涨日成交额": dollar.where(up, 0), "下跌日成交额": dollar.where(~up, 0)})
    out = g.groupby("区间下沿").sum()
    out["净额"] = out["上涨日成交额"] - out["下跌日成交额"]
    out["天数"] = g.groupby("区间下沿").size()
    out.index = out.index.astype(float)
    return out.sort_index(ascending=False)


def big_prints_section(ticker: str) -> list[str]:
    """最近一个交易日的逐笔主力资金和大单价位（需要 Alpaca 钥匙）。"""
    from quant_lab import alpaca_data as ad

    if not ad.has_keys():
        return ["", "八、逐笔大单 / 场外大宗：未接入 Alpaca（设置 APCA_API_KEY_ID / APCA_API_SECRET_KEY 后自动启用）"]
    try:
        dd = ad.daily(ticker, (pd.Timestamp.today() - pd.Timedelta(days=10)).strftime("%Y-%m-%d"))
        day = dd.index[-1]
        raw = ad.trades(ticker, day + pd.Timedelta(hours=9, minutes=30), day + pd.Timedelta(hours=16))
        t = ad.classify(raw)
        bar_dollars = float(dd["Volume"].iloc[-1] * dd["VWAP"].iloc[-1])
        raw_dollars = float((raw["price"] * raw["size"]).sum())
        from collections import Counter
        cc = Counter(c for cs in raw["conditions"] for c in cs).most_common(8)
        f = ad.flow_summary(t)
        out = ["", f"八、逐笔大单 / 场外大宗（{day.date()}，Alpaca 全市场逐笔）",
               f"  成交额 {f['成交额']/1e9:.2f} 十亿美元；主动净流入 {f['主动净流入']/1e6:+.0f} 百万；"
               f"大单（≥20 万美元）净流入 {f['大单净流入']/1e6:+.0f} 百万（{f['大单笔数']} 笔）",
               f"  场外（含暗池）成交占比 {f['场外占比']:.0%}；场外大宗（≥1 万股）{f['场外大宗额']/1e6:.0f} 百万，均价 {f['场外大宗均价']:.2f}；全天 VWAP {f['VWAP']:.2f}",
               "  大额成交（≥100 万美元）集中价位："]
        for _, r in ad.big_print_levels(t).iterrows():
            out.append(f"    {r['price']:.2f}  {r['dollars']/1e6:6.0f} 百万  {int(r['count'])} 笔  场外占 {r['off_share']:.0%}")
        out.append(f"  核对：日线成交额 {bar_dollars/1e9:.2f} 十亿；原始逐笔 {len(raw)} 笔 {raw_dollars/1e9:.2f} 十亿；过滤后 {len(t)} 笔；常见条件码 {cc}")
        out.append("  说明：主动买卖用 tick rule 判断；场外成交方向不可靠，只计金额不计净流入。这些信号还没回测，属于观察。")
        return out
    except Exception as e:  # noqa: BLE001
        return ["", f"八、逐笔大单 / 场外大宗：取数失败（{e}）"]


def main(ticker: str, prices=None):
    import yfinance as yf
    from tech_report import load

    ticker = ticker.upper().replace(".", "-")
    d = prices if prices is not None else load(ticker, start=(pd.Timestamp.today() - pd.Timedelta(days=800)).strftime("%Y-%m-%d"))
    spot = float(d["Close"].iloc[-1])
    L: list[tuple[float, str, float]] = []
    lines = [f"===== {ticker} 机构阻力位 / 支撑位 | 数据截至 {d.index[-1].date()} | 收盘 {spot:.2f} =====", ""]

    # 1. 锚定 VWAP
    lines.append("一、锚定 VWAP（从某天起买入者的平均成本）")
    for name, a in lv.vwap_anchors(d).items():
        v = lv.anchored_vwap(d, a)
        w = 1.5 if name in ("52周高点起", "52周低点起", "近60日低点起") else 1.0
        L.append((v, f"VWAP {name}", w))
        lines.append(f"  {name:<20} {v:8.2f}  距现价 {v/spot-1:+.1%}  （{'被套' if spot < v else '获利'}）")

    # 2. 成交量分布
    lines += ["", "二、成交量分布（筹码堆积处）"]
    for label, win, w in (("近 60 天", 60, 1.5), ("近 1 年", 252, 1.0)):
        prof = lv.volume_profile(d.iloc[-win:])
        hv, lvn = lv.hvn_lvn(prof)
        poc = float(prof.idxmax())
        L.append((poc, f"{label}最密集价位 POC", w + 0.5))
        for h in hv:
            if abs(h - poc) / poc > 0.005:
                L.append((h, f"{label}成交密集区", w))
        near_lvn = [x for x in lvn if abs(x / spot - 1) < 0.25]
        lines.append(f"  {label}：POC {poc:.2f}；成交密集区 " + ", ".join(f"{h:.1f}" for h in hv)
                     + "；成交稀疏区（价格易快速穿过）" + (", ".join(f"{x:.1f}" for x in near_lvn[:6]) or "无"))

    # 3. 均线
    lines += ["", "三、均线"]
    for n, w in ((20, 0.8), (50, 1.2), (100, 0.8), (200, 1.5)):
        m = float(d["Close"].rolling(n).mean().iloc[-1])
        L.append((m, f"{n}日均线", w))
        lines.append(f"  {n} 日均线 {m:.2f}（距现价 {m/spot-1:+.1%}）")

    # 4. 期权
    lines += ["", "四、期权未平仓量（45 天内到期）"]
    try:
        from sentiment_report import option_snapshot
        _, opt = option_snapshot(ticker, max_exp=10)
        o, issue = lv.clean_options(opt, spot)
        if o.empty:
            lines.append(f"  {issue}")
        else:
            ol = lv.option_levels(o, spot, iv_ok=not issue.startswith("平值"))
            if issue:
                lines.append(f"  注意：{issue}")
            lines.append(f"  call wall（现价上方看涨 OI 最大）：{ol['call_wall']:.1f}")
            lines.append(f"  put wall（现价下方看跌 OI 最大）：{ol['put_wall']:.1f}")
            lines.append("  看涨 OI 前五：" + ", ".join(f"{k:g}({v/1000:.0f}k)" for k, v in ol["top_calls"].items()))
            lines.append("  看跌 OI 前五：" + ", ".join(f"{k:g}({v/1000:.0f}k)" for k, v in ol["top_puts"].items()))
            L.append((ol["call_wall"], "期权 call wall", 1.5))
            L.append((ol["put_wall"], "期权 put wall", 1.5))
            if "gex" in ol:
                flip = ol["gamma_flip"]
                lines.append(f"  做市商 gamma 合计（估算，每涨 1%）：{ol['gex_total']/1e9:+.2f} 十亿美元；"
                             + ("正 = 做市商倾向高抛低吸、压低波动" if ol["gex_total"] > 0 else "负 = 做市商倾向追涨杀跌、放大波动"))
                if np.isfinite(flip):
                    lines.append(f"  gamma 翻转位（估算）：{flip:.1f}，价格在其上方波动通常较小")
                    L.append((flip, "gamma 翻转位", 1.0))
                lines.append("  gamma 最集中的行权价：" + ", ".join(f"{k:g}" for k in ol["gex_top"]))
            lines.append("  说明：数据来自雅虎延迟报价，未平仓量每天早上更新一次；gamma 用常见假设估算，方向仅供参考。")
    except Exception as e:  # noqa: BLE001
        lines.append(f"  取不到期权数据：{e}")

    # 5. 整数关口 + 分析师目标价
    lines += ["", "五、整数关口与分析师目标价"]
    unit = 10 if spot > 100 else (5 if spot > 30 else 1)
    for k in np.arange(np.floor(spot * 0.75 / unit) * unit, spot * 1.3, unit):
        if k > 0:
            L.append((float(k), "整数关口", 0.5 if k % (unit * 5) else 0.8))
    try:
        t = yf.Ticker(ticker).analyst_price_targets
        if t:
            lines.append("  分析师目标价：" + "，".join(f"{k} {v:.0f}" for k, v in t.items() if isinstance(v, (int, float))))
            if t.get("low"):
                L.append((float(t["low"]), "分析师最低目标价", 0.8))
    except Exception:  # noqa: BLE001
        lines.append("  分析师目标价：取不到")

    # 合并
    cl = lv.cluster_levels(L, spot)
    res = cl[(cl["价位"] > spot * 1.003) & (cl["距现价"] < 0.35)].sort_values("价位").head(8)
    sup = cl[(cl["价位"] < spot * 0.997) & (cl["距现价"] > -0.35)].sort_values("价位", ascending=False).head(8)
    lines += ["", "六、综合：上方阻力位（由近到远，★ 越多越重要）"]
    for _, r in res.iterrows():
        lines.append(f"  {r['价位']:8.2f}（{r['下沿']:.1f}–{r['上沿']:.1f}，{r['距现价']:+.1%}）{stars(r['分数'])}  {r['来源']}")
    lines += ["", "    下方支撑位（由近到远）"]
    for _, r in sup.iterrows():
        lines.append(f"  {r['价位']:8.2f}（{r['下沿']:.1f}–{r['上沿']:.1f}，{r['距现价']:+.1%}）{stars(r['分数'])}  {r['来源']}")

    # 资金流向按价位
    mp = money_by_price(d.iloc[-60:])
    lines += ["", "七、近 60 天各价区资金流向（按收盘价分区；上涨日成交额 − 下跌日成交额）",
              "  价区              天数   上涨日(亿$)  下跌日(亿$)   净额(亿$)"]
    step = spot * 0.02
    for lo_, r in mp.iterrows():
        mark = "  ← 现价" if lo_ <= spot < lo_ + step else ""
        lines.append(f"  {lo_:7.1f}–{lo_+step:7.1f}  {int(r['天数']):4d}  {r['上涨日成交额']/1e8:11.0f}  {r['下跌日成交额']/1e8:11.0f}  {r['净额']/1e8:+10.0f}{mark}")
    lines.append("  看法：现价上方净额为负（卖盘多）的价区，是之前大量卖出/被套的地方，反弹到那里容易遇到抛压。")
    if prices is None:
        lines += big_prints_section(ticker)
    lines += ["", "提醒：这些价位描述的是筹码和仓位分布，不保证价格会在那里停住。不构成投资建议。"]

    text = "\n".join(lines)
    print(text)
    dest = Path(os.environ.get("RESULT_DIR_STOCK", ROOT / "backtests" / "results"))
    dest.mkdir(parents=True, exist_ok=True)
    (dest / f"levels_{ticker}.txt").write_text(text, encoding="utf-8")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["WenQuanYi Micro Hei", "Noto Sans CJK SC", "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False
        w = d.iloc[-120:]
        prof = lv.volume_profile(d.iloc[-60:])
        fig, (ax, axp) = plt.subplots(1, 2, figsize=(12, 6), sharey=True, gridspec_kw={"width_ratios": [4, 1]})
        ax.plot(w.index, w["Close"], color="#1f2937", lw=1.4, label="收盘价")
        for _, r in res.head(5).iterrows():
            ax.axhline(r["价位"], color="#dc2626", lw=0.6 + 0.3 * min(r["分数"], 5), alpha=0.7)
            ax.text(w.index[0], r["价位"], f" {r['价位']:.1f} 阻力", color="#dc2626", va="bottom", fontsize=8)
        for _, r in sup.head(5).iterrows():
            ax.axhline(r["价位"], color="#16a34a", lw=0.6 + 0.3 * min(r["分数"], 5), alpha=0.7)
            ax.text(w.index[0], r["价位"], f" {r['价位']:.1f} 支撑", color="#16a34a", va="top", fontsize=8)
        ax.set_title(f"{ticker} 阻力 / 支撑（截至 {d.index[-1].date()}）")
        ax.grid(alpha=0.3)
        axp.barh(prof.index, prof.values, height=(prof.index[1] - prof.index[0]) if len(prof) > 1 else 1, color="#93c5fd")
        axp.set_title("近 60 天成交量分布")
        axp.set_xticks([])
        fig.tight_layout()
        fig.savefig(dest / f"levels_{ticker}.png", dpi=110)
    except Exception as e:  # noqa: BLE001
        print(f"画图失败：{e}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "NVDA")
