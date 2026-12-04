"""个股成交量分析。

    python scripts/volume_report.py NVDA

内容：
  1. 近 3 个月成交量最大的 10 天（日期、涨跌、量是 60 日均量的几倍）
  2. 近 10 周每周：成交量、上涨日成交量占比、周涨跌
  3. 成交量加权均价 VWAP：近 20 日、从 52 周高点起、从近期最低点起
  4. 成交量价格分布（近 60 天）：哪个价位成交最密集（POC）、70% 成交集中区间
  5. 底部特征：最低点那天前后的成交量
输出 vol_<代码>.txt 和 vol_<代码>.png。
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tech_report import load  # noqa: E402


def analyze(ticker: str, d: pd.DataFrame) -> tuple[str, dict]:
    d = d.copy()
    d["ret"] = d["Close"].pct_change()
    d["vol60"] = d["Volume"].rolling(60).mean().shift(1)  # 不含当天
    d["mult"] = d["Volume"] / d["vol60"]
    d["typ"] = (d["High"] + d["Low"] + d["Close"]) / 3
    d["dollar"] = d["typ"] * d["Volume"]
    out = [f"===== {ticker} 成交量分析 | 数据截至 {d.index[-1].date()} | 收盘 {d['Close'].iloc[-1]:.2f} =====\n"]

    r3 = d.iloc[-63:]
    top = r3.nlargest(10, "Volume")
    out.append("一、近 3 个月成交量最大的 10 天")
    out.append("  日期          收盘     涨跌     成交量(百万)  是60日均量的")
    for i, r in top.sort_index().iterrows():
        out.append(f"  {i.date()}  {r['Close']:8.2f}  {r['ret']:+7.1%}  {r['Volume'] / 1e6:10.0f}    {r['mult']:.1f} 倍")
    up_big = (top["ret"] > 0).sum()
    out.append(f"  其中上涨 {up_big} 天、下跌 {10 - up_big} 天")

    out.append("\n二、近 10 周")
    w = d.iloc[-60:].copy()
    w["up_vol"] = w["Volume"].where(w["ret"] > 0, 0)
    wk = w.resample("W-FRI").agg({"Volume": "sum", "up_vol": "sum", "Close": "last"})
    wk["周涨跌"] = wk["Close"].pct_change()
    wk = wk.iloc[-10:]
    avg_w = d["Volume"].iloc[-260:-60].mean() * 5
    out.append("  周五日期      周成交量(百万)  相对过去均值  上涨日成交占比  周涨跌")
    for i, r in wk.iterrows():
        out.append(f"  {i.date()}  {r['Volume'] / 1e6:12.0f}    {r['Volume'] / avg_w:6.1f} 倍     {r['up_vol'] / r['Volume']:6.0%}      "
                   + (f"{r['周涨跌']:+.1%}" if pd.notna(r['周涨跌']) else "—"))

    out.append("\n三、成交量加权均价（VWAP）：这段时间买入者的平均成本")
    c = d["Close"].iloc[-1]
    rec = d.iloc[-252:]
    hi_day, lo_day = rec["High"].idxmax(), rec.loc[rec["High"].idxmax():, "Low"].idxmin()

    def vwap(x):
        return (x["typ"] * x["Volume"]).sum() / x["Volume"].sum()

    levels = {
        "近 20 日": vwap(d.iloc[-20:]),
        f"从 52 周高点 {hi_day.date()} 起": vwap(d.loc[hi_day:]),
        f"从近期最低点 {lo_day.date()} 起": vwap(d.loc[lo_day:]),
        "近 1 年": vwap(rec),
    }
    for k, v in levels.items():
        out.append(f"  {k}：{v:.2f}，现价{'高于' if c > v else '低于'}它 {c / v - 1:+.1%}"
                   f"（{'这批买家平均在赚钱' if c > v else '这批买家平均在亏钱'}）")

    out.append("\n四、近 60 天成交量价格分布")
    x = d.iloc[-60:]
    bins = np.linspace(x["Low"].min(), x["High"].max(), 25)
    prof = np.zeros(len(bins) - 1)
    for _, r in x.iterrows():  # 把每天的成交量平均分摊到当天的高低区间
        lo, hi = r["Low"], r["High"]
        for j in range(len(prof)):
            a, b = bins[j], bins[j + 1]
            ov = max(0.0, min(hi, b) - max(lo, a))
            if hi > lo:
                prof[j] += r["Volume"] * ov / (hi - lo)
    mids = (bins[:-1] + bins[1:]) / 2
    poc = mids[prof.argmax()]
    order = np.argsort(prof)[::-1]
    cum, sel = 0.0, []
    for j in order:
        sel.append(j)
        cum += prof[j]
        if cum >= 0.7 * prof.sum():
            break
    va_lo, va_hi = bins[min(sel)], bins[max(sel) + 1]
    out.append(f"  成交最密集价位（POC）：约 {poc:.2f}")
    out.append(f"  70% 成交集中区间：{va_lo:.2f} – {va_hi:.2f}")
    out.append(f"  现价 {c:.2f} 位于该区间{'上方' if c > va_hi else '下方' if c < va_lo else '之内'}")

    out.append("\n五、底部特征")
    li = d.index.get_loc(lo_day)
    seg = d.iloc[max(0, li - 3): li + 4]
    out.append(f"  最低点 {lo_day.date()}（最低 {d.loc[lo_day, 'Low']:.2f}）前后：")
    for i, r in seg.iterrows():
        mark = " ← 最低点" if i == lo_day else ""
        out.append(f"    {i.date()}  收盘 {r['Close']:7.2f}  {r['ret']:+6.1%}  量 {r['mult']:.1f} 倍{mark}")
    after = d.loc[lo_day:].iloc[1:]
    if len(after):
        out.append(f"  最低点之后 {len(after)} 天：涨 {c / d.loc[lo_day, 'Close'] - 1:+.1%}，"
                   f"平均成交量是 60 日均量的 {after['mult'].mean():.1f} 倍，"
                   f"上涨日成交占比 {after['Volume'].where(after['ret'] > 0, 0).sum() / after['Volume'].sum():.0%}")

    out.append("\n提醒：成交量描述的是已经发生的买卖，回测中成交量类指标没有显著的预测力。不构成投资建议。")
    return "\n".join(out), {"bins": bins, "prof": prof, "poc": poc, "va": (va_lo, va_hi), "vwap": levels, "d": d}


def intraday_big_flow(ticker: str, top_share: float = 0.1) -> pd.DataFrame:
    """"主力资金"估算（和国内软件的思路类似）：
    取近 60 天的 5 分钟 K 线，每天成交量最大的前 10% 的 5 分钟段视为"大单时段"，
    该段收盘高于开盘记为流入、低于开盘记为流出，金额 = 成交量 × 均价。
    这只是估算，不是真实的逐笔大单数据。
    """
    flow = intraday_flow_batch([ticker], calendar_days=90, top_share=top_share)
    return flow.get(ticker, pd.DataFrame())


def intraday_flow_batch(tickers: list[str], calendar_days: int = 1, top_share: float = 0.1):
    from quant_lab import alpaca_data as ad

    if not ad.has_keys():
        raise ValueError("盘中资金需要 Alpaca SIP 授权")
    cutoff = pd.Timestamp(ad._default_end()).tz_convert(ad.NY)
    now = pd.Timestamp.now(tz=ad.NY)
    first = (now.date() - pd.Timedelta(days=calendar_days - 1)).isoformat()
    sessions = ad.market_calendar(first, now.date().isoformat())
    bounds = {
        pd.Timestamp(r["date"]).date(): tuple(pd.Timestamp(f"{r['date']} {r[k]}", tz=ad.NY) for k in ("open", "close"))
        for r in sessions
    }
    if not bounds or cutoff <= min(x[0] for x in bounds.values()):
        return {}
    bars = ad.bars(tickers, min(x[0] for x in bounds.values()), cutoff, timeframe="5Min", adjustment="split")
    return {tk: summarize_intraday_flow(frame, bounds, cutoff, top_share) for tk, frame in bars.items()}


def summarize_intraday_flow(x, bounds, cutoff, top_share=0.1) -> pd.DataFrame:
    x = x.sort_index().loc[lambda d: d.index + pd.Timedelta(minutes=5) <= cutoff]
    x = x.dropna(subset=["Open", "High", "Low", "Close", "Volume"]).loc[lambda d: d["Volume"].gt(0)].copy()
    if x.empty:
        return pd.DataFrame()
    x["day"] = x.index.date
    x["amt"] = (x["High"] + x["Low"] + x["Close"]) / 3 * x["Volume"]
    x["sgn"] = np.sign(x["Close"] - x["Open"])
    rows = []
    for day, g in x.groupby("day"):
        if day not in bounds:
            continue
        start, end = bounds[day]
        g = g.loc[(g.index >= start) & (g.index < end)]
        if g.empty:
            continue
        cut = g["Volume"].quantile(1 - top_share)
        big = g[g["Volume"] >= cut]
        rows.append({"日期": pd.Timestamp(day), "全天成交额": g["amt"].sum(),
                     "行情时间": g.index[-1] + pd.Timedelta(minutes=5),
                     "观察窗收盘": end,
                     "大单流入": big.loc[big["sgn"] > 0, "amt"].sum(), "大单流出": big.loc[big["sgn"] < 0, "amt"].sum(),
                     "全部流入": g.loc[g["sgn"] > 0, "amt"].sum(), "全部流出": g.loc[g["sgn"] < 0, "amt"].sum()})
    if not rows:
        return pd.DataFrame()
    t = pd.DataFrame(rows).set_index("日期")
    t["大单净流入"] = t["大单流入"] - t["大单流出"]
    t["全部净流入"] = t["全部流入"] - t["全部流出"]
    t["大单净流入占比"] = t["大单净流入"] / t["全天成交额"]
    return t


def finra_short_volume(ticker: str, days: int = 30) -> pd.DataFrame:
    """FINRA 每日卖空成交量（场外报告设施汇总，免费公开，次日公布）。
    卖空占比 = 卖空成交量 / 该渠道总成交量。注意：做市商对冲也会产生大量卖空，所以要看变化而不是绝对值。
    """
    import urllib.request

    rows = []
    day = pd.Timestamp.today().normalize()
    tried = 0
    while len(rows) < days and tried < days * 2:
        day -= pd.Timedelta(days=1)
        tried += 1
        if day.weekday() >= 5:
            continue
        url = f"https://cdn.finra.org/equity/regsho/daily/CNMSshvol{day:%Y%m%d}.txt"
        try:
            with urllib.request.urlopen(url, timeout=20) as r:
                text = r.read().decode()
        except Exception:
            continue
        for line in text.splitlines():
            p = line.split("|")
            if len(p) >= 5 and p[1] == ticker:
                rows.append({"日期": day, "卖空量": float(p[2]), "总量": float(p[4])})
                break
    t = pd.DataFrame(rows)
    if t.empty:
        return t
    t = t.set_index("日期").sort_index()
    t["卖空占比"] = t["卖空量"] / t["总量"]
    return t


def main_force_section(ticker: str, d: pd.DataFrame) -> str:
    out = ["\n六、主力资金（估算）"]
    try:
        t = intraday_big_flow(ticker)
        if t.empty:
            out.append("  没有拿到 5 分钟数据")
        else:
            last20 = t.iloc[-20:]
            out.append(f"  数据：Alpaca SIP {len(t)} 个交易日的完整 5 分钟 K 线；"
                       f"截至 {t['行情时间'].iloc[-1]:%Y-%m-%d %H:%M %Z}，前 10% 放量时段为估算代理")
            for label, sl in (("近 5 日", t.iloc[-5:]), ("近 20 日", last20), (f"近 {len(t)} 日", t)):
                out.append(f"  {label}：大单净流入 {sl['大单净流入'].sum() / 1e9:+.2f} 十亿美元，占同期成交额 "
                           f"{sl['大单净流入'].sum() / sl['全天成交额'].sum():+.1%}；全部 5 分钟段净流入 {sl['全部净流入'].sum() / 1e9:+.2f} 十亿美元")
            out.append("  最近 10 天：")
            out.append("    日期          收盘     大单净流入(十亿美元)  占当日成交额")
            for i, r in t.iloc[-10:].iterrows():
                cl = d["Close"].get(i, np.nan)
                out.append(f"    {i.date()}  {cl:8.2f}  {r['大单净流入'] / 1e9:+14.2f}        {r['大单净流入占比']:+.1%}")
            pos = (last20["大单净流入"] > 0).sum()
            out.append(f"  近 20 天中大单净流入为正的天数：{pos} / {len(last20)}")
    except Exception as e:
        out.append(f"  5 分钟数据获取失败：{e}")
    try:
        s = finra_short_volume(ticker)
        if s.empty:
            out.append("  FINRA 卖空数据：没有拿到")
        else:
            out.append(f"\n  FINRA 每日卖空占比（近 {len(s)} 个交易日）：近 5 日平均 {s['卖空占比'].iloc[-5:].mean():.1%}，"
                       f"之前平均 {s['卖空占比'].iloc[:-5].mean():.1%}，区间最高 {s['卖空占比'].max():.1%}（{s['卖空占比'].idxmax().date()}），"
                       f"最低 {s['卖空占比'].min():.1%}（{s['卖空占比'].idxmin().date()}）")
            out.append("  最近 10 天：" + "，".join(f"{i:%m-%d} {v:.0%}" for i, v in s["卖空占比"].iloc[-10:].items()))
    except Exception as e:
        out.append(f"  FINRA 卖空数据获取失败：{e}")
    out.append("  说明：美股没有官方的\"主力资金\"数据。大单净流入是按 5 分钟成交估算的；卖空占比里包含做市商对冲，"
               "只宜看变化方向。机构持仓（13F）和内部人买卖（Form 4）需要设置 SEC 身份后才能加入。")
    return "\n".join(out)


def chart(ticker, info, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    for f in ("Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Micro Hei", "WenQuanYi Zen Hei"):
        if any(f in x.name for x in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = f
            break
    plt.rcParams["axes.unicode_minus"] = False
    d = info["d"].iloc[-60:]
    fig = plt.figure(figsize=(11, 7))
    gs = fig.add_gridspec(2, 2, width_ratios=[4, 1.2], height_ratios=[2.2, 1], wspace=0.03, hspace=0.08)
    ax, axp, axv = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 0])
    ax.plot(d.index, d["Close"], color="#111827", lw=1.5, label="收盘价")
    cols = ["#2563eb", "#f59e0b", "#16a34a", "#9ca3af"]
    for (k, v), col in zip(info["vwap"].items(), cols):
        ax.axhline(v, color=col, ls="--", lw=1, label=f"VWAP {k}：{v:.1f}")
    ax.axhspan(*info["va"], color="#fde68a", alpha=0.25, label="70% 成交集中区")
    ax.legend(fontsize=7.5, loc="upper right")
    ax.set_title(f"{ticker} 近 60 天成交量分析（截至 {info['d'].index[-1].date()}）")
    ax.grid(alpha=0.25)
    ax.tick_params(labelbottom=False)
    mids = (info["bins"][:-1] + info["bins"][1:]) / 2
    axp.barh(mids, info["prof"] / 1e6, height=np.diff(info["bins"]) * 0.9, color="#93c5fd")
    axp.barh([info["poc"]], [info["prof"].max() / 1e6], height=np.diff(info["bins"])[0] * 0.9, color="#2563eb")
    axp.set_ylim(ax.get_ylim())
    axp.tick_params(labelleft=False)
    axp.set_xlabel("按价位成交量(百万)")
    colors = np.where(d["ret"] >= 0, "#16a34a", "#dc2626")
    axv.bar(d.index, d["Volume"] / 1e6, color=colors)
    axv.plot(d.index, d["vol60"] / 1e6, color="#111827", lw=0.9, label="60 日均量")
    axv.legend(fontsize=8)
    axv.set_ylabel("成交量(百万)")
    axv.grid(alpha=0.25)
    fig.savefig(path, dpi=110, bbox_inches="tight")


def main(ticker):
    ticker = ticker.upper().replace(".", "-")
    d = load(ticker)
    text, info = analyze(ticker, d)
    text = text.replace("\n\n提醒：成交量描述", main_force_section(ticker, d) + "\n\n提醒：成交量描述")
    print(text)
    dest = Path(os.environ.get("RESULT_DIR_STOCK", Path(__file__).resolve().parents[1] / "backtests" / "results"))
    dest.mkdir(parents=True, exist_ok=True)
    (dest / f"vol_{ticker}.txt").write_text(text, encoding="utf-8")
    try:
        chart(ticker, info, dest / f"vol_{ticker}.png")
    except Exception as e:
        print(f"画图失败：{e}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "NVDA")
