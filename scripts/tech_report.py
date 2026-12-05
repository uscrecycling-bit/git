"""个股技术分析：均线、RSI、MACD、布林带、ATR、成交量、支撑压力、斐波那契，并画图。

    python scripts/tech_report.py NVDA

输出 tech_<代码>.txt 和 tech_<代码>.png（到 RESULT_DIR_STOCK，默认 backtests/results）。
提醒：我们的回测显示，这类技术信号对大盘股的预测力很弱，这里只用来描述当前状态。
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def load(ticker: str, start: str = "2023-01-01") -> pd.DataFrame:
    """优先用 Alpaca（全市场 SIP），没有钥匙或出错时退回雅虎。"""
    from quant_lab import alpaca_data as ad

    if ad.has_keys():
        try:
            d = ad.daily(ticker, start)
            if len(d) > 50:
                print(f"数据源：Alpaca SIP（{ticker}）")
                out = d[["Open", "High", "Low", "Close", "Volume"]]
                out.attrs["source"] = "alpaca_sip"
                return out
        except Exception as e:  # noqa: BLE001
            print(f"Alpaca 失败，改用雅虎：{e}")
    import yfinance as yf

    df = yf.download(ticker, start=start, auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df[["Open", "High", "Low", "Close", "Volume"]].dropna()


def indicators(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    c = d["Close"]
    for n in (20, 50, 200):
        d[f"SMA{n}"] = c.rolling(n).mean()
    delta = c.diff()
    up, dn = delta.clip(lower=0), -delta.clip(upper=0)
    rs = up.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean() / dn.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    d["RSI14"] = 100 - 100 / (1 + rs)
    ema12, ema26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    d["MACD"] = ema12 - ema26
    d["MACD_signal"] = d["MACD"].ewm(span=9, adjust=False).mean()
    d["MACD_hist"] = d["MACD"] - d["MACD_signal"]
    mid, sd = c.rolling(20).mean(), c.rolling(20).std()
    d["BB_up"], d["BB_mid"], d["BB_low"] = mid + 2 * sd, mid, mid - 2 * sd
    d["BB_pctB"] = (c - d["BB_low"]) / (d["BB_up"] - d["BB_low"])
    d["BB_width"] = (d["BB_up"] - d["BB_low"]) / mid
    tr = pd.concat([d["High"] - d["Low"], (d["High"] - c.shift()).abs(), (d["Low"] - c.shift()).abs()], axis=1).max(axis=1)
    d["ATR14"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    d["VOL20"], d["VOL60"] = d["Volume"].rolling(20).mean(), d["Volume"].rolling(60).mean()
    d["OBV"] = (np.sign(c.diff()).fillna(0) * d["Volume"]).cumsum()
    # 2026-12-05 新增（观察，待 #64 检验）：短均线、趋势强度、随机指标、离 52 周高点
    d["EMA9"], d["EMA21"] = c.ewm(span=9, adjust=False).mean(), c.ewm(span=21, adjust=False).mean()
    up_move, dn_move = d["High"].diff(), -d["Low"].diff()
    plus_dm = up_move.where((up_move > dn_move) & (up_move > 0), 0.0)
    minus_dm = dn_move.where((dn_move > up_move) & (dn_move > 0), 0.0)
    atr_w = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    d["PDI14"] = 100 * plus_dm.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean() / atr_w
    d["MDI14"] = 100 * minus_dm.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean() / atr_w
    dx = 100 * (d["PDI14"] - d["MDI14"]).abs() / (d["PDI14"] + d["MDI14"]).replace(0, np.nan)
    d["ADX14"] = dx.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    lo14, hi14 = d["Low"].rolling(14).min(), d["High"].rolling(14).max()
    d["STOCH_K"] = 100 * (c - lo14) / (hi14 - lo14).replace(0, np.nan)
    d["STOCH_D"] = d["STOCH_K"].rolling(3).mean()
    d["FROM_52W_HIGH"] = c / d["High"].rolling(252, min_periods=120).max() - 1
    d["OBV_SLOPE20"] = d["OBV"].diff(20) / d["Volume"].rolling(20).sum().replace(0, np.nan)
    return d


def cross_dates(a: pd.Series, b: pd.Series):
    s = np.sign(a - b).dropna()
    ch = s[s != s.shift()].iloc[1:]
    return [(i.date(), "金叉（短线上穿长线）" if v > 0 else "死叉（短线下穿长线）") for i, v in ch.items()]


def swing_levels(d: pd.DataFrame, window: int = 5, lookback: int = 120):
    """近 lookback 天的局部高点和低点（前后各 window 天内的极值）。"""
    x = d.iloc[-lookback:]
    hi = x["High"][(x["High"] == x["High"].rolling(2 * window + 1, center=True).max())]
    lo = x["Low"][(x["Low"] == x["Low"].rolling(2 * window + 1, center=True).min())]
    return hi, lo


def report(ticker: str, d: pd.DataFrame) -> str:
    L = d.iloc[-1]
    c = L["Close"]
    out = [f"===== {ticker} 技术分析 | 数据截至 {d.index[-1].date()} | 收盘 {c:.2f} =====\n"]

    out.append("一、趋势（均线）")
    for n in (20, 50, 200):
        v = L[f"SMA{n}"]
        slope = d[f"SMA{n}"].iloc[-1] / d[f"SMA{n}"].iloc[-11] - 1
        out.append(f"  {n} 日均线 {v:.2f}，股价在其{'上方' if c > v else '下方'} {c / v - 1:+.1%}；均线近 10 日{'上升' if slope > 0 else '下降'} {slope:+.1%}")
    order = "多头排列（20>50>200）" if L["SMA20"] > L["SMA50"] > L["SMA200"] else (
        "空头排列（20<50<200）" if L["SMA20"] < L["SMA50"] < L["SMA200"] else "均线交错，趋势不明确")
    out.append(f"  排列：{order}")
    cx = cross_dates(d["SMA50"], d["SMA200"])
    if cx:
        out.append(f"  50/200 日均线最近一次交叉：{cx[-1][0]} {cx[-1][1]}")

    out.append("\n二、动能")
    rsi = L["RSI14"]
    zone = "超卖（<30）" if rsi < 30 else "超买（>70）" if rsi > 70 else "中性"
    out.append(f"  RSI(14) {rsi:.1f}，{zone}；5 天前 {d['RSI14'].iloc[-6]:.1f}")
    h, h1 = L["MACD_hist"], d["MACD_hist"].iloc[-2]
    out.append(f"  MACD {L['MACD']:.2f}，信号线 {L['MACD_signal']:.2f}，柱状 {h:+.2f}（前一日 {h1:+.2f}，"
               f"{'绿柱放大' if h > 0 and h > h1 else '绿柱缩小' if h > 0 else '红柱缩短，下跌动能减弱' if h > h1 else '红柱加长，下跌动能增强'}）")
    mx = cross_dates(d["MACD"], d["MACD_signal"])
    if mx:
        out.append(f"  MACD 最近一次交叉：{mx[-1][0]} {mx[-1][1]}")

    out.append("\n三、波动")
    out.append(f"  布林带(20,2)：上轨 {L['BB_up']:.2f}，中轨 {L['BB_mid']:.2f}，下轨 {L['BB_low']:.2f}；%B = {L['BB_pctB']:.2f}"
               f"（0 = 下轨，1 = 上轨）；带宽 {L['BB_width']:.1%}，一年中位数 {d['BB_width'].iloc[-252:].median():.1%}")
    out.append(f"  ATR(14) {L['ATR14']:.2f}，约占股价 {L['ATR14'] / c:.1%}（日均波动幅度）")

    out.append("\n四、成交量")
    out.append(f"  20 日均量 / 60 日均量 = {L['VOL20'] / L['VOL60']:.2f}；最近 5 天均量 / 60 日均量 = {d['Volume'].iloc[-5:].mean() / L['VOL60']:.2f}")
    obv_chg = d["OBV"].iloc[-1] - d["OBV"].iloc[-21]
    out.append(f"  OBV 近 21 天变化 {obv_chg / d['Volume'].iloc[-21:].sum():+.0%}（占同期总成交量，负 = 下跌日成交更多）")

    out.append("\n五、支撑与压力")
    hi52, lo52 = d["High"].iloc[-252:].max(), d["Low"].iloc[-252:].min()
    out.append(f"  52 周最高 {hi52:.2f}（{d['High'].iloc[-252:].idxmax().date()}），最低 {lo52:.2f}（{d['Low'].iloc[-252:].idxmin().date()}）")
    hi, lo = swing_levels(d)
    sup = sorted({round(v, 2) for v in lo if v < c}, reverse=True)[:3]
    res = sorted({round(v, 2) for v in hi if v > c})[:3]
    out.append(f"  近 120 天局部低点（下方支撑）：{', '.join(f'{v:.2f}' for v in sup) or '—'}")
    out.append(f"  近 120 天局部高点（上方压力）：{', '.join(f'{v:.2f}' for v in res) or '—'}")
    rec = d.iloc[-252:]
    top_i = rec["High"].idxmax()
    low_after = rec.loc[top_i:, "Low"].min()
    span = rec["High"].max() - low_after
    if span > 0:
        fib = {f"{p:.1%}": low_after + span * p for p in (0.236, 0.382, 0.5, 0.618)}
        out.append(f"  斐波那契回撤（52 周高点 {rec['High'].max():.2f} → 之后最低 {low_after:.2f}）：" +
                   "，".join(f"{k} {v:.2f}" for k, v in fib.items()))
    prev = d.iloc[-2]
    pp = (prev["High"] + prev["Low"] + prev["Close"]) / 3
    out.append(f"  经典枢轴（按前一日）：PP {pp:.2f}，R1 {2 * pp - prev['Low']:.2f}，S1 {2 * pp - prev['High']:.2f}，"
               f"R2 {pp + prev['High'] - prev['Low']:.2f}，S2 {pp - prev['High'] + prev['Low']:.2f}")

    out.append("\n提醒：我们的回测显示，RSI、均线、52 周高点等技术信号对大盘股基本没有预测力。以上只描述当前状态，不构成投资建议。")
    return "\n".join(out)


def chart(ticker: str, d: pd.DataFrame, path: Path, window: int = 250):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    for f in ("Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Micro Hei", "WenQuanYi Zen Hei", "SimHei"):
        if any(f in x.name for x in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = f
            break
    plt.rcParams["axes.unicode_minus"] = False
    import matplotlib.dates as mdates

    x = d.iloc[-window:]
    fig, ax = plt.subplots(4, 1, figsize=(11, 10), sharex=True, gridspec_kw={"height_ratios": [3.2, 1, 1, 1]})
    a = ax[0]
    a.plot(x.index, x["Close"], color="#1f2937", lw=1.4, label="收盘价")
    for n, col in ((20, "#2563eb"), (50, "#f59e0b"), (200, "#dc2626")):
        a.plot(x.index, x[f"SMA{n}"], color=col, lw=1, label=f"{n} 日均线")
    a.fill_between(x.index, x["BB_low"], x["BB_up"], color="#93c5fd", alpha=0.18, label="布林带")
    span = "近一年" if window >= 200 else f"近 {window} 个交易日"
    a.set_title(f"{ticker} 技术图（{span}，截至 {d.index[-1].date()}）")
    # 标出关键日期：区间最高、最低、最新
    hi_i, lo_i = x["Close"].idxmax(), x["Close"].idxmin()
    for t, dy in ((hi_i, 12), (lo_i, -18), (x.index[-1], 12)):
        a.annotate(f"{t:%m-%d}\n{x.loc[t, 'Close']:.0f}", (t, x.loc[t, "Close"]), textcoords="offset points",
                   xytext=(0, dy), ha="center", fontsize=8, fontweight="bold",
                   arrowprops=dict(arrowstyle="-", color="#6b7280", lw=0.6))
    a.legend(loc="upper left", fontsize=8, ncol=5)
    a.grid(alpha=0.25)
    colors = np.where(x["Close"].diff() >= 0, "#16a34a", "#dc2626")
    ax[1].bar(x.index, x["Volume"] / 1e6, color=colors, width=1.0)
    ax[1].plot(x.index, x["VOL20"] / 1e6, color="#111827", lw=0.8)
    ax[1].set_ylabel("成交量(百万)")
    for t in x["Volume"].nlargest(3 if window >= 200 else 4).index:  # 放量最大的几天标日期
        ax[1].annotate(f"{t:%m-%d}", (t, x.loc[t, "Volume"] / 1e6), textcoords="offset points", xytext=(0, 2),
                       ha="center", fontsize=7, color="#b91c1c" if x["Close"].diff().loc[t] < 0 else "#15803d")
    ax[2].plot(x.index, x["RSI14"], color="#7c3aed", lw=1)
    for lvl in (30, 70):
        ax[2].axhline(lvl, color="#9ca3af", ls="--", lw=0.8)
    ax[2].set_ylim(0, 100)
    ax[2].set_ylabel("RSI(14)")
    ax[3].bar(x.index, x["MACD_hist"], color=np.where(x["MACD_hist"] >= 0, "#16a34a", "#dc2626"), width=1.0)
    ax[3].plot(x.index, x["MACD"], color="#2563eb", lw=0.9, label="MACD")
    ax[3].plot(x.index, x["MACD_signal"], color="#f59e0b", lw=0.9, label="信号线")
    ax[3].legend(loc="upper left", fontsize=8)
    ax[3].set_ylabel("MACD")
    for a_ in ax[1:]:
        a_.grid(alpha=0.25)
    if window >= 200:
        ax[3].xaxis.set_major_locator(mdates.MonthLocator())
        ax[3].xaxis.set_major_formatter(mdates.DateFormatter("%y-%m"))
    else:
        ax[3].xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO))
        ax[3].xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
        for a_ in ax:
            a_.grid(alpha=0.35, axis="x")
    plt.setp(ax[3].get_xticklabels(), rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(path, dpi=110)


def main(ticker: str):
    ticker = ticker.upper().replace(".", "-")
    d = indicators(load(ticker))
    text = report(ticker, d)
    print(text)
    dest = Path(os.environ.get("RESULT_DIR_STOCK", Path(__file__).resolve().parents[1] / "backtests" / "results"))
    dest.mkdir(parents=True, exist_ok=True)
    (dest / f"tech_{ticker}.txt").write_text(text, encoding="utf-8")
    try:
        chart(ticker, d, dest / f"tech_{ticker}.png")
        chart(ticker, d, dest / f"tech_{ticker}_60d.png", window=60)
    except Exception as e:  # 图画不出来不影响文字报告
        print(f"画图失败：{e}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "NVDA")
