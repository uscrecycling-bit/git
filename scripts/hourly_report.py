"""小时级技术分析（盘中用）。

用法：python scripts/hourly_report.py NVDA
数据：雅虎 60 分钟 K 线（近 60 个交易日，只含正常交易时段）。
输出：hourly_<代码>.txt / hourly_<代码>.png（目录由 RESULT_DIR_STOCK 指定）
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[1]


def load(ticker: str) -> pd.DataFrame:
    """优先用 Alpaca（1 分钟线合成 60 分钟线），没有钥匙或出错时退回雅虎。"""
    from quant_lab import alpaca_data as ad

    if ad.has_keys():
        try:
            d = ad.hourly(ticker, days=60)
            if len(d) > 50:
                print(f"数据源：Alpaca SIP（{ticker}）")
                return d[["Open", "High", "Low", "Close", "Volume"]]
        except Exception as e:  # noqa: BLE001
            print(f"Alpaca 失败，改用雅虎：{e}")
    import yfinance as yf

    d = yf.download(ticker, period="60d", interval="60m", auto_adjust=False, prepost=False, progress=False)
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = d.columns.get_level_values(0)
    d = d[["Open", "High", "Low", "Close", "Volume"]].dropna()
    d.index = d.index.tz_convert("America/New_York")
    return d


def rsi(c: pd.Series, n: int = 14) -> pd.Series:
    dlt = c.diff()
    up = dlt.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-dlt.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def avwap(d: pd.DataFrame, start) -> float:
    w = d.loc[start:]
    tp = (w["High"] + w["Low"] + w["Close"]) / 3
    return float((tp * w["Volume"]).sum() / w["Volume"].sum())


def swings(d: pd.DataFrame, k: int = 3, n: int = 6):
    h, l = d["High"], d["Low"]
    hi = h[(h == h.rolling(2 * k + 1, center=True).max())].dropna()
    lo = l[(l == l.rolling(2 * k + 1, center=True).min())].dropna()
    return hi.tail(n), lo.tail(n)


def report(tk: str, d: pd.DataFrame) -> tuple[str, pd.DataFrame]:
    c = d["Close"]
    x = pd.DataFrame(index=d.index)
    x["EMA9"], x["EMA21"], x["EMA50"] = (c.ewm(span=s, adjust=False).mean() for s in (9, 21, 50))
    x["SMA200"] = c.rolling(200).mean()
    x["RSI"] = rsi(c)
    m = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    x["MACD"], x["SIG"] = m, m.ewm(span=9, adjust=False).mean()
    tr = pd.concat([d["High"] - d["Low"], (d["High"] - c.shift()).abs(), (d["Low"] - c.shift()).abs()], axis=1).max(axis=1)
    x["ATR"] = tr.rolling(14).mean()
    last = x.iloc[-1]
    p = float(c.iloc[-1])
    day = d.index[-1].date()
    today = d[d.index.date == day]
    days = sorted(set(d.index.date))
    prev = d[d.index.date == days[-2]] if len(days) > 1 else today
    low_idx = d["Low"].idxmin()

    L = [f"===== {tk} 小时级技术分析 | 最新 K 线 {d.index[-1]:%m-%d %H:%M}（美东）| 现价 {p:.2f} =====", ""]
    L.append("一、趋势（小时均线）")
    for k in ("EMA9", "EMA21", "EMA50", "SMA200"):
        if pd.notna(last[k]):
            L.append(f"  {k:<6} {last[k]:8.2f}  现价{'上方' if p > last[k] else '下方'} {p / last[k] - 1:+.1%}")
    order = [last["EMA9"], last["EMA21"], last["EMA50"]]
    L.append("  排列：" + ("多头（9>21>50）" if order[0] > order[1] > order[2] else "空头（9<21<50）" if order[0] < order[1] < order[2] else "交错"))
    cross = np.sign(x["EMA9"] - x["EMA21"]).diff().fillna(0)
    lc = cross[cross != 0].index
    if len(lc):
        L.append(f"  EMA9/21 最近交叉：{lc[-1]:%m-%d %H:%M} {'金叉' if cross.loc[lc[-1]] > 0 else '死叉'}")

    L += ["", "二、动能"]
    L.append(f"  RSI(14) {last['RSI']:.1f}（6 小时前 {x['RSI'].iloc[-7]:.1f}）"
             + ("  超卖" if last["RSI"] < 30 else "  超买" if last["RSI"] > 70 else ""))
    hist = x["MACD"] - x["SIG"]
    L.append(f"  MACD {last['MACD']:.2f} / 信号 {last['SIG']:.2f}，柱 {hist.iloc[-1]:+.2f}（前一根 {hist.iloc[-2]:+.2f}）")
    # 背离：最近 20 根内价格新低但 RSI 没新低
    w = x.iloc[-20:]
    pw = c.iloc[-20:]
    if pw.iloc[-1] <= pw.min() * 1.002 and w["RSI"].iloc[-1] > w["RSI"].min() + 3:
        L.append("  ⚠ 小时级底背离迹象：价格接近 20 小时新低，RSI 没有同步新低")

    L += ["", "三、今天"]
    if len(today):
        tv = avwap(d, today.index[0])
        L.append(f"  开 {today['Open'].iloc[0]:.2f}  高 {today['High'].max():.2f}  低 {today['Low'].min():.2f}  现 {p:.2f}；"
                 f"相对昨收 {p / prev['Close'].iloc[-1] - 1:+.1%}")
        L.append(f"  今日 VWAP {tv:.2f}，现价在其{'上方' if p > tv else '下方'}（{p / tv - 1:+.1%}）——盘中多空分界")
        L.append(f"  昨日 高 {prev['High'].max():.2f} / 低 {prev['Low'].min():.2f} / 收 {prev['Close'].iloc[-1]:.2f}")
        vol_avg = d.groupby(d.index.time)["Volume"].mean()
        lastv = today["Volume"].iloc[-1]
        norm = vol_avg.get(today.index[-1].time(), np.nan)
        if norm and np.isfinite(norm):
            L.append(f"  最新一小时成交量是同时段平均的 {lastv / norm:.1f} 倍")
    L.append(f"  ATR(14 小时) {last['ATR']:.2f}（约 {last['ATR'] / p:.1%}）")

    L += ["", "四、小时级支撑 / 压力"]
    hi, lo = swings(d)
    res = sorted({round(v, 2) for v in hi if v > p})[:4]
    sup = sorted({round(v, 2) for v in lo if v < p}, reverse=True)[:4]
    L.append("  上方摆动高点：" + (", ".join(f"{v:.2f}" for v in res) or "无"))
    L.append("  下方摆动低点：" + (", ".join(f"{v:.2f}" for v in sup) or "无"))
    L.append(f"  60 天最低 {d['Low'].min():.2f}（{low_idx:%m-%d %H:%M}），从该点起的 VWAP {avwap(d, low_idx):.2f}")
    L.append(f"  近 5 天 VWAP {avwap(d, d.index[d.index.date >= days[-5]][0]):.2f}")

    L += ["", "五、最近 8 小时"]
    for t, r in d.iloc[-8:].iterrows():
        L.append(f"  {t:%m-%d %H:%M}  开 {r['Open']:.2f} 高 {r['High']:.2f} 低 {r['Low']:.2f} 收 {r['Close']:.2f}  量 {r['Volume'] / 1e6:.1f}M")
    L += ["", "提醒：小时级信号噪音大，适合找盘中价位，不适合判断中期方向。不构成投资建议。"]
    return "\n".join(L), x


def chart(tk, d, x, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["WenQuanYi Micro Hei", "Noto Sans CJK SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    w = d.iloc[-120:]
    xx = x.loc[w.index]
    pos = np.arange(len(w))
    fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(12, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1, 1]})
    up = w["Close"] >= w["Open"]
    a1.vlines(pos, w["Low"], w["High"], color=np.where(up, "#16a34a", "#dc2626"), lw=0.8)
    a1.bar(pos, (w["Close"] - w["Open"]).abs(), bottom=np.minimum(w["Open"], w["Close"]), color=np.where(up, "#16a34a", "#dc2626"), width=0.6)
    for k, col in (("EMA9", "#2563eb"), ("EMA21", "#f59e0b"), ("EMA50", "#7c3aed")):
        a1.plot(pos, xx[k], color=col, lw=1, label=k)
    a1.legend(loc="upper left", fontsize=8)
    a1.set_title(f"{tk} 小时 K 线（近 120 小时）")
    a1.grid(alpha=0.3)
    a2.bar(pos, w["Volume"] / 1e6, color=np.where(up, "#86efac", "#fca5a5"))
    a2.set_ylabel("量(M)")
    a3.plot(pos, xx["RSI"], color="#7c3aed", lw=1)
    a3.axhline(70, ls="--", c="gray", lw=0.6)
    a3.axhline(30, ls="--", c="gray", lw=0.6)
    a3.set_ylabel("RSI")
    ticks = pos[::14]
    a3.set_xticks(ticks)
    a3.set_xticklabels([w.index[i].strftime("%m-%d %H") for i in ticks], rotation=0, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)


def main(tk: str):
    tk = tk.upper()
    d = load(tk)
    text, x = report(tk, d)
    print(text)
    dest = Path(os.environ.get("RESULT_DIR_STOCK", ROOT / "backtests" / "results"))
    dest.mkdir(parents=True, exist_ok=True)
    (dest / f"hourly_{tk}.txt").write_text(text, encoding="utf-8")
    try:
        chart(tk, d, x, dest / f"hourly_{tk}.png")
    except Exception as e:  # noqa: BLE001
        print(f"画图失败：{e}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "NVDA")
