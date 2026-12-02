"""周线技术分析：python scripts/weekly_report.py TSLA
周 K 由日线合成（优先 Alpaca，2016 起；否则雅虎）。均线用 10 / 30 / 40 周（40 周 ≈ 200 日）。"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def weekly(d: pd.DataFrame) -> pd.DataFrame:
    w = d.resample("W-FRI").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna()
    c = w["Close"]
    for n in (10, 30, 40):
        w[f"SMA{n}"] = c.rolling(n).mean()
    dl = c.diff()
    up, dn = dl.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean(), (-dl.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    w["RSI"] = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    e12, e26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    w["MACD"] = e12 - e26
    w["SIG"] = w["MACD"].ewm(span=9, adjust=False).mean()
    m, s = c.rolling(20).mean(), c.rolling(20).std()
    w["BBU"], w["BBM"], w["BBL"] = m + 2 * s, m, m - 2 * s
    tr = pd.concat([w["High"] - w["Low"], (w["High"] - c.shift()).abs(), (w["Low"] - c.shift()).abs()], axis=1).max(axis=1)
    w["ATR"] = tr.rolling(14).mean()
    return w


def swings(w: pd.DataFrame, k: int = 3, look: int = 104):
    x = w.iloc[-look:]
    hi = x["High"][(x["High"] == x["High"].rolling(2 * k + 1, center=True).max())]
    lo = x["Low"][(x["Low"] == x["Low"].rolling(2 * k + 1, center=True).min())]
    return hi, lo


def main(ticker: str):
    from tech_report import load

    ticker = ticker.upper().replace(".", "-")
    d = load(ticker, start="2016-01-01")
    w = weekly(d)
    r, p = w.iloc[-1], w.iloc[-2]
    spot = r["Close"]
    L = [f"===== {ticker} 周线技术分析 | 本周截至 {d.index[-1].date()} | 现价 {spot:.2f} =====", "", "一、趋势（周均线）"]
    for n in (10, 30, 40):
        v, v4 = w[f"SMA{n}"].iloc[-1], w[f"SMA{n}"].iloc[-5]
        L.append(f"  {n} 周均线 {v:.2f}，股价{'上方' if spot > v else '下方'} {spot/v-1:+.1%}；近 4 周均线 {v/v4-1:+.1%}")
    s10, s30, s40 = r["SMA10"], r["SMA30"], r["SMA40"]
    L.append("  排列：" + ("多头（10>30>40）" if s10 > s30 > s40 else "空头（10<30<40）" if s10 < s30 < s40 else "交错，长期趋势未定"))
    up_weeks = int((w["Close"].diff().iloc[-8:] > 0).sum())
    L.append(f"  最近 8 周：{up_weeks} 涨 {8-up_weeks} 跌；本周 {spot/p['Close']-1:+.1%}")
    L += ["", "二、动能",
          f"  周 RSI(14) {r['RSI']:.1f}（4 周前 {w['RSI'].iloc[-5]:.1f}）",
          f"  周 MACD {r['MACD']:.2f}，信号 {r['SIG']:.2f}，柱 {r['MACD']-r['SIG']:+.2f}（上周 {p['MACD']-p['SIG']:+.2f}）"]
    xs = np.sign(w["MACD"] - w["SIG"]).diff().fillna(0)
    if (xs != 0).any():
        t = xs[xs != 0].index[-1]
        L.append(f"  周 MACD 最近交叉：{t.date()} {'金叉' if xs[t] > 0 else '死叉'}")
    pb = (spot - r["BBL"]) / (r["BBU"] - r["BBL"])
    L += ["", "三、波动",
          f"  周布林(20,2)：上轨 {r['BBU']:.2f} 中轨 {r['BBM']:.2f} 下轨 {r['BBL']:.2f}；%B {pb:.2f}",
          f"  周 ATR(14) {r['ATR']:.2f}（约 {r['ATR']/spot:.1%}，一周常见波动幅度）",
          "", "四、量能",
          f"  最近 4 周均量 / 26 周均量 = {w['Volume'].iloc[-4:].mean()/w['Volume'].iloc[-26:].mean():.2f}"]
    hi, lo = swings(w)
    L += ["", "五、周线级支撑 / 压力（近 2 年摆动点）",
          "  上方：" + ", ".join(f"{v:.2f}（{i.date()}）" for i, v in hi[hi > spot].sort_values().head(4).items()),
          "  下方：" + ", ".join(f"{v:.2f}（{i.date()}）" for i, v in lo[lo < spot].sort_values(ascending=False).head(4).items()),
          f"  2 年最高 {w['High'].iloc[-104:].max():.2f}，最低 {w['Low'].iloc[-104:].min():.2f}",
          "", "提醒：周线看中长期结构，信号慢、反应滞后。技术指标对大盘股的预测力在我们的回测里很弱。不构成投资建议。"]
    text = "\n".join(L)
    print(text)
    dest = Path(os.environ.get("RESULT_DIR_STOCK", ROOT / "backtests" / "results"))
    dest.mkdir(parents=True, exist_ok=True)
    (dest / f"weekly_{ticker}.txt").write_text(text, encoding="utf-8")
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.rcParams["font.sans-serif"] = ["WenQuanYi Micro Hei", "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False
        x = w.iloc[-104:]
        fig, (a, b) = plt.subplots(2, 1, figsize=(12, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
        col = np.where(x["Close"] >= x["Open"], "#2a9d8f", "#e76f51")
        a.vlines(x.index, x["Low"], x["High"], color=col, lw=1)
        a.bar(x.index, (x["Close"] - x["Open"]).abs(), bottom=x[["Open", "Close"]].min(axis=1), color=col, width=4)
        for n, c in ((10, "#e9c46a"), (30, "#264653"), (40, "#9b2226")):
            a.plot(x.index, x[f"SMA{n}"], color=c, lw=1.2, label=f"{n} 周线")
        a.fill_between(x.index, x["BBL"], x["BBU"], color="#8d99ae", alpha=0.12, label="周布林带")
        a.legend(loc="upper left", fontsize=8)
        a.set_title(f"{ticker} 周线（近 2 年）")
        b.bar(x.index, x["MACD"] - x["SIG"], color=np.where(x["MACD"] >= x["SIG"], "#2a9d8f", "#e76f51"), width=4)
        b.plot(x.index, x["MACD"], color="#264653", lw=1)
        b.plot(x.index, x["SIG"], color="#e9c46a", lw=1)
        b.set_title("周 MACD", fontsize=9)
        fig.tight_layout()
        fig.savefig(dest / f"weekly_{ticker}.png", dpi=110)
    except Exception as e:  # noqa: BLE001
        print(f"画图失败：{e}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "TSLA")
