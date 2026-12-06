"""SQRC Stock Dashboard：按 W3Data 个股仪表盘的样式画（用户 2026-12-06：“根据里面的，创造与他一样的图型”）。

同样 6 张、同样顺序、同样画法，竖着排成一张长图，手机上从上往下看：
1. Fear Greed Index：上图收盘价折线；下图只在极端时出柱——贪婪（≥75）红柱向上、恐惧（≤25）绿柱向下，柱高 = 偏离 50 的分数 × 4
2. Darkpool Short Volume：FINRA 场外卖空量，柱子从 365 日均值画起，高于均值绿、低于红
3. Short Term Trend：L（看多，绿）/ S（看空，红）分数柱（自算近似：DI 差 × ADX；W3Data MegaTrend 公式未公开）
4. Option Call Volume：看涨成交量，从 365 日均值画起，高于绿、低于红
5. Option Put Call Ratio：同上
6. Option IV：折线，高于 365 日均值的段红、低于蓝
每张图左上角“日期 最新值”、右侧“AVG=均值 AveragePeriod=365”。只用我们自己的数据。💭 观察，不构成投资建议。
输出 reports/dashboard/<代码>.png。用法：python scripts/stock_dashboard.py [代码 ...]（默认 focus.txt）
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "reports" / "dashboard"
N = 60
GREEN, RED, BLUE, GREY = "#5a9a4a", "#d9534f", "#2f55d4", "#9a9a9a"


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "WenQuanYi Zen Hei"]
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def _fmt(v: float) -> str:
    a = abs(v)
    return f"{v / 1e6:.1f}M" if a >= 1e6 else f"{v / 1e3:.1f}K" if a >= 1e4 else f"{v:.2f}" if a < 10 else f"{v:.2f}" if a < 1000 else f"{v:,.0f}"


def _avg365(s: pd.Series) -> float:
    s = s.dropna()
    return float(s[s.index > s.index[-1] - pd.Timedelta(days=365)].mean())


def _frame(ax, title: str, day, value: str, vcolor: str, avg: float | None):
    ax.set_title(title, fontsize=14, color="#444", pad=24)
    ax.text(0, 1.02, f"{day:%y-%m-%d}", transform=ax.transAxes, fontsize=9, fontweight="bold")
    ax.text(.3, 1.02, value, transform=ax.transAxes, fontsize=10, fontweight="bold", color=vcolor)
    ax.text(.01, .93, "SQRC", transform=ax.transAxes, fontsize=11, fontweight="bold", va="top")
    if avg is not None:
        ax.text(.01, .84, f"AVG={_fmt(avg)} AveragePeriod=365", transform=ax.transAxes, fontsize=8, va="top")
    ax.grid(axis="y", color="#e6e6e6", lw=.8)
    ax.set_xticks([])
    for sp in ax.spines.values():
        sp.set_color("#d0d0d0")
    ax.tick_params(axis="y", labelsize=8, colors="#666")
    from matplotlib.ticker import FuncFormatter  # noqa: PLC0415
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: _fmt(y)))


def _bars_from_avg(ax, s: pd.Series, title: str, t: str, up=GREEN, down=RED):
    s = s.dropna()
    if s.empty:
        ax.set_title(f"{t} {title}", fontsize=14, color="#444"); ax.text(.5, .5, "No data yet", ha="center", transform=ax.transAxes, color="#999"); ax.set_xticks([]); ax.set_yticks([])
        return
    avg = _avg365(s)
    v = s.tail(N)
    x = np.arange(len(v))
    ax.bar(x, v.values - avg, bottom=avg, color=np.where(v.values >= avg, up, down), width=.75)
    lo, hi = min(v.min(), avg), max(v.max(), avg)
    pad = (hi - lo) * .08 or abs(avg) * .1 or 1
    ax.set_ylim(lo - pad, hi + pad * 3)
    ax.set_xlim(-.6, len(v) - .4)
    _frame(ax, f"{t} {title}", v.index[-1], _fmt(v.iloc[-1]), up if v.iloc[-1] >= avg else down, avg)


def draw(t: str) -> Path | None:
    from quant_lab import fear_greed as fg  # noqa: PLC0415
    import w3_panel  # noqa: PLC0415  复用 FINRA 缓存、趋势代理

    kp = ROOT / "data" / "kline" / f"{t}.csv"
    if not kp.is_file():
        return None
    d = pd.read_csv(kp, index_col=0, parse_dates=True)
    spy = pd.read_csv(ROOT / "data/kline/SPY.csv", index_col=0, parse_dates=True)["Close"]
    plt = _plt()
    fig = plt.figure(figsize=(8, 30))
    gs = fig.add_gridspec(7, 1, height_ratios=[1.2, .9, 1.6, 1.6, 1.6, 1.6, 1.6], hspace=.5)
    # 1 Fear Greed：价格 + 极端柱
    a1, a2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    px = d["Close"].tail(N)
    a1.plot(np.arange(len(px)), px.values, color="black", lw=1.2)
    a1.set_xlim(-.6, len(px) - .4)
    fgs = fg.score(fg.components(d, benchmark=spy)).reindex(px.index)
    _frame(a1, f"{t} Fear Greed Index", px.index[-1], f"{px.iloc[-1]:.2f}", GREEN if px.iloc[-1] >= px.iloc[-2] else RED, None)
    g = ((fgs - 50) * 4).where(fgs >= 75, 0).fillna(0)
    f = ((fgs - 50) * 4).where(fgs <= 25, 0).fillna(0)
    x = np.arange(len(px))
    a2.bar(x, g.values, color=RED, width=.6)
    a2.bar(x, f.values, color=GREEN, width=.6)
    a2.axhline(0, color=GREY, lw=.6)
    a2.set_ylim(-210, 210)
    a2.set_xlim(-.6, len(px) - .4)
    last = fgs.dropna()
    lg, lf = (g.iloc[-1], f.iloc[-1])
    a2.text(0, 1.04, f"{px.index[-1]:%y-%m-%d}", transform=a2.transAxes, fontsize=9, fontweight="bold")
    a2.text(.3, 1.04, f"Greed {lg:.0f}   Fear {lf:.0f}   (score {last.iloc[-1]:.0f})" if len(last) else "", transform=a2.transAxes, fontsize=9)
    a2.grid(axis="y", color="#e6e6e6", lw=.8); a2.set_xticks([]); a2.tick_params(axis="y", labelsize=8, colors="#666")
    for sp in a2.spines.values():
        sp.set_color("#d0d0d0")
    # 2 Darkpool Short Volume
    fs = None
    fp = ROOT / "data" / "finra_short" / f"{t}.csv"
    if fp.is_file():
        fs = pd.read_csv(fp, parse_dates=["date"]).set_index("date")["short"]
    _bars_from_avg(fig.add_subplot(gs[2]), fs if fs is not None else pd.Series(dtype=float), "Darkpool Short Volume", t)
    # 3 Short Term Trend
    a3 = fig.add_subplot(gs[3])
    ts = w3_panel.trend_strength(d).tail(N) * 10
    x = np.arange(len(ts))
    a3.bar(x, ts.values, color=np.where(ts.values >= 0, GREEN, RED), width=.75)
    a3.axhline(0, color=GREY, lw=.6)
    a3.set_xlim(-.6, len(ts) - .4)
    L, S = max(ts.iloc[-1], 0), max(-ts.iloc[-1], 0)
    _frame(a3, f"{t} Short Term Trend", ts.index[-1], f"L: {L:.0f}     S: {S:.0f}", GREEN if L > 0 else RED, None)
    # 4–6 期权（全量口径优先）
    op = ROOT / "data" / "options_full" / f"{t}.csv"
    if not op.is_file():
        op = ROOT / "data" / "options_hist" / f"{t}.csv"
    o = pd.read_csv(op, parse_dates=["日期"]).set_index("日期").sort_index() if op.is_file() else pd.DataFrame()
    _bars_from_avg(fig.add_subplot(gs[4]), o.get("看涨成交", pd.Series(dtype=float)).astype(float), "Option Call Volume", t)
    _bars_from_avg(fig.add_subplot(gs[5]), o.get("PC成交", pd.Series(dtype=float)).astype(float), "Option Put Call Ratio", t)
    a6 = fig.add_subplot(gs[6])
    iv = (o["ATM_IV"] * 100).dropna() if "ATM_IV" in o else pd.Series(dtype=float)
    if iv.empty:
        a6.set_title(f"{t} Option IV", fontsize=14, color="#444"); a6.text(.5, .5, "No data yet", ha="center", transform=a6.transAxes, color="#999"); a6.set_xticks([]); a6.set_yticks([])
    else:
        avg = _avg365(iv)
        v = iv.tail(250)
        x = np.arange(len(v))
        for i in range(1, len(v)):
            a6.plot(x[i - 1:i + 1], v.values[i - 1:i + 1], color=RED if v.values[i] >= avg else BLUE, lw=1)
        a6.set_xlim(-1, len(v))
        lo, hi = v.min(), v.max()
        a6.set_ylim(lo - (hi - lo) * .05, hi + (hi - lo) * .25)
        _frame(a6, f"{t} Option IV", v.index[-1], f"{v.iloc[-1]:.2f}", RED if v.iloc[-1] >= avg else BLUE, avg)
    fig.text(.5, .004, "SQRC · own data (Alpaca, FINRA) · not investment advice", ha="center", fontsize=8, color="#888")
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"{t}.png"
    fig.savefig(p, dpi=100, bbox_inches="tight")
    plt.close(fig)
    return p


if __name__ == "__main__":
    tick = [a.upper() for a in sys.argv[1:]]
    if not tick:
        f = ROOT / "focus.txt"
        tick = [x.split("#")[0].strip().upper() for x in f.read_text(encoding="utf-8").splitlines() if x.split("#")[0].strip()]
    for t in dict.fromkeys(tick):
        try:
            print(draw(t))
        except Exception as exc:  # noqa: BLE001
            print(f"{t}：失败 {type(exc).__name__}: {exc}")
