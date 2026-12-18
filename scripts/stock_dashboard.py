"""SQRC Stock Dashboard：按 W3Data 个股仪表盘的样式画（用户 2026-12-06：“根据里面的，创造与他一样的图型”）。

同样 6 张、同样顺序、同样画法，竖着排成一张长图，手机上从上往下看：
1. Fear Greed Index（SQRC-FG V1.1）：上图收盘价；中图 0–100 总分 + CNN 五档底色 + 五类分；下图巴菲特出柱——≤25 极度恐惧 → 红色 Greed 向上，≥75 极度贪婪 → 绿色 Fear 向下
2. Darkpool Short Volume：FINRA 场外卖空量，柱子从 365 日均值画起，高于均值绿、低于红；下图暗池仓位（净卖空 20 日累计，Stockgrid 口径）
3. Short Term Trend：L（看多，绿）/ S（看空，红）分数柱（自算近似：DI 差 × ADX；W3Data MegaTrend 公式未公开）
4. Option Call Volume：看涨成交量，从 365 日均值画起，高于绿、低于红
5. Option Put Call Ratio：同上
6. Option IV：折线，高于 365 日均值的段红、低于蓝
每张图左上角“日期 最新值”、右侧“AVG=均值 AveragePeriod=365”。只用我们自己的数据。💭 观察，不构成投资建议。
输出 reports/dashboard/<代码>/<序号_名称>.png，6 个项目各一张（用户 2026-12-06：“一项项列出来进行制作”）。用法：python scripts/stock_dashboard.py [代码 ...]（默认 focus.txt）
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


CLASSES = {"价格": ["动量", "强度", "RSI"], "成交": ["广度"], "期权": ["PutCall", "恐慌溢价"],
           "空头": ["卖空压力"], "相对": ["避险", "风险偏好"]}  # SQRC-FG V1.1：五大类各 20%（shared/设计/个股恐惧贪婪-SQRC-FG-V1.0.md）


def fg_detail(d: pd.DataFrame, t: str) -> pd.DataFrame:
    """SQRC-FG V1.1：9 个分项 → 每项 0–100 分（2 年均值 / 标准差标准化，截 ±2.5）→ 类内平均 → 五类等权 = 总分。
    返回各分项分、五类分、“总分”、“项数”。少于 5 项当天不出分（不补造）。只用 t 日及以前的数据。"""
    k = lambda x: pd.read_csv(ROOT / "data/kline" / f"{x}.csv", index_col=0, parse_dates=True)["Close"]  # noqa: E731
    c, v = d["Close"], d["Volume"]
    comp = {"动量": c / c.rolling(125).mean() - 1}
    hi, lo = c.rolling(252).max(), c.rolling(252).min()
    comp["强度"] = (c - lo) / (hi - lo).replace(0, np.nan)
    dc = c.diff()
    up, dn = dc.clip(lower=0).ewm(alpha=1 / 14).mean(), (-dc.clip(upper=0)).ewm(alpha=1 / 14).mean()
    comp["RSI"] = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    comp["广度"] = v.where(dc > 0, 0).rolling(20).sum() / v.rolling(20).sum()
    for name in ("options_full", "options_hist"):
        op = ROOT / "data" / name / f"{t}.csv"
        if op.is_file():
            o = pd.read_csv(op, index_col=0, parse_dates=True).reindex(c.index)
            comp["PutCall"] = -o["PC成交"].rolling(5, min_periods=3).mean()
            comp["恐慌溢价"] = -(o["ATM_IV"] / o["ATM_IV"].rolling(50, min_periods=20).mean())
            break
    fp = ROOT / "data" / "finra_short" / f"{t}.csv"
    if fp.is_file():
        f = pd.read_csv(fp, parse_dates=["date"]).set_index("date")
        comp["卖空压力"] = -(f["short"] / f["total"]).reindex(c.index).rolling(5, min_periods=3).mean()
    for x, name in (("TLT", "避险"), ("SPY", "风险偏好")):
        try:
            comp[name] = c.pct_change(20) - k(x).reindex(c.index).pct_change(20)
        except FileNotFoundError:
            pass
    z = pd.DataFrame(comp)
    m, sd = z.rolling(504, min_periods=120).mean(), z.rolling(504, min_periods=120).std()
    sc = (((z - m) / sd).clip(-2.5, 2.5) / 5 + .5) * 100
    out = sc.copy()
    for cls, cols in CLASSES.items():
        cc = [x for x in cols if x in sc]
        if cc:
            out[cls] = sc[cc].mean(axis=1)
    cls = [x for x in CLASSES if x in out]
    out["项数"] = sc.notna().sum(axis=1)
    out["总分"] = out[cls].mean(axis=1).where(out["项数"] >= 5)
    return out


def buffett_fg(d: pd.DataFrame, t: str) -> pd.Series:
    """个股恐惧贪婪总分（0–100，越高越贪婪）= fg_detail 的“总分”。"""
    return fg_detail(d, t)["总分"]


def fg_signal(score: pd.Series) -> str:
    """巴菲特出信号：≥75 极度贪婪 → 该恐惧；≤25 且比 3 天前回升 ≥5 → 该贪婪（恐慌回升确认，不接飞刀）。"""
    s = score.dropna()
    if s.empty:
        return ""
    x = s.iloc[-1]
    if x >= 75:
        return "该恐惧（极度贪婪）"
    if x <= 25:
        return "该贪婪（极度恐惧，已回升）" if len(s) > 3 and x - s.iloc[-4] >= 5 else "极度恐惧，等回升"
    return ""


def _lvl(x: float) -> str:
    """CNN 分档。"""
    return "Extreme Fear" if x <= 25 else "Fear" if x < 45 else "Neutral" if x <= 55 else "Greed" if x < 75 else "Extreme Greed"


def _dates(ax, idx, n=6):
    """底部日期刻度（用户 2026-12-06：“还可以提高”——加日期，知道每根柱是哪天）。"""
    idx = pd.DatetimeIndex(idx)
    if len(idx) < 2:
        return
    pos = np.unique(np.linspace(0, len(idx) - 1, n).round().astype(int))
    fmt = "%y-%m" if (idx[-1] - idx[0]).days > 200 else "%m-%d"
    ax.set_xticks(pos)
    ax.set_xticklabels([idx[i].strftime(fmt) for i in pos], fontsize=7.5, color="#666")
    ax.tick_params(axis="x", length=0)


def _badge(ax, text: str, color: str):
    """右上角信号牌：Bullish / Bearish 等。"""
    ax.text(1, 1.02, f" {text} ", transform=ax.transAxes, fontsize=9, fontweight="bold", ha="right", color="white",
            bbox={"boxstyle": "round,pad=.25", "fc": color, "ec": "none"})


def _price(ax, px: pd.Series, idx):
    """淡灰色股价线（右轴），对照看指标和价格是否同步。"""
    v = px.reindex(pd.DatetimeIndex(idx)).ffill()
    if v.notna().sum() < 2:
        return
    a = ax.twinx()
    a.plot(np.arange(len(v)), v.values, color="#9a9a9a", lw=1, alpha=.8)
    a.tick_params(axis="y", labelsize=7, colors="#aaa", length=0)
    for sp in a.spines.values():
        sp.set_visible(False)


def _frame(ax, title: str, day, value: str, vcolor: str, avg: float | None, idx=None, badge=None, avg_period: int = 365):
    ax.set_title(title, fontsize=14, color="#444", pad=24)
    ax.text(0, 1.02, f"{day:%y-%m-%d}", transform=ax.transAxes, fontsize=9, fontweight="bold")
    ax.text(.3, 1.02, value, transform=ax.transAxes, fontsize=10, fontweight="bold", color=vcolor)
    ax.text(.01, .93, "SQRC", transform=ax.transAxes, fontsize=11, fontweight="bold", va="top")
    if avg is not None:
        ax.text(.01, .84, f"AVG={_fmt(avg)} AveragePeriod={avg_period}", transform=ax.transAxes, fontsize=8, va="top")
    ax.grid(axis="y", color="#e6e6e6", lw=.8)
    ax.set_xticks([])
    if idx is not None:
        _dates(ax, idx)
    if badge:
        _badge(ax, *badge)
    for sp in ax.spines.values():
        sp.set_color("#d0d0d0")
    ax.tick_params(axis="y", labelsize=8, colors="#666")
    from matplotlib.ticker import FuncFormatter  # noqa: PLC0415
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: _fmt(y)))


def _bars_from_avg(ax, s: pd.Series, title: str, t: str, up=GREEN, down=RED, words=("Bullish", "Bearish"), px=None):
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
    hi_ = v.iloc[-1] >= avg
    _frame(ax, f"{t} {title}", v.index[-1], _fmt(v.iloc[-1]), up if hi_ else down, avg, idx=v.index,
           badge=(words[0], up) if hi_ else (words[1], down))
    if px is not None:
        _price(ax, px, v.index)


ITEMS = ["1_FearGreed", "2_DarkpoolShort", "3_ShortTermTrend", "4_CallVolume", "5_PutCallRatio", "6_OptionIV", "7_DarkpoolMoneyFlow"]  # 和 W3Data 一样 6 项（用户 2026-12-06 选定，不要看跌成交量）


def _save(fig, t: str, name: str) -> Path:
    d = OUT / t
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{name}.png"
    fig.text(.99, .01, "SQRC · own data · not investment advice", ha="right", fontsize=7, color="#999")
    fig.savefig(p, dpi=110, bbox_inches="tight")
    import matplotlib.pyplot as plt  # noqa: PLC0415
    plt.close(fig)
    return p


def draw(t: str) -> list[Path]:
    """6 个项目各出一张图：reports/dashboard/<代码>/<序号_名称>.png。"""
    from quant_lab import fear_greed as fg  # noqa: PLC0415
    import w3_panel  # noqa: PLC0415  复用趋势代理

    kp = ROOT / "data" / "kline" / f"{t}.csv"
    if not kp.is_file():
        return []
    d = pd.read_csv(kp, index_col=0, parse_dates=True)
    spy = pd.read_csv(ROOT / "data/kline/SPY.csv", index_col=0, parse_dates=True)["Close"]
    plt = _plt()
    out = []
    # 1 Fear Greed：价格 + 极端柱
    fig, (a1, a3, a2) = plt.subplots(3, 1, figsize=(8, 9), gridspec_kw={"height_ratios": [1.3, 1.1, 1], "hspace": .55})
    px = d["Close"].tail(N)
    x = np.arange(len(px))
    a1.plot(x, px.values, color="black", lw=1.2)
    a1.set_xlim(-.6, len(px) - .4)
    det = fg_detail(d, t).reindex(px.index)
    fgs = det["总分"]
    _s = fg_detail(d, t)["总分"].reindex(px.index).dropna()
    _lv = _lvl(_s.iloc[-1]) if len(_s) else None
    _frame(a1, f"{t} Fear Greed Index", px.index[-1], f"{px.iloc[-1]:.2f}", GREEN if px.iloc[-1] >= px.iloc[-2] else RED, None,
           idx=px.index, badge=(_lv, RED if "Fear" in _lv else GREEN if "Greed" in _lv else GREY) if _lv else None)
    # 中图（用户 2026-12-06：“分数做得更细，看得清楚”）：0–100 总分折线 + CNN 五档底色 + 右侧五类分
    for y0, y1, col in ((0, 25, "#f6c9c7"), (25, 45, "#fbe3d6"), (45, 55, "#eeeeee"), (55, 75, "#dcebd5"), (75, 100, "#bfdcb3")):
        a3.axhspan(y0, y1, color=col, lw=0)
    a3.plot(x, fgs.values, color="#333", lw=1.4)
    if fgs.notna().any():
        a3.scatter([x[-1]], [fgs.iloc[-1]], color="#333", s=18, zorder=3)
    a3.set_ylim(0, 100); a3.set_xlim(-.6, len(px) - .4); a3.set_yticks([0, 25, 45, 55, 75, 100])
    a3.set_xticks([]); a3.tick_params(axis="y", labelsize=8, colors="#666")
    last = fgs.dropna()
    if len(last):
        s0 = last.iloc[-1]
        ch = s0 - last.iloc[-6] if len(last) > 5 else np.nan
        a3.text(0, 1.04, f"Score {s0:.1f} / 100   5d {ch:+.1f}", transform=a3.transAxes, fontsize=10, fontweight="bold",
                color=RED if s0 <= 45 else GREEN if s0 >= 55 else "#444")
        # 用户 2026-12-06：“用数字比较好”——线上每 5 天标一次分数，最后一天必标
        for i in list(range(len(x) - 1, -1, -5)):
            if pd.notna(fgs.iloc[i]):
                a3.annotate(f"{fgs.iloc[i]:.0f}", (x[i], fgs.iloc[i]), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7, color="#333")
        row = det.iloc[-1]
        parts = [f"{e} {row[c]:.0f}" for c, e in (("价格", "Price"), ("成交", "Volume"), ("期权", "Options"), ("空头", "Short"), ("相对", "Relative")) if c in det and pd.notna(row[c])]
        a3.text(1, 1.04, " · ".join(parts), transform=a3.transAxes, fontsize=7.5, ha="right", color="#555")
    for sp in a3.spines.values():
        sp.set_color("#d0d0d0")
    g = ((50 - fgs) * 4).where(fgs <= 25, 0).fillna(0)
    f = (-(fgs - 50) * 4).where(fgs >= 75, 0).fillna(0)
    a2.bar(x, g.values, color=RED, width=.6)
    a2.bar(x, f.values, color=GREEN, width=.6)
    a2.axhline(0, color=GREY, lw=.6)
    a2.set_ylim(-210, 210)
    a2.set_xlim(-.6, len(px) - .4)
    a2.text(0, 1.04, f"{px.index[-1]:%y-%m-%d}", transform=a2.transAxes, fontsize=9, fontweight="bold")
    a2.text(.3, 1.04, f"Greed {g.iloc[-1]:.0f}   Fear {f.iloc[-1]:.0f}", transform=a2.transAxes, fontsize=9)
    a2.grid(axis="y", color="#e6e6e6", lw=.8); _dates(a2, px.index); a2.tick_params(axis="y", labelsize=8, colors="#666")
    if not (g.abs().sum() or f.abs().sum()):
        a2.text(.5, .7, "No extreme readings in window (≤25 → Greed bar, ≥75 → Fear bar)", transform=a2.transAxes,
                ha="center", va="center", fontsize=8.5, color="#999")
    for sp in a2.spines.values():
        sp.set_color("#d0d0d0")
    out.append(_save(fig, t, ITEMS[0]))
    # 2 Darkpool Short Volume
    fs = pd.Series(dtype=float)
    fp = ROOT / "data" / "finra_short" / f"{t}.csv"
    raw = pd.DataFrame()
    if fp.is_file():
        raw = pd.read_csv(fp, parse_dates=["date"])
        fs = raw.set_index("date")["short"]
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(8, 8), gridspec_kw={"hspace": .5})
    _bars_from_avg(ax, fs, "Darkpool Short Volume", t, px=d["Close"])
    # 下图：暗池仓位（净卖空 20 日累计，Stockgrid 口径；用户 2026-12-06：“暗池数据太重要了”）
    if len(raw):
        from quant_lab import dp_position as dpp  # noqa: PLC0415
        dp = dpp.compute(raw.assign(ticker=t)).set_index("date")
        pos = dp["暗池仓位"].dropna().tail(N)
        if len(pos):
            from quant_lab.dp_position import position_rolling_mean  # noqa: PLC0415
            pos_avg, pos_state = position_rolling_mean(pos, window=20)
            xx = np.arange(len(pos))
            avg_values = pos_avg.to_numpy(dtype=float)
            above = pos.gt(pos_avg).fillna(False).to_numpy()
            ax2.fill_between(xx, pos.values, avg_values, where=above, color=GREEN, alpha=.3, lw=0)
            ax2.fill_between(xx, pos.values, avg_values, where=~above & pos_avg.notna().to_numpy(), color=RED, alpha=.3, lw=0)
            ax2.plot(xx, pos.values, color="#333", lw=1.2, label="DP Position")
            ax2.plot(xx, avg_values, color="#e87520", lw=1.0, ls="--", label="20d mean")
            ax2.set_xlim(-.6, len(pos) - .4)
            ax2.legend(fontsize=8, loc="upper left")
            ns = dp["净卖空"].iloc[-1]
            state = pos_state.iloc[-1]
            mean_latest = pos_avg.iloc[-1]
            state_color = GREEN if state == "Above 20d mean" else RED if state == "Below 20d mean" else GREY
            value = f"{_fmt(pos.iloc[-1])} vs 20d avg {_fmt(mean_latest)}; today net short {_fmt(ns)}"
            _frame(ax2, f"{t} Dark Pool Position (20d net short)", pos.index[-1], value,
                   state_color, mean_latest if pd.notna(mean_latest) else None, idx=pos.index,
                   badge=(state, state_color), avg_period=20)
            _price(ax2, d["Close"], pos.index)
    out.append(_save(fig, t, ITEMS[1]))
    # 3 Short Term Trend
    fig, a3 = plt.subplots(figsize=(8, 4.5))
    ts = w3_panel.trend_strength(d).tail(N) * 10
    x = np.arange(len(ts))
    a3.bar(x, ts.values, color=np.where(ts.values >= 0, GREEN, RED), width=.75)
    a3.axhline(0, color=GREY, lw=.6)
    a3.set_xlim(-.6, len(ts) - .4)
    L, S = max(ts.iloc[-1], 0), max(-ts.iloc[-1], 0)
    _frame(a3, f"{t} Short Term Trend", ts.index[-1], f"L: {L:.0f}     S: {S:.0f}", GREEN if L > 0 else RED, None,
           idx=ts.index, badge=("Bullish", GREEN) if L > 0 else ("Bearish", RED))
    _price(a3, d["Close"], ts.index)
    out.append(_save(fig, t, ITEMS[2]))
    # 4–6 期权（全量口径优先）
    op = ROOT / "data" / "options_full" / f"{t}.csv"
    if not op.is_file():
        op = ROOT / "data" / "options_hist" / f"{t}.csv"
    o = pd.read_csv(op, parse_dates=["日期"]).set_index("日期").sort_index() if op.is_file() else pd.DataFrame()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    _bars_from_avg(ax, o.get("看涨成交", pd.Series(dtype=float)).astype(float), "Option Call Volume", t, px=d["Close"])
    out.append(_save(fig, t, ITEMS[3]))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    _bars_from_avg(ax, o.get("PC成交", pd.Series(dtype=float)).astype(float), "Option Put Call Ratio", t, words=("Fear", "Greed"), px=d["Close"])
    out.append(_save(fig, t, ITEMS[4]))
    fig, a6 = plt.subplots(figsize=(8, 4.5))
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
        _frame(a6, f"{t} Option IV", v.index[-1], f"{v.iloc[-1]:.2f}", RED if v.iloc[-1] >= avg else BLUE, avg, idx=v.index,
               badge=("IV High", RED) if v.iloc[-1] >= avg else ("IV Low", BLUE))
    out.append(_save(fig, t, ITEMS[5]))
    # 7 Darkpool MoneyFlow（金额版；用户 2026-12-06：“dark pool 资金流动在 W3data 多次出现”）
    #   上：每天暗池卖空金额 = FINRA 卖空股数 × 收盘，从 365 日均值画起（W3 口径：高于均值 Bullish）
    #   下：场外大宗成交金额（主力资金，Alpaca 逐笔派生）柱 + 大宗均价线 vs 收盘
    fig, (m1, m2) = plt.subplots(2, 1, figsize=(8, 8), gridspec_kw={"hspace": .5})
    usd = (fs * d["Close"].reindex(fs.index)).dropna() if len(fs) else pd.Series(dtype=float)
    _bars_from_avg(m1, usd, "Darkpool MoneyFlow ($ short)", t, px=d["Close"])
    fl = ROOT / "data" / "flow" / f"{t}.csv"
    if fl.is_file():
        q = pd.read_csv(fl, parse_dates=["日期"]).set_index("日期").sort_index().tail(N)
        if {"场外大宗", "大宗均价"} <= set(q.columns) and q["场外大宗"].notna().any():
            xx = np.arange(len(q))
            above = (q["大宗均价"] >= q["收盘"]).values
            m2.bar(xx, q["场外大宗"].values, color=np.where(above, GREEN, RED), width=.75, alpha=.85)
            m2.set_xlim(-.6, len(q) - .4)
            share = q["场外占比"].iloc[-1] if "场外占比" in q else np.nan
            _frame(m2, f"{t} Darkpool Block Prints ($)", q.index[-1],
                   f"{_fmt(q['场外大宗'].iloc[-1])}   avg px {q['大宗均价'].iloc[-1]:.2f}   off-exch {share:.0%}",
                   GREEN if above[-1] else RED, None, idx=q.index,
                   badge=("Blocks above close", GREEN) if above[-1] else ("Blocks below close", RED))
            a = m2.twinx()
            a.plot(xx, q["收盘"].values, color="#9a9a9a", lw=1)
            a.scatter(xx, q["大宗均价"].values, s=8, color="#333", zorder=3)
            a.tick_params(axis="y", labelsize=7, colors="#aaa", length=0)
            for sp in a.spines.values():
                sp.set_visible(False)
            m2.text(.01, .84, "bar = block $; dot = block avg price; grey = close", transform=m2.transAxes, fontsize=7.5, va="top", color="#666")
    else:
        m2.axis("off")
    out.append(_save(fig, t, ITEMS[6]))
    return out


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
