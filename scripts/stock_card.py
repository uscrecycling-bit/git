"""单股图（用户 2026-12-24：“关键不是多”）：四格，每格只回答一个问题。

① 价格：趋势和支撑压力（20/60/200 日线、锚定均价、筹码密集区）② 量：突破真不真 ③ 主力：每天净买还是净卖（柱状，用户 2026-12-24 定） ④ 情绪：太怕还是太贪
输入 = alpaca_live_client.py --mode bars --json 的结果，加私库已存的资金和暗池。不取行情，不碰账户；图不能公开。
python scripts/stock_card.py <代码> <结果.json> <私库目录> <输出.png>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import main_force_chart as mf  # noqa: E402

from quant_lab import fear_greed as fg  # noqa: E402

SHOW = 60  # 画多少个交易日
VALUE = 0.7  # 筹码密集区 = 成交量最集中的 70%


def daily(rows: list) -> pd.DataFrame:
    d = pd.DataFrame([r[:6] for r in rows], columns=["t", "Open", "High", "Low", "Close", "Volume"])
    d.index = pd.to_datetime(d.pop("t").str[:10])
    return d


def adx(d: pd.DataFrame, n: int = 14) -> pd.DataFrame:
    up, down, prior = d["High"].diff(), -d["Low"].diff(), d["Close"].shift()
    tr = pd.concat([d["High"] - d["Low"], (d["High"] - prior).abs(), (d["Low"] - prior).abs()], axis=1).max(axis=1)

    def smooth(x):
        return x.ewm(alpha=1 / n, adjust=False).mean()
    plus, minus = (100 * smooth(a.where((a > b) & (a > 0), 0.0)) / smooth(tr) for a, b in ((up, down), (down, up)))
    return pd.DataFrame({"+DI": plus, "-DI": minus, "ADX": smooth(100 * (plus - minus).abs() / (plus + minus).replace(0, np.nan)), "ATR": smooth(tr)})


def anchor(d: pd.DataFrame) -> pd.Timestamp:
    """锚点 = 近 60 天成交量最大的那天：大资金换手最多，从那天起算平均成本。"""
    return d["Volume"].tail(SHOW).idxmax()


def avwap(m30: pd.DataFrame, start: pd.Timestamp) -> float | None:
    x = m30[m30.index >= start]
    price = (x["High"] + x["Low"] + x["Close"]) / 3
    return float((price * x["Volume"]).sum() / x["Volume"].sum()) if x["Volume"].sum() else None


def profile(m30: pd.DataFrame, bins: int = 40) -> tuple[pd.Series, float, float, float]:
    """(每档成交量, 最密价位, 密集区下沿, 上沿)。每根 30 分钟线的量平均摊在它的高低价之间。"""
    lo, hi = float(m30["Low"].min()), float(m30["High"].max())
    edge = np.linspace(lo, hi, bins + 1)
    vol = np.zeros(bins)
    for h, low, v in m30[["High", "Low", "Volume"]].to_numpy():
        part = np.clip(np.minimum(h, edge[1:]) - np.maximum(low, edge[:-1]), 0, None)
        if part.sum() > 0:
            vol += v * part / part.sum()
        else:
            vol[min(bins - 1, int(np.searchsorted(edge, low, side="right")) - 1)] += v
    top = int(vol.argmax())
    a = b = top
    while vol[a:b + 1].sum() < VALUE * vol.sum():  # 从最密处往两边扩，先吃量大的一边
        left, right = vol[a - 1] if a else -1, vol[b + 1] if b < bins - 1 else -1
        a, b = (a - 1, b) if left >= right else (a, b + 1)
    mid = (edge[:-1] + edge[1:]) / 2
    return pd.Series(vol, index=mid), float(mid[top]), float(edge[a]), float(edge[b + 1])


def four_hour(m30: pd.DataFrame) -> str:
    """4 小时方向：盘中每天两根（9:30–13:30、13:30–收盘）。收盘在 20 根均线上面且均线往上 = 偏多，反过来 = 偏空，其余 = 盘整。"""
    x = m30.between_time("09:30", "15:59")
    late = (x.index.hour * 60 + x.index.minute >= 13 * 60 + 30).astype(int)
    c = x["Close"].groupby([x.index.date, late]).last()
    if len(c) < 24:
        return "数据不足"
    ma = c.rolling(20).mean()
    up, rise = c.iloc[-1] > ma.iloc[-1], ma.iloc[-1] > ma.iloc[-4]
    return "偏多" if up and rise else "偏空" if not up and not rise else "盘整"


def zones(d: pd.DataFrame, atr: float, poc: float, avg: float | None, each: int = 2) -> list[dict]:
    """支撑和压力区：近 60 天的转折高低点、没补的缺口、换手最多的价位、锚定均价和三条均线，靠得近的合成一区。证据越多越可靠；上下各取最近的两区。"""
    q, last, near = d.tail(SHOW), float(d["Close"].iloc[-1]), 3
    found = []  # (价位, 理由, 分量)
    for i in range(near, len(q) - 1):
        part = q.iloc[max(0, i - near):i + near + 1]
        if q["High"].iloc[i] == part["High"].max():
            found.append((float(q["High"].iloc[i]), "前高", 1.0))
        if q["Low"].iloc[i] == part["Low"].min():
            found.append((float(q["Low"].iloc[i]), "前低", 1.0))
    for i in range(1, len(q)):
        top, bottom, rest = q["Low"].iloc[i - 1], q["High"].iloc[i], q.iloc[i:]
        if top - bottom > atr * 0.5 and rest["High"].max() < top:  # 往下跳空，还没补完
            found.append((float(top), "缺口", 1.0))
        top, bottom = q["Low"].iloc[i], q["High"].iloc[i - 1]
        if top - bottom > atr * 0.5 and rest["Low"].min() > bottom:
            found.append((float(bottom), "缺口", 1.0))
    found.append((poc, "换手最多", 1.0))
    found += [(avg, "锚定均价", 1.0)] if avg else []
    found += [(float(v), f"{n}日线", 0.5) for n in (20, 60, 200) if (v := d["Close"].rolling(n).mean().iloc[-1]) == v]
    groups: list[list] = []
    for x in sorted(found):
        if groups and x[0] - groups[-1][0][0] <= atr * 0.6:
            groups[-1].append(x)
        else:
            groups.append([x])
    out = []
    for g in groups:
        lo, hi, score = g[0][0], g[-1][0], sum(x[2] for x in g)
        if score >= 1.5:  # 只有一个理由的不算
            why = pd.Series([x[1] for x in g]).value_counts(sort=False)
            out.append({"low": lo, "high": hi, "score": score, "kind": "支撑" if (lo + hi) / 2 < last else "压力", "why": "、".join(f"{k}×{n}" if n > 1 else k for k, n in why.items())})
    down = [z for z in out if z["kind"] == "支撑"][-each:]
    up = [z for z in out if z["kind"] == "压力"][:each]
    return down + up


def view(d: pd.DataFrame, m30: pd.DataFrame, spy: pd.Series, mood: pd.Series) -> dict:
    """图上和结论用的数字；只描述，不给买卖建议。"""
    c, last = d["Close"], float(d["Close"].iloc[-1])
    ma = {n: float(c.rolling(n).mean().iloc[-1]) for n in (20, 60, 200)}
    x = adx(d).iloc[-1]
    start = anchor(d)
    day = start.tz_localize(m30.index.tz) if m30.index.tz is not None else start
    both = pd.concat([c, spy], axis=1, keys=["a", "b"]).dropna()
    strong = float(both["a"].iloc[-1] / both["a"].iloc[-21] - both["b"].iloc[-1] / both["b"].iloc[-21]) if len(both) > 20 else None
    _, poc, low, high = profile(m30)
    avg = avwap(m30, day)
    above = sum(last > v for v in ma.values() if v == v)
    return {"last": last, "ma": ma, "adx": float(x["ADX"]), "atr": float(x["ATR"]), "anchor": start, "avwap": avg, "zones": zones(d, float(x["ATR"]), poc, avg), "poc": poc, "low": low, "high": high,
            "rs20": strong, "mood": float(mood.dropna().iloc[-1]) if mood.notna().any() else None,
            "h4": four_hour(m30), "trend": "盘整" if x["ADX"] < 20 else "偏多" if above == 3 else "偏空" if above == 0 else "均线分歧"}


def force(ticker: str, folder: Path) -> pd.DataFrame:
    for p in (ROOT / "data" / "flow" / f"{ticker}.csv", folder / "flow" / f"{ticker}.csv"):
        if p.is_file():
            d = mf.table(ticker, pd.read_csv(p), mf.dark_days(folder))
            return d.assign(日期=pd.to_datetime(d["日期"])).set_index("日期")
    return pd.DataFrame()


def draw(ticker: str, d: pd.DataFrame, m30: pd.DataFrame, v: dict, f: pd.DataFrame, mood: pd.Series, out: Path, stamp: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = ["Noto Sans CJK SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    q = d.tail(SHOW)
    at, n = {k: i for i, k in enumerate(q.index)}, len(q)
    fig, ax = plt.subplots(4, 1, figsize=(9.6, 13.4), facecolor=mf.BG, gridspec_kw={"height_ratios": [4.4, 1.2, 1.8, 1.3], "hspace": 0.33})
    titles = ("① 价格：绿区 = 支撑，红区 = 压力；黄 20 日，蓝 60 日，紫 200 日；右边灰条 = 换手", "② 成交量（万股）：亮色 = 平时 1.5 倍以上", "③ 主力净额（亿美元）：绿 = 净买，红 = 净卖", "④ 恐慌贪婪：0 最怕，100 最贪")
    for a, t in zip(ax, titles, strict=True):
        a.set_facecolor(mf.BG)
        a.set_title(t, loc="left", color=mf.FG, fontsize=13.5, pad=8)
        a.tick_params(colors=mf.DIM, labelsize=11, length=0)
        a.grid(axis="y", color=mf.GRID, lw=0.8)
        a.set_axisbelow(True)
        a.set_xlim(-1, n + 10)
        a.set_xticks(range(0, n, 8), [f"{k.month}/{k.day}" for k in q.index[::8]])
        for s in a.spines.values():
            s.set_visible(False)
    color = [mf.UP if x >= o else mf.DOWN for o, x in zip(q["Open"], q["Close"], strict=True)]
    a = ax[0]
    for z in v["zones"]:
        c, pad = mf.UP if z["kind"] == "支撑" else mf.DOWN, max(0.0, v["atr"] * 0.12 - (z["high"] - z["low"]) / 2)
        a.axhspan(z["low"] - pad, z["high"] + pad, color=c, alpha=0.2, lw=0)
        a.text(-0.6, (z["low"] + z["high"]) / 2, f"{z['kind']} {z['low']:.0f}–{z['high']:.0f}" if z["high"] - z["low"] >= 1 else f"{z['kind']} {z['low']:.0f}", color=mf.FG, fontsize=11, va="center",
               bbox={"facecolor": mf.BG, "edgecolor": c, "lw": 0.8, "pad": 2.5, "alpha": 0.85}, zorder=6)
    vol, *_ = profile(m30)
    a.barh(vol.index, vol / vol.max() * 9, left=n + 0.5, height=(vol.index[1] - vol.index[0]) * 0.8, color="#59616e")
    a.vlines(range(n), q["Low"], q["High"], color=color, lw=1)
    a.bar(range(n), (q["Close"] - q["Open"]).abs().clip(lower=v["atr"] * 0.03), bottom=q[["Open", "Close"]].min(axis=1), width=0.64, color=color)
    for k, c in ((20, "#e8b44c"), (60, mf.LINE), (200, "#c9a7ff")):
        a.plot(range(n), d["Close"].rolling(k).mean().tail(n), color=c, lw=1.6)
    if v["avwap"]:
        a.plot([at[v["anchor"]], n - 1], [v["avwap"]] * 2, color=mf.FG, lw=1.3, ls=(0, (5, 3)))
        a.annotate(f"{v['anchor'].month}/{v['anchor'].day} 起均价 {v['avwap']:.0f}", (at[v["anchor"]], v["avwap"]), xytext=(2, -13), textcoords="offset points", color=mf.FG, fontsize=10.5)
    wide = q["Volume"] / d["Volume"].rolling(20).mean().shift().tail(n) >= 1.5
    ax[1].bar(range(n), q["Volume"] / 1e4, width=0.64, color=[c if w else "#3a414d" for c, w in zip(color, wide, strict=True)])
    if len(f):
        f = f[f.index >= q.index[0]]
        net, xs = f["主力净额"] / 1e8, [at[k] for k in f.index if k in at]
        net = net[[k in at for k in f.index]]
        ax[2].bar(xs, net, width=0.64, color=[mf.UP if y >= 0 else mf.DOWN for y in net])
        ax[2].axhline(0, color=mf.DIM, lw=1)
        for i, y in zip(xs, net, strict=True):  # 只标最大的几天，免得挤
            if abs(y) >= net.abs().nlargest(4).min():
                ax[2].annotate(f"{y:+.1f}", (i, y), xytext=(0, 4 if y >= 0 else -4), textcoords="offset points", ha="center", va="bottom" if y >= 0 else "top", color=mf.FG, fontsize=10.5)
        ax[2].annotate(f"合计 {net.sum():+.1f}", (n + 0.5, 0), xytext=(0, 6), textcoords="offset points", color=mf.FG, fontsize=12, va="bottom")
        ax[2].margins(y=0.22)
    else:
        ax[2].text(n / 2, 0.5, "这只股票还没有主力资金记录", color=mf.DIM, ha="center", fontsize=12)
    m = mood.reindex(q.index)
    ax[3].plot(range(n), m, color="#e8b44c", lw=2)
    for y, c in ((25, mf.UP), (75, mf.DOWN)):
        ax[3].axhline(y, color=c, lw=1, ls=(0, (4, 3)))
    ax[3].set(ylim=(10, 90), yticks=[25, 50, 75])
    if v["mood"] is not None:
        ax[3].text(n, v["mood"], f"{v['mood']:.0f}", color=mf.FG, fontsize=12, va="center")
    fig.suptitle(f"{ticker}  {v['last']:.2f}", x=0.07, y=0.982, ha="left", color=mf.FG, fontsize=22, fontweight="bold")
    strong = "" if v["rs20"] is None else f" · 20 天比 SPY {'强' if v['rs20'] >= 0 else '弱'} {abs(v['rs20']):.1%}"
    fig.text(0.07, 0.935, f"日线：{v['trend']}（ADX {v['adx']:.0f}） · 4 小时：{v['h4']} → {'方向一致' if v['trend'] == v['h4'] else '方向不一致'}", color=mf.FG, fontsize=13)
    fig.text(0.07, 0.913, f"{strong.lstrip(' ·')}{' · ' if strong else ''}筹码密集区 {v['low']:.0f}–{v['high']:.0f} · 每天波动约 {v['atr']:.1f}", color=mf.DIM, fontsize=12.5)
    fig.text(0.07, 0.02, f"{stamp}。数据：Alpaca。主力 = 交易所单笔 ≥20 万 + 暗池 ≥100 万，买卖为推断。仅供研究，不构成投资建议。", color=mf.DIM, fontsize=10)
    fig.subplots_adjust(left=0.075, right=0.98, top=0.88, bottom=0.065)
    fig.savefig(out, dpi=125, facecolor=mf.BG)
    plt.close(fig)


def main(argv: list[str]) -> int:
    ticker, folder, out = argv[0].upper(), Path(argv[2]), Path(argv[3])
    got = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
    d, spy = daily(got["daily"]), daily(got["spy"])["Close"]
    m = pd.DataFrame([r[:6] for r in got["m30"]], columns=["t", "Open", "High", "Low", "Close", "Volume"])
    m.index = pd.to_datetime(m.pop("t"), utc=True).dt.tz_convert("America/New_York")
    m = m[m.index >= d.index[-min(SHOW, len(d))].tz_localize(m.index.tz)]
    long = folder / "kline" / f"{ticker}.csv"  # 恐慌贪婪要三年日线
    old = pd.read_csv(long, index_col=0, parse_dates=True)[["Close", "Volume"]] if long.is_file() else d[["Close", "Volume"]]
    whole = pd.concat([old[old.index < d.index[0]], d[["Close", "Volume"]]])
    opt = ROOT / "data" / "options_hist" / f"{ticker}.csv"
    mood = fg.score(fg.components(whole, pd.read_csv(opt, index_col=0, parse_dates=True) if opt.is_file() else None))
    v = view(d, m, spy, mood)
    draw(ticker, d, m, v, force(ticker, folder), mood, out, got["text"])
    print(json.dumps({**v, "anchor": str(v["anchor"].date())}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
