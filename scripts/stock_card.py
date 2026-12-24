"""单股图（用户 2026-12-24：“关键不是多”）：四格，每格只回答一个问题。

① 价格：趋势和支撑压力（20/60/200 日线、锚定均价）② 量：突破真不真 ③ 主力：每天净买还是净卖（柱状，用户 2026-12-24 定） ④ 情绪：太怕还是太贪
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

import kline_patterns as kp  # noqa: E402
from quant_lab import elliott as ew  # noqa: E402
from quant_lab import fear_greed as fg  # noqa: E402

SHOW = 60  # 画多少个交易日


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


def zones(d: pd.DataFrame, atr: float, avg: float | None, each: int = 2) -> list[dict]:
    """支撑和压力区，照手画的规矩：转折高低点从影线尖画到实体边（最多 0.4 倍 ATR），重叠的合成一区；再加没补的缺口、锚定均价和三条均线。
    两个以上理由才画；近 60 天的最高和最低一定画。上下各取最近的两区。dots = 价格真的在那里转头的日子。"""
    q, last, near = d.tail(SHOW), float(d["Close"].iloc[-1]), 3
    top, bottom = q[["Open", "Close"]].max(axis=1), q[["Open", "Close"]].min(axis=1)
    peak, floor = int(q["High"].to_numpy().argmax()), int(q["Low"].to_numpy().argmin())
    found = []  # (下沿, 上沿, 理由, 分量, 第几天, 转折价)
    for i in range(near, len(q)):
        part = q.iloc[max(0, i - near):i + near + 1]
        hi, lo = float(q["High"].iloc[i]), float(q["Low"].iloc[i])
        if (i < len(q) - 1 and hi == part["High"].max()) or i == peak:
            found.append((max(float(top.iloc[i]), hi - atr * 0.4), hi, "60 天最高" if i == peak else "前高", 2.0 if i == peak else 1.0, i, hi))
        if (i < len(q) - 1 and lo == part["Low"].min()) or i == floor:
            found.append((lo, min(float(bottom.iloc[i]), lo + atr * 0.4), "60 天最低" if i == floor else "前低", 2.0 if i == floor else 1.0, i, lo))
    for i in range(1, len(q)):
        edge, rest = float(q["Low"].iloc[i - 1]), q.iloc[i:]
        if edge - q["High"].iloc[i] > atr * 0.5 and rest["High"].max() < edge:  # 往下跳空，还没补完
            found.append((edge, edge, "缺口", 1.0, i - 1, None))
        edge = float(q["High"].iloc[i - 1])
        if q["Low"].iloc[i] - edge > atr * 0.5 and rest["Low"].min() > edge:
            found.append((edge, edge, "缺口", 1.0, i - 1, None))
    now = {f"{n}日线": float(d["Close"].rolling(n).mean().iloc[-1]) for n in (20, 60, 200)}
    found += [(v, v, k, 0.5, None, None) for k, v in now.items() if pd.notna(v)]
    found += [(avg, avg, "锚定均价", 1.0, None, None)] if avg else []
    groups: list[list] = []
    for x in sorted(found, key=lambda x: (x[0] + x[1]) / 2):
        g = groups[-1] if groups else None
        if g and x[0] <= max(y[1] for y in g) + atr * 0.25 and max(x[1], *(y[1] for y in g)) - min(x[0], *(y[0] for y in g)) <= atr * 0.6:
            g.append(x)
        else:
            groups.append([x])
    out = []
    for g in groups:
        lo, hi, score = min(x[0] for x in g), max(x[1] for x in g), sum(x[3] for x in g)
        if score >= 1.5:
            why = pd.Series([x[2] for x in g]).value_counts(sort=False)
            days = [x[4] for x in g if x[4] is not None]
            out.append({"low": lo, "high": hi, "score": score, "kind": "支撑" if (lo + hi) / 2 < last else "压力", "why": "、".join(f"{k}×{n}" if n > 1 else k for k, n in why.items()),
                        "start": min(days) if days else None, "dots": [(x[4], x[5], x[2].endswith(("高",))) for x in g if x[5] is not None]})
    return [z for z in out if z["kind"] == "支撑"][-each:] + [z for z in out if z["kind"] == "压力"][:each]


def waves(d: pd.DataFrame, look: int = 250) -> dict:
    """波浪：沿用 quant_lab.elliott 的固定数法（3 倍 ATR 拐点），铁律在这里全部检查，外加楔形例外。ends = [(日期, 价位, 浪号)]，最后一浪没走完，浪号带 ?。"""
    x = d[["Open", "High", "Low", "Close"]]
    piv, h, lo = ew.zigzag(x), x["High"].to_numpy(), x["Low"].to_numpy()
    t = len(x) - 1
    got = ew.count_at(piv, t, h, lo, look, x["Close"].to_numpy(), ew.atr(x).to_numpy())
    if not got["wave"]:
        return {"text": "看不清", "ends": [], "ok": False}
    p = piv[(piv["confirm"] <= t) & (piv["pos"] >= t - look)]
    last = p.iloc[-1]
    pts = [(int(a), float(b)) for a, b in zip(p["pos"], p["price"], strict=True)]
    if t > last["pos"]:
        seg = slice(int(last["pos"]) + 1, t + 1)
        i = int(last["pos"]) + 1 + int(np.argmax(h[seg]) if last["kind"] == "L" else np.argmin(lo[seg]))
        pts.append((i, float(h[i] if last["kind"] == "L" else lo[i])))
        if got["early"]:
            pts.append((t, float(x["Close"].iloc[-1])))
    side = p[p["kind"] == ("L" if got["dir"] == "U" else "H")]
    first = (side.sort_values(["price", "pos"], ascending=[True, False]) if got["dir"] == "U" else side.sort_values(["price", "pos"])).iloc[0 if got["dir"] == "U" else -1]
    seq = [q for q in pts if q[0] >= first["pos"]]
    names = [""] + [ew.WAVES[k % 8] for k in range(len(seq) - 1)]
    assert names[-1] == got["wave"], (names, got)
    ends = [(d.index[i], y, w + ("?" if k == len(seq) - 1 else "")) for k, ((i, y), w) in enumerate(zip(seq, names, strict=True))]
    begin = max((k for k, w in enumerate(names) if w == "1"), default=1) - 1  # 这一轮从哪里数起
    up = got["dir"] == "U"
    y = [(v if up else -v) for _, v in seq[begin:]]  # 换成“往上数”，上升下跌用同一套规则；y[k] = 第 k 浪的终点
    leg = [0.0] + [abs(b - a) for a, b in zip(y, y[1:], strict=False)]
    n = len(y) - 1  # 走到第几浪（A = 6）
    bad = ("2 浪破了起点" if n >= 2 and y[2] < y[0] else "3 浪没超过 1 浪" if n >= 4 and y[3] <= y[1] else
           "4 浪进了 1 浪" if n >= 4 and y[4] < y[1] else "3 浪最短" if n >= 5 and leg[3] < min(leg[1], leg[5]) else "")
    # 唯一例外 = 楔形：4 浪可以进 1 浪，但一浪比一浪短，而且 4 浪不破 2 浪的终点
    wedge = bad == "4 浪进了 1 浪" and leg[3] < leg[1] and leg[4] < leg[2] and y[4] > y[2] and (n < 5 or leg[5] < leg[3])
    if wedge:
        wrong, below = (max(y[2], y[3] - leg[2]), True) if n == 4 else (y[4] + leg[3], False) if n == 5 else (None, True)
    else:
        wrong, below = (y[0], True) if n == 2 else (y[1], True) if n == 4 else (y[4] + leg[3], False) if n == 5 and leg[3] < leg[1] else (None, True)
    text = f"{'上升' if up else '下跌'}" + (f"第 {got['wave']} 浪" if n <= 5 else f"五浪后的 {got['wave']} 浪")
    limit = "" if wrong is None else f"，{'跌破' if below == up else '涨过'} {abs(wrong):.0f} 就是数错"
    text += f"，像楔形{limit}" if wedge else f"，但 {bad}，数不清" if bad else limit
    return {"text": text, "ends": ends, "ok": not bad}


def weekly(d: pd.DataFrame) -> pd.DataFrame:
    return d.resample("W-FRI").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()


def candles(d: pd.DataFrame, look: int = 10) -> list[dict]:
    """近几天的 K 线形态；看涨要在支撑、看跌要在阻力，而且放量，才算有用（尼森的规矩）。十字星没有方向，不列。"""
    p, x = kp.patterns(d), kp.context(d)
    out = []
    for t in d.index[-look:]:
        for name in p.columns[p.loc[t]]:
            if name != "十字星":
                bull = name in kp.BULL
                out.append({"day": t, "name": name, "bull": bull, "good": bool(x.loc[t, "近支撑" if bull else "近阻力"] and x.loc[t, "放量"])})
    return out


def view(d: pd.DataFrame, m30: pd.DataFrame, spy: pd.Series, mood: pd.Series, long: pd.DataFrame) -> dict:
    """图上和结论用的数字；只描述，不给买卖建议。"""
    c, last = d["Close"], float(d["Close"].iloc[-1])
    ma = {n: float(c.rolling(n).mean().iloc[-1]) for n in (20, 60, 200)}
    x = adx(d).iloc[-1]
    start = anchor(d)
    day = start.tz_localize(m30.index.tz) if m30.index.tz is not None else start
    both = pd.concat([c, spy], axis=1, keys=["a", "b"]).dropna()
    strong = float(both["a"].iloc[-1] / both["a"].iloc[-21] - both["b"].iloc[-1] / both["b"].iloc[-21]) if len(both) > 20 else None
    avg = avwap(m30, day)
    above = sum(last > v for v in ma.values() if v == v)
    return {"last": last, "ma": ma, "adx": float(x["ADX"]), "atr": float(x["ATR"]), "anchor": start, "avwap": avg, "zones": zones(d, float(x["ATR"]), avg),
            "rs20": strong, "mood": float(mood.dropna().iloc[-1]) if mood.notna().any() else None,
            "h4": four_hour(m30), "waves": waves(d), "big": waves(weekly(long), 156)["text"], "candles": candles(d), "trend": "盘整" if x["ADX"] < 20 else "偏多" if above == 3 else "偏空" if above == 0 else "均线分歧"}


def force(ticker: str, folder: Path) -> pd.DataFrame:
    for p in (ROOT / "data" / "flow" / f"{ticker}.csv", folder / "flow" / f"{ticker}.csv"):
        if p.is_file():
            d = mf.table(ticker, mf.by_quote(ticker, pd.read_csv(p), folder), mf.dark_days(folder))
            return d.assign(日期=pd.to_datetime(d["日期"])).set_index("日期")
    return pd.DataFrame()


def fight(ticker: str, folder: Path, days: int = 10) -> str:
    """近 10 个存档日里，最近一次碰到支撑或压力而且买卖明显偏一边（≥57%）。多数时候接近一半一半，那就不写。"""
    for p in sorted((folder / "level_touch").glob("20*.csv"), reverse=True)[:days]:
        x = pd.read_csv(p)
        x = x[(x["代码"] == ticker) & (x["区内占比"] >= 0.05) & ((x["主动买占比"] - 0.5).abs() >= 0.07)]
        if len(x):
            r = x.loc[(x["主动买占比"] - 0.5).abs().idxmax()]
            buy, t = r["主动买占比"], pd.Timestamp(r["日期"])
            end = "收在上面" if r["收盘"] > r["上沿"] else "收在下面" if r["收盘"] < r["下沿"] else "收在区内"
            return f"{t.month}/{t.day} 碰{r['类型']} {r['下沿']:.0f}–{r['上沿']:.0f}：{max(buy, 1 - buy):.0%} 主动{'买' if buy > 0.5 else '卖'}，{end}"
    return ""


def draw(ticker: str, d: pd.DataFrame, v: dict, f: pd.DataFrame, mood: pd.Series, out: Path, stamp: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = ["Noto Sans CJK SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    q = d.tail(SHOW)
    at, n = {k: i for i, k in enumerate(q.index)}, len(q)
    fig, ax = plt.subplots(4, 1, figsize=(9.6, 14), facecolor=mf.BG, gridspec_kw={"height_ratios": [4.4, 1.2, 1.8, 1.3], "hspace": 0.33})
    titles = ("① 价格：绿区 = 支撑，红区 = 压力，圆圈 = 浪号（灰 = 不可靠）；黄 20 日，蓝 60 日，紫 200 日", "② 成交量（万股）：亮色 = 平时 1.5 倍以上", "③ 主力净额（亿美元）：绿 = 净买，红 = 净卖", "④ 恐慌贪婪：0 最怕，100 最贪")
    for a, t in zip(ax, titles, strict=True):
        a.set_facecolor(mf.BG)
        a.set_title(t, loc="left", color=mf.FG, fontsize=13.5, pad=8)
        a.tick_params(colors=mf.DIM, labelsize=11, length=0)
        a.grid(axis="y", color=mf.GRID, lw=0.8)
        a.set_axisbelow(True)
        a.set_xlim(-1, n + 11)
        a.set_xticks(range(0, n, 8), [f"{k.month}/{k.day}" for k in q.index[::8]])
        for s in a.spines.values():
            s.set_visible(False)
    color = [mf.UP if x >= o else mf.DOWN for o, x in zip(q["Open"], q["Close"], strict=True)]
    a = ax[0]
    turned = {t for t, _, k in v["waves"]["ends"] if k}  # 有浪号的转头日不再画三角
    notes = [[v["last"], f"现价 {v['last']:.0f}", mf.FG]]
    for z in v["zones"]:  # 从第一次转头那天画到右边，字写在右边空白处，不挡 K 线
        c, pad = mf.UP if z["kind"] == "支撑" else mf.DOWN, max(0.0, v["atr"] * 0.12 - (z["high"] - z["low"]) / 2)
        lo, hi, x0 = z["low"] - pad, z["high"] + pad, z["start"] if z["start"] is not None else n * 0.6
        a.fill_between([x0, n + 0.5], lo, hi, color=c, alpha=0.2, lw=0)
        a.hlines([lo, hi], x0, n + 0.5, color=c, lw=0.9, alpha=0.75)
        notes.append([(lo + hi) / 2, f"{z['kind']} {z['low']:.0f}–{z['high']:.0f}", c])
        for i, y, high in z["dots"]:
            if q.index[i] in turned:
                continue
            a.plot(i, y + v["atr"] * (0.22 if high else -0.22), marker="v" if high else "^", ms=6, color=mf.FG, zorder=6)
    a.hlines(v["last"], n - 1, n + 0.5, color=mf.FG, lw=1)
    a.vlines(range(n), q["Low"], q["High"], color=color, lw=1)
    a.bar(range(n), (q["Close"] - q["Open"]).abs().clip(lower=v["atr"] * 0.03), bottom=q[["Open", "Close"]].min(axis=1), width=0.64, color=color)
    for k, c in ((20, "#e8b44c"), (60, mf.LINE), (200, "#c9a7ff")):
        a.plot(range(n), d["Close"].rolling(k).mean().tail(n), color=c, lw=1.6)
    if v["avwap"]:
        a.plot([at[v["anchor"]], n - 1], [v["avwap"]] * 2, color=mf.FG, lw=1.3, ls=(0, (5, 3)))
        a.annotate(f"{v['anchor'].month}/{v['anchor'].day} 起均价 {v['avwap']:.0f}", (at[v["anchor"]], v["avwap"]), xytext=(2, -13), textcoords="offset points", color=mf.FG, fontsize=10.5)
    w = [(at[t], y, k) for t, y, k in v["waves"]["ends"] if t in at]
    a.plot([i for i, *_ in w], [y for _, y, _ in w], color=mf.FG, lw=1.1, alpha=0.55, ls=(0, (2, 2)))
    for j, (i, y, k) in enumerate(w):
        top = y > w[j - 1][1] if j else len(w) > 1 and y > w[1][1]
        if k:
            a.annotate(k, (i, y), xytext=(0, 13 if top else -13), textcoords="offset points", ha="center", va="center", color=mf.BG, fontsize=11, fontweight="bold",
                       bbox={"boxstyle": "circle,pad=0.22", "facecolor": "#e8b44c" if v["waves"]["ok"] else "#8b93a1", "edgecolor": "none"}, zorder=7)
    for x in v["candles"]:
        if x["good"]:
            k = q.loc[x["day"]]
            a.annotate(x["name"], (at[x["day"]], k["Low"] if x["bull"] else k["High"]), xytext=(0, -14 if x["bull"] else 14), textcoords="offset points", ha="center", va="center",
                       color=mf.UP if x["bull"] else mf.DOWN, fontsize=11, fontweight="bold", bbox={"facecolor": mf.BG, "edgecolor": "none", "pad": 1, "alpha": 0.8}, zorder=7)
    a.margins(y=0.1)  # 上下留空给浪号
    gap, notes = (a.get_ylim()[1] - a.get_ylim()[0]) * 0.047, sorted(notes, key=lambda x: x[0])
    here = next(i for i, x in enumerate(notes) if x[2] == mf.FG)  # 现价不动，其余往上下让开，字不叠
    for i in range(here + 1, len(notes)):
        notes[i][0] = max(notes[i][0], notes[i - 1][0] + gap)
    for i in range(here - 1, -1, -1):
        notes[i][0] = min(notes[i][0], notes[i + 1][0] - gap)
    for y, word, c in notes:
        a.text(n + 1, y, word, color=c, fontsize=12, fontweight="bold", va="center")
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
        ax[2].set(ylim=(0, 1), yticks=[])
        ax[2].text(n / 2, 0.5, "这只股票还没有主力资金记录", color=mf.DIM, ha="center", fontsize=12)
    m = mood.reindex(q.index)
    ax[3].plot(range(n), m, color="#e8b44c", lw=2)
    for y, c in ((25, mf.UP), (75, mf.DOWN)):
        ax[3].axhline(y, color=c, lw=1, ls=(0, (4, 3)))
    ax[3].set(ylim=(0, 100), yticks=[25, 50, 75])
    if v["mood"] is not None:
        ax[3].text(n, v["mood"], f"{v['mood']:.0f}", color=mf.FG, fontsize=12, va="center")
    fig.suptitle(f"{ticker}  {v['last']:.2f}", x=0.07, y=0.982, ha="left", color=mf.FG, fontsize=22, fontweight="bold")
    strong = "" if v["rs20"] is None else f" · 20 天比 SPY {'强' if v['rs20'] >= 0 else '弱'} {abs(v['rs20']):.1%}"
    fig.text(0.07, 0.935, f"日线：{v['trend']}（ADX {v['adx']:.0f}） · 4 小时：{v['h4']} → {'方向一致' if v['trend'] == v['h4'] else '方向不一致'}", color=mf.FG, fontsize=13)
    fig.text(0.07, 0.913, f"{strong.lstrip(' ·')}{' · ' if strong else ''}每天波动约 {v['atr']:.1f}", color=mf.DIM, fontsize=12.5)
    good, new = [x for x in v["candles"] if x["good"]][-1:], v["candles"][-1:]
    say = [f"{x['day'].month}/{x['day'].day} {x['name']}（{'看涨' if x['bull'] else '看跌'}，{'位置和量都对' if x['good'] else '位置或量不够，先不算'}）" for x in good + [x for x in new if x not in good]]
    fig.text(0.07, 0.895, f"波浪：周线{v['big']}；日线{v['waves']['text']}", color=mf.FG, fontsize=12.5)
    if v.get("fight"):
        fig.text(0.07, 0.859, f"谁在买：{v['fight']}", color=mf.FG, fontsize=12.5)
    fig.text(0.07, 0.877, "K 线：" + ("；".join(say) or "近 10 天没有明显形态"), color=mf.FG, fontsize=12.5)
    fig.text(0.07, 0.02, f"{stamp}。数据：Alpaca。主力 = 交易所单笔 ≥20 万 + 暗池 ≥100 万，买卖为推断。仅供研究，不构成投资建议。", color=mf.DIM, fontsize=10)
    fig.subplots_adjust(left=0.075, right=0.98, top=0.827, bottom=0.065)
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
    old = pd.read_csv(long, index_col=0, parse_dates=True)if long.is_file() else d
    both = pd.concat([old[old.index < d.index[0]], d])  # 长历史 + 最新日线
    whole = both[["Close", "Volume"]]
    opt = ROOT / "data" / "options_hist" / f"{ticker}.csv"
    mood = fg.score(fg.components(whole, pd.read_csv(opt, index_col=0, parse_dates=True) if opt.is_file() else None))
    v = view(d, m, spy, mood, both)
    v["fight"] = fight(ticker, folder)
    draw(ticker, d, v, force(ticker, folder), mood, out, got["text"])
    print(json.dumps({**v, "anchor": str(v["anchor"].date())}, ensure_ascii=False, default=lambda x: str(x)[:10]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
