"""每日主力图（用户 2026-12-24）：交易所大单 + 暗池大单，买卖分开，加累计线和股价。存私库 sqrc-data/main_force/。

- 交易所：data/flow/<代码>.csv 的大单买额 / 卖额（单笔 ≥20 万）。买卖以私库 exchange_flow/ 为准（按成交时的买卖价推断）；没有的日子暂用价格涨跌推断，图上写明几天。
- 暗池：darkpool_trades/<日期>.csv（场外单笔 ≥100 万，按成交价和当时报价推断）。约定价、均价、盘后（多半按收盘价）和没有报价的分不出买卖，不计入，另存金额。
- 名单 = 重点股 focus.txt + 盘中期权名单（用户 2026-12-24：我监督的股票都需要主力资金数据），两边改了这里自动跟着改；另画一张总表.png。
- 两样都存过的日子才画；存过但这只股票没有 ≥100 万的暗池单算 0。只读已有数据，不取行情，不碰账户。日志公开，只写天数。
python scripts/main_force_chart.py <私库目录> [代码 ...]
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DAYS = 25
SPECIAL = set("UW479BCGHMNPQRVZ")  # 价钱不是当时谈的：约定价、均价、补报等
COLS = ["日期", "交易所买", "交易所卖", "交易所净额", "暗池买", "暗池卖", "暗池净额", "暗池分不出", "主力净额", "累计", "占成交额", "收盘", "涨跌"]
ROWS = 10  # 明细表列最近几天
README = """# 每日主力图（自动更新，只读）

`总表.png` 一张看全部；`<代码>.png` 是图，`<代码>.csv` 是数字（美元）。主力净额 = 交易所大单（≥20 万）买减卖 + 暗池大单（≥100 万）买减卖。
买卖是推断的；暗池里多数金额分不出买卖，另列一栏。不是买卖信号；不能公开或转发。
"""
BG, FG, DIM, GRID, UP, DOWN, LINE = "#0b0d10", "#f2f2f2", "#a3a9b2", "#262b33", "#3fb984", "#e5484d", "#6ea8fe"


def watch() -> list[str]:
    from quant_lab.live_monitor import OPTIONS
    focus = [x.strip() for x in (ROOT / "focus.txt").read_text(encoding="utf-8").splitlines() if x.strip() and not x.startswith("#")]
    return list(dict.fromkeys(focus + [t for t in OPTIONS if t not in ("SPX", "NDX")]))  # 指数没有股票成交，看 SPY、QQQ


def dark_side(d: pd.DataFrame) -> pd.Series:
    """每笔暗池单：1 买、-1 卖、0 分不出。"""
    bid, ask, px = (pd.to_numeric(d[c], errors="coerce") for c in ("买价", "卖价", "价格"))
    fair = (bid > 0) & (ask >= bid) & (px >= bid * 0.995) & (px <= ask * 1.005)
    plain = ~d["条件码"].fillna("").astype(str).map(lambda c: bool(SPECIAL & set(c)))
    side = d["推断方向"].map({"偏买": 1, "偏卖": -1}).fillna(0)
    return side.where(fair & plain & d["时段"].ne("盘后"), 0)


def dark_days(folder: Path) -> pd.DataFrame:
    out = []
    for p in sorted((folder / "darkpool_trades").glob("20*.csv"))[-DAYS * 2:]:
        d = pd.read_csv(p)
        d = d[d["作废"].ne("是")]
        d = d.assign(方=dark_side(d))
        for t, x in d.groupby("代码"):
            by = x.groupby("方")["成交额"].sum()
            out.append([p.stem, t, *(float(by.get(k, 0)) for k in (1, -1, 0))])
    return pd.DataFrame(out, columns=["日期", "代码", "暗池买", "暗池卖", "暗池分不出"])


def by_quote(ticker: str, flow: pd.DataFrame, folder: Path) -> pd.DataFrame:
    """把按价格涨跌推断的大单买卖额，换成按成交时买卖价推断的（exchange_flow/）；旧法 = True 的日子还没换。"""
    f = flow.assign(旧法=True)
    got = [pd.read_csv(p) for p in sorted((folder / "exchange_flow").glob("20*.csv"))[-DAYS * 2:]]
    if not got:
        return f
    new = pd.concat(got)
    new = new[new["代码"] == ticker].drop_duplicates("日期", keep="last").set_index("日期")
    hit = f["日期"].isin(new.index)
    for c in ("大单买额", "大单卖额"):
        f[c] = f[c].astype(float)
        f.loc[hit, c] = f.loc[hit, "日期"].map(new[c]).astype(float)
    f.loc[hit, "旧法"] = False
    return f


def table(ticker: str, flow: pd.DataFrame, dark: pd.DataFrame) -> pd.DataFrame:
    f = flow.rename(columns={"大单买额": "交易所买", "大单卖额": "交易所卖"})[["日期", "交易所买", "交易所卖", "成交额", "收盘"]].sort_values("日期")
    f["涨跌"] = f["收盘"].pct_change()
    own = dark[dark["代码"] == ticker].drop(columns="代码").set_index("日期").reindex(sorted(set(dark["日期"])), fill_value=0.0).rename_axis("日期").reset_index()
    d = f.merge(own, on="日期").dropna(subset=["交易所买", "交易所卖", "收盘"]).sort_values("日期").tail(DAYS).reset_index(drop=True)
    d["交易所净额"], d["暗池净额"] = d["交易所买"] - d["交易所卖"], d["暗池买"] - d["暗池卖"]
    d["主力净额"] = d["交易所净额"] + d["暗池净额"]
    d["占成交额"] = d["主力净额"] / d["成交额"]
    d["累计"] = d["主力净额"].cumsum()
    return d[COLS]


def draw(ticker: str, d: pd.DataFrame, path: Path, old: int = 0) -> None:
    """六格：净额、交易所买卖、暗池买卖、暗池分不出、累计、股价；下面是最近几天的明细表（用户 2026-12-24：主力图要详细一些）。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    plt.rcParams["font.family"] = ["Noto Sans CJK SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    x, e, n = list(range(len(d))), 1e8, len(d)
    size = 8 if n > 20 else 9.5
    days = [f"{int(v[5:7])}/{int(v[8:])}" for v in d["日期"]]
    fig = plt.figure(figsize=(10.5, 21), facecolor=BG)
    grid = fig.add_gridspec(7, 1, height_ratios=[2.1, 2.2, 2.2, 1.2, 1.4, 1.4, 2.7], hspace=0.42, left=0.075, right=0.975, top=0.925, bottom=0.062)
    ax = [fig.add_subplot(grid[i]) for i in range(6)]
    titles = ("① 主力净额（亿美元）：交易所 + 暗池，绿 = 净买，红 = 净卖", "② 交易所大单（单笔 ≥20 万）：买多少、卖多少", "③ 暗池大单（单笔 ≥100 万）：买多少、卖多少",
              "④ 暗池分不出买卖的金额（收盘价成交、约定价），没算进上面", "⑤ 累计净额：往上 = 一直在进", f"⑥ {ticker} 收盘价（美元）")
    for a, t in zip(ax, titles, strict=True):
        a.set_facecolor(BG)
        a.set_title(t, loc="left", color=FG, fontsize=14, pad=9)
        a.tick_params(colors=DIM, labelsize=10.5, length=0)
        a.grid(axis="y", color=GRID, lw=0.8)
        a.set_axisbelow(True)
        a.set_xticks(x, days, fontsize=9)
        a.set_xlim(-0.7, n - 0.3)
        for s in a.spines.values():
            s.set_visible(False)

    def note(a, i, y, text, up):
        a.annotate(text, (i, y), xytext=(0, 4 if up else -4), textcoords="offset points", ha="center", va="bottom" if up else "top", color=FG, fontsize=size, bbox={"facecolor": BG, "edgecolor": "none", "pad": 0.4, "alpha": 0.75})

    def fmt(v, sign=""):
        return format(v, f"{sign}.{1 if abs(v) >= 10 else 2}f")

    net = d["主力净额"] / e
    ax[0].bar(x, net, width=0.64, color=[UP if v >= 0 else DOWN for v in net])
    ax[0].axhline(0, color=DIM, lw=1)
    for i, v in enumerate(net):
        note(ax[0], i, v, fmt(v, "+"), v >= 0)
    ax[0].margins(y=0.16)
    for a, name in ((ax[1], "交易所"), (ax[2], "暗池")):
        buy, sell = d[f"{name}买"] / e, d[f"{name}卖"] / e
        a.bar(x, buy, width=0.64, color=UP)
        a.bar(x, -sell, width=0.64, color=DOWN)
        a.axhline(0, color=BG, lw=2)
        for i, (b, s) in enumerate(zip(buy, sell, strict=True)):
            note(a, i, b, fmt(b), True)
            note(a, i, -s, fmt(s), False)
        a.margins(y=0.16)
        a.yaxis.set_major_formatter(lambda v, _: f"{abs(v):g}")
        total = d[f"{name}净额"].sum() / e
        a.legend(handles=[Patch(color=UP, label=f"买 {buy.sum():.1f} 亿"), Patch(color=DOWN, label=f"卖 {sell.sum():.1f} 亿"), Patch(color=BG, label=f"净额 {total:+.1f} 亿")],
                 loc="upper right", ncol=3, frameon=False, labelcolor=FG, fontsize=11, bbox_to_anchor=(1, 1.19), handlelength=1.2, columnspacing=1.2)
    grey = d["暗池分不出"] / e
    ax[3].bar(x, grey, width=0.64, color="#59616e")
    for i, v in enumerate(grey):
        note(ax[3], i, v, fmt(v), True)
    ax[3].margins(y=0.2)
    for a, v, f in ((ax[4], d["累计"] / e, lambda q: fmt(q, "+")), (ax[5], d["收盘"], lambda q: f"{q:.0f}")):
        a.plot(x, v, color=LINE, lw=2, marker="o", ms=4.5)
        a.margins(y=0.26)
        for i, q in enumerate(v):
            note(a, i, q, f(q), True)
    ax[4].axhline(0, color=DIM, lw=1)

    t = fig.add_subplot(grid[6])
    t.axis("off")
    head = ["日期", "收盘", "涨跌", "交易所买", "交易所卖", "暗池买", "暗池卖", "主力净额", "占成交额"]
    show = d.tail(ROWS).iloc[::-1]
    body = [[f"{int(r['日期'][5:7])}/{int(r['日期'][8:])}", f"{r['收盘']:.2f}", f"{r['涨跌']:+.1%}", *(fmt(r[k] / e) for k in ("交易所买", "交易所卖", "暗池买", "暗池卖")), fmt(r["主力净额"] / e, "+"), f"{r['占成交额']:+.1%}"] for _, r in show.iterrows()]
    tab = t.table(cellText=body, colLabels=head, loc="upper center", cellLoc="center", edges="horizontal")
    tab.auto_set_font_size(False)
    tab.set_fontsize(11.5)
    tab.scale(1, 1.62)
    for (row, col), cell in tab.get_celld().items():
        cell.set_edgecolor(GRID)
        cell.set_facecolor(BG)
        cell.get_text().set_color(DIM if not row else FG)
        if row and col in (2, 7, 8):  # 前面带正负号，颜色只是辅助
            cell.get_text().set_color(UP if not body[row - 1][col].startswith("-") else DOWN)
    t.set_title(f"⑦ 最近 {len(show)} 天明细（亿美元）", loc="left", color=FG, fontsize=14, pad=9)
    known = (d["暗池买"] + d["暗池卖"]).sum()
    share = known / max(1.0, known + d["暗池分不出"].sum())
    good, last5 = int((net > 0).sum()), net.tail(5).sum()
    fig.suptitle(f"{ticker} 每日主力图", x=0.055, y=0.977, ha="left", color=FG, fontsize=23, fontweight="bold")
    fig.text(0.055, 0.949, f"{days[0]}–{days[-1]} 合计 {net.sum():+.1f} 亿 · {n} 天里 {good} 天净买、{n - good} 天净卖 · 最近 5 天 {last5:+.1f} 亿", color=DIM, fontsize=13)
    fig.text(0.055, 0.012, f"买卖是推断的：看成交价靠近当时的买价还是卖价；暗池金额只有 {share:.0%} 分得出。{f"有 {old} 天的交易所买卖暂用旧方法（看涨跌）。" if old else ""}\n数据：Alpaca SIP。仅供研究，不构成投资建议。", color=DIM, fontsize=10.5, va="bottom")
    fig.savefig(path, dpi=115, facecolor=BG)
    plt.close(fig)


def expiry(days: list[str]) -> set[str]:
    """季度期权到期日：3、6、9、12 月第三个星期五，休市就是前一个交易日。那天多是换仓，合计时去掉。"""
    out = set()
    for y, m in {(int(d[:4]), int(d[5:7])) for d in days if int(d[5:7]) % 3 == 0}:
        third = pd.date_range(f"{y}-{m:02d}-01", periods=21, freq="D")
        third = str([d for d in third if d.weekday() == 4][2].date())
        near = [d for d in days if str((pd.Timestamp(third) - pd.Timedelta(days=3)).date()) <= d <= third]
        if near and max(days) >= third:
            out.add(max(near))
    return out


def overview(rows: dict[str, pd.DataFrame], path: Path) -> pd.DataFrame:
    """一张总表：最近 5 个交易日逐日的主力净额（亿美元，表头写日期）、5 天合计和全段合计，合计都去掉季度到期日；按 5 天合计占成交额从高到低。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = ["Noto Sans CJK SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    days = sorted({x for d in rows.values() for x in d["日期"]})
    show, skip = days[-5:], expiry(days)
    keep = [x for x in show if x not in skip]
    out = []
    for k, d in rows.items():
        d = d.set_index("日期")
        net, money = d["主力净额"].reindex(days), (d["主力净额"] / d["占成交额"]).reindex(days)
        out.append([k, *net[show], net[keep].sum(), net[[x for x in days if x not in skip]].sum(), net[keep].sum() / money[keep].sum()])
    t = pd.DataFrame(out, columns=["代码", *show, "5天合计", "全段合计", "5天占成交额"]).sort_values("5天占成交额", ascending=False).reset_index(drop=True)
    short = [f"{int(x[5:7])}/{int(x[8:])}" for x in show]
    whole = f"{int(days[0][5:7])}/{int(days[0][8:])}–{short[-1]}"
    half = -(-len(t) // 2)  # 横放：左右两半，手机横过来看
    fig, axes = plt.subplots(1, 2, figsize=(19, 2.3 + 0.52 * half), facecolor=BG)
    gone = "、".join(f"{int(x[5:7])}/{int(x[8:])}" for x in sorted(skip))
    top = 1 - 0.55 / fig.get_figheight()
    fig.text(0.02, top, f"主力资金总表 · {show[0]} 到 {show[-1]}", color=FG, fontsize=23, fontweight="bold", va="center")
    fig.text(0.98, top, "单位：亿美元；绿 = 净买，红 = 净卖" + (f"；{gone} 是季度到期日（灰色），合计已去掉" if gone else ""), color=DIM, fontsize=13.5, va="center", ha="right")
    at = [2.1 + 1.1 * i for i in range(len(show))] + [7.85, 9.15, 9.95]
    heads = [w + ("*" if x in skip else "") for w, x in zip(short, show, strict=True)] + [f"{len(keep)} 天合计", whole, "占比"]
    for side, ax in enumerate(axes):
        ax.axis("off")
        ax.set(xlim=(0, 10), ylim=(half + 0.1, -0.9))
        for x, h in zip([0.05, *at], ["代码", *heads], strict=True):
            ax.text(x, -0.4, h, color=DIM if h == "代码" else FG, fontsize=13, va="center", ha="left" if h == "代码" else "right")
        for i, (_, x) in enumerate(t.iloc[side * half:(side + 1) * half].iterrows()):
            ax.axhline(i + 0.02, color=GRID, lw=0.8)
            ax.text(0.05, i + 0.52, x["代码"], color=FG, fontsize=15, fontweight="bold", va="center")
            for place, c in zip(at, t.columns[1:], strict=True):
                v = x[c]
                word = "缺" if pd.isna(v) else f"{v:+.1%}" if c == "5天占成交额" else f"{v / 1e8:+.2f}"
                ax.text(place, i + 0.52, word, color=DIM if pd.isna(v) or c in skip or v == 0 else UP if v > 0 else DOWN, fontsize=14, va="center", ha="right",
                        fontweight="bold" if c == "5天合计" else "normal")
    fig.text(0.02, 0.25 / fig.get_figheight(), "主力 = 交易所单笔 ≥20 万 + 暗池 ≥100 万；买卖为推断，暗池多数金额分不出买卖。数据：Alpaca。仅供研究，不构成投资建议。", color=DIM, fontsize=11.5)
    fig.subplots_adjust(left=0.02, right=0.98, top=1 - 0.95 / fig.get_figheight(), bottom=0.55 / fig.get_figheight(), wspace=0.07)
    fig.savefig(path, dpi=125, facecolor=BG)
    plt.close(fig)
    return t


def main(argv: list[str]) -> int:
    folder, names = Path(argv[0]), argv[1:] or watch()
    dark, box, rows = dark_days(folder), folder / "main_force", {}
    bad = 0
    box.mkdir(parents=True, exist_ok=True)
    (box / "README.md").write_text(README, encoding="utf-8")
    for t in names:
        p = ROOT / "data" / "flow" / f"{t}.csv"
        flow = by_quote(t, pd.read_csv(p), folder) if p.is_file() else pd.DataFrame()
        d = table(t, flow, dark) if len(flow) else pd.DataFrame()
        if len(d) < 2:
            print("::warning::有一只的数据不到 2 天，没有画")
            bad += 1
            continue
        d.round({"占成交额": 5, "涨跌": 5}).round(5).to_csv(box / f"{t}.csv", index=False)
        draw(t, d, box / f"{t}.png", old=int(flow.loc[flow["日期"].isin(d["日期"]), "旧法"].sum()))
        rows[t] = d
        print(f"主力图：{len(d)} 天")
    if not argv[1:] and rows:
        overview(rows, box / "总表.png").round(6).to_csv(box / "总表.csv", index=False)
    print(f"画了 {len(rows)} 只，缺 {bad} 只")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
