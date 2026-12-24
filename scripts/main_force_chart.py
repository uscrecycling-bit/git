"""每日主力图（用户 2026-12-24）：交易所大单 + 暗池大单，买卖分开，加累计线和股价。存私库 sqrc-data/main_force/。

- 交易所：data/flow/<代码>.csv 的大单买额 / 卖额（单笔 ≥20 万，按价格涨跌推断）。
- 暗池：darkpool_trades/<日期>.csv（场外单笔 ≥100 万，按成交价和当时报价推断）。约定价、均价、盘后（多半按收盘价）和没有报价的分不出买卖，不计入，另存金额。
- 两样都有的日子才画；缺的日子跳过并写明。只读已有数据，不取行情，不碰账户。日志公开，只写天数。
python scripts/main_force_chart.py <私库目录> [代码 ...]
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NAMES = ["SPY", "QQQ", "NVDA", "TSLA", "SPCX"]
DAYS = 25
SPECIAL = set("UW479BCGHMNPQRVZ")  # 价钱不是当时谈的：约定价、均价、补报等
COLS = ["日期", "交易所买", "交易所卖", "暗池买", "暗池卖", "暗池分不出", "主力净额", "累计", "收盘"]
README = """# 每日主力图（自动更新，只读）

`<代码>.png` 是图，`<代码>.csv` 是数字（美元）。主力净额 = 交易所大单（≥20 万）买减卖 + 暗池大单（≥100 万）买减卖。
买卖是推断的；暗池里多数金额分不出买卖，另列一栏。不是买卖信号；不能公开或转发。
"""
BG, FG, DIM, GRID, UP, DOWN, LINE = "#0b0d10", "#f2f2f2", "#a3a9b2", "#262b33", "#3fb984", "#e5484d", "#6ea8fe"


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


def table(ticker: str, flow: pd.DataFrame, dark: pd.DataFrame) -> pd.DataFrame:
    f = flow.rename(columns={"大单买额": "交易所买", "大单卖额": "交易所卖"})[["日期", "交易所买", "交易所卖", "收盘"]]
    d = f.merge(dark[dark["代码"] == ticker].drop(columns="代码"), on="日期").dropna().sort_values("日期").tail(DAYS).reset_index(drop=True)
    d["主力净额"] = d["交易所买"] - d["交易所卖"] + d["暗池买"] - d["暗池卖"]
    d["累计"] = d["主力净额"].cumsum()
    return d[COLS]


def draw(ticker: str, d: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    plt.rcParams["font.family"] = ["Noto Sans CJK SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    x, e = list(range(len(d))), 1e8
    buy, sell, net = (d["交易所买"] + d["暗池买"]) / e, (d["交易所卖"] + d["暗池卖"]) / e, d["主力净额"] / e
    fig, ax = plt.subplots(4, 1, figsize=(9, 14.2), facecolor=BG, gridspec_kw={"height_ratios": [2.2, 2.2, 1.6, 1.6], "hspace": 0.42})
    titles = ("① 主力净额：每天净买 / 净卖（亿美元）", "② 主力买多少、卖多少（亿美元）", "③ 累计净额（亿美元）：往上 = 一直在进", f"④ {ticker} 收盘价（美元）")
    for a, t in zip(ax, titles, strict=True):
        a.set_facecolor(BG)
        a.set_title(t, loc="left", color=FG, fontsize=15, pad=10)
        a.tick_params(colors=DIM, labelsize=11, length=0)
        a.grid(axis="y", color=GRID, lw=0.8)
        a.set_axisbelow(True)
        a.set_xticks(x, [f"{int(v[5:7])}/{int(v[8:])}" for v in d["日期"]], fontsize=9 if len(d) > 18 else 10)
        for s in a.spines.values():
            s.set_visible(False)
    for a in ax:
        a.set_xlim(-0.7, len(d) - 0.3)
    size, digits = 9 if len(d) > 18 else 11, 1 if net.abs().max() >= 1 else 2
    ax[0].bar(x, net, width=0.62, color=[UP if v >= 0 else DOWN for v in net])
    ax[0].axhline(0, color=DIM, lw=1)
    pad = net.abs().max() * 0.03
    for i, v in enumerate(net):
        ax[0].text(i, v + (pad if v >= 0 else -pad), f"{v:+.{digits}f}", ha="center", va="bottom" if v >= 0 else "top", color=FG, fontsize=size)
    ax[0].margins(y=0.13)
    ax[1].bar(x, buy, width=0.62, color=UP)
    ax[1].bar(x, -sell, width=0.62, color=DOWN)
    ax[1].axhline(0, color=BG, lw=2)
    ax[1].yaxis.set_major_formatter(lambda v, _: f"{abs(v):g}")
    ax[1].legend(handles=[Patch(color=UP, label="主动买"), Patch(color=DOWN, label="主动卖")], loc="upper right", ncol=2, frameon=False, labelcolor=DIM, fontsize=12, bbox_to_anchor=(1, 1.2))
    for a, v, fmt in ((ax[2], d["累计"] / e, "+.1f"), (ax[3], d["收盘"], ".0f")):
        a.plot(x, v, color=LINE, lw=2, marker="o", ms=5)
        a.margins(y=0.24)
        a.annotate(format(v.iloc[-1], fmt), (x[-1], v.iloc[-1]), xytext=(0, 9), textcoords="offset points", ha="center", color=FG, fontsize=12)
    ax[2].axhline(0, color=DIM, lw=1)
    first, last = (f"{int(v[5:7])}/{int(v[8:])}" for v in (d["日期"].iloc[0], d["日期"].iloc[-1]))
    known = (d["暗池买"] + d["暗池卖"]).sum()
    share = known / max(1.0, known + d["暗池分不出"].sum())
    fig.suptitle(f"{ticker} 每日主力图", x=0.07, y=0.972, ha="left", color=FG, fontsize=21, fontweight="bold")
    fig.text(0.07, 0.938, f"{first}–{last} 合计 {d['累计'].iloc[-1] / e:+.1f} 亿 · 主力 = 交易所单笔 ≥20 万 + 暗池单笔 ≥100 万", color=DIM, fontsize=12)
    fig.text(0.07, 0.018, f"买卖是推断的。暗池金额只有 {share:.0%} 分得出买卖，其余（收盘价成交、约定价）没有算进来。\n数据：Alpaca SIP。仅供研究，不构成投资建议。", color=DIM, fontsize=10.5, va="bottom")
    fig.subplots_adjust(left=0.09, right=0.97, top=0.9, bottom=0.085)
    fig.savefig(path, dpi=125, facecolor=BG)
    plt.close(fig)


def main(argv: list[str]) -> int:
    folder, names = Path(argv[0]), argv[1:] or NAMES
    dark, box, bad = dark_days(folder), folder / "main_force", 0
    box.mkdir(parents=True, exist_ok=True)
    (box / "README.md").write_text(README, encoding="utf-8")
    for t in names:
        p = ROOT / "data" / "flow" / f"{t}.csv"
        d = table(t, pd.read_csv(p), dark) if p.is_file() else pd.DataFrame()
        if len(d) < 2:
            print("::warning::有一只的数据不到 2 天，没有画")
            bad += 1
            continue
        d.round(2).to_csv(box / f"{t}.csv", index=False)
        draw(t, d, box / f"{t}.png")
        print(f"主力图：{len(d)} 天")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
