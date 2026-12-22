"""把大盘面板和个股趋势卡画成图片（深色卡片，仿幸运老师截图），方便在 Discord / 微信转发。

python scripts/card_images.py → reports/cards/大盘面板.png、reports/cards/个股趋势卡.png、reports/cards/个股/<代码>.png
读 data/market_dashboard.csv、data/trend_cards.csv（先跑 market_dashboard.py、trend_cards.py）。不构成投资建议。
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "cards"
BG, CARD, EDGE = "#0b0f17", "#111827", "#1f2937"
INVERT = {"VIX", "MOVE INDEX", "10Y TREASURY"}
WHITE, MUTE, GREEN, RED, BLUE = "#f3f4f6", "#9ca3af", "#22c55e", "#ef4444", "#60a5fa"

for name in ("WenQuanYi Micro Hei", "Noto Sans CJK SC", "Noto Sans CJK JP", "Microsoft YaHei"):
    if any(name == f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False


def _num(v, small=False):
    v = float(v)
    if abs(v) >= 1000:
        return f"{v:,.2f}" if small else f"{v:,.0f}"
    return f"{v:,.2f}" if abs(v) < 100 or small else f"{v:,.0f}"


def _pct(v):
    return f"{float(v):+.1f}%", (GREEN if float(v) >= 0 else RED)


def _line(ax, x, y, parts, size):
    """一行多段不同颜色的文字：parts = [(文字, 颜色, 粗体)]。"""
    r = ax.figure.canvas.get_renderer()
    for text, color, bold in parts:
        t = ax.text(x, y, text, color=color, fontsize=size, fontweight="bold" if bold else "normal", va="top", ha="left",
                    transform=ax.transData)
        bb = t.get_window_extent(renderer=r).transformed(ax.transData.inverted())
        x = bb.x1


def _dma_parts(r, last):
    parts = []
    for n in (20, 60, 200):
        v = r.get(f"DMA{n}")
        if pd.isna(v):
            continue
        if parts:
            parts.append(("  ·  ", MUTE, False))
        parts += [(f"{n}DMA ", MUTE, False), (_num(v), GREEN if last > float(v) else RED, False)]
    return parts


def draw_card(ax, x0, y0, w, h, r, kind):
    ax.add_patch(FancyBboxPatch((x0 + 0.06, y0 + 0.06), w - 0.12, h - 0.12, boxstyle="round,pad=0,rounding_size=0.18",
                                fc=CARD, ec=EDGE, lw=1.2))
    x, y = x0 + 0.35, y0 + h - 0.35
    name = r["名称"] if kind == "dash" else r["代码"]
    ax.text(x, y, str(name).upper(), color=MUTE, fontsize=11, fontweight="bold", va="top")
    if kind == "dash" and r.get("状态") != "正常":
        ax.text(x, y - 0.6, f"缺数据 · {r['来源']}", color=MUTE, fontsize=11, va="top")
        return
    last = float(r["收盘"])
    chg = float(r["涨跌"] if kind == "dash" else r["涨跌%"])
    unit = " bp" if kind == "dash" and r.get("涨跌单位") == "bp" else "%"
    up = chg >= 0
    inv = kind == "dash" and str(r.get("名称")) in INVERT   # 风险指标：下跌、Bearish 对股市是好事，颜色反过来（同老师面板）
    good = (lambda b: b != inv)
    _line(ax, x, y - 0.5, [(_num(last, small=True) + "  ", WHITE, True),
                           (f"{'▲' if up else '▼'} {chg:+.2f}{unit}", GREEN if good(up) else RED, True)], 17)
    trend = str(r.get("趋势") or "")
    stack = r.get("排列") if isinstance(r.get("排列"), str) else ""
    _line(ax, x, y - 1.25, [(trend, GREEN if good(trend.startswith("Bull")) else RED, True)] +
          ([("  " + stack, GREEN if stack == "BullStack" else RED, False)] if stack else []), 12)
    ew = r.get("EWT") if isinstance(r.get("EWT"), str) else ""
    st = r.get("EWT状态") if isinstance(r.get("EWT状态"), str) else ""
    if ew:
        _line(ax, x, y - 1.75, [(f"EWT {ew}", BLUE, True)] + ([(f" ({st})", MUTE, False)] if st else []), 11)
    _line(ax, x, y - 2.25, _dma_parts(r, last), 10.5)
    if kind == "dash":
        a, ca = _pct(r["距52周高%"])
        b, cb = _pct(r["距52周低%"])
        c, cc = _pct(r["YTD%"])
        _line(ax, x, y - 2.75, [("52WD ", MUTE, False), (a, ca, False), ("  ·  52WR ", MUTE, False), (b, cb, False),
                                ("  ·  YTD ", MUTE, False), (c, cc, False)], 10.5)
        ax.text(x, y - 3.25, f"{r['日期']} · {r['来源']}", color=MUTE, fontsize=10, va="top")
    else:
        a, ca = _pct(r["距52周高%"])
        _line(ax, x, y - 2.75, [("52WD ", MUTE, False), (a, ca, False)], 10.5)
        ax.text(x, y - 3.25, f"{r['日期']} 收盘", color=MUTE, fontsize=10, va="top")


def grid(rows, cols, title, sub, kind, path, w=6.2, h=4.0):
    n = len(rows)
    nr = (n + cols - 1) // cols
    W, H = cols * w, nr * h + 1.6
    fig = plt.figure(figsize=(W * 0.62, H * 0.62), dpi=150, facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    ax.text(0.3, H - 0.35, title, color=WHITE, fontsize=22, fontweight="bold", va="top")
    ax.text(0.3, H - 1.05, sub, color=MUTE, fontsize=11, va="top")
    for i, r in enumerate(rows):
        draw_card(ax, (i % cols) * w, H - 1.6 - (i // cols + 1) * h, w, h, r, kind)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=BG)
    plt.close(fig)


def main() -> int:
    made = []
    p = ROOT / "data" / "market_dashboard.csv"
    if p.exists():
        d = pd.read_csv(p)
        ok = d[d["状态"] == "正常"]
        sub = (f"{ok['日期'].max()} · {len(d)} 格：{int((ok['趋势'] == 'Bullish Trend').sum())} Bullish、"
               f"{int((ok['趋势'] == 'Bearish Trend').sum())} Bearish · SQRC · 不构成投资建议")
        grid(d.to_dict("records"), 6, "Market Dashboard 大盘面板", sub, "dash", OUT / "大盘面板.png")
        made.append("大盘面板")
    p = ROOT / "data" / "trend_cards.csv"
    if p.exists():
        t = pd.read_csv(p)
        sub = f"{t['日期'].max()} 收盘 · {len(t)} 只 · 趋势 = 收盘相对 200 日线 · EWT 为规则化波浪（观察）· 不构成投资建议"
        grid(t.to_dict("records"), 5, "个股趋势卡", sub, "stock", OUT / "个股趋势卡.png")
        for r in t.to_dict("records"):
            fig = plt.figure(figsize=(6.2 * 0.62, 4.0 * 0.62), dpi=150, facecolor=BG)
            ax = fig.add_axes([0, 0, 1, 1])
            ax.set_xlim(0, 6.2)
            ax.set_ylim(0, 4.0)
            ax.axis("off")
            draw_card(ax, 0, 0, 6.2, 4.0, r, "stock")
            (OUT / "个股").mkdir(parents=True, exist_ok=True)
            fig.savefig(OUT / "个股" / f"{r['代码']}.png", facecolor=BG)
            plt.close(fig)
        made.append(f"个股趋势卡 {len(t)} 只")
    print("图片卡：" + ("、".join(made) if made else "没有数据"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
