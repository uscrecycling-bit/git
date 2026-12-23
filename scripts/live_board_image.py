"""暗池大单表格图（版式按用户 2026-12-23 给的样图）：每只股票一行，笔数、总额、买 / 卖、超大单、大单、最后一笔。"""
from __future__ import annotations

import io

BG, LINE, FG, DIM, GREEN, RED, GREY = "#060606", "#2b2b2b", "#f2f2f2", "#9a9a9a", "#4cc38a", "#e5484d", "#8b949e"
ETFS = {"SPY", "QQQ", "IWM", "DIA", "SMH", "SOXX", "BIL", "SGOV", "GLD", "IVE"}
X = [0, 2.3, 4.9, 6.6, 9.5, 11.8, 13.9, 15.4]  # 列边界


def usd(v: float) -> str:
    return f"${v / 1e9:.1f}B" if v >= 1e9 else f"${v / 1e6:.1f}M"


def draw(rows: list[dict], day: str, end: str, failed: list[str] = ()) -> bytes:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Zen Hei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    n = max(1, len(rows))
    fig, ax = plt.subplots(figsize=(13.5, 0.46 * (n + 4.6)), facecolor=BG)
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(-0.4, X[-1] + 0.4)
    ax.set_ylim(n + 2.5, -2.1)
    ax.axis("off")
    mid = X[-1] / 2
    ax.text(mid, -1.2, f"暗池大单 · {day} {end} ET · 开盘至今", color=FG, fontsize=19, ha="center", va="center", weight="bold")
    ax.plot([0, X[-1], X[-1], 0, 0], [-0.5, -0.5, n + 0.5, n + 0.5, -0.5], color=LINE, lw=1.2)
    for x in X[1:-1]:
        ax.plot([x, x], [-0.5, n + 0.5], color=LINE, lw=1)
    for x, h in zip(X, ["代码", "笔数", "总额", "买 / 卖", r"超大单（≥\$50M）", r"大单（\$5M–50M）", "最后一笔"], strict=False):
        ax.text(x + 0.15, 0, h, color=FG, fontsize=12.5, va="center", weight="bold")

    def pair(x, y, buy, sell):
        x += 0.25
        for v, c in ((buy, GREEN), (sell, RED)):
            if v:
                ax.plot([x], [y], "o", color=c, ms=9)
                ax.text(x + 0.17, y, str(v), color=FG, fontsize=13, va="center")
                x += 0.85
        if not buy and not sell:
            ax.text(x - 0.1, y, "—", color=DIM, fontsize=13, va="center")

    for i, r in enumerate(rows, 1):
        ax.plot([0, X[-1]], [i - 0.5] * 2, color=LINE, lw=1)
        ax.plot([0.25], [i], "o", color={"买": GREEN, "卖": RED}.get(r["ref_lean"], GREY), ms=10)
        name = r["ticker"] + ("（ETF）" if r["ticker"] in ETFS else "")
        for x, t in ((0.47, name), (X[1] + 0.15, f"{r['trades']} · 买{r['ref_buy_trades']}/卖{r['ref_sell_trades']}"),
                     (X[2] + 0.15, usd(r["notional"])), (X[3] + 0.15, f"{usd(r['ref_buy_notional'])} / {usd(r['ref_sell_notional'])}"),
                     (X[6] + 0.15, r["latest"])):
            ax.text(x, i, t.replace("$", r"\$"), color=FG, fontsize=13, va="center")
        pair(X[4], i, r["ref_ultra_buy"], r["ref_ultra_sell"])
        pair(X[5], i, r["ref_big_buy"], r["ref_big_sell"])
    if not rows:
        ax.text(mid, 1, "没有单笔 ≥500 万美元的场外成交", color=DIM, fontsize=13, ha="center", va="center")
    note = ("数据：Alpaca SIP 实时场外成交（含暗池和券商内部撮合）。红绿按 Lee-Ready 推断，圆点看买卖金额哪边多，只作参考。不构成投资建议。"
            + (f"\n未读到：{'、'.join(failed)}" if failed else ""))
    ax.text(0, n + 1.4, note, color=DIM, fontsize=10.5, va="center")
    out = io.BytesIO()
    fig.savefig(out, dpi=110, facecolor=BG)
    plt.close(fig)
    return out.getvalue()
