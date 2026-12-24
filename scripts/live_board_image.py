"""两张表格图（版式和名称按用户 2026-12-23 的样图）：Big Dark Pool Trades、Big Option Trades。每只股票一行。"""
from __future__ import annotations

import io

BG, LINE, FG, DIM, GREEN, RED, GREY, WHITE = "#060606", "#2b2b2b", "#f2f2f2", "#9a9a9a", "#4cc38a", "#e5484d", "#8b949e", "#e4dcf2"
ETFS = {"SPY", "QQQ", "IWM", "DIA", "SMH", "SOXX", "BIL", "SGOV", "GLD", "IVE"}
INDEXES = {"SPX", "NDX"}
X = [0, 2.3, 4.9, 6.6, 9.5, 11.8, 13.9, 15.4]  # 列边界
XO = [0, 2.2, 4.6, 6.6, 9.1, 13.3, 18.0, 19.6]


def usd(v: float) -> str:
    return "$0" if not v else f"${v / 1e9:.1f}B" if v >= 1e9 else f"${v / 1e6:.1f}M"


def _canvas(title: str, heads: list[str], n: int, cols: list[float], note: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Zen Hei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(max(13.5, 0.785 * cols[-1]), 0.46 * (n + 4.6)), facecolor=BG)
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(-0.4, cols[-1] + 0.4)
    ax.set_ylim(n + 2.5, -2.1)
    ax.axis("off")
    ax.text(cols[-1] / 2, -1.2, title, color=FG, fontsize=19, ha="center", va="center", weight="bold")
    ax.plot([0, cols[-1], cols[-1], 0, 0], [-0.5, -0.5, n + 0.5, n + 0.5, -0.5], color=LINE, lw=1.2)
    for x in cols[1:-1]:
        ax.plot([x, x], [-0.5, n + 0.5], color=LINE, lw=1)
    for x, h in zip(cols, heads, strict=False):
        ax.text(x + 0.15, 0, h, color=FG, fontsize=12.5, va="center", weight="bold")
    for i in range(1, n + 1):
        ax.plot([0, cols[-1]], [i - 0.5] * 2, color=LINE, lw=1)
    ax.text(0, n + 1.4, note, color=DIM, fontsize=10.5, va="center")
    return fig, ax


def _dots(ax, x: float, y: float, items) -> None:
    x += 0.25
    for v, c in items:
        if v:
            ax.plot([x], [y], "o", color=c, ms=9)
            ax.text(x + 0.17, y, str(v), color=FG, fontsize=13, va="center")
            x += 0.5 + 0.17 * len(str(v))
    if not any(v for v, _ in items):
        ax.text(x - 0.1, y, "—", color=DIM, fontsize=13, va="center")


def _texts(ax, y: float, dot: str, name: str, cells) -> None:
    ax.plot([0.25], [y], "o", color=dot, ms=10)
    for x, t in [(0.47, name), *cells]:
        ax.text(x, y, t.replace("$", r"\$"), color=FG, fontsize=13, va="center")


def _png(fig) -> bytes:
    import matplotlib.pyplot as plt

    out = io.BytesIO()
    fig.savefig(out, dpi=110, facecolor=BG)
    plt.close(fig)
    return out.getvalue()


def _name(t: str) -> str:
    return t + ("（指数）" if t in INDEXES else "（ETF）" if t in ETFS else "")


def draw(rows: list[dict], day: str, end: str, failed: list[str] = ()) -> bytes:
    note = ("数据：Alpaca SIP 实时场外成交，开盘至今，单笔 ≥500 万美元（含暗池和券商内部撮合）。🟢买 🔴卖 按 Lee-Ready 推断，灰=事先定价的配对单，不分买卖。不构成投资建议。"
            .replace("🟢", "绿=").replace("🔴", "红=") + (f"\n未读到：{'、'.join(failed)}" if failed else ""))
    fig, ax = _canvas(f"Big Dark Pool Trades · {day} {end}", ["代码", "笔数", "总额", "买 / 卖", r"超大单（≥\$50M）", r"大单（\$5M–50M）", "最后一笔"],
                      max(1, len(rows)), X, note)
    for i, r in enumerate(rows, 1):
        _texts(ax, i, {"买": GREEN, "卖": RED}.get(r["ref_lean"], GREY), _name(r["ticker"]),
               [(X[1] + 0.15, f"{r['trades']} · 买{r['ref_buy_trades']}/卖{r['ref_sell_trades']}"), (X[2] + 0.15, usd(r["notional"])),
                (X[3] + 0.15, f"{usd(r['ref_buy_notional'])} / {usd(r['ref_sell_notional'])}"), (X[6] + 0.15, r["latest"])])
        _dots(ax, X[4], i, [(r["ref_ultra_buy"], GREEN), (r["ref_ultra_sell"], RED), (r.get("ref_ultra_priced", 0), GREY)])
        _dots(ax, X[5], i, [(r["ref_big_buy"], GREEN), (r["ref_big_sell"], RED), (r.get("ref_big_priced", 0), GREY)])
    if not rows:
        ax.text(X[-1] / 2, 1, "没有单笔 ≥500 万美元的场外成交", color=DIM, fontsize=13, ha="center", va="center")
    return _png(fig)


def _marks(ax, x: float, y: float, r: dict, k: str) -> None:
    """绿 / 红 / 白圆点，没录到报价的是红色 ❓（按用户样图）。"""
    known = [(r[f"bull_{k}"], GREEN), (r[f"bear_{k}"], RED), (r[f"mid_{k}"], WHITE), (r.get(f"combo_{k}", 0), GREY)]
    if any(v for v, _ in known) or not r[f"unk_{k}"]:
        _dots(ax, x, y, known)
    x += 0.25 + sum(0.5 + 0.17 * len(str(v)) for v, _ in known if v)
    if r[f"unk_{k}"]:
        ax.text(x, y, "?", color=RED, fontsize=16, weight="bold", ha="center", va="center")
        ax.text(x + 0.17, y, str(r[f"unk_{k}"]), color=FG, fontsize=13, va="center")


def draw_options(rows: list[dict], day: str, end: str, failed: list[str] = ()) -> bytes:
    note = ("数据：Alpaca OPRA 实时期权成交，开盘至今，单笔 ≥100 万美元（SPX、NDX ≥200 万），不含价内超过 5% 的。绿=看多（主动买看涨 / 卖看跌），红=看空（主动买看跌 / 卖看涨），\n"
            "白=成交在买卖价中间，?=没录到当时报价。灰=组合单（价差、箱式等），不分多空。方向只看单腿，是推断，也可能是对冲。不构成投资建议。"
            + (f" 未读到：{'、'.join(failed)}" if failed else ""))
    fig, ax = _canvas(f"Big Option Trades · {day} {end}", ["Symbol", "Trades", "Total premium", "Bull / Bear premium", r"Ultra BigTrades (≥\$10M)", "Big Trades", "Latest"],
                      max(1, len(rows)), XO, note)
    for i, r in enumerate(rows, 1):
        up, down = r["bull_premium"], r["bear_premium"]
        name = r["ticker"] + (" (INDEX)" if r["ticker"] in INDEXES else " (ETF)" if r["ticker"] in ETFS else "")
        _texts(ax, i, GREEN if up > down else RED if down > up else GREY, name,
               [(XO[1] + 0.15, f"{r['trades']} · C{r['calls']}/P{r['puts']}"), (XO[2] + 0.15, usd(r["premium"])),
                (XO[3] + 0.15, f"{usd(up)} / {usd(down)}" if up or down or not r["unk_premium"] else "?"), (XO[6] + 0.15, r["latest"])])
        _marks(ax, XO[4], i, r, "ultra")
        _marks(ax, XO[5], i, r, "big")
    if not rows:
        ax.text(XO[-1] / 2, 1, "没有单笔 ≥100 万美元的期权成交", color=DIM, fontsize=13, ha="center", va="center")
    return _png(fig)
