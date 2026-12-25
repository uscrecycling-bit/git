"""两张表格图（版式和名称按用户 2026-12-23 的样图）：Big Dark Pool Trades、Big Option Trades。每只股票一行。"""
from __future__ import annotations

import io

BG, LINE, FG, DIM, GREEN, RED, GREY, WHITE = "#060606", "#2b2b2b", "#f2f2f2", "#9a9a9a", "#4fd896", "#f0465a", "#8b949e", "#e4dcf2"
ETFS = {"SPY", "QQQ", "IWM", "DIA", "SMH", "SOXX", "BIL", "SGOV", "GLD", "IVE", "IBIT"}
INDEXES = {"SPX", "NDX"}
TOP = 16  # 横版一屏放 16 只，其余写在底部一行
X = [0, 2.3, 4.6, 6.3, 9.1, 11.8, 14.0, 15.4]  # 列边界
XO = [0, 2.3, 4.6, 6.35, 8.9, 11.8, 15.0, 16.4]


def usd(v: float) -> str:
    return "$0" if not v else f"${v / 1e9:.1f}B" if v >= 1e9 else f"${v / 1e6:.1f}M"


def _ball(ax, x: float, y: float, color: str, size: float) -> None:
    """带高光的小圆球：从深到浅叠几层。"""
    from matplotlib.colors import to_rgb

    base = to_rgb(color)
    for i in range(12):
        k = i / 11
        tone = [min(1, c * (0.62 + 0.5 * k) + 0.22 * k * k) for c in base]
        ax.plot([x - 0.028 * k], [y - 0.05 * k], "o", color=tone, ms=size * (1 - 0.78 * k), mew=0, zorder=3 + i)


def _canvas(title: str, heads: list[str], n: int, cols: list[float], note: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    plt.rcParams["font.family"] = ["Inter", "Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Zen Hei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    low = max(n + 1.2 + 0.6 * len(note.splitlines()), 17)
    fig, ax = plt.subplots(figsize=(13.5, 0.38 * (low + 2.0)), facecolor=BG)
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(-0.4, cols[-1] + 0.4)
    ax.set_ylim(low, -2.0)
    ax.axis("off")
    ax.text(cols[-1] / 2, -1.2, title, color=FG, fontsize=19, ha="center", va="center", weight="bold")
    ax.add_patch(FancyBboxPatch((0, -0.5), cols[-1], n + 1, boxstyle="round,pad=0,rounding_size=0.14", fc="none", ec=LINE, lw=1.2, mutation_aspect=2))
    for x in cols[1:-1]:
        ax.plot([x, x], [-0.5, n + 0.5], color=LINE, lw=1)
    for x, h in zip(cols, heads, strict=False):
        ax.text(x + 0.15, 0, h, color=FG, fontsize=12.5, va="center", weight="bold")
    for i in range(1, n + 1):
        ax.plot([0, cols[-1]], [i - 0.5] * 2, color=LINE, lw=1)
    ax.text(0, n + 0.8, note, color=DIM, fontsize=9.5, va="top", linespacing=1.35)
    return fig, ax


def _dots(ax, x: float, y: float, items) -> None:
    x += 0.25
    for v, c in items:
        if v:
            _ball(ax, x, y, c, 11.5)
            ax.text(x + 0.14, y, str(v), color=FG, fontsize=13, va="center")
            x += 0.36 + 0.125 * len(str(v))
    if not any(v for v, _ in items):
        ax.text(x - 0.1, y, "—", color=DIM, fontsize=13, va="center")


def _texts(ax, y: float, dot: str, name: str, cells) -> None:
    _ball(ax, 0.25, y, dot, 11.5)
    for x, t in [(0.47, name), *cells]:
        ax.text(x, y, t.replace("$", r"\$"), color=FG, fontsize=13, va="center")


def _png(fig) -> bytes:
    import matplotlib.pyplot as plt

    out = io.BytesIO()
    fig.savefig(out, dpi=110, facecolor=BG)
    plt.close(fig)
    return out.getvalue()


def _name(t: str) -> str:
    return t + (" (INDEX)" if t in INDEXES else " (ETF)" if t in ETFS else "")


def _rest(rows: list[dict]) -> str:
    return "\n其余：" + "、".join(f"{r['ticker']} {r['trades']}笔" for r in rows[TOP:]) if len(rows) > TOP else ""


def draw(rows: list[dict], day: str, end: str, failed: list[str] = ()) -> bytes:
    note = ("数据：Alpaca SIP 实时场外成交，前一晚 21:00 到现在（夜盘、盘前、盘中、盘后一起算），单笔 ≥500 万美元（含暗池和券商内部撮合）。🟢买 🔴卖 按 Lee-Ready 推断，只作参考。不构成投资建议。"
            .replace("🟢", "绿=").replace("🔴", "红=") + _rest(rows) + (f"\n未读到：{'、'.join(failed)}" if failed else ""))
    fig, ax = _canvas(f"Dark Pool Trades · {day} {end}", ["Symbol", "Trades", "Total notional", "Buy / Sell", r"Ultra BigTrades (≥\$50M)", "BigTrades", "Latest"],
                      max(1, min(len(rows), TOP)), X, note)
    for i, r in enumerate(rows[:TOP], 1):
        _texts(ax, i, {"买": GREEN, "卖": RED}.get(r["ref_lean"], GREY), _name(r["ticker"]),
               [(X[1] + 0.15, f"{r['trades']} · B{r['ref_buy_trades']}/S{r['ref_sell_trades']}"), (X[2] + 0.15, usd(r["notional"])),
                (X[3] + 0.15, f"{usd(r['ref_buy_notional'])} / {usd(r['ref_sell_notional'])}"), (X[6] + 0.15, r["latest"])])
        _dots(ax, X[4], i, [(r["ref_ultra_buy"], GREEN), (r["ref_ultra_sell"], RED)])
        _dots(ax, X[5], i, [(r["ref_big_buy"], GREEN), (r["ref_big_sell"], RED)])
    if not rows:
        ax.text(X[-1] / 2, 1, "没有单笔 ≥500 万美元的场外成交", color=DIM, fontsize=13, ha="center", va="center")
    return _png(fig)


def _marks(ax, x: float, y: float, r: dict, k: str) -> None:
    """绿 / 红 / 白圆点，没录到报价的是红色 ❓（按用户样图）。"""
    known = [(r[f"bull_{k}"], GREEN), (r[f"bear_{k}"], RED), (r[f"mid_{k}"], WHITE)]
    if any(v for v, _ in known) or not r[f"unk_{k}"]:
        _dots(ax, x, y, known)
    x += 0.25 + sum(0.36 + 0.125 * len(str(v)) for v, _ in known if v)
    if r[f"unk_{k}"]:
        ax.text(x, y, "?", color=RED, fontsize=16, weight="bold", ha="center", va="center")
        ax.text(x + 0.14, y, str(r[f"unk_{k}"]), color=FG, fontsize=13, va="center")


def draw_options(rows: list[dict], day: str, end: str, failed: list[str] = ()) -> bytes:
    note = ("数据：Alpaca OPRA 实时期权成交，开盘至今，单笔 ≥100 万美元（SPX、NDX ≥200 万），不含价内超过 5% 的。绿=看多（主动买看涨 / 卖看跌），红=看空（主动买看跌 / 卖看涨），\n"
            "白=成交在买卖价中间，?=没录到当时报价。方向是推断；组合单按每一腿分别判断，也可能是对冲。不构成投资建议。"
            + _rest(rows) + (f" 未读到：{'、'.join(failed)}" if failed else ""))
    fig, ax = _canvas(f"Big Option Trades · {day} {end}", ["Symbol", "Trades", "Total premium", "Bull / Bear premium", r"Ultra BigTrades (≥\$10M)", "Big Trades", "Latest"],
                      max(1, min(len(rows), TOP)), XO, note)
    for i, r in enumerate(rows[:TOP], 1):
        up, down = r["bull_premium"], r["bear_premium"]
        _texts(ax, i, GREEN if up > down else RED if down > up else GREY, _name(r["ticker"]),
               [(XO[1] + 0.15, f"{r['trades']} · C{r['calls']}/P{r['puts']}"), (XO[2] + 0.15, usd(r["premium"])),
                (XO[3] + 0.15, f"{usd(up)} / {usd(down)}" if up or down or not r["unk_premium"] else "?"), (XO[6] + 0.15, r["latest"])])
        _marks(ax, XO[4], i, r, "ultra")
        _marks(ax, XO[5], i, r, "big")
    if not rows:
        ax.text(XO[-1] / 2, 1, "没有单笔 ≥100 万美元的期权成交", color=DIM, fontsize=13, ha="center", va="center")
    return _png(fig)
