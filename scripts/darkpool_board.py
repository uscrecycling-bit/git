"""场外大单看板：python scripts/darkpool_board.py [日期] [代码 ...]

日期留空 = 最近一个完整交易日；代码留空 = focus.txt。
输出 reports/darkpool_board/<日期>.csv 和 .png（只有派生汇总）。观察用，0 票。
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quant_lab import alpaca_data as ad  # noqa: E402
from quant_lab import darkpool_board as db  # noqa: E402
from quant_lab import sip_sessions as ss  # noqa: E402

OUT = ROOT / "reports" / "darkpool_board"
GREEN, RED, GREY, FG = "#3ddc84", "#ff5a5f", "#8b949e", "#e6edf3"


def money(v: float) -> str:
    return "—" if not v else f"${v / 1e9:.2f}B" if v >= 1e9 else f"${v / 1e6:.1f}M"


def draw(d: pd.DataFrame, day: str, path: Path, failed: list[str]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Zen Hei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    heads = [("代码", 0.0), ("笔数 / 总额", 1.2), ("已知单：买 / 卖", 3.1), ("未知单", 5.3), ("未知单成本", 6.6), ("收盘价", 7.95),
             ("距成本", 9.0), ("判断", 10.0), ("距全天均价", 10.9), ("收盘后大单（均价）", 12.3), ("昨收盘后大单\n今开 / 今收", 15.2)]
    n = len(d)
    fig, ax = plt.subplots(figsize=(17, 2.6 + 0.42 * n), facecolor="#0d1117")
    ax.set_facecolor("#0d1117")
    ax.set_xlim(-0.4, 17.0)
    ax.set_ylim(n + 2.1, -1.9)
    ax.axis("off")
    ax.text(8.3, -1.35, f"场外大单（含暗池）· {day} · 单笔 ≥ 500 万美元", color=FG, fontsize=17, ha="center", weight="bold")
    for h, x in heads:
        ax.text(x, -0.1, h, color=GREY, fontsize=10.5, va="center")
    tone = {"承接": GREEN, "站上": GREEN, "派发": RED, "跌破": RED}

    def num(v, f):
        return "—" if v is None or pd.isna(v) else format(v, f)

    for i, r in enumerate(d.itertuples(), 1):
        ax.axhline(i - 0.5, color="#21262d", lw=0.8)
        after = f"{r.after_trades} 笔 {money(r.after_notional)}（{num(r.after_cost, ',.2f')}）" if r.after_trades else "—"
        for x, t, col in [(0, r.ticker, FG), (1.2, f"{r.trades} / {money(r.notional)}", FG), (3.1, money(r.buy_notional), GREEN),
                          (4.15, money(r.sell_notional), RED), (5.3, money(r.unknown_notional), FG), (6.6, num(r.unknown_cost, ",.2f"), FG),
                          (7.95, num(r.close, ",.2f"), FG), (9.0, num(r.close_vs_cost, "+.2%"), tone.get(r.cost_view, GREY)),
                          (10.0, r.cost_view, tone.get(r.cost_view, GREY)), (10.9, num(r.close_vs_vwap, "+.2%"), GREY), (12.3, after, FG)]:
            ax.text(x, i, t, color=col, fontsize=11.5, va="center")
        if isinstance(r.open_vs_prev_after, str) and r.open_vs_prev_after:
            ax.text(15.2, i, r.open_vs_prev_after, color=tone.get(r.open_vs_prev_after, GREY), fontsize=11.5, va="center")
            ax.text(15.95, i, r.close_vs_prev_after, color=tone.get(r.close_vs_prev_after, GREY), fontsize=11.5, va="center")
        else:
            ax.text(15.2, i, "—", color=GREY, fontsize=11.5, va="center")
    void = [f"{r.ticker} {r.void_trades} 笔 {money(r.void_notional)}" for r in d.itertuples() if r.void_trades]
    note = ("已知单：和成交前报价比得出买 / 卖。未知单：不猜单笔方向；成本 = 组合单（7/V）和价差中间单的成交均价，收盘价高于成本 0.2% 以上记“承接”，低于记“派发”。\n"
            "承接 / 派发是观察标签，未经检验；要和“距全天均价”对照，两者差不多说明只是跟着大盘走。收盘后大单不定方向，看下一交易日。\n"
            + (f"已剔除作废成交：{'；'.join(void)}。" if void else "")
            + "数据：Alpaca SIP，场外代码 D（含暗池与券商内部撮合）。不构成投资建议。" + (f" 未取到：{'、'.join(failed)}" if failed else ""))
    ax.text(-0.3, n + 1.35, note, color=GREY, fontsize=9.5, va="center")
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def main(argv: list[str]) -> int:
    day = argv.pop(0) if argv and re.fullmatch(r"\d{4}-\d{2}-\d{2}", argv[0]) else None
    tickers = [a.upper() for a in argv] or [
        s for s in (ln.split("#")[0].strip().upper() for ln in (ROOT / "focus.txt").read_text(encoding="utf-8").splitlines()) if s]
    now = pd.Timestamp.now(tz=ad.NY)
    start = (pd.Timestamp(day) if day else now) - pd.Timedelta(days=10)
    # 收盘后窗口内的成交也要过了免费档延迟才算完整
    done = ss.completed_sessions(ss.session_schedule(start, now), pd.Timestamp(ad._default_end()) - db.AFTER_CLOSE)
    target = pd.Timestamp(day) if day else max(done, default=None)
    if target not in done:
        print("目标日期不是已完成的交易日，或收盘后数据还没过 15 分钟延迟")
        return 1
    earlier = [d for d in done if d < target]
    prev = OUT / f"{max(earlier).date()}.csv" if earlier else None
    prev_cost = {}
    if prev and prev.exists():
        old = pd.read_csv(prev)
        if "after_cost" in old:
            prev_cost = old.dropna(subset=["after_cost"]).set_index("ticker")["after_cost"].to_dict()
    rows, failed = [], []
    for t in dict.fromkeys(tickers):
        try:
            rows.append(db.build(t, target, done[target], prev_after_cost=prev_cost.get(t)))
            print(t, rows[-1]["trades"], "笔", money(rows[-1]["notional"]), "未知单", rows[-1]["cost_view"], rows[-1]["close_vs_cost"], flush=True)
        except Exception as exc:  # 不打印 URL 或密钥
            failed.append(t)
            print(f"{t}: 失败 {ss.fetch_error(exc)}", flush=True)
    if not rows:
        return 1
    d = pd.DataFrame(rows).sort_values(["trades", "notional"], ascending=False)
    OUT.mkdir(parents=True, exist_ok=True)
    name = str(target.date())
    d.to_csv(OUT / f"{name}.csv", index=False)
    draw(d, name, OUT / f"{name}.png", failed)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
