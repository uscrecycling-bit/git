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
    heads = [("代码", 0.0), ("笔数", 1.3), ("总额", 2.1), ("买", 3.4), ("卖", 4.6), ("方向未知", 5.8),
             ("超大单 ≥5千万\n买 / 卖 / 未知", 7.2), ("大单 500万–5千万\n买 / 卖 / 未知", 9.0),
             ("收盘后 10 分钟", 11.0), ("最后一笔", 13.1)]
    n = len(d)
    fig, ax = plt.subplots(figsize=(14.5, 2.4 + 0.42 * n), facecolor="#0d1117")
    ax.set_facecolor("#0d1117")
    ax.set_xlim(-0.4, 14.3)
    ax.set_ylim(n + 1.7, -1.9)
    ax.axis("off")
    ax.text(6.95, -1.35, f"场外大单（含暗池）· {day} · 单笔 ≥ 500 万美元", color=FG, fontsize=17, ha="center", weight="bold")
    for h, x in heads:
        ax.text(x, -0.1, h, color=GREY, fontsize=10.5, va="center")
    for i, r in enumerate(d.itertuples(), 1):
        ax.axhline(i - 0.5, color="#21262d", lw=0.8)
        c = {"偏买": GREEN, "偏卖": RED}.get(r.lean, GREY)
        ax.plot([-0.2], [i], "o", color=c, ms=8)
        after = f"{r.after_trades} 笔 {money(r.after_notional)}" if r.after_trades else "—"
        for x, t, col in [(0, r.ticker, FG), (1.3, str(r.trades), FG), (2.1, money(r.notional), FG),
                          (3.4, money(r.buy_notional), GREEN), (4.6, money(r.sell_notional), RED),
                          (5.8, money(r.unknown_notional), GREY),
                          (11.0, after, FG), (13.1, r.latest or "—", FG)]:
            ax.text(x, i, t, color=col, fontsize=11.5, va="center")
        for x0, k in ((7.2, "ultra"), (9.0, "big")):
            for j, (s, col) in enumerate((("buy", GREEN), ("sell", RED), ("unknown", GREY))):
                ax.text(x0 + 0.5 * j, i, str(getattr(r, f"{k}_{s}")), color=col, fontsize=11.5, va="center")
    note = ("买 / 卖按成交前 1 秒内的买卖报价推断；价差中间、特殊条件和收盘后成交不分方向。圆点：灰 = 能分方向的不到一半。\n"
            "数据：Alpaca SIP，场外代码 D（含暗池与券商内部撮合）。观察用，不构成投资建议。"
            + (f" 未取到：{'、'.join(failed)}" if failed else ""))
    ax.text(-0.3, n + 1.15, note, color=GREY, fontsize=9.5, va="center")
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def main(argv: list[str]) -> int:
    day = argv.pop(0) if argv and re.fullmatch(r"\d{4}-\d{2}-\d{2}", argv[0]) else None
    if argv and argv[0].upper() == "TRACK1":
        # 轨一复刻模式：tickers 输入以 TRACK1 开头时转 scripts/darkpool_track1.py
        # （中间价规则，16:06 截止对齐原图快照；观察 0 票）
        import subprocess
        cmd = [sys.executable, str(ROOT / "scripts" / "darkpool_track1.py")]
        if day:
            cmd.append(day)
        cmd += ["--cutoff", "16:06"] + [a.upper() for a in argv[1:]]
        return subprocess.call(cmd)
    tickers = [a.upper() for a in argv] or [
        s for s in (ln.split("#")[0].strip().upper() for ln in (ROOT / "focus.txt").read_text(encoding="utf-8").splitlines()) if s]
    now = pd.Timestamp.now(tz=ad.NY)
    start = pd.Timestamp(day) if day else now - pd.Timedelta(days=10)
    # 收盘后 10 分钟的成交也要过了免费档延迟才算完整
    done = ss.completed_sessions(ss.session_schedule(start, now), pd.Timestamp(ad._default_end()) - db.AFTER_CLOSE)
    target = pd.Timestamp(day) if day else max(done, default=None)
    if target not in done:
        print("目标日期不是已完成的交易日，或收盘后数据还没过 15 分钟延迟")
        return 1
    rows, failed = [], []
    for t in dict.fromkeys(tickers):
        try:
            rows.append(db.build(t, target, done[target]))
            print(t, rows[-1]["trades"], "笔", money(rows[-1]["notional"]), "可分方向", rows[-1]["classified_fraction"], flush=True)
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
