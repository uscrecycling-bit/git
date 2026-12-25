"""场外大单看板：python scripts/darkpool_board.py [日期] [代码 ...]

日期留空 = 最近一个完整交易日；代码留空 = focus.txt + EXTRA。加 --skip-existing：当天已算过就跳过。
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
EXTRA = ["AMZN", "IWM", "AVGO", "PANW", "GLD", "IVE", "BIL", "SGOV", "IBIT", "INTC"]
GREEN, RED, GREY, FG = "#3ddc84", "#ff5a5f", "#8b949e", "#e6edf3"


def money(v: float) -> str:
    return "—" if not v else f"${v / 1e9:.2f}B" if v >= 1e9 else f"${v / 1e6:.1f}M"


def draw(d: pd.DataFrame, day: str, path: Path, failed: list[str]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Zen Hei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    heads = [("代码", 0.0), ("笔数  买 / 卖", 2.2), ("总额", 3.9), ("金额  买 / 卖", 5.2), ("买入占比", 7.9),
             ("超大单 ≥5千万\n买 / 卖", 9.2), ("大单 500万–5千万\n买 / 卖", 10.9), ("最后一笔", 12.7)]
    d = d[d["trades"] > 0]
    n = len(d)
    fig, ax = plt.subplots(figsize=(14, 2.4 + 0.42 * n), facecolor="#0d1117")
    ax.set_facecolor("#0d1117")
    ax.set_xlim(-0.4, 13.9)
    ax.set_ylim(n + 1.7, -1.9)
    ax.axis("off")
    ax.text(6.75, -1.35, f"暗池大单 · {day} · 单笔 ≥ 500 万美元", color=FG, fontsize=17, ha="center", weight="bold")
    for h, x in heads:
        ax.text(x, -0.1, h, color=GREY, fontsize=10.5, va="center")
    for i, r in enumerate(d.itertuples(), 1):
        ax.axhline(i - 0.5, color="#21262d", lw=0.8)
        ax.plot([-0.2], [i], "o", color={"买": GREEN, "卖": RED}.get(r.ref_lean, GREY), ms=9)
        share = "—" if pd.isna(r.ref_buy_share) else f"{r.ref_buy_share:.0%}"
        for x, t, col in [(0, "SPX（SPY 代表）" if r.ticker == "SPY" else r.ticker, FG), (2.2, r.ref_buy_trades, GREEN),
                          (2.9, r.ref_sell_trades, RED), (3.9, money(r.notional), FG), (5.2, money(r.ref_buy_notional), GREEN),
                          (6.5, money(r.ref_sell_notional), RED), (7.9, share, FG), (9.2, r.ref_ultra_buy, GREEN), (9.8, r.ref_ultra_sell, RED),
                          (10.9, r.ref_big_buy, GREEN), (11.5, r.ref_big_sell, RED), (12.7, r.latest, FG)]:
            ax.text(x, i, str(t), color=col, fontsize=11.5, va="center")
    note = ("判断方法：成交价高于成交前买卖中间价算买，低于算卖，正好在中间看上一笔涨跌；买的金额多为绿，卖的多为红。\n"
            "数据：Alpaca SIP 场外成交（含暗池与券商内部撮合），开盘至收盘后 30 分钟，已剔除作废成交。买卖为推断，不构成投资建议。"
            + (f" 未取到：{'、'.join(failed)}" if failed else ""))
    ax.text(-0.3, n + 1.15, note, color=GREY, fontsize=9.5, va="center")
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def main(argv: list[str]) -> int:
    skip = "--skip-existing" in argv
    argv = [a for a in argv if a != "--skip-existing"]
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
        s for s in (ln.split("#")[0].strip().upper() for ln in (ROOT / "focus.txt").read_text(encoding="utf-8").splitlines()) if s] + EXTRA
    now = pd.Timestamp.now(tz=ad.NY)
    start = (pd.Timestamp(day) if day else now) - pd.Timedelta(days=10)
    # 收盘后窗口内的成交也要过了免费档延迟才算完整
    done = ss.completed_sessions(ss.session_schedule(start, now), pd.Timestamp(ad._default_end()) - db.AFTER_CLOSE)
    target = pd.Timestamp(day) if day else max(done, default=None)
    if target not in done:
        print("目标日期不是已完成的交易日，或收盘后数据还没过 15 分钟延迟")
        return 1
    if skip and (OUT / f"{target.date()}.png").exists():
        print(target.date(), "已算过，跳过")
        return 0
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
            print(t, rows[-1]["trades"], "笔", money(rows[-1]["notional"]), "买", money(rows[-1]["ref_buy_notional"]), "卖", money(rows[-1]["ref_sell_notional"]), rows[-1]["ref_lean"], flush=True)
        except Exception as exc:  # 不打印 URL 或密钥
            failed.append(t)
            print(f"{t}: 失败 {ss.fetch_error(exc)}", flush=True)
    if not rows:
        return 1
    d = pd.DataFrame(rows)
    order = {"买": 0, "卖": 1}
    d = (d.assign(_first=d["ticker"].ne("SPY"), _lean=d["ref_lean"].map(order).fillna(2))
         .sort_values(["_first", "_lean", "ref_buy_share", "notional"], ascending=[True, True, False, False]).drop(columns=["_first", "_lean"]))
    OUT.mkdir(parents=True, exist_ok=True)
    name = str(target.date())
    d.to_csv(OUT / f"{name}.csv", index=False)
    draw(d, name, OUT / f"{name}.png", failed)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
