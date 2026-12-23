"""暗池大单看板轨一复刻：验证与外部图（2026-12-22 16:21 版）是否一致。

规则（用户 2026-12-22 提供的方法轨一）：
- Alpaca SIP 逐笔，exchange == "D"（FINRA TRF 场外，含暗池），09:30–16:30 ET
- 单笔 >= $5M；$5M–$50M BigTrades，>= $50M Ultra BigTrades
- 方向：成交价 vs 成交前 1 秒内最近 NBBO 中间价，高判买、低判卖；
  正好中间价按 tick test（与上一笔场外大单价比）归类
- 不排除特殊条件码（与轨二保守口径的区别，复刻原图用）
输出 reports/darkpool_track1/<日期>.csv 和 .png。观察用，0 票，不进模型。
用法：python scripts/darkpool_track1.py [日期] [--cutoff=HH:MM] [代码 ...]
验证 2026-12-22 16:21 原图时必须加 --cutoff=16:06：原图是延迟约 15 分钟的
快照（最新成交 16:05:53），跑到 16:30 会多算 16:06–16:30 的大单，必然对不上。
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quant_lab import alpaca_data as ad  # noqa: E402
from quant_lab import sip_sessions as ss  # noqa: E402
from quant_lab.darkpool_board import prior_quote  # noqa: E402

BIG, ULTRA = 5_000_000, 50_000_000
OUT = ROOT / "reports" / "darkpool_board"
GREEN, RED, GREY, FG = "#3ddc84", "#ff5a5f", "#8b949e", "#e6edf3"


def money(v: float) -> str:
    return f"${v / 1e9:.1f}B" if v >= 1e9 else f"${v / 1e6:.1f}M"


VOID = {"canceled", "cancelled", "incorrect"}


def build(symbol: str, bounds, cutoff: str | None = None) -> dict:
    open_t, close_t = bounds
    end = close_t + pd.Timedelta(minutes=30)  # 轨一时间窗 09:30–16:30
    if cutoff:  # 与某张盘中快照对账时截到快照的数据截止时刻
        hh, mm = (int(x) for x in cutoff.split(":"))
        end = min(end, close_t.normalize() + pd.Timedelta(hours=hh, minutes=mm))
    params = {"start": ad._iso(open_t), "end": ad._iso(end), "limit": 10000, "feed": "sip"}
    prints = []
    for page in ad._paged(f"{ad.BASE}/{symbol}/trades", params, "trades"):
        for r in page:
            if r.get("x") != ad.OFF_EXCHANGE or r.get("u") in VOID or r["p"] * r["s"] < BIG:
                continue
            prints.append({"time": pd.Timestamp(r["t"]).tz_convert(ad.NY),
                           "price": float(r["p"]), "notional": float(r["p"] * r["s"])})
    prints.sort(key=lambda p: p["time"])
    prev_price, last_side = None, "buy"
    for p in prints:
        q = prior_quote(symbol, p["time"])
        bid, ask = (q or {}).get("bp") or 0, (q or {}).get("ap") or 0
        if 0 < bid < ask:
            mid = (bid + ask) / 2
            if p["price"] > mid:
                side = "buy"
            elif p["price"] < mid:
                side = "sell"
            elif prev_price is not None and p["price"] != prev_price:
                side = "buy" if p["price"] > prev_price else "sell"
            else:
                side = last_side
        elif prev_price is not None and p["price"] != prev_price:
            side = "buy" if p["price"] > prev_price else "sell"
        else:
            side = last_side
        p["side"] = side
        prev_price, last_side = p["price"], side
    buys = [p for p in prints if p["side"] == "buy"]
    sells = [p for p in prints if p["side"] == "sell"]
    row = {"ticker": symbol, "trades": len(prints), "buy_n": len(buys), "sell_n": len(sells),
           "notional": sum(p["notional"] for p in prints),
           "buy_notional": sum(p["notional"] for p in buys),
           "sell_notional": sum(p["notional"] for p in sells),
           "ultra_buy": sum(p["notional"] >= ULTRA for p in buys),
           "ultra_sell": sum(p["notional"] >= ULTRA for p in sells),
           "big_buy": sum(p["notional"] < ULTRA for p in buys),
           "big_sell": sum(p["notional"] < ULTRA for p in sells),
           "latest": max(p["time"] for p in prints).strftime("%H:%M:%S") if prints else ""}
    return row


def draw(d: pd.DataFrame, day: str, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "DejaVu Sans"]
    heads = [("Symbol", 0.0), ("Trades", 1.6), ("Total notional", 3.2), ("Buy / Sell", 5.0),
             ("Ultra BigTrades (≥$50M)", 7.6), ("BigTrades", 10.2), ("Latest", 12.2)]
    n = len(d)
    fig, ax = plt.subplots(figsize=(14.5, 2.4 + 0.42 * n), facecolor="#000000")
    ax.set_facecolor("#000000")
    ax.set_xlim(-0.4, 13.6)
    ax.set_ylim(n + 1.7, -1.9)
    ax.axis("off")
    ax.text(6.6, -1.35, f"Dark Pool Trades · {day} · Track1 复刻（中间价规则）",
            color=FG, fontsize=16, ha="center", weight="bold")
    for h, x in heads:
        ax.text(x, -0.1, h, color=GREY, fontsize=10.5, va="center")
    for i, r in enumerate(d.itertuples(), 1):
        ax.axhline(i - 0.5, color="#21262d", lw=0.8)
        c = GREEN if r.buy_notional >= r.sell_notional else RED
        ax.plot([-0.2], [i], "o", color=c, ms=8)
        for x, t in [(0, r.ticker), (1.6, f"{r.trades} · B{r.buy_n}/S{r.sell_n}"),
                     (3.2, money(r.notional)),
                     (5.0, f"{money(r.buy_notional)} / {money(r.sell_notional)}"),
                     (12.2, r.latest or "—")]:
            ax.text(x, i, t, color=FG, fontsize=11.5, va="center")
        for x0, b, s in ((7.6, r.ultra_buy, r.ultra_sell), (10.2, r.big_buy, r.big_sell)):
            if b:
                ax.plot([x0], [i], "o", color=GREEN, ms=8)
                ax.text(x0 + 0.22, i, str(b), color=FG, fontsize=11.5, va="center")
            if s:
                ax.plot([x0 + 0.85], [i], "o", color=RED, ms=8)
                ax.text(x0 + 1.07, i, str(s), color=FG, fontsize=11.5, va="center")
            if not b and not s:
                ax.text(x0, i, "—", color=GREY, fontsize=11.5, va="center")
    ax.text(-0.3, n + 1.15, "轨一复刻：中间价规则+tick test，不排除特殊条件码；方向为推断，观察用 0 票。数据 Alpaca SIP 代码 D。",
            color=GREY, fontsize=9.5, va="center")
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="#000000")
    plt.close(fig)


def main(argv: list[str]) -> int:
    day = argv.pop(0) if argv and re.fullmatch(r"\d{4}-\d{2}-\d{2}", argv[0]) else None
    cutoff = None
    rest = []
    for a in argv:
        if a.startswith("--cutoff="):
            cutoff = a.split("=", 1)[1]
            if not re.fullmatch(r"\d{2}:\d{2}", cutoff):
                print("cutoff 格式应为 HH:MM")
                return 1
        else:
            rest.append(a)
    tickers = [a.upper() for a in rest]
    now = pd.Timestamp.now(tz=ad.NY)
    start = pd.Timestamp(day) if day else now - pd.Timedelta(days=10)
    done = ss.completed_sessions(ss.session_schedule(start, now),
                                 pd.Timestamp(ad._default_end()) - pd.Timedelta(minutes=30))
    target = pd.Timestamp(day) if day else max(done, default=None)
    if target not in done:
        print("目标日期不是已完成交易日或数据未过延迟")
        return 1
    rows = []
    for t in dict.fromkeys(tickers):
        try:
            rows.append(build(t, done[target], cutoff))
            print(t, rows[-1]["trades"], "笔", money(rows[-1]["notional"]),
                  f"B{rows[-1]['buy_n']}/S{rows[-1]['sell_n']}", flush=True)
        except Exception as exc:
            print(f"{t}: 失败 {ss.fetch_error(exc)}", flush=True)
    if not rows:
        return 1
    d = pd.DataFrame(rows).sort_values(["trades", "notional"], ascending=False)
    OUT.mkdir(parents=True, exist_ok=True)
    name = str(target.date())
    d.to_csv(OUT / f"track1-{name}.csv", index=False)
    draw(d, name, OUT / f"track1-{name}.png")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
