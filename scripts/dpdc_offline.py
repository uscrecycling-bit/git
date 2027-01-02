#!/usr/bin/env python3
"""DPDC V1.0 offline comparison. Research only. PRODUCTION_WEIGHT = 0.0.

Default run uses the synthetic fixture and writes a markdown report of aggregates.
Real SIP mode needs APCA_API_KEY_ID / APCA_API_SECRET_KEY, pulls a short window,
and still writes aggregates only. Raw ticks are not saved.

不构成投资建议。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

from quant_lab import alpaca_data as ad  # noqa: E402
from quant_lab.dpim_resolve import fetch_quotes_window, fetch_trades_window, to_ns  # noqa: E402
from research.dpdc.evaluate import evaluate, render_markdown  # noqa: E402
from research.dpdc.fixtures import synthetic_session  # noqa: E402
from research.dpdc.pipeline import WATCHLIST, classify_tape  # noqa: E402


def run_synthetic() -> tuple[dict, str]:
    tape = synthetic_session()
    got = classify_tape(tape["prints"], {tape["symbol"]: tape["quotes"]}, {tape["symbol"]: tape["trades"]})
    report = evaluate(got["rows"])
    bvc_bits = []
    for sym, bars in got["bvc"].items():
        known = [b for b in bars if b["status"] == "SHARE"]
        if not known:
            bvc_bits.append(f"{sym}: 区间不足，BVC 占比未知")
            continue
        buy = sum(b["buy_money"] or 0 for b in known)
        money = sum(b["money"] or 0 for b in known)
        share = "n/a" if money <= 0 else f"{100.0 * buy / money:.1f}%"
        bvc_bits.append(f"{sym}: 有占比的分钟 {len(known)}，这些分钟的买入金额占比 {share}（区间估计，不是单笔方向）")
    note = (
        "数据：合成夹具，不是交易所逐笔。没有独立真实方向标签。"
        f" 场内成交排除 {got['skipped_on_exchange']} 笔。权重 {got['weight']}。"
    )
    md = render_markdown(
        report,
        title="DPDC V1.0 对照报告（合成夹具，样本外）",
        data_note=note,
        bvc_note="；".join(bvc_bits) or "无 BVC 区间",
    )
    md += (
        "\n## 局限\n\n"
        "- 本报告是合成夹具，不是真实暗池成交。样本外大单在夹具里被放在买一，买卖偏差接近 −1，只说明夹具结构，不代表市场。\n"
        "- 没有独立真实方向，不能报告准确率，也不能判断是否达到 80%。\n"
        "- 本环境没有 Alpaca 钥匙，真实 SIP 未跑。有钥匙时：`python scripts/dpdc_offline.py --symbol SPY --start-ns ... --end-ns ...`，只写汇总。\n"
        "- 代码 D 含券商内部化，不是纯暗池。SPX 没有 SIP 股票逐笔。\n"
        "- FI 按 SIP 做了适配：等时报价不用；原文 tick 回退不做。BJZZ 在整分和中点上通常不给方向。\n"
        "- 观察，0 票，PRODUCTION_WEIGHT = 0.0。不构成投资建议。\n"
    )
    return report, md


def run_real(symbol: str, start_ns: int, end_ns: int) -> tuple[dict, str]:
    if not ad.has_keys():
        raise SystemExit("没有 APCA_API_KEY_ID / APCA_API_SECRET_KEY，真实 SIP 未拉取。")
    symbol = symbol.upper()
    if symbol not in WATCHLIST:
        raise SystemExit("代码不在 DPDC 观察名单内。")
    if symbol == "SPX":
        raise SystemExit("SPX 不是 SIP 股票逐笔，本次不拉取。")
    trades = fetch_trades_window(symbol, start_ns, end_ns)
    quotes = fetch_quotes_window(symbol, start_ns - 2_000_000_000, end_ns)
    prints = []
    tick_trades = []
    for tr in trades:
        ns = to_ns(tr.get("t"))
        prints.append({
            "symbol": symbol,
            "t": tr.get("t"),
            "ns": ns,
            "execution_ns": ns,
            "trade_time_basis": "unknown",
            "price": tr.get("p"),
            "size": tr.get("s"),
            "exchange": tr.get("x"),
            "conditions": tr.get("c") or [],
            "trade_id": tr.get("i"),
            "update": tr.get("u"),
        })
        tick_trades.append({"t": tr.get("t"), "p": tr.get("p"), "conditions": tr.get("c") or []})
    # Alpaca historical `t` is the tape timestamp. This runner does not claim it is
    # independently verified as the matching-engine execution time. Prints whose
    # conditions say late/out-of-sequence and whose basis stays unknown are refused
    # by process.execution_time only when basis is report. Here basis is unknown,
    # and delayed codes with no separate execution clock are refused below.
    for pr in prints:
        codes = pr.get("conditions") or []
        if any(c in ("Z", "L", "U") for c in codes):
            pr["trade_time_basis"] = "report"
            pr["report_only"] = True
            pr["execution_ns"] = None
    got = classify_tape(prints, {symbol: quotes}, {symbol: tick_trades})
    report = evaluate(got["rows"])
    note = (
        f"数据：Alpaca SIP 历史成交与报价，{symbol}，窗口长度受免费档限制，只保留汇总。"
        " 原始逐笔不写入报告。迟报条件且无法另证成交时刻的，记 UNKNOWN。"
        " 没有独立真实方向标签，准确率不报告。"
    )
    md = render_markdown(
        report,
        title=f"DPDC V1.0 对照报告（{symbol} 真实 SIP 汇总）",
        data_note=note,
        bvc_note="BVC 只估计分钟买卖金额占比，不给单笔方向。",
    )
    # Drop in-memory ticks before returning.
    trades.clear()
    quotes.clear()
    prints.clear()
    return report, md


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="DPDC V1.0 offline research comparison")
    p.add_argument("--synthetic", action="store_true", help="run the synthetic fixture")
    p.add_argument("--symbol", default="")
    p.add_argument("--start-ns", type=int, default=0)
    p.add_argument("--end-ns", type=int, default=0)
    p.add_argument("--out", default="")
    args = p.parse_args(argv)
    if args.symbol:
        if not args.start_ns or not args.end_ns or args.end_ns <= args.start_ns:
            raise SystemExit("真实数据需要 --start-ns 和 --end-ns")
        _, md = run_real(args.symbol, args.start_ns, args.end_ns)
    else:
        _, md = run_synthetic()
    if args.out:
        Path(args.out).write_text(md, encoding="utf-8")
    else:
        sys.stdout.write(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
