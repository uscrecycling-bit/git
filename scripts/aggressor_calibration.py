"""OF1：10 只股票最近 5 个交易日，对照涨跌规则和报价法。没有钥匙就留空。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quant_lab import alpaca_data as ad  # noqa: E402
from quant_lab.aggressor_calibration import SYMBOLS, day_row, render  # noqa: E402
from quant_lab.darkpool_direction import quotes  # noqa: E402

OUT = ROOT / "reports" / "eval" / "主动方向分类校准-2026-12.md"


def _sessions(today: str) -> list[dict]:
    start = str((ad.pd.Timestamp(today) - ad.pd.Timedelta(days=14)).date())
    rows = ad.market_calendar(start, today)
    done = []
    now = ad.pd.Timestamp.now(tz=ad.NY)
    for row in rows:
        close = ad.pd.Timestamp(f"{row['date']} {row['close']}", tz=ad.NY)
        if close <= now:
            done.append(row)
    return done[-5:]


def run() -> list[dict]:
    today = str(ad.pd.Timestamp.now(tz=ad.NY).date())
    sessions = _sessions(today)
    found = []
    for row in sessions:
        start = ad.pd.Timestamp(f"{row['date']} {row['open']}", tz=ad.NY)
        end = ad.pd.Timestamp(f"{row['date']} {row['close']}", tz=ad.NY)
        for symbol in SYMBOLS:
            try:
                tape = ad.trades(symbol, start, end)
                book = ad.classify(tape, bounds=(start, end)) if len(tape) else tape
                nbbo = quotes(symbol, start, end) if len(tape) else book
                found.append(day_row(symbol, row["date"], book, nbbo))
            except Exception as exc:  # noqa: BLE001
                found.append({
                    "代码": symbol, "日期": row["date"], "分类一致率": None, "日Delta差": None,
                    "大单净买差": None, "两边都分出": 0, "报价法覆盖率": None,
                    "错误": type(exc).__name__,
                })
                print(f"[OF1] {symbol} {row['date']} {type(exc).__name__}")
    return found


def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if not ad.has_keys():
        text = render([], "这次没有 Alpaca 钥匙，10 只 × 5 个交易日的逐笔和 NBBO 没有拉取。表留空，没有编造。")
    else:
        text = render(run(), "数据是 Alpaca SIP 逐笔和成交前的 NBBO。某一天失败则该格留空。")
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print(f"[OF1] {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
