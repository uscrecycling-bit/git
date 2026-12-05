"""Generate full reports for the watchlist after a completed NYSE session."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import full_report
from quant_lab import alpaca_data, notify, scanners, sip_sessions


def run(session, *, targets=None, push=False):
    if not alpaca_data.has_keys():
        raise RuntimeError("需要 Alpaca SIP 凭据")
    date = pd.Timestamp(session).normalize()
    complete = sip_sessions.completed_sessions(sip_sessions.session_schedule(date, date))
    if date not in complete:
        print(f"{date.date()} 没有已完成的常规交易时段。")
        return 0
    tickers = targets or scanners.read_watchlist(ROOT / "watchlist.txt")
    tickers = list(dict.fromkeys(t.upper().replace(".", "-") for t in tickers))
    if not tickers:
        raise RuntimeError("关注名单为空")
    messages, failed = full_report.main(tickers, daily_session=date)
    if push:
        for _, message in messages:
            try:
                notify.send_discord(message, dry_run=False)
            except RuntimeError:
                print("Discord 未配置，报告已保留。")
                break
    print(f"DAILY_REPORTS {len(tickers) - len(failed)}/{len(tickers)} significant={len(messages)}")
    if failed:
        print("缺少当天行情：" + "、".join(failed))
    return int(bool(failed))


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", default=str(pd.Timestamp.now(tz=alpaca_data.NY).date()))
    parser.add_argument("--tickers", nargs="+", help="手动验收用。留空使用完整关注名单。")
    parser.add_argument("--push", action="store_true")
    opts = parser.parse_args()
    return run(opts.session, targets=opts.tickers, push=opts.push)


if __name__ == "__main__":
    raise SystemExit(cli())

