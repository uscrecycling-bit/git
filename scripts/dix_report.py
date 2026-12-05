"""Update the 6A MA DIX observation using FINRA's CNMS daily files."""
from __future__ import annotations

import importlib
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "examples")]
from quant_lab import alpaca_data as ad, dix, popular, sixa

DEST = ROOT / "data/dix"


def main():
    if not ad.has_keys():
        print("DIX 缺少 Alpaca SIP 授权")
        return
    now = pd.Timestamp.now(tz=ad.NY)
    start = now.normalize().tz_localize(None) - pd.Timedelta(days=470)
    rows = ad.market_calendar(str(start.date()), str(now.date()))
    cutoff = pd.Timestamp(ad._default_end())
    sessions = pd.DatetimeIndex([row["date"] for row in rows
                                if pd.Timestamp(f"{row['date']} {row['close']}", tz=ad.NY) <= cutoff])
    if sessions.empty:
        print("DIX 无完整交易日")
        return
    roster = importlib.import_module("18_honest_eval").load_members()
    if roster is None or roster.empty:
        print("DIX 无历史标普成分名单")
        return
    roster = roster.sort_index()
    archive = DEST / "history.csv"
    prior = pd.read_csv(archive, index_col=0, parse_dates=True) if archive.is_file() else pd.DataFrame()
    todo = sessions.difference(prior.index)
    # Date-only snapshots are used starting the next calendar day.
    wanted = {day: i for day, i in zip(todo, roster.index.searchsorted(todo, side="left") - 1) if i >= 0}
    collected = {}
    if wanted:
        symbols = sorted(set().union(*(roster["set"].iloc[i] for i in set(wanted.values()))))
        end = pd.Timestamp(max(wanted)) + pd.Timedelta(days=1)
        end = end.tz_localize("America/New_York") if end.tzinfo is None else end
        end = min(end, pd.Timestamp(ad._default_end()))  # 免费档不能请求最近 15 分钟
        bars = ad.bars([symbol.replace("-", ".") for symbol in symbols], min(wanted), end, adjustment="raw")
        nominal = pd.DataFrame({symbol.replace(".", "-"): f["Close"].set_axis(
            f.index.tz_localize(None).normalize()) for symbol, f in bars.items()})
        with ThreadPoolExecutor(max_workers=4) as pool:
            dates = list(wanted)
            for day, trades in zip(dates, pool.map(popular.finra_day, dates)):
                if day in nominal.index:
                    i = wanted[day]
                    result = dix.daily_ratio(trades, nominal.loc[day], roster["set"].iloc[i], roster.index[i])
                    if result is not None:
                        collected[day] = result
    series = pd.concat([prior, pd.DataFrame.from_dict(collected, orient="index")]).sort_index()
    if series.empty:
        print("DIX 无可用 FINRA 与 Alpaca 重叠样本")
        return
    DEST.mkdir(parents=True, exist_ok=True)
    tmp = archive.with_suffix(".tmp")
    series.to_csv(tmp, index_label="date")
    tmp.replace(archive)
    spy = ad.daily("SPY", str(series.index.min().date()))
    summary = dix.descriptive(series, spy, sessions[-1])
    summary["last_closed_session"] = sessions[-1]
    summary["latest_session_available"] = summary["as_of"] == sessions[-1]
    summary["roster_age_days"] = (pd.Timestamp(summary["as_of"]) - pd.Timestamp(summary["roster_as_of"])).days
    sixa.write_json(DEST / "latest.json", summary)
    print(f"DIX {summary['as_of']:%Y-%m-%d} | {summary['ratio']:.2%} | 已存 {len(series)} 日，新增 {len(collected)} 日")


if __name__ == "__main__":
    main()
