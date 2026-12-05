"""Fill the F5d market-total Put/Call input from dated official Cboe daily summaries."""
import argparse
import importlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
from threading import Lock, local
from time import monotonic, sleep

import pandas as pd
import requests

URL = "https://www.cboe.com/markets/us/options/market-statistics/daily"
FIRST = "2019-10-07"
DATE = re.compile(r'"selectedDate"\s*:\s*"(\d{4}-\d{2}-\d{2})"')
RATIO = re.compile(r"TOTAL PUT/CALL RATIO\s*</td>\s*<td[^>]*>\s*(\d+(?:\.\d+)?)\s*</td>")
LIMIT = Lock()
SESSION = local()
next_request = 0.0


def dated_ratio(text, day):
    matches = set(DATE.findall(text.replace(r'\"', '"')))
    match = RATIO.search(text)
    if matches != {day} or match is None:
        return None
    value = float(match.group(1))
    return value if value > 0 else None


def fetch(day):
    global next_request
    if not hasattr(SESSION, "client"):
        SESSION.client = requests.Session()
    for attempt in range(3):
        with LIMIT:
            sleep(max(0.0, next_request - monotonic()))
            next_request = monotonic() + .55
        try:
            response = SESSION.client.get(URL, params={"dt": day}, timeout=(8, 28))
            if response.status_code == 200:
                return day, dated_ratio(response.text, day)
            if response.status_code not in {429, 500, 502, 503, 504}:
                return day, None
        except requests.RequestException:
            pass
        sleep(3 * (attempt + 1))
    return day, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("calendar", type=Path, help="CSV with Alpaca SPY sessions in first column")
    parser.add_argument("output", type=Path)
    parser.add_argument("--market-history", type=Path)
    parser.add_argument("--window-market-history", type=Path,
                        help="Fetch only the trailing windows of all frozen panic events")
    parser.add_argument("--replace-f5-section", type=Path)
    args = parser.parse_args()
    if bool(args.market_history) != bool(args.replace_f5_section):
        parser.error("Both --market-history and --replace-f5-section are required to evaluate F5d")
    if args.market_history:
        evaluate(args.calendar, args.output, args.market_history, args.replace_f5_section)
        return
    days = pd.to_datetime(pd.read_csv(args.calendar).iloc[:, 0]).dt.strftime("%Y-%m-%d")
    selected = sorted({day for day in days if day >= FIRST})
    if args.window_market_history:
        runner = importlib.import_module("52_fear_greed_study")
        market = pd.read_csv(args.window_market_history, index_col=0, parse_dates=True).research_score
        selected = sorted(set(selected) & event_windows(market, runner.study))
    if not selected:
        raise SystemExit("No eligible Cboe dates")
    path = args.output
    prior = dict(pd.read_csv(path).itertuples(index=False, name=None)) if path.exists() else {}
    missing = [day for day in selected if day not in prior]
    path.parent.mkdir(parents=True, exist_ok=True)

    def checkpoint():
        frame = pd.Series(prior, name="总P/C", dtype=float).sort_index().rename_axis("日期")
        temporary = path.with_suffix(".tmp")
        frame.to_csv(temporary)
        temporary.replace(path)

    with ThreadPoolExecutor(max_workers=6) as pool:
        for position, (day, value) in enumerate(pool.map(fetch, missing), 1):
            if value is not None:
                prior[day] = value
            if position % 50 == 0:
                checkpoint()
                print(f"Cboe {position}/{len(missing)} fetched, {len(prior)} validated", flush=True)
    checkpoint()
    covered = len(set(prior) & set(selected))
    print(f"Cboe {covered}/{len(selected)} selected dates validated through {selected[-1]}.", flush=True)


def event_windows(market, study):
    event = study.spaced(study.turn(market))
    dates = set()
    for i, date in enumerate(market.index):
        if event.loc[date]:
            dates.update(market.index[max(0, i - 254):i].strftime("%Y-%m-%d"))
    return dates


def evaluate(spy_path, ratio_path, market_path, report):
    runner = importlib.import_module("52_fear_greed_study")
    study = runner.study
    market = pd.read_csv(market_path, index_col=0, parse_dates=True).research_score
    spy = pd.read_csv(spy_path, index_col=0, parse_dates=True).reindex(market.index)
    if spy[["Open", "Close"]].isna().any().any():
        raise ValueError("The Alpaca SPY history must cover every F0 session")
    delta = market - market.rolling(5, min_periods=5).min()
    if (market.sub(25).abs().le(.00001) | delta.sub(5).abs().le(.00001)).any():
        raise ValueError("Market archive rounding can affect a frozen threshold")
    observed = pd.read_csv(ratio_path, index_col=0, parse_dates=True)["总P/C"]
    observed = observed.loc[spy.index[0]:spy.index[-1]]
    if observed.count() < 126:
        raise ValueError("Insufficient official Cboe observations after backfill")
    confirm = runner.cboe_confirm(observed, spy.index)
    panic = study.spaced(study.turn(market))
    lines = runner.confirmation_lines("F5d-Cboe", confirm, panic, spy.Open, spy.Close)
    required = sorted(d for d in event_windows(market, study) if d >= FIRST)
    present = len(set(observed.dropna().index.strftime("%Y-%m-%d")) & set(required))
    coverage = (f"- 恐慌消退事件所需的 {len(required):,} 个官网可查日期中，"
                f"{present:,} 日核验通过（{required[0]} 至 {required[-1]}）。"
                f"SPY 使用 Alpaca SIP 日线。[Cboe 官方日度统计]({URL})")
    lines[2:2] = [coverage, ""]
    source = report.read_text(encoding="utf-8")
    begin = source.index("## F5d-Cboe\n")
    end = source.index("## F5e-顶背离\n", begin)
    report.write_text(source[:begin] + "\n".join(lines) + "\n" + source[end:], encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
