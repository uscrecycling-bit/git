"""Calibrate full-report combinations on Alpaca SIP and dated S&P 500 membership."""
from __future__ import annotations

import importlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from full_report import pattern_score, patterns
from quant_lab import alpaca_data, fear_greed, pro_model, report_evidence, scanners
from quant_lab import full_report_calibration as cal
from quant_lab.backtest_utils import newey_west_t

FIELDS = ("Open", "High", "Low", "Close", "Volume")
OUT = ROOT / "data" / "full_report_calibration.json"
JOINT_COLUMNS = ["tech", "money", "mood", "market"]
PILLARS = {"技术面": "tech", "资金面": "money", "情绪面": "mood", "期权面": "option", "基本面": "fundamental"}



def history_for_symbol(symbol, data, session_index, eligible, spy):
    trend = cal.trend_score(data["Close"])
    dates = data.index.intersection(eligible)
    positions = data.index.get_indexer(dates)
    shapes = pd.Series([
        pattern_score(patterns(data.iloc[max(0, i - 89):i + 1], scoring_only=True))
        for i in positions
    ], index=dates, dtype=int)
    tech = (trend + shapes).clip(-1, 1)
    mood = cal.stock_sentiment(fear_greed.score(fear_greed.components(data, benchmark=spy)))
    market = cal.market_score(spy)
    path = ROOT / "data/flow" / f"{symbol}.csv"
    flow = (pd.read_csv(path, index_col=0, parse_dates=True).sort_index().reindex(session_index)
            if path.is_file() else pd.DataFrame(index=session_index, columns=["收盘", "大单净买"], dtype=float))
    money = cal.money_score(flow["收盘"], flow["大单净买"])
    option_h = report_evidence.dated_csv(ROOT / "data/options_hist" / f"{symbol}.csv", "日期", session_index[-1])
    option = report_evidence.option_state(option_h, data["Close"], session_index)
    value_file = ROOT / "data/signals/价值因子.csv"
    if value_file.is_file():
        value = pd.read_csv(value_file, parse_dates=["日期"])
        flags = value.loc[value["代码"].eq(symbol) & value["方向"].eq("多") & value["状态"].isin(["有效", "部分有效"]), "日期"]
    else:
        flags = []
    fundamental = pd.Series(1., index=pd.DatetimeIndex(flags).unique()).reindex(session_index)
    return pd.concat([tech.rename("tech"), money.rename("money"), mood.rename("mood"),
                      option.rename("option"), fundamental.rename("fundamental"),
                      market.rename("market")], axis=1, sort=True).reindex(dates).dropna(subset=["tech", "mood", "market"])


def joint_keys(frame):
    return [cal.combination(*row) for row in frame[JOINT_COLUMNS].itertuples(index=False, name=None)]


def label_returns(opens, closes, horizon):
    entry = opens.shift(-1)
    planned_exit = opens.shift(-horizon - 1)
    # Last available close before the planned exit, within the holding window only.
    recent_close = closes.ffill(limit=horizon - 1) if horizon > 1 else closes
    prior_close = recent_close.shift(-horizon)
    exit_price = planned_exit.combine_first(prior_close)
    return (exit_price / entry * (1 - cal.COST) / (1 + cal.COST) - 1).iloc[:-horizon - 1]


def describe(group, horizon):
    dates = group.groupby(level="date").agg(excess=("excess", "mean"), count=("returns", "size"))
    excess_t = newey_west_t(dates.excess, lags=horizon - 1)
    return {"samples": len(group), "dates": len(dates), "up": float(group.returns.gt(0).mean()),
            "loss_5": float(group.returns.lt(-0.05).mean()), "mean_excess": float(group.excess.mean()),
            "newey_west_t": float(excess_t) if np.isfinite(excess_t) else None}


def summarize(scores, prices, members, *, by_pillar=None):
    sessions = prices["Close"].index
    output = {"discovery": {}, "validation": {}}
    for horizon in cal.HORIZONS:
        dates = cal.cohort_dates(sessions, horizon)
        values = label_returns(prices["Open"], prices["Close"], horizon)
        pool = values.where(members.reindex_like(values).fillna(False))
        benchmark = pool.mean(axis=1).where(pool.count(axis=1).ge(30))
        for phase in output:
            sample = scores.loc[scores.index.get_level_values("date").isin(dates.index[dates[phase]])].copy()
            realized = values.stack().rename("returns").reindex(sample.index)
            sample["returns"] = realized
            sample["excess"] = realized - benchmark.reindex(sample.index.get_level_values("date")).to_numpy()
            sample = sample.dropna(subset=["returns", "excess"])
            for key, group in sample.groupby("combination", sort=True):
                output[phase].setdefault(key, {})[str(horizon)] = describe(group, horizon)
            if by_pillar is not None:
                for name, column in PILLARS.items():
                    stats = by_pillar[phase].setdefault(name, {})
                    if column in sample:
                        for score, group in sample.groupby(column):
                            stats.setdefault(str(int(score)), {})[str(horizon)] = describe(group, horizon)
    return output


def main():
    os.environ["PRICE_SOURCE"] = "alpaca"
    membership = importlib.import_module("18_honest_eval")
    history = membership.load_members()
    if history is None or history.empty:
        raise SystemExit("缺少日期明确的标普历史成分，终止校准。")
    core = {"SPY", "QQQ", "AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA"}
    watch = set(scanners.read_watchlist(ROOT / "watchlist.txt")) | core
    history = history.sort_index()
    first = max(0, history.index.searchsorted(alpaca_data.ALPACA_START, side="right") - 1)
    symbols = sorted(set.union(*history["set"].iloc[first:]) | watch | {"SPY"})
    # Use the last completed NYSE session, with a one-day buffer against partial source bars.
    today = pd.Timestamp.now(tz=alpaca_data.NY).date()
    fetched = pro_model.download_prices(symbols, "2016-01-04", end=str(today))
    if "SPY" not in fetched["Close"]:
        raise SystemExit("Alpaca 缺少 SPY 日线。")
    spy = fetched["Close"]["SPY"].dropna()
    sessions = spy.index[spy.index < pd.Timestamp(today)]
    spy = spy.reindex(sessions)
    prices = {key: fetched[key].reindex(sessions) for key in FIELDS}
    columns = prices["Close"].columns
    members = membership.make_mask(history)(sessions, columns).shift(1, fill_value=False)
    members.loc[members.index > history.index.max()] = False
    # Preserve point-in-time membership and supplement it with the declared fixed watchlist.
    allowed = members.copy()
    allowed.loc[:, allowed.columns.intersection(watch)] = True
    print(f"Alpaca SIP: {len(columns)} tickers / {len(symbols)} requested; "
          f"PIT through {history.index.max().date()}; price through {sessions[-1].date()}", flush=True)
    jobs = {}
    workers = min(4, os.cpu_count() or 1)
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for symbol in columns:
            data = pd.concat({key: prices[key][symbol] for key in FIELDS}, axis=1).dropna()
            allowed_dates = sessions[allowed[symbol].to_numpy()]
            if len(data) >= 252 and len(allowed_dates):
                jobs[symbol] = executor.submit(history_for_symbol, symbol, data, sessions, allowed_dates, spy)
        frames = {}
        for i, (symbol, job) in enumerate(jobs.items(), 1):
            frame = job.result()
            if not frame.empty:
                frame["combination"] = joint_keys(frame)
                frames[symbol] = frame
            if i % 50 == 0:
                print(f"Scored {i}/{len(jobs)} symbols.", flush=True)
    if not frames:
        raise SystemExit("没有可校准的评分记录。")
    scores = pd.concat(frames, names=["symbol", "date"]).swaplevel().sort_index()
    standalone = {"discovery": {}, "validation": {}}
    result = summarize(scores, prices, members, by_pillar=standalone)
    if not all(result.values()):
        raise SystemExit("发现期或验证期没有完成标签的样本。")
    artifact = {"schema": 1, "source": "alpaca_sip", "as_of": str(sessions[-1].date()),
                "split": str(cal.SPLIT.date()), "pit_end": str(history.index.max().date()),
                "cost_each_side": cal.COST, "pool": "PIT S&P 500 plus fixed current watchlist",
                "ticker_coverage": {"requested": len(symbols), "bars": len(columns), "scored": len(frames)},
                "standalone": standalone, **result}
    temporary = OUT.with_suffix(".tmp")
    temporary.write_text(json.dumps(artifact, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(OUT)
    print(f"CALIBRATED {len(scores)} score rows; {len(result['validation'])} validation combinations.", flush=True)


if __name__ == "__main__":
    main()
