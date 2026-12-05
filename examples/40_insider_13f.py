"""SEC Form 4 / 13F point-in-time event study with Alpaca SIP returns."""
from __future__ import annotations

import argparse
import importlib
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "examples")]
from quant_lab import insider_13f as sec, pro_model
from quant_lab.backtest_utils import exit_prices, newey_west_t

SPLIT = pd.Timestamp("2021-01-04")
COST = .001


def known_manifest(path, id_col):
    meta = pd.read_csv(path, dtype={id_col: str, "ticker": str})
    for column in ("valid_from", "valid_to", "known_on"):
        meta[column] = sec.filed_date(meta[column].replace("", pd.NA))
    meta["ticker"] = meta.ticker.str.strip().str.upper().str.replace(".", "-", regex=False)
    return meta


def industries_at(metadata, day):
    known = metadata.loc[metadata.valid_from.le(day) & metadata.known_on.le(day)
                         & (metadata.valid_to.isna() | metadata.valid_to.gt(day))]
    latest = known.sort_values(["known_on", "valid_from"]).drop_duplicates("ticker", keep="last")
    return latest.set_index("ticker").industry


def universe_on(members, day):
    pos = members.index.searchsorted(day, side="right") - 1
    return members["set"].iloc[pos] if pos >= 0 and day <= members.index.max() else set()


def cohort(entry, exit_day):
    if exit_day < SPLIT:
        return "discovery"
    if entry >= SPLIT:
        return "validation"
    return None


def evaluation(events, prices, members, industry):
    opens, closes = prices["Open"], prices["Close"]
    sessions = opens.index
    samples, information = [], []
    monthly = pd.Series(sessions, index=sessions).groupby(sessions.to_period("M")).last()
    by_entry = dict(tuple(events.groupby("entry")))
    for horizon in (1, 3, 6):
        for entry in sorted(set(by_entry) | set(monthly)):
            a = sessions.get_loc(entry)
            if a == 0:
                continue
            signal = sessions[a - 1]
            b = sessions.searchsorted(entry + pd.DateOffset(months=horizon), side="left")
            if b >= len(sessions) or (phase := cohort(entry, sessions[b])) is None:
                continue
            sector = industries_at(industry, signal)
            names = sorted(set(opens.columns) & set(sector.index) & universe_on(members, signal))
            if not names:
                continue
            entry_prices = opens.loc[entry, names]
            returns = exit_prices(opens, closes, a, b, names) / entry_prices * (1 - COST) / (1 + COST) - 1
            by_sector = sector.reindex(names)
            base = returns.groupby(by_sector).transform("mean")
            base = base.where(returns.groupby(by_sector).transform("count").ge(3))
            excess = returns - base
            if entry in by_entry:
                selected = excess.reindex(by_entry[entry].ticker).dropna()
                if len(selected):
                    samples.append((phase, horizon, entry, len(selected), selected.mean()))
            if entry in monthly.values:
                trailing = events.loc[events.entry.lt(entry) & events.entry.ge(entry - pd.Timedelta(days=30))]
                counts = trailing.ticker.value_counts().reindex(excess.index, fill_value=0)
                valid = excess.notna()
                if counts[valid].nunique() > 1 and valid.sum() >= 10:
                    ic = counts[valid].rank().corr(excess[valid].rank())
                    information.append((phase, horizon, entry, ic))
    return (pd.DataFrame(samples, columns=["phase", "months", "entry", "n", "excess"]),
            pd.DataFrame(information, columns=["phase", "months", "entry", "rank_ic"]))


def main(args):
    os.environ["PRICE_SOURCE"] = "alpaca"
    forms = pd.concat([sec.form4(p) for p in args.form4], ignore_index=True).drop_duplicates("ACCESSION_NUMBER")
    holdings = pd.concat([sec.form13f(p) for p in args.form13f], ignore_index=True)
    insider = sec.insider_events(forms)
    votes = sec.fund_votes(holdings)
    print("SEC INPUT", len(forms), len(holdings), len(insider), len(votes))
    if args.parse_only:
        return
    if not args.mapping or not args.industry:
        raise SystemExit("收益检验需要有历史有效期和公开日期的 CUSIP 对照及行业映射。")
    members = importlib.import_module("18_honest_eval").load_members()
    if members is None or members.empty:
        raise SystemExit("缺少时点标普 500 成分。")
    mapping = known_manifest(args.mapping, "cusip")
    industry = known_manifest(args.industry, "ticker")
    mapped = sec.map_votes(votes, mapping)
    funds = sec.consensus_events(mapped)
    print(f"MAPPING {len(mapped)}/{len(votes)} votes resolved")
    symbols = sorted(set().union(*members["set"]) & set(industry.ticker))
    prices = pro_model.download_prices([*symbols, "SPY"], args.start)
    sessions = prices["Close"]["SPY"].dropna().index
    today = pd.Timestamp.now(tz="America/New_York").normalize().tz_localize(None)
    sessions = sessions[sessions < today]
    prices = {k: df.reindex(sessions) for k, df in prices.items()}
    for name, events in [("Form4", insider), ("13F", funds)]:
        samples, ic = evaluation(sec.next_entries(events, sessions), prices, members, industry)
        for (phase, horizon), group in samples.groupby(["phase", "months"]):
            t = newey_west_t(group.excess, max(1, horizon * 21 - 1))
            monthly = ic.loc[ic.phase.eq(phase) & ic.months.eq(horizon), "rank_ic"]
            print(name, phase, horizon, "n/dates/excess/t/rank_ic/ic_months",
                  int(group.n.sum()), len(group), group.excess.mean(), t, monthly.mean(), len(monthly))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--form4", nargs="+", required=True)
    parser.add_argument("--form13f", nargs="+", required=True)
    parser.add_argument("--mapping")
    parser.add_argument("--industry")
    parser.add_argument("--start", default="2016-01-04")
    parser.add_argument("--parse-only", action="store_true")
    main(parser.parse_args())
