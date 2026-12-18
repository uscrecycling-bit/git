"""Compare stored SIP flow turnover with split-adjusted Alpaca daily bars."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def compare_turnover(flow: pd.DataFrame, bars: pd.DataFrame) -> pd.DataFrame:
    """Return aligned daily flow/official turnover ratios; missing values stay missing."""
    f = flow.copy()
    b = bars.copy()
    f.index = pd.to_datetime(f.index).tz_localize(None).normalize()
    b.index = pd.to_datetime(b.index).tz_localize(None).normalize()
    official = b["Close"] * b["Volume"]
    out = pd.DataFrame({"flow_turnover": f["成交额"], "official_turnover": official})
    out["ratio"] = out["flow_turnover"] / out["official_turnover"].where(out["official_turnover"].gt(0))
    return out.dropna(subset=["flow_turnover", "official_turnover"])


def main(start: str = "2026-01-01", end: str | None = None) -> None:
    from quant_lab import alpaca_data as ad

    focus = [line.strip().upper() for line in (ROOT / "focus.txt").read_text(encoding="utf-8").splitlines()
             if line.strip() and not line.lstrip().startswith("#")]
    bars = ad.bars(focus, start, end, timeframe="1Day", adjustment="split")
    print("ticker,days,coverage,median_ratio,p05_ratio,days_below_95pct")
    for ticker in focus:
        path = ROOT / "data" / "flow" / f"{ticker}.csv"
        if ticker not in bars or not path.is_file():
            print(f"{ticker},0,0.0000,,,,")
            continue
        flow = pd.read_csv(path, index_col=0, parse_dates=True)
        ticker_bars = bars[ticker].copy()
        ticker_bars.index = pd.to_datetime(ticker_bars.index).tz_localize(None).normalize()
        joined = compare_turnover(flow, ticker_bars)
        potential = len(ticker_bars.loc[pd.Timestamp(start):])
        coverage = len(joined) / potential if potential else 0.0
        if joined.empty:
            print(f"{ticker},0,{coverage:.4f},,,")
            continue
        print(f"{ticker},{len(joined)},{coverage:.4f},{joined['ratio'].median():.4f},"
              f"{joined['ratio'].quantile(.05):.4f},{int(joined['ratio'].lt(.95).sum())}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2026-01-01")
    parser.add_argument("--end")
    args = parser.parse_args()
    main(args.start, args.end)

