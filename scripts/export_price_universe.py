"""Export the complete Alpaca panel universe and observed sessions as small CSV assets."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _session_dates(index: pd.Index) -> pd.DatetimeIndex:
    dates = pd.DatetimeIndex(index)
    if dates.tz is not None:
        dates = dates.tz_convert("America/New_York").tz_localize(None)
    return dates.normalize()


def export(price_cache: Path, output_dir: Path, calendar_rows: list[dict]) -> tuple[Path, Path]:
    cached = pd.read_pickle(price_cache)
    metadata = cached.get("metadata", {})
    if metadata.get("source") != "alpaca":
        raise ValueError("PIT universe/calendar must come from the Alpaca-only panel")
    prices = cached.get("prices", {})
    close = prices.get("Close")
    if close is None or close.empty or close.index.has_duplicates or not close.index.is_monotonic_increasing:
        raise ValueError("Alpaca close panel is missing or has an invalid session index")
    calendar = pd.DatetimeIndex(pd.to_datetime([row["date"] for row in calendar_rows]))
    if calendar.empty or calendar.has_duplicates or not calendar.is_monotonic_increasing:
        raise ValueError("Alpaca market calendar is missing, unsorted, or duplicated")
    output_dir.mkdir(parents=True, exist_ok=True)
    tickers_path = output_dir / "alpaca_tickers.csv"
    sessions_path = output_dir / "alpaca_sessions.csv"
    pd.DataFrame({"ticker": sorted(str(t).upper() for t in close.columns)}).to_csv(tickers_path, index=False)
    pd.DataFrame({"session": _session_dates(calendar)}).to_csv(
        sessions_path, index=False, date_format="%Y-%m-%d")
    return tickers_path, sessions_path


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: export_price_universe.py <alpaca_price_cache.pkl> <output_dir>")
    from quant_lab.alpaca_data import market_calendar

    panel = pd.read_pickle(sys.argv[1])["prices"]["Close"]
    last_session = max(_session_dates(panel.index)[-1], pd.Timestamp.now(tz="America/New_York").tz_localize(None).normalize())
    # Include future sessions so the latest after-close filing can be assigned a
    # next usable session even when this workflow runs over the weekend.
    calendar_end = (last_session + pd.Timedelta(days=30)).strftime("%Y-%m-%d")
    # SEC companyfacts can include filings predating the price universe, so keep
    # the true usable date for every event rather than clamping old filings to 2005.
    sessions = market_calendar("1970-01-01", calendar_end)
    a, b = export(Path(sys.argv[1]), Path(sys.argv[2]), sessions)
    print(f"Alpaca universe: {a} ({sum(1 for _ in a.open(encoding='utf-8')) - 1} tickers); sessions: {b}")

