"""Official candidate scoring. Only approved value membership has weight."""
import pandas as pd


def score_candidates(tickers: pd.Index, value_picks: set) -> pd.Series:
    return pd.Series(tickers.isin(value_picks), index=tickers, dtype=float) * 100.0
