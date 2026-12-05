"""Shared sector inputs and the rotation experiment's 3/6/12-month momentum."""
import pandas as pd

SECTORS = {"XLK": "科技", "XLF": "金融", "XLV": "医疗", "XLY": "可选消费", "XLP": "必需消费", "XLE": "能源",
           "XLI": "工业", "XLB": "材料", "XLU": "公用事业", "XLRE": "房地产", "XLC": "通信"}


def mom(monthly: pd.DataFrame) -> pd.DataFrame:
    return (monthly / monthly.shift(3) - 1 + monthly / monthly.shift(6) - 1 + monthly / monthly.shift(12) - 1) / 3


def latest(close: pd.DataFrame) -> dict:
    close = close.reindex(columns=list(SECTORS)).dropna(how="all").sort_index()
    if close.empty:
        return {}
    session = close.index[-1]
    monthly = close.resample("ME").last()
    scores = mom(monthly).iloc[-1].where(close.iloc[-1].notna()).dropna().sort_values(ascending=False, kind="stable")
    above = monthly.iloc[-1].gt(monthly.rolling(10).mean().iloc[-1])
    if scores.empty:
        return {}
    return {"as_of": session.date(), "status": "observation", "period": "3/6/12 months",
            "source": "Alpaca SIP / quant_lab.sector_rotation",
            "rows": [{"ticker": tk, "name": SECTORS[tk], "rank": i, "momentum": score, "above_10m": bool(above[tk])}
                     for i, (tk, score) in enumerate(scores.items(), 1)]}
