"""数据加载：优先用 yfinance 在线下载，也支持读取本地 CSV。

返回的 DataFrame 以日期为索引，至少包含 Open / High / Low / Close / Volume 五列。
"""
from __future__ import annotations

import pandas as pd

REQUIRED = ["Open", "High", "Low", "Close", "Volume"]


def load_yfinance(ticker: str, start: str, end: str) -> pd.DataFrame:
    """用 yfinance 下载日线数据（auto_adjust=True 表示价格已做分红拆股复权）。"""
    import yfinance as yf  # 延迟导入：没装 yfinance 也能用 CSV

    df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):  # 新版 yfinance 返回多级列
        df.columns = df.columns.get_level_values(0)
    return _clean(df)


def load_csv(path: str) -> pd.DataFrame:
    """读取本地 CSV，第一列为日期。"""
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    return _clean(df)


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"数据缺少列: {missing}")
    df = df[REQUIRED].sort_index()
    df = df[~df.index.duplicated(keep="last")].dropna()
    if df.empty:
        raise ValueError("数据为空，请检查代码和日期范围")
    return df
