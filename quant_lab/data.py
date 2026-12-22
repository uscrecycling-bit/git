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


_CBOE_VIX = {"VIXCLS": "VIX", "VXVCLS": "VIX3M"}


def _load_cboe_vix(series_id: str, start: str | None = None,
                   local_path=None) -> pd.Series:
    """FRED VIXCLS/VXVCLS 失败时，改用 Cboe 官方日线（失败再回退仓库 data/macro/vol_family.csv）。"""
    from pathlib import Path

    sym = _CBOE_VIX[series_id]
    s = None
    try:
        from quant_lab import free_data

        s = free_data.cboe(sym)
    except Exception:
        s = None
    if s is None or s.empty:
        p = Path(local_path) if local_path is not None else Path(__file__).resolve().parents[1] / "data/macro/vol_family.csv"
        if p.is_file():
            df = pd.read_csv(p, index_col=0, parse_dates=True).sort_index()
            if sym in df.columns:
                s = pd.to_numeric(df[sym], errors="coerce").dropna()
    if s is None or s.empty:
        raise RuntimeError(f"Cboe 备用源无 {series_id}（{sym}）数据")
    s = pd.Series(s.astype(float).values, index=pd.to_datetime(s.index), name=series_id).sort_index()
    s = s[~s.index.duplicated(keep="last")].dropna()
    return s.loc[start:] if start else s


def load_fred(series_id: str, start: str | None = None) -> pd.Series:
    """从 FRED 下载宏观数据（免费、不需要密钥），如 DGS10（10 年期国债收益率）、DGS2。

    FRED 取不到时：国债收益率（DGS*、T10Y2Y）和 TGA（WTREGEN）改从财政部取（quant_lab.treasury），
    隔夜逆回购（RRPONTSYD）改从纽约联储取（quant_lab.nyfed），
    美联储总资产（WALCL）、广义美元指数（DTWEXBGS）改从美联储 H.4.1 / H.10 整包取（quant_lab.fed_h41），
    VIX（VIXCLS）/ VIX3M（VXVCLS）改从 Cboe 官方源或本地 vol_family.csv 取，口径和单位相同；其他序列照旧报错，不补造。
    """
    try:
        return _load_fred_only(series_id, start)
    except Exception as exc:
        from quant_lab import fed_h41, nyfed, treasury

        for name, mod in (("财政部", treasury), ("纽约联储", nyfed), ("美联储", fed_h41)):
            if series_id in mod.SERIES:
                print(f"[宏观] FRED {series_id} 失败（{type(exc).__name__}），改用{name}数据")
                return mod.load(series_id, start)
        if series_id in _CBOE_VIX:
            print(f"[宏观] FRED {series_id} 失败（{type(exc).__name__}），改用 Cboe 数据")
            return _load_cboe_vix(series_id, start)
        raise


def _load_fred_only(series_id: str, start: str | None = None) -> pd.Series:
    import os

    # 2026-12-19 起 FRED 对无 User-Agent 的请求返回 403：显式带上 UA；
    # 若配置了 FRED_API_KEY（GitHub Secret，可选），失败时改走官方 API。
    ua = os.environ.get("SEC_USER_AGENT") or "Mozilla/5.0 (research; quant_lab)"
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    try:
        import io

        import requests

        r = requests.get(url, headers={"User-Agent": ua}, timeout=30)  # 超时也算失败，好走备用源
        r.raise_for_status()
        df = pd.read_csv(io.StringIO(r.text), na_values=".")
    except Exception:
        key = os.environ.get("FRED_API_KEY")
        if not key:
            raise
        api = ("https://api.stlouisfed.org/fred/series/observations"
               f"?series_id={series_id}&api_key={key}&file_type=json")
        try:
            r = requests.get(api, headers={"User-Agent": ua}, timeout=30)
            r.raise_for_status()
            obs = r.json()["observations"]
        except Exception as exc:  # 不把带密钥的 URL 带进日志
            raise RuntimeError(f"FRED API 取数失败：{type(exc).__name__}") from None
        df = pd.DataFrame({"date": [o["date"] for o in obs],
                           series_id: pd.to_numeric([o["value"] for o in obs], errors="coerce")})
    s = pd.Series(df.iloc[:, 1].values, index=pd.to_datetime(df.iloc[:, 0]), name=series_id).astype(float)
    return s.loc[start:] if start else s


def load_close(ticker: str, start: str, end: str) -> pd.Series:
    """只取收盘价，适合指数（^VIX）这类没有成交量的数据。"""
    import yfinance as yf

    df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df["Close"].dropna()


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"数据缺少列: {missing}")
    df = df[REQUIRED].sort_index()
    df = df[~df.index.duplicated(keep="last")].dropna()
    if df.empty:
        raise ValueError("数据为空，请检查代码和日期范围")
    return df
