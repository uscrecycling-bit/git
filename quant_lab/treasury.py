"""美国财政部免费数据：FRED 取不到时的备用源（2026-12-19 起 FRED 对 GitHub runner 返回 403）。

只覆盖 FRED 里本来就转载自财政部的序列，口径相同，输出单位与 FRED 一致：
  DGS1MO … DGS30  每日国债收益率曲线（%）            ← home.treasury.gov Daily Treasury Par Yield Curve
  T10Y2Y          10 年 − 2 年（百分点）              ← 同上相减
  WTREGEN         财政部一般账户 TGA 周均值（截至周三，百万美元） ← fiscaldata 每日国库报表 DTS 期末余额
免费、不需要密钥。WALCL / RRPONTSYD / BAML / DTWEX 不是财政部数据，不在这里。
"""
from __future__ import annotations

import io
import os

import pandas as pd

YIELD_URL = ("https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
             "daily-treasury-rates.csv/{year}/all?type=daily_treasury_yield_curve"
             "&field_tdr_date_value={year}&page&_format=csv")
DTS_URL = "https://api.fiscaldata.treasury.gov/services/api/fiscal_service/v1/accounting/dts/operating_cash_balance"

# 财政部收益率曲线列名（统一成小写、去空格后匹配）→ FRED 序列
_TENORS = {"1mo": "DGS1MO", "1month": "DGS1MO", "3mo": "DGS3MO", "3month": "DGS3MO",
           "6mo": "DGS6MO", "6month": "DGS6MO", "1yr": "DGS1", "1year": "DGS1",
           "2yr": "DGS2", "2year": "DGS2", "3yr": "DGS3", "3year": "DGS3",
           "5yr": "DGS5", "5year": "DGS5", "7yr": "DGS7", "7year": "DGS7",
           "10yr": "DGS10", "10year": "DGS10", "20yr": "DGS20", "20year": "DGS20",
           "30yr": "DGS30", "30year": "DGS30"}
SERIES = set(_TENORS.values()) | {"T10Y2Y", "WTREGEN"}
FIRST_YIELD_YEAR = 1990  # 财政部网站收益率曲线从 1990 年开始
FIRST_DTS_DATE = "2005-10-01"  # fiscaldata 每日国库报表起始


def _ua() -> str:
    return os.environ.get("SEC_USER_AGENT") or "Mozilla/5.0 (research; quant_lab)"


def _get(url: str, params: dict | None = None) -> "requests.Response":  # noqa: F821
    import requests

    r = requests.get(url, params=params, headers={"User-Agent": _ua()}, timeout=60)
    r.raise_for_status()
    return r


def parse_yield_csv(text: str) -> pd.DataFrame:
    """一年的收益率曲线 CSV → 以日期为索引、列为 FRED 序列名（%）。"""
    raw = pd.read_csv(io.StringIO(text))
    if raw.empty:
        return pd.DataFrame()
    date_col = next(c for c in raw.columns if c.strip().lower() == "date")
    out = {}
    for c in raw.columns:
        key = c.strip().lower().replace(" ", "").replace(".", "")
        if key in _TENORS:
            out[_TENORS[key]] = pd.to_numeric(raw[c], errors="coerce")
    df = pd.DataFrame(out)
    df.index = pd.to_datetime(raw[date_col], format="mixed")
    return df.sort_index()


def yield_curve(start: str | None = None) -> pd.DataFrame:
    first = max(FIRST_YIELD_YEAR, pd.Timestamp(start).year if start else FIRST_YIELD_YEAR)
    frames = []
    for year in range(first, pd.Timestamp.now(tz="America/New_York").year + 1):
        text = _get(YIELD_URL.format(year=year)).text
        frames.append(parse_yield_csv(text))
    df = pd.concat([f for f in frames if not f.empty]).sort_index()
    df = df[~df.index.duplicated(keep="last")]
    return df.loc[start:] if start else df


def parse_dts(rows: list[dict]) -> pd.Series:
    """DTS 期末余额（百万美元，按日）。

    2021-10 起账户名为 “Treasury General Account (TGA) Closing Balance”，金额在 open_today_bal；
    之前是 “Federal Reserve Account”，金额在 close_today_bal。两种都取第一个非空值。
    """
    vals = {}
    for r in rows:
        acct = str(r.get("account_type", ""))
        tga_close = "closing balance" in acct.lower() and "tga" in acct.lower()
        fed_acct = acct.strip().lower() == "federal reserve account"
        if not (tga_close or fed_acct):
            continue
        for field in ("close_today_bal", "open_today_bal"):
            v = pd.to_numeric(r.get(field), errors="coerce")
            if pd.notna(v):
                d = pd.Timestamp(r["record_date"])
                if tga_close or d not in vals:  # 同日两种都有时以新口径为准
                    vals[d] = float(v)
                break
    return pd.Series(vals, name="WTREGEN", dtype=float).sort_index()


def to_week_average(daily: pd.Series) -> pd.Series:
    """按 FRED WTREGEN 口径（H.4.1 周均值，截至周三的 7 个自然日，周末 / 假日沿用前一工作日余额）。"""
    if daily.empty:
        return daily
    cal = pd.date_range(daily.index.min(), daily.index.max())
    filled = daily.reindex(cal).ffill()
    wk = filled.resample("W-WED").agg(["mean", "count"])
    return wk.loc[wk["count"] == 7, "mean"].rename("WTREGEN")


def tga(start: str | None = None) -> pd.Series:
    since = max(pd.Timestamp(start or FIRST_DTS_DATE), pd.Timestamp(FIRST_DTS_DATE)) - pd.Timedelta(days=7)
    rows, page = [], 1
    while True:
        js = _get(DTS_URL, {"filter": f"record_date:gte:{since:%Y-%m-%d}",
                            "fields": "record_date,account_type,close_today_bal,open_today_bal",
                            "page[size]": 10000, "page[number]": page}).json()
        rows += js.get("data", [])
        if page >= int(js.get("meta", {}).get("total-pages", 1)):
            break
        page += 1
    s = to_week_average(parse_dts(rows))
    return s.loc[start:] if start else s


def load(series_id: str, start: str | None = None) -> pd.Series:
    """与 quant_lab.data.load_fred 同名同单位的财政部版本。"""
    if series_id == "WTREGEN":
        return tga(start)
    if series_id not in SERIES:
        raise KeyError(f"{series_id} 不是财政部数据")
    curve = yield_curve(start)
    s = curve["DGS10"] - curve["DGS2"] if series_id == "T10Y2Y" else curve[series_id]
    return s.dropna().rename(series_id)
