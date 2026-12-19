"""纽约联储免费数据：FRED RRPONTSYD（隔夜逆回购，十亿美元）的备用源。

来源：markets.newyorkfed.org 公开 API，逆回购操作结果，按操作日把 Overnight 操作的接受金额相加。
FRED 的 RRPONTSYD 就是转载这个数（单位：十亿美元），免费、不需要密钥。
"""
from __future__ import annotations

import os

import pandas as pd

URL = "https://markets.newyorkfed.org/api/rp/reverserepo/propositions/search.json"
SERIES = {"RRPONTSYD"}
FIRST_YEAR = 2013  # 隔夜逆回购常设便利 2013-09 起


def parse_operations(js: dict) -> pd.Series:
    ops = (js.get("repo") or {}).get("operations") or []
    vals: dict[pd.Timestamp, float] = {}
    for op in ops:
        # search 接口不返回 term 字段：只要是逆回购且没有标成非隔夜就算
        if str(op.get("operationType", "Reverse Repo")).strip().lower() != "reverse repo":
            continue
        if op.get("term") and str(op["term"]).strip().lower() != "overnight":
            continue
        amt = pd.to_numeric(op.get("totalAmtAccepted"), errors="coerce")
        if pd.isna(amt):
            continue
        d = pd.Timestamp(op["operationDate"])
        vals[d] = vals.get(d, 0.0) + float(amt) / 1e9
    return pd.Series(vals, name="RRPONTSYD", dtype=float).sort_index()


def load(series_id: str = "RRPONTSYD", start: str | None = None) -> pd.Series:
    if series_id not in SERIES:
        raise KeyError(f"{series_id} 不是纽约联储数据")
    import requests

    ua = os.environ.get("SEC_USER_AGENT") or "Mozilla/5.0 (research; quant_lab)"
    first = max(FIRST_YEAR, pd.Timestamp(start).year if start else FIRST_YEAR)
    parts = []
    for year in range(first, pd.Timestamp.now(tz="America/New_York").year + 1):
        r = requests.get(URL, params={"startDate": f"{year}-01-01", "endDate": f"{year}-12-31"},
                         headers={"User-Agent": ua}, timeout=60)
        r.raise_for_status()
        parts.append(parse_operations(r.json()))
    s = pd.concat([p for p in parts if not p.empty]).sort_index()
    s = s[~s.index.duplicated(keep="last")].rename("RRPONTSYD")
    return s.loc[start:] if start else s
