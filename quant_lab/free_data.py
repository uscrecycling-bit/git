"""免费官方数据源（都不需要密钥）：
  FRED   美联储流动性（资产负债表、逆回购、财政部存款账户）、信用利差、收益率曲线
  CBOE   VIX9D / VIX / VIX3M / VVIX / SKEW 每日历史 CSV
  FINRA  ATS（暗池）每周按股票成交汇总（官方，延迟 2–4 周）
只保存派生指标，不提交原始授权数据。不构成投资建议。
"""
from __future__ import annotations

import io

import numpy as np
import pandas as pd
import requests

from quant_lab.data import load_fred

CBOE_URL = "https://cdn.cboe.com/api/global/us_indices/daily_prices/{}_History.csv"
FINRA_URL = "https://api.finra.org/data/group/otcMarket/name/weeklySummary"
UA = {"User-Agent": "Mozilla/5.0 (research; quant_lab)"}


# ---------------- FRED：流动性 / 信用 / 利率 ----------------

def _to_billions(s: pd.Series) -> pd.Series:
    s = s.dropna()
    return s / 1000 if s.median() > 1e5 else s  # 百万美元 → 十亿美元


def liquidity(start: str = "2015-01-01") -> pd.DataFrame:
    """净流动性 = 美联储总资产 − 逆回购 − 财政部存款账户（十亿美元，周频）。"""
    walcl = _to_billions(load_fred("WALCL", start))
    rrp = _to_billions(load_fred("RRPONTSYD", start)).resample("W-WED").mean()
    tga = _to_billions(load_fred("WTREGEN", start))
    d = pd.concat({"美联储总资产": walcl, "逆回购": rrp, "财政部账户": tga}, axis=1).sort_index().ffill().dropna()
    d["净流动性"] = d["美联储总资产"] - d["逆回购"] - d["财政部账户"]
    return d


def credit_rates(start: str = "2015-01-01") -> pd.DataFrame:
    ids = {"高收益债利差": "BAMLH0A0HYM2", "10年期": "DGS10", "2年期": "DGS2", "10年-2年": "T10Y2Y"}
    return pd.concat({k: load_fred(v, start) for k, v in ids.items()}, axis=1).sort_index().ffill()


# ---------------- CBOE：波动率家族 ----------------

def cboe(symbol: str) -> pd.Series:
    r = requests.get(CBOE_URL.format(symbol), headers=UA, timeout=60)
    r.raise_for_status()
    d = pd.read_csv(io.StringIO(r.text))
    d.columns = [c.strip().upper() for c in d.columns]
    col = "CLOSE" if "CLOSE" in d else ([c for c in d.columns if c != "DATE"][-1])
    return pd.Series(d[col].astype(float).values, index=pd.to_datetime(d["DATE"]), name=symbol).sort_index()


def vol_family() -> pd.DataFrame:
    out = {}
    for s in ("VIX9D", "VIX", "VIX3M", "VVIX", "SKEW"):
        try:
            out[s] = cboe(s)
        except Exception as e:  # noqa: BLE001
            print(f"CBOE {s} 取数失败：{e}")
    return pd.DataFrame(out).sort_index()


# ---------------- FINRA：暗池（ATS）每周成交 ----------------

def finra_ats_weekly(symbol: str, weeks: int = 26) -> pd.DataFrame:
    """每周该股票在所有 ATS（暗池）合计的成交股数和笔数。FINRA 公开数据集，无需密钥（有频率限制）。"""
    body = {
        "limit": 5000,
        "compareFilters": [
            {"compareType": "EQUAL", "fieldName": "issueSymbolIdentifier", "fieldValue": symbol},
            {"compareType": "EQUAL", "fieldName": "summaryTypeCode", "fieldValue": "ATS_W_SMBL"},
        ],
    }
    r = requests.post(FINRA_URL, json=body, headers={**UA, "Accept": "application/json"}, timeout=60)
    r.raise_for_status()
    js = r.json() if r.text.strip() else []
    if not js:
        return pd.DataFrame()
    d = pd.DataFrame(js)
    qty = next((c for c in d.columns if "ShareQuantity" in c), None)
    cnt = next((c for c in d.columns if "TradeCount" in c), None)
    wk = next((c for c in d.columns if "weekStartDate" in c), None)
    if not (qty and wk):
        raise ValueError(f"FINRA 返回字段变了：{list(d.columns)[:12]}")
    g = d.groupby(wk).agg(暗池股数=(qty, "sum"), 暗池笔数=(cnt, "sum") if cnt else (qty, "size"))
    g.index = pd.to_datetime(g.index)
    g["平均每笔股数"] = g["暗池股数"] / g["暗池笔数"].replace(0, np.nan)
    return g.sort_index().tail(weeks)
