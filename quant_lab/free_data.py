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
    """百万美元 → 十亿美元。单位只看第一条记录判断（不用全样本统计量，避免用到未来数据；ChatGPT 审查）。"""
    s = s.dropna()
    return s / 1000 if len(s) and s.iloc[0] > 1e5 else s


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
    start = (pd.Timestamp.today() - pd.Timedelta(weeks=weeks + 6)).strftime("%Y-%m-%d")
    body = {
        "limit": 5000,
        "dateRangeFilters": [{"fieldName": "weekStartDate", "startDate": start,
                              "endDate": pd.Timestamp.today().strftime("%Y-%m-%d")}],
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


# ---------------- 情绪调查：NAAIM 经理人仓位、AAII 散户 ----------------

NAAIM_PAGE = "https://naaim.org/programs/naaim-exposure-index/"
AAII_XLS = "https://www.aaii.com/files/surveys/sentiment.xls"


def naaim() -> pd.Series:
    """NAAIM 主动型基金经理平均股票仓位（0–200，100 = 满仓），每周三公布。从官网页面找 Excel 下载链接。"""
    import re

    page = requests.get(NAAIM_PAGE, headers=UA, timeout=60).text
    links = re.findall(r'href="([^"]+\.xlsx?)"', page)
    if not links:
        raise ValueError("NAAIM 页面上没找到 Excel 链接")
    url = links[0] if links[0].startswith("http") else "https://naaim.org" + links[0]
    d = pd.read_excel(io.BytesIO(requests.get(url, headers=UA, timeout=60).content))
    dc = next(c for c in d.columns if "date" in str(c).lower())
    vc = next(c for c in d.columns if any(k in str(c).lower() for k in ("naaim", "mean", "average")))
    s = pd.Series(pd.to_numeric(d[vc], errors="coerce").values, index=pd.to_datetime(d[dc], errors="coerce"), name="NAAIM")
    return s[s.index.notna()].dropna().sort_index()


def aaii() -> pd.DataFrame:
    """AAII 散户情绪（看多/中性/看空 %），每周四公布。官网文件有时需要登录，取不到就返回空表。"""
    r = requests.get(AAII_XLS, headers=UA, timeout=60)
    r.raise_for_status()
    raw = pd.read_excel(io.BytesIO(r.content), header=None)
    hdr = next(i for i in range(min(10, len(raw))) if "Bullish" in " ".join(map(str, raw.iloc[i].values)))
    d = pd.read_excel(io.BytesIO(r.content), header=hdr)
    d = d.rename(columns={d.columns[0]: "date"})
    d["date"] = pd.to_datetime(d["date"], errors="coerce")
    d = d.dropna(subset=["date"]).set_index("date")
    keep = {c: c for c in d.columns if str(c).strip() in ("Bullish", "Neutral", "Bearish")}
    d = d[list(keep)].apply(pd.to_numeric, errors="coerce").dropna()
    return (d * 100 if d.max().max() <= 1 else d).sort_index()


# ---------------- CFTC：期货持仓（COT，Traders in Financial Futures） ----------------
CFTC_TFF = "https://publicreporting.cftc.gov/resource/gpe5-46if.json"  # 金融期货，只含期货
COT_CODES = {"ES": "13874A", "NQ": "209742"}  # E-mini 标普 500、E-mini 纳指 100
COT_GROUPS = {"交易商": "dealer", "资管": "asset_mgr", "杠杆基金": "lev_money"}


def _cot_col(cols, prefix, side):
    """在 CFTC 字段里找某类交易者的多/空持仓列（字段名偶有 _all 后缀）。"""
    for c in cols:
        if c.startswith(prefix) and f"positions_{side}" in c and "spread" not in c and "change" not in c and "pct" not in c:
            return c
    return None


def cot_parse(rows: list[dict]) -> pd.DataFrame:
    """把 CFTC JSON 记录转成周表：各类交易者净持仓、占未平仓比例，以及“可用日”。
    报告是周二的数据、周五下午公布，所以可用日 = 报告日 + 3 天，回测必须用可用日对齐。"""
    d = pd.DataFrame(rows)
    if d.empty:
        return d
    d["日期"] = pd.to_datetime(d["report_date_as_yyyy_mm_dd"]).dt.normalize()
    oi_col = "open_interest_all" if "open_interest_all" in d else [c for c in d if c.startswith("open_interest")][0]
    out = pd.DataFrame({"日期": d["日期"], "未平仓": pd.to_numeric(d[oi_col], errors="coerce")})
    for name, pre in COT_GROUPS.items():
        lo, sh = _cot_col(d.columns, pre, "long"), _cot_col(d.columns, pre, "short")
        if lo and sh:
            net = pd.to_numeric(d[lo], errors="coerce") - pd.to_numeric(d[sh], errors="coerce")
            out[f"{name}净持仓"] = net
            out[f"{name}净占比"] = net / out["未平仓"]
    out = out.groupby("日期").last().sort_index()
    out["可用日"] = [cot_release_date(d) for d in out.index]
    return out


def cot_release_date(report: pd.Timestamp) -> pd.Timestamp:
    """估计公布日：通常是报告日（周二）后的周五 15:30 美东；当周三到周五有联邦假日时顺延到下一个工作日
    （例如感恩节、六月节周，CFTC 改在周一公布；Codex v3 复核 P0）。回测必须在公布日之后的下一个开盘才成交。
    这是按规则推算的保守估计，没有逐周核对 CFTC 历史发布日历。"""
    from pandas.tseries.holiday import USFederalHolidayCalendar
    report = pd.Timestamp(report).normalize()
    fri = report + pd.Timedelta(days=3)
    hol = USFederalHolidayCalendar().holidays(report - pd.Timedelta(days=7), report + pd.Timedelta(days=14))
    if any((h > report) and (h <= fri) for h in hol):
        nxt = fri + pd.Timedelta(days=3)  # 下周一
        while nxt in hol or nxt.weekday() >= 5:
            nxt += pd.Timedelta(days=1)
        return nxt
    return fri


def cot_tff(market: str = "ES", start: str = "2006-01-01") -> pd.DataFrame:
    code = COT_CODES.get(market, market)
    rows, off = [], 0
    while True:
        q = {"cftc_contract_market_code": code, "$where": f"report_date_as_yyyy_mm_dd >= '{start}T00:00:00'",
             "$order": "report_date_as_yyyy_mm_dd", "$limit": 5000, "$offset": off}
        r = requests.get(CFTC_TFF, params=q, headers=UA, timeout=60)
        r.raise_for_status()
        batch = r.json()
        rows += batch
        if len(batch) < 5000:
            break
        off += 5000
    return cot_parse(rows)


def pct_rank_trailing(s: pd.Series, window: int = 156) -> pd.Series:
    """滚动百分位（只用过去 window 周，含当周），避免用全样本。"""
    return s.rolling(window, min_periods=52).apply(lambda x: (x[:-1] < x[-1]).mean() if len(x) > 1 else np.nan, raw=True)
