"""点时（point-in-time）财报因子：从 SEC companyfacts（XBRL）算，每个数字只在它的"申报日"之后才可用。

因子（方向按学术文献的本意，数值越大越看好）：
  SUE          标准化盈利超预期：季度稀释 EPS 同比变化 ÷ 过去 8 个季度同比变化的标准差（Q4 = 全年 − 前三季）
  盈利能力      毛利 ÷ 总资产（Novy-Marx）；没有毛利科目时用 营收 − 营业成本
  应计质量      −（净利润 − 经营现金流）÷ 总资产（Sloan：应计越高越差，所以取负）
  资产增长      −总资产同比增速（Cooper 等：扩张越快越差，所以取负）
  盈利收益率    净利润 ÷ 市值（股数 × 当时未复权股价）
同一期数字多次申报（后来的报告会重述）时，只用第一次公布的：那才是当时市场看到的。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EPS_TAGS = ["EarningsPerShareDiluted", "EarningsPerShareBasicAndDiluted", "EarningsPerShareBasic"]
NI_TAGS = ["NetIncomeLoss", "ProfitLoss", "NetIncomeLossAvailableToCommonStockholdersBasic"]
GP_TAGS = ["GrossProfit"]
REV_TAGS = ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet",
            "RevenueFromContractWithCustomerIncludingAssessedTax"]
COGS_TAGS = ["CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold"]
OCF_TAGS = ["NetCashProvidedByUsedInOperatingActivities",
            "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"]
ASSET_TAGS = ["Assets"]
FORMS = {"10-K", "10-Q", "10-K/A", "10-Q/A", "20-F", "40-F"}


def _rows(facts: dict, tags: list[str], unit: str, ns: str = "us-gaap") -> pd.DataFrame:
    """把多个候选标签的数据合在一起；同一 (start, end) 保留最早申报的那条。"""
    g = facts.get("facts", {}).get(ns, {})
    out = []
    for pri, tag in enumerate(tags):
        for r in g.get(tag, {}).get("units", {}).get(unit, []):
            if r.get("form") not in FORMS or "filed" not in r or "end" not in r:
                continue
            out.append((r.get("start"), r["end"], r["filed"], float(r["val"]), pri))
    if not out:
        return pd.DataFrame(columns=["start", "end", "filed", "val", "days"])
    d = pd.DataFrame(out, columns=["start", "end", "filed", "val", "pri"])
    d["end"], d["filed"] = pd.to_datetime(d["end"]), pd.to_datetime(d["filed"])
    d["start"] = pd.to_datetime(d["start"])
    d["days"] = (d["end"] - d["start"]).dt.days
    d = d.sort_values(["filed", "pri"]).drop_duplicates(["start", "end"], keep="first")
    return d.drop(columns="pri")


def _duration(d: pd.DataFrame, lo: int, hi: int) -> pd.DataFrame:
    x = d[(d["days"] >= lo) & (d["days"] <= hi)]
    return x.sort_values("filed").drop_duplicates("end", keep="first").sort_values("end")


def _instant(d: pd.DataFrame) -> pd.DataFrame:
    x = d[d["start"].isna()]
    return x.sort_values("filed").drop_duplicates("end", keep="first").sort_values("end")


def quarterly_eps(facts: dict) -> pd.DataFrame:
    """季度 EPS（含由年报推出的 Q4），列：end, filed, val。"""
    r = _rows(facts, EPS_TAGS, "USD/shares")
    if r.empty:
        return r[["end", "filed", "val"]]
    q = _duration(r, 75, 105)[["end", "filed", "val"]]
    fy = _duration(r, 350, 380)
    extra = []
    for _, a in fy.iterrows():
        if (abs((q["end"] - a["end"]).dt.days) <= 10).any():
            continue  # 已经有这个季度
        win = q[(q["end"] > a["end"] - pd.Timedelta(days=300)) & (q["end"] < a["end"] - pd.Timedelta(days=60))]
        if len(win) == 3:
            extra.append({"end": a["end"], "filed": a["filed"], "val": a["val"] - win["val"].sum()})
    if extra:
        q = pd.concat([q, pd.DataFrame(extra)], ignore_index=True)
    return q.sort_values("end").reset_index(drop=True)


def sue_events(q: pd.DataFrame, min_hist: int = 4, window: int = 8) -> pd.DataFrame:
    """每个季度一条 SUE（申报日可用）。"""
    if len(q) < min_hist + 4:
        return pd.DataFrame(columns=["filed", "SUE"])
    q = q.sort_values("end").reset_index(drop=True)
    diffs = []
    for i, r in q.iterrows():
        prev = q[(q["end"] < r["end"] - pd.Timedelta(days=340)) & (q["end"] > r["end"] - pd.Timedelta(days=390))]
        diffs.append(r["val"] - prev["val"].iloc[-1] if len(prev) else np.nan)
    q["d"] = diffs
    out = []
    for i in range(len(q)):
        hist = q["d"].iloc[max(0, i - window):i].dropna()
        if len(hist) >= min_hist and pd.notna(q["d"].iloc[i]):
            sd = hist.std(ddof=1)
            if sd > 0:
                out.append({"filed": q["filed"].iloc[i], "SUE": float(np.clip(q["d"].iloc[i] / sd, -10, 10))})
    return pd.DataFrame(out)


def annual_events(facts: dict) -> pd.DataFrame:
    """年度因子事件：filed, 盈利能力, 应计质量, 资产增长, 净利润（给盈利收益率用）。"""
    ni = _duration(_rows(facts, NI_TAGS, "USD"), 350, 380)
    if ni.empty:
        return pd.DataFrame()
    gp = _duration(_rows(facts, GP_TAGS, "USD"), 350, 380)
    if gp.empty:
        rev = _duration(_rows(facts, REV_TAGS, "USD"), 350, 380)
        cogs = _duration(_rows(facts, COGS_TAGS, "USD"), 350, 380)
        gp = rev.merge(cogs[["end", "val"]], on="end", suffixes=("", "_c"))
        gp["val"] = gp["val"] - gp["val_c"]
    ocf = _duration(_rows(facts, OCF_TAGS, "USD"), 350, 380)
    assets = _instant(_rows(facts, ASSET_TAGS, "USD"))

    def near(df, end, tol=10):
        if df.empty:
            return np.nan
        m = df[abs((df["end"] - end).dt.days) <= tol]
        return float(m["val"].iloc[0]) if len(m) else np.nan

    out = []
    for _, r in ni.iterrows():
        a = near(assets, r["end"])
        a_prev = near(assets, r["end"] - pd.Timedelta(days=365), tol=20)
        if not a or np.isnan(a) or a <= 0:
            continue
        g, o = near(gp, r["end"]), near(ocf, r["end"])
        out.append({"filed": r["filed"], "净利润": r["val"],
                    "盈利能力": g / a if pd.notna(g) else np.nan,
                    "应计质量": -(r["val"] - o) / a if pd.notna(o) else np.nan,
                    "资产增长": -(a / a_prev - 1) if pd.notna(a_prev) and a_prev > 0 else np.nan})
    return pd.DataFrame(out)


def shares_events(facts: dict) -> pd.DataFrame:
    r = _rows(facts, ["EntityCommonStockSharesOutstanding"], "shares", ns="dei")
    if r.empty:
        return pd.DataFrame(columns=["filed", "shares"])
    r = r.sort_values("filed").groupby("filed", as_index=False)["val"].sum()  # 多类股相加
    return r.rename(columns={"val": "shares"})


def asof_panel(events: dict[str, pd.DataFrame], col: str, dates: pd.DatetimeIndex, max_age_days: int) -> pd.DataFrame:
    """把每只股票的事件表按"申报日 ≤ 调仓日"对齐到月度面板；太旧（超过 max_age_days）的视为缺失。"""
    left = pd.DataFrame({"date": pd.DatetimeIndex(dates).astype("datetime64[ns]")})
    cols = {}
    for tk, ev in events.items():
        if ev is None or ev.empty or col not in ev:
            continue
        e = ev[["filed", col]].dropna().sort_values("filed")
        if e.empty:
            continue
        e = e.rename(columns={"filed": "date"})
        e["date"] = e["date"].astype("datetime64[ns]")
        e["_t"] = e["date"]
        m = pd.merge_asof(left, e, on="date", direction="backward")
        age = (m["date"] - m["_t"]).dt.days
        cols[tk] = m[col].where(age <= max_age_days).to_numpy()
    return pd.DataFrame(cols, index=pd.DatetimeIndex(dates))
