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

from bisect import bisect_left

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
            out.append((r.get("start"), r["end"], r["filed"], float(r["val"]), pri, r.get("accn")))
    if not out:
        return pd.DataFrame(columns=["start", "end", "filed", "val", "days", "accession"])
    d = pd.DataFrame(out, columns=["start", "end", "filed", "val", "pri", "accession"])
    d["end"], d["filed"] = pd.to_datetime(d["end"]), pd.to_datetime(d["filed"])
    d["start"] = pd.to_datetime(d["start"])
    d["days"] = (d["end"] - d["start"]).dt.days
    d = d.sort_values(["filed", "pri", "accession"]).drop_duplicates(["start", "end"], keep="first")
    return d.drop(columns="pri")


def _duration(d: pd.DataFrame, lo: int, hi: int) -> pd.DataFrame:
    x = d[(d["days"] >= lo) & (d["days"] <= hi)]
    return x.sort_values("filed").drop_duplicates("end", keep="first").sort_values("end")


def _instant(d: pd.DataFrame) -> pd.DataFrame:
    x = d[d["start"].isna()]
    return x.sort_values("filed").drop_duplicates("end", keep="first").sort_values("end")


def quarterly_eps(facts: dict) -> pd.DataFrame:
    """季度 EPS 事件（含由年报推出的 Q4），保留来源 accession。"""
    r = _rows(facts, EPS_TAGS, "USD/shares")
    if r.empty:
        return r[["end", "filed", "val", "accession"]]
    q = _duration(r, 75, 105)[["end", "filed", "val", "accession"]]
    fy = _duration(r, 350, 380)
    extra = []
    for _, a in fy.iterrows():
        win = q[(q["end"] > a["end"] - pd.Timedelta(days=300)) & (q["end"] < a["end"] - pd.Timedelta(days=60))]
        win = win.sort_values("filed").drop_duplicates("end", keep="first")
        if len(win) == 3:
            filed = max(a["filed"], win["filed"].max())
            direct = (q["end"] - a["end"]).abs() <= pd.Timedelta(days=10)
            if not (direct & (q["filed"] <= filed)).any():
                extra.append({"end": a["end"], "filed": filed, "val": a["val"] - win["val"].sum(),
                              "accession": a["accession"]})
                # A later direct disclosure supersedes the estimate only once it is published.
                q.loc[direct, "end"] = a["end"]
    if extra:
        q = pd.concat([q, pd.DataFrame(extra)], ignore_index=True)
    return q.sort_values(["end", "filed"]).reset_index(drop=True)


def sue_events(q: pd.DataFrame, min_hist: int = 4, window: int = 8) -> pd.DataFrame:
    """Replay filing events so a later filing cannot change SUE on earlier dates."""
    if q.empty:
        return pd.DataFrame(columns=["filed", "period_end", "SUE"])
    known, known_accessions = {}, {}
    last = None
    out = []
    for filed, filings in q.groupby("filed", sort=True):
        known.update(zip(filings["end"], filings["val"]))
        if "accession" in filings:
            known_accessions.update(zip(filings["end"], filings["accession"]))
        if len(known) < min_hist + 4:
            continue
        ends = sorted(known)
        diffs = []
        for end in ends[-(window + 1):]:
            i = bisect_left(ends, end - pd.Timedelta(days=340)) - 1
            diff = known[end] - known[ends[i]] if i >= 0 and (end - ends[i]).days < 390 else np.nan
            diffs.append(diff)
        hist = np.asarray(diffs[:-1])
        hist = hist[np.isfinite(hist)]
        if len(hist) < max(min_hist, 2) or not np.isfinite(diffs[-1]):
            continue
        sd = hist.std(ddof=1)
        if sd > 0:
            value = float(np.clip(diffs[-1] / sd, -10, 10))
            event = (ends[-1], value)
            if event != last:
                out.append({"filed": filed, "period_end": ends[-1], "accession": known_accessions.get(ends[-1]), "SUE": value})
                last = event
    return pd.DataFrame(out, columns=["filed", "period_end", "accession", "SUE"])


def annual_events(facts: dict) -> pd.DataFrame:
    """年度因子事件：filed, 盈利能力, 应计质量, 资产增长, 净利润（给盈利收益率用）。"""
    ni = _duration(_rows(facts, NI_TAGS, "USD"), 350, 380)
    if ni.empty:
        return pd.DataFrame(columns=["filed", "period_end", "accession"])
    gp = _duration(_rows(facts, GP_TAGS, "USD"), 350, 380)
    if gp.empty:
        rev = _duration(_rows(facts, REV_TAGS, "USD"), 350, 380)
        cogs = _duration(_rows(facts, COGS_TAGS, "USD"), 350, 380)
        gp = rev.merge(cogs[["end", "val", "filed", "accession"]], on="end", suffixes=("", "_c"))
        gp["val"] = gp["val"] - gp["val_c"]
    ocf = _duration(_rows(facts, OCF_TAGS, "USD"), 350, 380)
    assets = _instant(_rows(facts, ASSET_TAGS, "USD"))

    def near(df, end, tol=10):
        """返回 (数值, 申报日, accession)；找不到返回空值。"""
        if df.empty:
            return np.nan, pd.NaT, None
        m = df[abs((df["end"] - end).dt.days) <= tol]
        if not len(m):
            return np.nan, pd.NaT, None
        f = m["filed"].iloc[0]
        acc = m["accession"].iloc[0] if "accession" in m else None
        if "filed_c" in m:  # 毛利由收入−成本推出：两者都申报了才可用
            f = max(f, m["filed_c"].iloc[0])
            if m["filed_c"].iloc[0] > m["filed"].iloc[0]:
                acc = m["accession_c"].iloc[0]
        return float(m["val"].iloc[0]), f, acc

    # 每个特征单独成一条事件，申报日 = 参与计算的所有字段里最晚的那个（Codex 审查 P0：
    # 以前只沿用净利润的申报日，晚申报的毛利、现金流、资产会被提前用上）
    out = []
    for _, r in ni.iterrows():
        a, fa, aa = near(assets, r["end"])
        a_prev, fp, ap = near(assets, r["end"] - pd.Timedelta(days=365), tol=20)
        if not a or np.isnan(a) or a <= 0:
            continue
        g, fg, ag = near(gp, r["end"])
        o, fo, ao = near(ocf, r["end"])
        out.append({"filed": r["filed"], "period_end": r["end"], "accession": r["accession"], "净利润": r["val"]})
        if pd.notna(g):
            out.append({"filed": max(fa, fg), "period_end": r["end"], "accession": ag if fg >= fa else aa, "盈利能力": g / a})
        if pd.notna(o):
            choices = [(r["filed"], r["accession"]), (fa, aa), (fo, ao)]
            acc = max(choices, key=lambda x: (x[0], str(x[1] or "")))[1]
            out.append({"filed": max(r["filed"], fa, fo), "period_end": r["end"], "accession": acc, "应计质量": -(r["val"] - o) / a})
        if pd.notna(a_prev) and a_prev > 0:
            out.append({"filed": max(fa, fp), "period_end": r["end"], "accession": aa if fa >= fp else ap, "资产增长": -(a / a_prev - 1)})
    return pd.DataFrame(out)


def shares_events(facts: dict) -> pd.DataFrame:
    r = _rows(facts, ["EntityCommonStockSharesOutstanding"], "shares", ns="dei")
    if r.empty:
        return pd.DataFrame(columns=["filed", "period_end", "accession", "shares"])
    r = r.sort_values("filed").groupby(["filed", "end", "accession"], as_index=False, dropna=False)["val"].sum()  # 多类股相加
    return r.rename(columns={"val": "shares", "end": "period_end"})


def asof_panel(events: dict[str, pd.DataFrame], col: str, dates: pd.DatetimeIndex, max_age_days: int) -> pd.DataFrame:
    """按可用日（有 provenance 时为 usable_from_session，否则为 filed）对齐事件。"""
    left = pd.DataFrame({"date": pd.DatetimeIndex(dates).astype("datetime64[ns]")})
    cols = {}
    for tk, ev in events.items():
        if ev is None or ev.empty or col not in ev:
            continue
        available = "usable_from_session" if "usable_from_session" in ev.columns else "filed"
        e = ev[[available, col]].dropna().sort_values(available)
        if e.empty:
            continue
        e = e.rename(columns={available: "date"})
        e["date"] = e["date"].astype("datetime64[ns]")
        e["_t"] = e["date"]
        m = pd.merge_asof(left, e, on="date", direction="backward")
        age = (m["date"] - m["_t"]).dt.days
        cols[tk] = m[col].where(age <= max_age_days).to_numpy()
    return pd.DataFrame(cols, index=pd.DatetimeIndex(dates))
