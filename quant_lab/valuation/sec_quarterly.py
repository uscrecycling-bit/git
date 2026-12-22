"""SEC companyfacts → 每次申报一行的“当时可见”季度快照（TTM）。纯函数，可测试；下载在 scripts/build_valuation_fundamentals.py。

时点规则：
- 每一行只用当次申报日（含）以前已经申报的数字；以后的重述不会改写历史行。
- 同一期间多次申报，只取第一次公布的（和 quant_lab/fundamentals_pit.py 一致）。
- 可用日 = SEC 接受时间之后的下一个交易日。8-K（第 2.02 项）的业绩公布日另存，只作信息；数字仍以 10-Q / 10-K 为准。
TTM = 最近财年 + 本年累计 − 去年同期累计；缺任何一项就留空，不估。"""
from __future__ import annotations

import numpy as np
import pandas as pd

PERIODIC = ("10-K", "10-Q", "10-K/A", "10-Q/A", "20-F", "40-F", "10-KT", "10-QT")
OFFERING = ("S-1", "S-1/A", "424B4", "424B3", "424B1")        # 新上市公司第一份 10-Q 之前只有招股书
DUR = {   # 累计 / 期间项；按顺序取第一个有值的标签
    "营收": ["RevenuesNetOfInterestExpense", "Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",   # 总营收优先：合同收入不含套期和租赁（VST 差 6%）
          "SalesRevenueNet", "RevenueFromContractWithCustomerIncludingAssessedTax", "RegulatedAndUnregulatedOperatingRevenue"],
    "营业成本": ["CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold", "CostOfGoodsAndServiceExcludingDepreciationDepletionAndAmortization"],
    "毛利": ["GrossProfit"],
    "营业利润": ["OperatingIncomeLoss"],
    "净利润": ["NetIncomeLossAvailableToCommonStockholdersBasic", "NetIncomeLoss", "ProfitLoss"],
    "经营现金流": ["NetCashProvidedByUsedInOperatingActivities", "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"],
    "资本支出": ["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets", "PaymentsToAcquireOtherPropertyPlantAndEquipment", "PaymentsToAcquireRealEstateInvestmentProperty"],
    "折旧摊销": ["DepreciationDepletionAndAmortization", "DepreciationAmortizationAndAccretionNet", "DepreciationAndAmortization", "DepreciationAmortizationAndOther", "Depreciation"],
    "股权激励": ["ShareBasedCompensation", "AllocatedShareBasedCompensationExpense"],
    "利息支出": ["InterestExpense", "InterestExpenseNonoperating", "InterestExpenseDebt"],
    "现金股息": ["PaymentsOfDividendsCommonStock", "PaymentsOfDividends"],
}
PER_SHARE = {"每股收益": ["EarningsPerShareDiluted", "EarningsPerShareBasicAndDiluted", "EarningsPerShareBasic"], "每股股息": ["CommonStockDividendsPerShareDeclared", "CommonStockDividendsPerShareCashPaid"]}
INST = {
    "总资产": ["Assets"], "股东权益": ["StockholdersEquity"], "优先股": ["PreferredStockValue", "PreferredStockValueOutstanding"], "少数股东权益": ["MinorityInterest"], "权益含少数": ["StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"], "商誉": ["Goodwill"],
    "现金等价物": ["CashAndCashEquivalentsAtCarryingValue", "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"],
    "短期投资": ["MarketableSecuritiesCurrent", "ShortTermInvestments", "AvailableForSaleSecuritiesDebtSecuritiesCurrent", "DebtSecuritiesAvailableForSaleExcludingAccruedInterestCurrent"],
    "短期债券": ["DebtSecuritiesCurrent"], "流通股票": ["EquitySecuritiesFvNi", "EquitySecuritiesFvNiCurrent"],     # NVDA 2026 起把短期投资拆成两行
    "长期有价证券": ["MarketableSecuritiesNoncurrent", "AvailableForSaleSecuritiesDebtSecuritiesNoncurrent"],
    "长期负债": ["LongTermDebtNoncurrent", "LongTermDebtAndCapitalLeaseObligations", "LongTermDebtAndFinanceLeaseObligationsNoncurrent", "LongTermNotesPayable"],
    "一年内到期负债": ["LongTermDebtCurrent", "LongTermDebtAndCapitalLeaseObligationsCurrent", "DebtCurrent"],
    "短期借款": ["CommercialPaper", "ShortTermBorrowings", "OtherShortTermBorrowings"],
    "负债合计标签": ["LongTermDebt", "DebtInstrumentCarryingAmount"],
    "非流通股权投资": ["EquitySecuritiesWithoutReadilyDeterminableFairValueAmount", "OtherLongTermInvestments", "LongTermInvestments", "EquityMethodInvestments"],
}
WSH = ["WeightedAverageNumberOfDilutedSharesOutstanding", "WeightedAverageNumberOfSharesOutstandingBasic"]
KEY = ("营收", "净利润", "经营现金流")
BANK_SIC = {6021, 6022, 6029, 6035, 6036, 6199, 6211}
POWER_SIC = {4911, 4931, 4991, 4932}


def business_of(sic) -> str:
    s = int(sic) if str(sic).isdigit() else 0
    return "bank" if s in BANK_SIC else "reit" if s == 6798 else "power" if s in POWER_SIC else "insurance" if 6300 <= s < 6500 else "corp"


def _norm(acc) -> str:
    return str(acc).replace("-", "")


def rows(facts: dict, tags: list[str], unit: str, ns: str = "us-gaap", forms=PERIODIC + OFFERING) -> pd.DataFrame:
    g = facts.get("facts", {}).get(ns, {})
    out = [(r.get("start"), r["end"], r["filed"], float(r["val"]), i, _norm(r.get("accn")), r["form"])
           for i, tag in enumerate(tags) for r in g.get(tag, {}).get("units", {}).get(unit, []) if r.get("form") in forms and "filed" in r and "end" in r]
    d = pd.DataFrame(out, columns=["start", "end", "filed", "val", "pri", "accn", "form"])
    for c in ("start", "end", "filed"):
        d[c] = pd.to_datetime(d[c])
    d["days"] = (d["end"] - d["start"]).dt.days
    return d.sort_values(["filed", "pri"], kind="stable").drop_duplicates(["start", "end"], keep="first")


class Arr:
    """rows() 的 numpy 版：天数用整数，查找比 pandas 快一两个数量级。"""

    def __init__(self, d: pd.DataFrame):
        day = lambda c: d[c].to_numpy("datetime64[D]").astype("int64")  # noqa: E731
        self.start, self.end, self.filed = day("start"), day("end"), day("filed")
        self.inst = d["start"].isna().to_numpy()
        self.days = np.where(self.inst, -1, self.end - self.start)
        self.val = d["val"].to_numpy(float)

    def upto(self, filed) -> "Arr":
        m, o = self.filed <= _day(filed), object.__new__(Arr)
        for k in ("start", "end", "filed", "inst", "days", "val"):
            setattr(o, k, getattr(self, k)[m])
        return o


def _day(t) -> int:
    return int(np.datetime64(pd.Timestamp(t), "D").astype("int64"))


def _arr(d) -> Arr:
    return d if isinstance(d, Arr) else Arr(d)


def _pick(d: Arr, end: int, lo, hi, tol=12) -> int | None:
    m = np.flatnonzero((np.abs(d.end - end) <= tol) & (d.days >= lo) & (d.days <= hi))
    return int(m[0]) if len(m) else None


def ttm(d, end) -> float:
    """d 已按“当时可见”截断。"""
    d, end = _arr(d), _day(end)
    m = np.flatnonzero((np.abs(d.end - end) <= 7) & (d.days >= 0) & (d.days <= 380))
    if not len(m):
        return np.nan
    c = m[np.argmax(d.days[m])]
    if d.days[c] >= 350:
        return float(d.val[c])
    fy = _pick(d, d.start[c] - 1, 350, 380)
    prev = _pick(d, d.end[c] - 365, d.days[c] - 14, d.days[c] + 14)
    if fy is not None and prev is not None:
        return float(d.val[fy] + d.val[c] - d.val[prev])
    q = [_quarter(d, end - 91 * k) for k in range(4)]
    return float(sum(q)) if all(np.isfinite(v) for v in q) else np.nan


def _quarter(d: Arr, end: int) -> float:
    x = _pick(d, end, 75, 105)
    if x is not None:
        return float(d.val[x])
    fy = _pick(d, end, 350, 380)
    nine = None if fy is None else _pick(d, d.end[fy] - 91, 255, 290, tol=16)
    return float(d.val[fy] - d.val[nine]) if nine is not None else np.nan


def quarter(d, end) -> float:
    return _quarter(_arr(d), _day(end))


def instant(d, end) -> float:
    d = _arr(d)
    m = np.flatnonzero(d.inst & (np.abs(d.end - _day(end)) <= 7))
    return float(d.val[m[0]]) if len(m) else np.nan


def snapshots(facts: dict, meta: dict[str, dict], sessions: pd.DatetimeIndex, announce: list[tuple] = ()) -> pd.DataFrame:
    """meta：accession → {accepted_at, form, …}；announce：[(申报日, 接受时间)]，8-K 第 2.02 项。"""
    dur = {k: rows(facts, v, "USD") for k, v in DUR.items()}
    dur |= {k: rows(facts, v, "USD/shares") for k, v in PER_SHARE.items()}
    ins = {k: rows(facts, v, "USD") for k, v in INST.items()}
    dur, ins = {k: Arr(v) for k, v in dur.items()}, {k: Arr(v) for k, v in ins.items()}
    wsh = rows(facts, WSH, "shares")
    dei = rows(facts, ["EntityCommonStockSharesOutstanding"], "shares", ns="dei")
    base = pd.concat([rows(facts, DUR["营收"], "USD"), rows(facts, DUR["净利润"], "USD")])
    base = base[base["days"].between(75, 380)]
    out = []
    has_periodic = False
    for (filed, accn), g in base.groupby(["filed", "accn"], sort=True):
        form, end = g["form"].iloc[0], g["end"].max()
        if out and end < out[-1]["period_end"]:
            continue                                      # 补报旧期间
        if form in OFFERING and has_periodic:
            continue
        has_periodic |= form in PERIODIC
        m = meta.get(accn) or {}
        if not m.get("accepted_at"):
            continue                                      # 没有接受时间就不猜
        acc_ny = pd.Timestamp(m["accepted_at"]).tz_convert("America/New_York").normalize().tz_localize(None)
        nxt = sessions[sessions > acc_ny]
        if not len(nxt):
            continue
        r = {"period_end": end, "form": form, "accession": accn, "filed": filed, "accepted_at": m["accepted_at"], "usable_from": nxt[0]}
        ann = [a for a in announce if end < pd.Timestamp(a[0]) <= filed]
        r["业绩公布日_8K"] = pd.Timestamp(ann[0][0]) if ann else pd.NaT
        for k, d in dur.items():
            v = d.upto(filed)
            r[k] = ttm(v, end)
            if k in ("营收", "净利润", "营业利润", "毛利"):
                r[k + "_季"] = quarter(v, end)
                r[k + "_去年TTM"] = ttm(v, end - pd.Timedelta(days=365))
            if k in ("营收", "净利润"):
                r[k + "_去年季"] = quarter(v, end - pd.Timedelta(days=365))
        if not np.isfinite(r["毛利"]) and np.isfinite(r["营收"]) and np.isfinite(r["营业成本"]):
            r["毛利"] = r["营收"] - r["营业成本"]
        for k, d in ins.items():
            r[k] = instant(d.upto(filed), end)
        fin = np.isfinite
        if not fin(r["股东权益"]) and fin(r["权益含少数"]):
            r["股东权益"] = r["权益含少数"] - (r["少数股东权益"] if fin(r["少数股东权益"]) else 0)
        if not fin(r["短期投资"]) and fin(r["短期债券"]):
            r["短期投资"] = r["短期债券"] + (r["流通股票"] if fin(r["流通股票"]) else 0)
        w = wsh[wsh["filed"] <= filed]
        w = w[(abs((w["end"] - end).dt.days) <= 7)]
        r["稀释股数"] = float(w.loc[w["days"].idxmin(), "val"]) if len(w) else np.nan
        e = dei[(dei["filed"] <= filed) & (dei["accn"] == accn)]
        r["封面股数"] = float(e["val"].max()) if len(e) else np.nan
        out.append(r)
    d = pd.DataFrame(out)
    if d.empty:
        return d
    d["自由现金流"] = d["经营现金流"] - d["资本支出"]
    d["缺失"] = d.apply(lambda x: "、".join(k for k in ("营收", "营业利润", "净利润", "经营现金流", "资本支出", "折旧摊销", "股东权益", "稀释股数") if not np.isfinite(x[k])), axis=1)
    return d.drop_duplicates(["period_end"], keep="first").reset_index(drop=True)
