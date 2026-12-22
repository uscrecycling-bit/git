"""SEC companyfacts → 季度时点快照：每份 10-Q / 10-K 一行，过去 12 个月（TTM）口径。

时点规则：
  - 每个数字取“这份申报当天及以前”最新公布的版本（后来的重述不会倒流到以前）；
  - TTM = 上一财年 + 本年累计 − 去年同期累计；凑不齐就留空，不估；
  - 可用日 = SEC 受理日之后的第一个交易日；8-K（2.02 项）业绩公告日另外记录，只作参考，不提前使用数字。"""
from __future__ import annotations

import pandas as pd

FORMS = {"10-K", "10-Q", "10-K/A", "10-Q/A", "10-KT", "10-QT", "S-1", "S-1/A", "424B4", "424B1", "20-F", "40-F"}
REPORTS = {"10-K", "10-Q", "10-KT", "10-QT", "20-F", "40-F", "424B4", "424B1", "S-1/A", "S-1"}
CORE = "us-gaap"

FLOW = {   # 期间数（TTM）；按顺序取第一个能算出来的科目
    "rev": ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "RevenuesNetOfInterestExpense", "SalesRevenueNet", "RevenueFromContractWithCustomerIncludingAssessedTax",
            "RegulatedAndUnregulatedOperatingRevenue"],
    "gross": ["GrossProfit"],
    "cogs": ["CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold"],
    "ebit": ["OperatingIncomeLoss"],
    "pretax": ["IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
               "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments"],
    "interest": ["InterestExpense", "InterestExpenseNonoperating", "InterestExpenseDebt"],
    "ni": ["NetIncomeLossAvailableToCommonStockholdersBasic", "NetIncomeLoss", "ProfitLoss"],
    "cfo": ["NetCashProvidedByUsedInOperatingActivities", "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"],
    "capex": ["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets", "PaymentsToAcquireOtherPropertyPlantAndEquipment"],
    "da": ["DepreciationDepletionAndAmortization", "DepreciationAmortizationAndAccretionNet", "DepreciationAndAmortization", "Depreciation"],
    "sbc": ["ShareBasedCompensation"],
    "div": ["PaymentsOfDividendsCommonStock", "PaymentsOfDividends"],
}
STOCK = {  # 时点数；同组相加，组内取第一个有的
    "cash": [["CashAndCashEquivalentsAtCarryingValue", "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"]],
    "st_inv": [["ShortTermInvestments", "MarketableSecuritiesCurrent", "AvailableForSaleSecuritiesDebtSecuritiesCurrent", "DebtSecuritiesAvailableForSaleExcludingAccruedInterestCurrent"]],
    "lt_inv": [["MarketableSecuritiesNoncurrent", "AvailableForSaleSecuritiesDebtSecuritiesNoncurrent", "DebtSecuritiesAvailableForSaleExcludingAccruedInterestNoncurrent"]],
    "debt_lt": [["LongTermDebtNoncurrent", "LongTermDebtAndCapitalLeaseObligations", "LongTermDebt", "SeniorLongTermNotes", "ConvertibleNotesPayableNoncurrent"]],
    "debt_st": [["LongTermDebtCurrent", "DebtCurrent", "LongTermDebtAndCapitalLeaseObligationsCurrent"], ["CommercialPaper", "ShortTermBorrowings"]],
    "pref": [["PreferredStockValue", "PreferredStockValueOutstanding"]],
    "minority": [["MinorityInterest"]],
    "equity": [["StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"]],
    "goodwill": [["Goodwill"]],
    "assets": [["Assets"]],
}
EPS = ["EarningsPerShareDiluted", "EarningsPerShareBasicAndDiluted"]
DIL = ["WeightedAverageNumberOfDilutedSharesOutstanding", "WeightedAverageNumberOfSharesOutstandingBasic"]
COLUMNS = ["period_end", "filed", "form", "accession", *FLOW, *STOCK, "eps", "rev_q", "rev_q_prev", "ni_q", "shares_diluted", "shares_out", "tags"]


def _index(facts: dict, tag: str, unit: str, ns: str = CORE) -> dict:
    """{(start, end): [(filed, value), …]}，按申报日排序。"""
    out: dict = {}
    for r in facts.get("facts", {}).get(ns, {}).get(tag, {}).get("units", {}).get(unit, []):
        if r.get("form") in FORMS and r.get("filed") and r.get("end") and r.get("val") is not None:
            out.setdefault((r.get("start"), r["end"]), []).append((r["filed"], float(r["val"])))
    for v in out.values():
        v.sort(key=lambda x: x[0])
    return out


def _known(ix: dict, asof: str) -> dict:
    """asof 当天及以前公布的最新版本：{(start, end): value}。"""
    out = {}
    for k, v in ix.items():
        x = [val for f, val in v if f <= asof]
        if x:
            out[k] = x[-1]
    return out


def _d(s) -> pd.Timestamp:
    return pd.Timestamp(s)


def ttm(known: dict, end: str) -> float | None:
    """TTM：年报直接用；否则 上一财年 + 累计 − 去年同期累计；再不行用四个单季相加。"""
    e = _d(end)
    dur = [((_d(b) - _d(a)).days, _d(a), _d(b), v) for (a, b), v in known.items() if a]
    cur = sorted((x for x in dur if abs((x[2] - e).days) <= 3 and x[0] <= 380), key=lambda x: -x[0])
    for n, s, _, v in cur:
        if n >= 350:
            return v
        if n < 75:
            continue
        fy = [x for x in dur if 350 <= x[0] <= 380 and abs((s - x[2]).days) <= 8]
        prev = [x for x in dur if abs(x[0] - n) <= 10 and abs((e - x[2]).days - 365) <= 12]
        if fy and prev:
            return fy[0][3] + v - prev[0][3]
    q, t = [], e
    for _ in range(4):
        hit = [x for x in dur if 75 <= x[0] <= 105 and abs((x[2] - t).days) <= 12]
        if not hit:
            return None
        q.append(hit[0][3])
        t = hit[0][1] - pd.Timedelta(days=1)
    return sum(q)


def quarter(known: dict, end: str, back: int = 0) -> float | None:
    """单季值；back=1 表示去年同季。年报那一季用 全年 − 前九个月。"""
    e = _d(end) - pd.Timedelta(days=365 * back)
    dur = [((_d(b) - _d(a)).days, _d(a), _d(b), v) for (a, b), v in known.items() if a]
    hit = [x for x in dur if 75 <= x[0] <= 105 and abs((x[2] - e).days) <= 12]
    if hit:
        return hit[0][3]
    fy = [x for x in dur if 350 <= x[0] <= 380 and abs((x[2] - e).days) <= 12]
    if fy:
        nine = [x for x in dur if 255 <= x[0] <= 290 and abs((x[1] - fy[0][1]).days) <= 8]
        if nine:
            return fy[0][3] - nine[0][3]
    return None


def _instant(known: dict, end: str) -> float | None:
    for (a, b), v in known.items():
        if not a and abs((_d(b) - _d(end)).days) <= 3:
            return v
    return None


def snapshots(facts: dict) -> pd.DataFrame:
    """一家公司全部季度快照。同一报告期只保留第一次申报（后来的 10-Q/A 不倒流）。"""
    fx = {k: [(t, _index(facts, t, "USD")) for t in v] for k, v in FLOW.items()}
    sx = {k: [[(t, _index(facts, t, "USD")) for t in g] for g in v] for k, v in STOCK.items()}
    ex = [_index(facts, t, "USD/shares") for t in EPS]
    dx = [_index(facts, t, "shares") for t in DIL]
    # 报告清单：每个 accession 的报告期 = 该申报里资产负债表科目的最晚日期
    rep: dict = {}
    for tag in ("Assets", "StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest", "CashAndCashEquivalentsAtCarryingValue"):
        for r in facts.get("facts", {}).get(CORE, {}).get(tag, {}).get("units", {}).get("USD", []):
            if r.get("form") in REPORTS and r.get("accn"):
                a = rep.setdefault(r["accn"], {"filed": r["filed"], "form": r["form"], "end": r["end"]})
                a["end"] = max(a["end"], r["end"])
    dei = facts.get("facts", {}).get("dei", {}).get("EntityCommonStockSharesOutstanding", {}).get("units", {}).get("shares", [])
    rows, seen = [], set()
    for acc, a in sorted(rep.items(), key=lambda x: (x[1]["filed"], x[1]["end"])):
        if a["end"] in seen or (_d(a["filed"]) - _d(a["end"])).days > 200:
            continue
        seen.add(a["end"])
        row = {"period_end": a["end"], "filed": a["filed"], "form": a["form"], "accession": acc}
        tags = {}
        for k, cand in fx.items():
            row[k] = None
            for t, ix in cand:
                v = ttm(_known(ix, a["filed"]), a["end"]) if ix else None
                if v is not None:
                    row[k], tags[k] = v, t
                    break
        for k, groups in sx.items():
            got = []
            for g in groups:
                for t, ix in g:
                    v = _instant(_known(ix, a["filed"]), a["end"]) if ix else None
                    if v is not None:
                        got.append(v)
                        tags.setdefault(k, t)
                        break
            row[k] = sum(got) if got else None
        if row["gross"] is None and None not in (row["rev"], row["cogs"]):
            row["gross"], tags["gross"] = row["rev"] - row["cogs"], "rev-cogs"
        row["eps"] = next((v for ix in ex if ix and (v := ttm(_known(ix, a["filed"]), a["end"])) is not None), None)
        rq = dict(fx["rev"]).get(tags.get("rev"), {})
        nq = dict(fx["ni"]).get(tags.get("ni"), {})
        row["rev_q"], row["rev_q_prev"] = quarter(_known(rq, a["filed"]), a["end"]), quarter(_known(rq, a["filed"]), a["end"], 1)
        row["ni_q"] = quarter(_known(nq, a["filed"]), a["end"])
        dil = [(quarter_shares(_known(ix, a["filed"]), a["end"])) for ix in dx if ix]
        row["shares_diluted"] = next((v for v in dil if v), None)
        out = [r["val"] for r in dei if r.get("accn") == acc]
        row["shares_out"] = float(sum({(r["end"], r["val"]): r["val"] for r in dei if r.get("accn") == acc}.values())) if out else None
        row["tags"] = ";".join(f"{k}={v}" for k, v in sorted(tags.items()))
        rows.append(row)
    return pd.DataFrame(rows, columns=COLUMNS)


def quarter_shares(known: dict, end: str) -> float | None:
    """最近一期的加权稀释股数（优先单季，没有就用最短的累计期）。"""
    hit = sorted(((_d(b) - _d(a)).days, v) for (a, b), v in known.items() if a and abs((_d(b) - _d(end)).days) <= 3)
    return hit[0][1] if hit else None


def usable_from(accepted_at, sessions: pd.DatetimeIndex) -> pd.Timestamp | None:
    """受理时间（UTC）→ 美东日期 → 之后第一个交易日。"""
    if not accepted_at:
        return None
    t = pd.Timestamp(accepted_at)
    t = t.tz_localize("UTC") if t.tzinfo is None else t
    d = t.tz_convert("America/New_York").normalize().tz_localize(None)
    i = sessions.searchsorted(d, side="right")
    return sessions[i] if i < len(sessions) else None


def earnings_8k(recent: dict, period_end: str, filed: str) -> str | None:
    """报告期结束到 10-Q/10-K 申报之间，最早一份含 2.02 项（业绩公告）的 8-K 申报日。"""
    z = [d for f, d, it in zip(recent.get("form", []), recent.get("filingDate", []), recent.get("items", [])) if f == "8-K" and "2.02" in str(it) and period_end < d <= filed]
    return min(z) if z else None
