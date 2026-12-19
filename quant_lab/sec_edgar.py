"""SEC EDGAR 资金流数据（对应 6A 里的 MA）：Form 4 内部人交易、13F 机构持仓。

和 Megapro 原脚本的区别：
- 用 SEC 官方免费接口（data.sec.gov），不用无头浏览器爬网页、不伪装 User-Agent。
  SEC 要求在 User-Agent 里写明身份，例如 "Zhang San zhangsan@example.com"，
  并且每秒不超过 10 次请求。请设置环境变量 SEC_USER_AGENT。
- 直接解析 XML 原文件，不解析渲染后的 HTML，字段不会因为网页改版而错位。
- Form 4 只把交易代码 P（公开市场买入）算作买入、S（公开市场卖出）算作卖出。
  原脚本把 A（公司授予的股票奖励）也当成"买入"，这会严重污染信号。
- 回测时按"申报日"对齐，而不是交易日：交易发生后最多 2 个工作日才公开，
  用交易日会偷看未来。
- 13F 的 value 字段：2023-01-03 之前单位是千美元，之后是美元，这里自动换算。
"""
from __future__ import annotations

import os
import time
import json
from email.utils import parsedate_to_datetime
import xml.etree.ElementTree as ET

import pandas as pd

SEC_13F_DOLLAR_SWITCH = pd.Timestamp("2023-01-03")
_last_call = [0.0]


# ---------------- 网络部分 ----------------

def _get(url: str) -> bytes:
    import requests  # 延迟导入：只解析本地文件时不需要

    ua = os.environ.get("SEC_USER_AGENT")
    if not ua:
        raise RuntimeError('请先设置环境变量 SEC_USER_AGENT，例如 "Zhang San zhangsan@example.com"')
    # Only retry transient transport failures, rate limiting, and server errors.
    # Permanent client errors (notably 404/403) should not be amplified.
    for attempt in range(5):
        wait = 0.12 - (time.time() - _last_call[0])
        if wait > 0:
            time.sleep(wait)
        try:
            r = requests.get(url, headers={"User-Agent": ua, "Accept-Encoding": "gzip, deflate"}, timeout=30)
            _last_call[0] = time.time()
            r.raise_for_status()
            return r.content
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else None
            transient = status in {408, 425, 429} or (status is not None and status >= 500)
            retry_after = exc.response.headers.get("Retry-After") if exc.response is not None else None
            if not transient or attempt == 4:
                raise
            try:
                if retry_after:
                    try:
                        delay = max(0.0, float(retry_after))
                    except ValueError:
                        retry_at = parsedate_to_datetime(retry_after)
                        delay = max(0.0, retry_at.timestamp() - time.time())
                    delay = min(60.0, delay)
                else:
                    delay = 0.5 * (2 ** attempt)
            except (TypeError, ValueError, OverflowError):
                delay = 0.5 * (2 ** attempt)
            time.sleep(delay)
        except (requests.Timeout, requests.ConnectionError):
            _last_call[0] = time.time()
            if attempt == 4:
                raise
            time.sleep(0.5 * (2 ** attempt))
    raise RuntimeError("SEC request retry loop exhausted")


def _accession_key(value: str) -> str:
    return str(value).replace("-", "").strip()


def _submission_records(payload: dict) -> list[dict]:
    """Flatten one SEC submissions response (recent or archived) by accession."""
    recent = payload.get("filings", {}).get("recent", payload)
    if not isinstance(recent, dict):
        return []
    accessions = recent.get("accessionNumber", [])
    dates = recent.get("filingDate", [])
    accepted = recent.get("acceptanceDateTime", [])
    periods = recent.get("reportDate", [])
    forms = recent.get("form", [])
    out = []
    for i, acc in enumerate(accessions):
        if not acc:
            continue
        out.append({
            "accession": _accession_key(acc),
            "filed": dates[i] if i < len(dates) else None,
            "accepted_at": accepted[i] if i < len(accepted) else None,
            "period_end": periods[i] if i < len(periods) else None,
            "form": forms[i] if i < len(forms) else None,
        })
    return out


def submission_metadata_by_cik(cik: int, required_accessions: set[str] | None = None) -> dict[str, dict]:
    """Get filing dates, report periods and acceptance timestamps for XBRL accessions.

    The SEC submissions endpoint keeps only a recent window in ``recent`` and points
    older filings to supplemental JSON files. Fetch only historical files needed to
    resolve the XBRL accessions, rather than silently assigning a guessed timestamp.
    """
    cik = int(cik)
    payload = json.loads(_get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json"))
    records = _submission_records(payload)
    found = {r["accession"]: r for r in records}
    wanted = {_accession_key(a) for a in (required_accessions or set())}
    missing = wanted - found.keys()
    for item in payload.get("filings", {}).get("files", []):
        name = item.get("name")
        if not name or not missing:
            continue
        # Filing dates in accession numbers encode their filing year. This skips
        # unrelated history shards while still covering old companyfacts facts.
        years = {f"20{a[10:12]}" for a in missing if len(a) >= 12 and a[10:12].isdigit()}
        filing_from = str(item.get("filingFrom", ""))[:4]
        filing_to = str(item.get("filingTo", "9999"))[:4]
        if years and not any(filing_from <= year <= filing_to for year in years):
            continue
        archived = json.loads(_get(f"https://data.sec.gov/submissions/{name}"))
        for row in _submission_records(archived):
            if row["accession"] in missing:
                found[row["accession"]] = row
        missing = wanted - found.keys()
    return found


def accession_numbers(facts: dict) -> set[str]:
    """Distinct XBRL accession numbers needed to resolve a company's PIT events."""
    out = set()
    for namespace in facts.get("facts", {}).values():
        for concept in namespace.values():
            for values in concept.get("units", {}).values():
                for row in values:
                    acc = row.get("accn")
                    if acc and row.get("form") in {"10-K", "10-Q", "10-K/A", "10-Q/A", "20-F", "40-F"}:
                        out.add(_accession_key(acc))
    return out


def ticker_to_cik(ticker: str) -> int:
    import json

    table = json.loads(_get("https://www.sec.gov/files/company_tickers.json"))
    for row in table.values():
        if row["ticker"].upper() == ticker.upper():
            return int(row["cik_str"])
    raise KeyError(f"找不到 {ticker} 的 CIK")


def list_filings(cik: int, form: str = "4") -> pd.DataFrame:
    """列出某公司最近的申报（submissions 接口的 recent 部分，大约最近 1000 份）。"""
    import json

    data = json.loads(_get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json"))
    recent = pd.DataFrame(data["filings"]["recent"])
    out = recent[recent["form"] == form].copy()
    out["filingDate"] = pd.to_datetime(out["filingDate"])
    acc = out["accessionNumber"].str.replace("-", "", regex=False)
    doc = out["primaryDocument"].str.split("/").str[-1]  # 去掉 xslF345X05/ 之类的渲染前缀
    out["xml_url"] = [
        f"https://www.sec.gov/Archives/edgar/data/{cik}/{a}/{d}" for a, d in zip(acc, doc)
    ]
    return out[["filingDate", "accessionNumber", "xml_url"]].reset_index(drop=True)


def fetch_insider_trades(ticker: str, max_filings: int = 200) -> pd.DataFrame:
    """下载某只股票最近的 Form 4，并解析成交易表。"""
    cik = ticker_to_cik(ticker)
    filings = list_filings(cik, "4").head(max_filings)
    frames = []
    for _, f in filings.iterrows():
        try:
            df = parse_form4(_get(f["xml_url"]))
        except Exception as e:  # 个别文件格式异常时跳过，不中断整体
            print(f"跳过 {f['xml_url']}: {e}")
            continue
        df["filingDate"] = f["filingDate"]
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def fetch_company_facts_by_cik(cik: int) -> dict:
    import json

    return json.loads(_get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{int(cik):010d}.json"))


def fetch_company_facts(ticker: str) -> dict:
    """下载一家公司全部 XBRL 财报数据（免费，来自 10-K / 10-Q）。"""
    import json

    cik = ticker_to_cik(ticker)
    return json.loads(_get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"))


# 同一个科目，不同公司、不同年份可能用不同的标签，按顺序取第一个有数据的
FACT_TAGS = {
    "revenue": ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues",
                "SalesRevenueNet", "RevenueFromContractWithCustomerIncludingAssessedTax"],
    "gross_profit": ["GrossProfit"],
    "operating_income": ["OperatingIncomeLoss"],
    "net_income": ["NetIncomeLoss"],
    "equity": ["StockholdersEquity"],
    "assets": ["Assets"],
}


def annual_fundamentals(facts: dict) -> pd.DataFrame:
    """从 companyfacts 提取年度数据。每行 = 一个财年，带上"申报日"，回测时按申报日使用。

    返回列：fiscal_end, filed, revenue, gross_profit, operating_income, net_income, equity, assets
    """
    gaap = facts.get("facts", {}).get("us-gaap", {})
    out: dict[str, pd.DataFrame] = {}
    for name, tags in FACT_TAGS.items():
        rows = []
        for tag in tags:
            for r in gaap.get(tag, {}).get("units", {}).get("USD", []):
                if r.get("form") != "10-K":
                    continue
                end = pd.Timestamp(r["end"])
                if "start" in r:  # 利润表科目：只要约一整年的区间
                    days = (end - pd.Timestamp(r["start"])).days
                    if not 350 <= days <= 380:
                        continue
                rows.append({"fiscal_end": end, "filed": pd.Timestamp(r["filed"]), name: float(r["val"])})
            if rows:
                break
        if rows:
            df = pd.DataFrame(rows).sort_values("filed")
            # 同一财年多次申报（后来的 10-K 会重述旧年份），只保留第一次公布的数字：那才是当时能看到的
            out[name] = df.drop_duplicates("fiscal_end", keep="first")
    if not out:
        return pd.DataFrame()
    # 总股本（用来算市值和估值），在 dei 命名空间、单位是 shares
    srows = []
    for r in facts.get("facts", {}).get("dei", {}).get("EntityCommonStockSharesOutstanding", {}).get("units", {}).get("shares", []):
        if r.get("form") == "10-K":
            srows.append({"filed": pd.Timestamp(r["filed"]), "shares": float(r["val"])})
    merged = None
    for name, df in out.items():
        df = df[["fiscal_end", "filed", name]]
        if merged is None:
            merged = df
        else:
            merged = merged.merge(df.drop(columns="filed"), on="fiscal_end", how="outer")
    merged = merged.sort_values("filed")
    if srows:
        sh = pd.DataFrame(srows).groupby("filed").last().reset_index().sort_values("filed")
        merged = pd.merge_asof(merged.dropna(subset=["filed"]), sh, on="filed", direction="backward")
    return merged.sort_values("fiscal_end").reset_index(drop=True)


# ---------------- 解析部分（不需要联网，可单独测试） ----------------

def _strip_ns(root: ET.Element) -> ET.Element:
    for el in root.iter():
        if isinstance(el.tag, str) and "}" in el.tag:
            el.tag = el.tag.split("}", 1)[1]
    return root


def _val(node, path, cast=str, default=None):
    el = node.find(path)
    if el is None:
        return default
    v = el.find("value")
    text = (v.text if v is not None else el.text) or ""
    text = text.strip()
    if text == "":
        return default
    try:
        return cast(text)
    except ValueError:
        return default


def parse_form4(xml: bytes | str) -> pd.DataFrame:
    """解析一份 Form 4 XML，返回非衍生品交易表（每行一笔）。"""
    root = _strip_ns(ET.fromstring(xml))
    owner = root.find("reportingOwner")
    rel = owner.find("reportingOwnerRelationship") if owner is not None else None

    def flag(name):
        return _val(rel, name, str, "0") in ("1", "true", "True") if rel is not None else False

    base = {
        "ticker": (_val(root, "issuer/issuerTradingSymbol") or "").upper(),
        "issuerCik": _val(root, "issuer/issuerCik", int),
        "ownerCik": _val(owner, "reportingOwnerId/rptOwnerCik", int) if owner is not None else None,
        "ownerName": _val(owner, "reportingOwnerId/rptOwnerName") if owner is not None else None,
        "isDirector": flag("isDirector"),
        "isOfficer": flag("isOfficer"),
        "officerTitle": _val(rel, "officerTitle") if rel is not None else None,
        "isTenPercentOwner": flag("isTenPercentOwner"),
    }
    rows = []
    for t in root.findall("nonDerivativeTable/nonDerivativeTransaction"):
        rows.append({
            **base,
            "transactionDate": pd.to_datetime(_val(t, "transactionDate")),
            "code": _val(t, "transactionCoding/transactionCode"),
            "shares": _val(t, "transactionAmounts/transactionShares", float, 0.0),
            "price": _val(t, "transactionAmounts/transactionPricePerShare", float, 0.0),
            "acqDisp": _val(t, "transactionAmounts/transactionAcquiredDisposedCode"),
            "sharesAfter": _val(t, "postTransactionAmounts/sharesOwnedFollowingTransaction", float),
            "directIndirect": _val(t, "ownershipNature/directOrIndirectOwnership"),
        })
    return pd.DataFrame(rows)


def parse_13f_infotable(xml: bytes | str, filing_date) -> pd.DataFrame:
    """解析 13F 的持仓明细（information table），value 统一换算成美元。"""
    root = _strip_ns(ET.fromstring(xml))
    multiplier = 1 if pd.Timestamp(filing_date) >= SEC_13F_DOLLAR_SWITCH else 1000
    rows = []
    for it in root.findall("infoTable"):
        rows.append({
            "issuer": _val(it, "nameOfIssuer"),
            "class": _val(it, "titleOfClass"),
            "cusip": _val(it, "cusip"),
            "value_usd": _val(it, "value", float, 0.0) * multiplier,
            "shares": _val(it, "shrsOrPrnAmt/sshPrnamt", float, 0.0),
            "shareType": _val(it, "shrsOrPrnAmt/sshPrnamtType"),
            "putCall": _val(it, "putCall"),
            "discretion": _val(it, "investmentDiscretion"),
            "voteSole": _val(it, "votingAuthority/Sole", float, 0.0),
            "voteShared": _val(it, "votingAuthority/Shared", float, 0.0),
            "voteNone": _val(it, "votingAuthority/None", float, 0.0),
        })
    return pd.DataFrame(rows)


# ---------------- 因子部分 ----------------

def insider_factor(trades: pd.DataFrame, index: pd.DatetimeIndex, lookback_days: int = 90) -> pd.Series:
    """内部人净买入因子：过去 lookback_days 天里，公开市场买入的人数 − 卖出的人数。

    - 只用代码 P（买）和 S（卖）。
    - 按申报日计入，并且从申报日的下一个交易日才开始可用（避免当天盘后申报被提前使用）。
    - 按"人数"而不是金额，避免一个大股东的单笔交易主导信号。
    """
    if trades.empty:
        return pd.Series(0.0, index=index, name="MA_内部人净买入")
    t = trades[trades["code"].isin(["P", "S"])].copy()
    t["sign"] = t["code"].map({"P": 1, "S": -1})
    # 同一个人同一天同方向的多笔，算一次
    daily = t.drop_duplicates(["ownerCik", "filingDate", "sign"])
    out = []
    for d in index:
        window = daily[(daily["filingDate"] < d) & (daily["filingDate"] >= d - pd.Timedelta(days=lookback_days))]
        buyers = window.loc[window["sign"] > 0, "ownerCik"].nunique()
        sellers = window.loc[window["sign"] < 0, "ownerCik"].nunique()
        out.append(buyers - sellers)
    return pd.Series(out, index=index, dtype=float, name="MA_内部人净买入")

