"""SEC EDGAR 聪明钱（免费，需 SEC_USER_AGENT = "姓名 邮箱"）：
  13F   知名基金最近两个季度持仓对比：新建仓、清仓、大幅加仓/减仓
  Form 4 公司内部人（高管/董事）公开市场买入（P）和卖出（S）
13F 有 45 天延迟，只能看方向，不能用来追短线。不构成投资建议。
"""
from __future__ import annotations

import os
import time
import xml.etree.ElementTree as ET

import pandas as pd
import requests

FUNDS = {  # CIK：基金名（名字只是标签，实际名称以 SEC 返回为准）
    1067983: "伯克希尔（巴菲特）", 1336528: "潘兴广场（阿克曼）", 1649339: "Scion（伯里）",
    1656456: "Appaloosa（泰珀）", 1536411: "Duquesne（德鲁肯米勒）", 1350694: "桥水（达利欧）",
    1167483: "老虎环球", 1135730: "Coatue", 1061768: "Baupost（克拉曼）", 1040273: "Third Point（勒布）",
    1709323: "喜马拉雅（李录）", 1029160: "索罗斯基金",
    1103804: "Viking Global", 1061165: "Lone Pine", 1541617: "Altimeter", 1747057: "D1 Capital",
}
_last = [0.0]


def _get(url: str) -> requests.Response:
    ua = os.getenv("SEC_USER_AGENT")
    if not ua:
        raise RuntimeError("需要环境变量 SEC_USER_AGENT（姓名 邮箱），SEC 要求")
    wait = 0.15 - (time.time() - _last[0])
    if wait > 0:
        time.sleep(wait)
    r = requests.get(url, headers={"User-Agent": ua, "Accept-Encoding": "gzip, deflate"}, timeout=60)
    _last[0] = time.time()
    r.raise_for_status()
    return r


def submissions(cik: int) -> tuple[str, pd.DataFrame]:
    js = _get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json").json()
    rec = pd.DataFrame(js["filings"]["recent"])
    return js.get("name", ""), rec


def _strip(tag: str) -> str:
    return tag.split("}")[-1]


def _xml_rows(root, item: str) -> list[dict]:
    out = []
    for el in root.iter():
        if _strip(el.tag) == item:
            row = {}
            for sub in el.iter():
                if sub is not el and sub.text and sub.text.strip():
                    row[_strip(sub.tag)] = sub.text.strip()
            out.append(row)
    return out


def holdings_13f(cik: int, acc: str) -> pd.DataFrame:
    base = f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc.replace('-', '')}"
    idx = _get(base + "/index.json").json()["directory"]["item"]
    xmls = [i["name"] for i in idx if i["name"].lower().endswith(".xml") and "primary" not in i["name"].lower()]
    if not xmls:
        return pd.DataFrame()
    root = ET.fromstring(_get(f"{base}/{xmls[0]}").content)
    d = pd.DataFrame(_xml_rows(root, "infoTable"))
    if d.empty:
        return d
    d = d[d.get("putCall").isna()] if "putCall" in d else d          # 只看正股，不看期权
    d["value"] = pd.to_numeric(d["value"], errors="coerce")
    d["shares"] = pd.to_numeric(d.get("sshPrnamt"), errors="coerce")
    return d.groupby(["nameOfIssuer", "cusip"], as_index=False)[["value", "shares"]].sum()


def fund_changes(cik: int, top: int = 6) -> dict:
    name, rec = submissions(cik)
    f = rec[rec["form"].isin(["13F-HR", "13F-HR/A"])]
    f = f[f["form"] == "13F-HR"].sort_values("reportDate", ascending=False)
    if len(f) < 2:
        return {"名称": name, "错误": "13F 不足两期"}
    a, b = f.iloc[0], f.iloc[1]
    now, prev = holdings_13f(cik, a["accessionNumber"]), holdings_13f(cik, b["accessionNumber"])
    if now.empty:
        return {"名称": name, "错误": "解析不到持仓表"}
    m = now.merge(prev, on=["cusip"], how="outer", suffixes=("", "_前"))
    m["nameOfIssuer"] = m["nameOfIssuer"].fillna(m["nameOfIssuer_前"])
    m[["value", "shares", "value_前", "shares_前"]] = m[["value", "shares", "value_前", "shares_前"]].fillna(0)
    total = m["value"].sum()
    m["仓位%"] = m["value"] / total * 100 if total else 0
    m["股数变化%"] = (m["shares"] / m["shares_前"].where(m["shares_前"] > 0) - 1) * 100
    new = m[(m["shares_前"] == 0) & (m["shares"] > 0)].nlargest(top, "value")
    gone = m[(m["shares"] == 0) & (m["shares_前"] > 0)].nlargest(top, "value_前")
    keep = m[(m["shares"] > 0) & (m["shares_前"] > 0)]
    add = keep[keep["股数变化%"] >= 20].nlargest(top, "value")
    cut = keep[keep["股数变化%"] <= -20].nlargest(top, "value_前")
    return {"名称": name, "季度": a["reportDate"], "上季": b["reportDate"], "申报日": a["filingDate"],
            "总市值": total, "前五大": m.nlargest(5, "value")[["nameOfIssuer", "仓位%"]].values.tolist(),
            "新建仓": new, "清仓": gone, "加仓": add, "减仓": cut}


def ticker_cik() -> dict[str, int]:
    js = _get("https://www.sec.gov/files/company_tickers.json").json()
    return {v["ticker"].upper(): int(v["cik_str"]) for v in js.values()}


def insider_form4(cik: int, days: int = 90, max_docs: int = 60) -> pd.DataFrame:
    """最近 days 天的 Form 4：只取公开市场买入 P / 卖出 S。"""
    _, rec = submissions(cik)
    rec["filingDate"] = pd.to_datetime(rec["filingDate"])
    f = rec[(rec["form"] == "4") & (rec["filingDate"] >= pd.Timestamp.today() - pd.Timedelta(days=days))].head(max_docs)
    rows = []
    for _, r in f.iterrows():
        doc = r["primaryDocument"].split("/")[-1]  # 去掉 xslF345X05/ 这类渲染目录，取原始 XML
        url = f"https://www.sec.gov/Archives/edgar/data/{cik}/{r['accessionNumber'].replace('-', '')}/{doc}"
        try:
            root = ET.fromstring(_get(url).content)
        except Exception:  # noqa: BLE001
            continue
        owner = next((e.text for e in root.iter() if _strip(e.tag) == "rptOwnerName"), "")
        title = next((e.text for e in root.iter() if _strip(e.tag) == "officerTitle"), "") or ""
        for el in root.iter():
            if _strip(el.tag) != "nonDerivativeTransaction":
                continue
            code = _find(el, "transactionCode")
            if code not in ("P", "S"):
                continue
            rows.append({"日期": _find(el, "transactionDate", "value") or str(r["filingDate"].date()), "人": owner, "职位": title,
                         "类型": "买入" if code == "P" else "卖出",
                         "股数": _f(_find(el, "transactionShares", "value")), "价格": _f(_find(el, "transactionPricePerShare", "value"))})
    d = pd.DataFrame(rows)
    if not d.empty:
        d["金额"] = d["股数"] * d["价格"]
    return d


def _find(el, tag: str, child: str | None = None) -> str | None:
    for e in el.iter():
        if _strip(e.tag) == tag:
            if child is None:
                return (e.text or "").strip() or None
            for c in e.iter():
                if _strip(c.tag) == child and c.text and c.text.strip():
                    return c.text.strip()
    return None


def _f(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.0
