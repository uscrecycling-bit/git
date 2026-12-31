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
# 原主体改报 13F-NT（持仓由新主体合并申报）后，日报改用新主体；FUNDS 原样保留，历史研究继续按旧主体取数。
SUCCESSORS = {1336528: 2026053}
RETRY = (429, 500, 502, 503, 504)
_last = [0.0]


def _get(url: str) -> requests.Response:
    ua = os.getenv("SEC_USER_AGENT")
    if not ua:
        raise RuntimeError("需要环境变量 SEC_USER_AGENT（姓名 邮箱），SEC 要求")
    for attempt in range(4):
        wait = 0.15 - (time.time() - _last[0])
        if wait > 0:
            time.sleep(wait)
        try:
            r = requests.get(url, headers={"User-Agent": ua, "Accept-Encoding": "gzip, deflate"}, timeout=60)
        except (requests.ConnectionError, requests.Timeout):
            _last[0] = time.time()
            if attempt == 3:
                raise
        else:
            _last[0] = time.time()
            if r.status_code not in RETRY or attempt == 3:
                r.raise_for_status()
                return r
        time.sleep(2 ** (attempt + 1))                # 限流或超时：等 2、4、8 秒再试
    raise RuntimeError("SEC 请求失败")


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
    """最近两季正股对比，和六大机构看板共用同一套核心：合并 13F-HR/A、核对金额单位、识别拆并股和换 CUSIP。
    任一季不完整或单位没核实，就只返回“错误”，不给市值、排名和变动。top 只限制列出的只数，“只数”是全部变动。"""
    from quant_lab import institutional_13f as core
    from quant_lab import institutional_collect as col

    cik = SUCCESSORS.get(cik, cik)
    name, rec = submissions(cik)
    f = rec[rec["form"].isin(["13F-HR", "13F-HR/A"])]
    periods = sorted(f["reportDate"].unique(), reverse=True)[:2]
    if len(periods) < 2:
        return {"名称": name, "错误": "13F 不足两期"}
    now, before = periods
    if core.previous_quarter(now) != before:
        return {"名称": name, "错误": f"缺少 {now} 的上一季申报，不比较"}
    filings = [col.fetch_filing(cik, {"inst": "fund", "form": r["form"], "accession": r["accessionNumber"], "filed": r["filingDate"],
                                      "period": r["reportDate"], "accepted": r["acceptanceDateTime"]})
               for _, r in f[f["reportDate"].isin(periods)].iterrows()]
    prices = col.read_json(col.DATA / "prices.json", {})
    for p in periods:
        wanted = {r["cusip"] for x in filings if x["period"] == p for r in x["rows"]} - set(prices.get(p, {}))
        try:
            prices.setdefault(p, {}).update(col.parse_ftd(col.ftd_blob(p), wanted, p.replace("-", "")) if wanted else {})
        except Exception as e:  # noqa: BLE001  参考价读不到时用仓库已有的；还不够就按“单位未核实”处理
            print(f"[13F] {p} 季末参考价没读到：{type(e).__name__}")
    ref, adjusted, tickers = col.references(col.ROOT, filings, prices)
    built = core.build(filings, ref, adjusted, tickers, {"fund": {"entities": [{"cik": cik}]}})
    snap = built["snapshots"].get(("fund", now))
    if not snap or snap["compare"] != "OK":
        why = {"UNIT_UNVERIFIED": "金额单位没核实，不给市值、不判断变动", "INCOMPLETE": "申报不完整，不判断变动"}
        return {"名称": name, "季度": now, "错误": why.get(snap["compare"] if snap else "", "持仓表不可用，不判断变动")}
    m = pd.DataFrame([[c["issuer"], c["title"], c["cusip"], c["kind"], c["value"], c["value_prev"], c["shares"], c["shares_prev"], c["chg_pct"], c["action"]]
                      for c in built["changes"] if c["period"] == now and c["kind"] not in core.OPTIONS],           # 只看正股，不看期权
                     columns=["nameOfIssuer", "title", "cusip", "kind", "value", "value_前", "shares", "shares_前", "股数变化%", "action"])
    total = m["value"].sum()
    m["仓位%"] = m["value"] / total * 100 if total else 0
    new, gone = m[m["action"] == "NEW"], m[m["action"] == "EXIT"]
    add = m[(m["action"] == "ADD") & (m["股数变化%"] >= 20)]
    cut = m[(m["action"] == "CUT") & (m["股数变化%"] <= -20)]
    return {"名称": name, "季度": now, "上季": before, "申报日": snap["last"]["filed"], "总市值": total,
            "单位": snap["unit"]["unit"], "前五大": m.nlargest(5, "value")[["nameOfIssuer", "仓位%"]].values.tolist(),
            "只数": {"新建仓": len(new), "加仓": len(add), "减仓": len(cut), "清仓": len(gone)},
            "待核": m[m["action"] == "REVIEW"], "新建仓": new.nlargest(top, "value"), "清仓": gone.nlargest(top, "value_前"),
            "加仓": add.nlargest(top, "value"), "减仓": cut.nlargest(top, "value_前"),
            "全部": {"新建仓": new, "清仓": gone, "加仓": add, "减仓": cut}}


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
