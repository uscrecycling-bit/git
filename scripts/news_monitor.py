"""公司大新闻监控：重点股票的 Alpaca（Benzinga）新闻 + SEC 申报 + 纳斯达克停牌 + 美联储公告，发到 Discord；早上、收盘后各发一份汇总。
只转发标题和链接，不存原文，不写仓库；日志只记条数。只描述新闻，不判断涨跌。不构成投资建议。

python scripts/news_monitor.py            # 只取一次，打印条数，不发送
python scripts/news_monitor.py --send --minutes 335     # 循环监控"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import discord_message as dm  # noqa: E402
from quant_lab import alpaca_data as ad  # noqa: E402
from quant_lab import sec_edgar as se  # noqa: E402

NY = "America/New_York"
# 只监控公司（ETF 没有公司新闻）；名称用来确认标题说的是这家公司
NAMES = {"TSLA": "tesla", "NVDA": "nvidia", "SPCX": "spacex", "VST": "vistra", "AMD": r"\bamd\b|advanced micro", "GOOGL": "alphabet|google", "META": r"\bmeta\b", "MU": "micron", "GEV": "ge vernova",
         "TSM": "tsmc|taiwan semi", "AAPL": "apple", "MSFT": "microsoft", "AMZN": "amazon"}
KINDS = [
    ("监管 / 诉讼", r"\b(sec|doj|ftc|nhtsa|eu|court|judge)\b.*\b(probe|charge|sue|fine|order|rul|investigat|block|approv)|lawsuit|sues\b|sued\b|probe|investigat|antitrust|subpoena|export (control|curb|ban|licen)|\bban(s|ned)?\b|recall"),
    ("并购 / 投资", r"\bacqui|merger|buyout|takeover|to buy\b|\bstake\b|\binvest(s|ing)? \$"),
    ("业绩 / 指引", r"\b(reports?|posts?|announces?)\b.*\b(quarter|results|earnings)|\bq[1-4]\b.*\b(eps|revenue|results|sales)|guidance|raises? (outlook|forecast)|(cuts?|lowers?) (outlook|forecast)|preliminary"),
    ("高管变动", r"\b(ceo|cfo|coo|chair(man|woman)?|president)\b.*\b(resign|step|depart|leav|appoint|name|out\b|fired|retire)|\b(resign|appoint|names?)\w*\b.*\b(ceo|cfo|coo|chair)"),
    ("融资 / 回购 / 分红", r"offering|buyback|repurchase|special dividend|stock split|convertible|raises? \$|\bnotes due\b|layoff|job cuts|cuts? .*jobs"),
    ("订单 / 合作", r"contract|\bdeal\b|partner|agreement|\borders?\b|supply|selects?\b|awarded"),
    ("产量 / 交付", r"deliver(y|ies)|production|shipments?|\bplant\b|factory|\bhalts?\b|outage|shutdown|recalls?"),
    ("新产品 / 技术", r"unveil|launch|introduc|\bdebuts?\b|robotaxi|starship|regulatory approval"),
]
NOISE = re.compile(r"\bwhy\b|here's|here are|price target|analyst|\brating\b|upgrade|downgrade|reiterat|maintains|options? (activity|traders|market)|unusual|whale|stocks? to (buy|watch)|if you (had )?invested|"
                   r"\b(top|best) \d|what's (going on|happening)|movers|pre-?market|after-?hours|preview|ahead of|expected to|should you|could\b|\bmight\b|technical|\betf\b|cramer|\?$", re.I)
FORMS = {"8-K": "重大事件公告", "6-K": "外国公司公告", "10-Q": "季报", "10-K": "年报", "20-F": "年报（外国公司）", "S-1": "发行登记", "S-4": "并购登记", "424B5": "增发说明书", "424B4": "招股书",
         "SC 13D": "大股东举牌", "SCHEDULE 13D": "大股东举牌", "NT 10-Q": "季报延期", "NT 10-K": "年报延期", "25": "退市通知"}
ITEMS = {"1.01": "签订重大协议", "1.02": "终止重大协议", "1.03": "破产", "1.05": "网络安全事件", "2.01": "完成收购或出售", "2.02": "公布业绩", "2.03": "新增重大债务", "2.05": "重组 / 裁员", "2.06": "重大减值",
         "3.01": "退市或不合规通知", "3.02": "私募股票", "4.01": "更换审计师", "4.02": "过去财报不可再依赖", "5.01": "控制权变化", "5.02": "高管或董事变动", "7.01": "自愿披露", "8.01": "其他重要事项"}
RSS = {"halt": "https://www.nasdaqtrader.com/rss.aspx?feed=tradehalts", "fed": "https://www.federalreserve.gov/feeds/press_monetary.xml", "cnbc": "https://www.cnbc.com/id/100003114/device/rss/rss.html"}


def kind_of(headline: str) -> str | None:
    """大新闻的类别；普通新闻、分析师评级、行情解读返回 None。"""
    if NOISE.search(headline):
        return None
    return next((k for k, p in KINDS if re.search(p, headline, re.I)), None)


def pick(items: list[dict]) -> list[dict]:
    """Alpaca 新闻 → 大新闻。标题要提到公司，关联股票不超过 4 只（太多通常是盘点文章）。"""
    out = []
    for n in items:
        h = " ".join(str(n.get("headline") or "").split())
        hit = [t for t in n.get("symbols") or [] if t in NAMES and re.search(NAMES[t] + "|" + rf"\b{t}\b", h, re.I)]
        k = kind_of(h)
        if hit and k and len(n.get("symbols") or []) <= 4:
            out.append({"id": f"n{n['id']}", "时间": pd.Timestamp(n["created_at"]).tz_convert(NY), "代码": hit[0], "类别": k, "标题": h[:220], "链接": n.get("url") or "", "来源": "Benzinga"})
    return out


def filings(cik: int, ticker: str, payload: dict) -> list[dict]:
    r = payload.get("filings", {}).get("recent", {})
    out = []
    for f, a, t, i, doc in zip(r.get("form", []), r.get("accessionNumber", []), r.get("acceptanceDateTime", []), r.get("items", []), r.get("primaryDocument", [])):
        if f.replace("/A", "") not in FORMS:
            continue
        what = "、".join(ITEMS[x] for x in str(i).split(",") if x in ITEMS) or FORMS[f.replace("/A", "")]
        out.append({"id": a, "时间": pd.Timestamp(t).tz_convert(NY), "代码": ticker, "类别": f"SEC {f}", "标题": what, "链接": f"https://www.sec.gov/Archives/edgar/data/{cik}/{a.replace('-', '')}/{doc}", "来源": "SEC"})
    return out


def rss(xml: bytes) -> list[dict]:
    out = []
    for e in ET.fromstring(xml).iter("item"):
        g = {c.tag.split("}")[-1]: (c.text or "").strip() for c in e}
        out.append({"title": g.get("title", ""), "link": g.get("link", ""), "guid": g.get("guid") or g.get("link") or g.get("title", ""), "date": g.get("pubDate", ""), **{k: g[k] for k in ("IssueSymbol", "ReasonCode", "HaltTime", "HaltDate") if k in g}})
    return out


def feed(name: str) -> list[dict]:
    import requests

    r = requests.get(RSS[name], headers={"User-Agent": "Mozilla/5.0 (SQRC news monitor)"}, timeout=20)
    r.raise_for_status()
    return rss(r.content)


def feed_events(name: str, items: list[dict]) -> list[dict]:
    now, out = pd.Timestamp.now(tz=NY), []
    for x in items:
        if name == "halt" and x.get("IssueSymbol") in NAMES:
            out.append({"id": f"h{x['IssueSymbol']}{x.get('HaltDate')}{x.get('HaltTime')}", "时间": now, "代码": x["IssueSymbol"], "类别": "停牌", "标题": f"{x.get('HaltTime', '')[:8]} 停牌，原因代码 {x.get('ReasonCode', '未知')}", "链接": "https://www.nasdaqtrader.com/trader.aspx?id=TradeHalts", "来源": "Nasdaq"})
        elif name == "fed":
            out.append({"id": f"f{x['guid']}", "时间": now, "代码": "美联储", "类别": "货币政策", "标题": x["title"][:220], "链接": x["link"], "来源": "Federal Reserve"})
    return out


def text(events: list[dict], head: str) -> str:
    L = [head]
    for e in sorted(events, key=lambda x: x["时间"]):
        L.append(f"• **{e['代码']}**｜{e['类别']}｜{e['时间']:%H:%M} ET\n{e['标题']}（{e['来源']}）\n<{e['链接']}>")
    return "\n".join(L + ["标题为原文，未经核实；不判断涨跌，不构成投资建议。"])


def send(msg: str) -> bool:
    """用 discord_message 发送；日志不打印内容。"""
    os.environ["MESSAGE"] = msg
    return dm.main(["--send"]) == 0


def alpaca(start, end) -> list[dict]:
    return pick([n for page in ad.news(start, end, list(NAMES)) for n in page])       # ad.news 逐页返回列表


def digest(name: str, hours: float) -> str:
    now = pd.Timestamp.now(tz=NY)
    ev, seen, n = [], set(), {}
    for e in reversed(alpaca(now - pd.Timedelta(hours=hours), now)):
        key = re.sub(r"\W+", "", e["标题"].lower())[:50]
        if key not in seen and n.get(e["代码"], 0) < 2:
            seen.add(key)
            n[e["代码"]] = n.get(e["代码"], 0) + 1
            ev.append(e)
    msg = text(ev[:14], f"📰 **公司新闻{name}｜{now:%m-%d}**（过去 {hours:g} 小时）")
    if not ev:
        msg = f"📰 **公司新闻{name}｜{now:%m-%d}**\n重点公司没有大新闻。"
    try:
        top = feed("cnbc")[:5]
        msg += "\n\n**CNBC 头条**\n" + "\n".join(f"• {x['title'][:160]}\n<{x['link']}>" for x in top)
    except Exception as e:  # noqa: BLE001
        print("CNBC 取数失败：", type(e).__name__)
    return msg


DIGESTS = {"早报": (8, 35, 16), "晚报": (16, 35, 8)}


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--send", action="store_true")
    ap.add_argument("--minutes", type=float, default=0)
    a = ap.parse_args(argv)
    stop = time.time() + a.minutes * 60
    ciks = {}
    try:
        table = json.loads(se._get("https://www.sec.gov/files/company_tickers.json"))
        ciks = {r["ticker"]: int(r["cik_str"]) for r in table.values() if r["ticker"] in NAMES}
    except Exception as e:  # noqa: BLE001
        print("SEC 代码表取数失败：", type(e).__name__)
    seen: set[str] = set()
    first, since, sent, fails = True, pd.Timestamp.now(tz=NY) - pd.Timedelta(minutes=3), 0, {}
    begun = pd.Timestamp.now(tz=NY)
    done = {k for k, (h, m, _) in DIGESTS.items() if (begun.hour, begun.minute) > (h, m + 20)}     # 启动太晚就不补发汇总
    while True:
        now, ev, failed = pd.Timestamp.now(tz=NY), [], set()
        base = []                                     # SEC、停牌、美联储：第一轮只登记已有的，不发送
        jobs = [("Alpaca", lambda: ev.extend(alpaca(since - pd.Timedelta(minutes=2), now)))]
        jobs += [(f"SEC {t}", lambda t=t, c=c: base.extend(filings(c, t, json.loads(se._get(f"https://data.sec.gov/submissions/CIK{c:010d}.json"))))) for t, c in ciks.items()]
        jobs += [(k, lambda k=k: base.extend(feed_events(k, feed(k)))) for k in ("halt", "fed")]
        for name, job in jobs:
            try:
                job()
            except Exception as e:  # noqa: BLE001  单个来源失败不影响其他来源
                fails[name] = fails.get(name, 0) + 1
                failed.add(name)
                print(f"{name} 取数失败：{type(e).__name__}")
        if "Alpaca" not in failed:
            since = now                               # 失败时保留起点，下一轮补取
        new = [e for e in ev + ([] if first else base) if e["id"] not in seen]
        seen |= {e["id"] for e in ev + base}
        print(f"{now:%H:%M} 新闻 {len(ev)}，公告登记 {len(base)}，新 {len(new)}", flush=True)
        if a.send and new and send(text(new[:8], "🗞️ **公司大新闻**")):
            sent += len(new[:8])
        for k, (h, m, hours) in DIGESTS.items():
            if k not in done and (now.hour, now.minute) >= (h, m) and now.weekday() < 5:
                done.add(k)
                try:
                    msg = digest(k, hours)
                    print(f"{k} 已生成")
                    if a.send:
                        send(msg)
                except Exception as e:  # noqa: BLE001  汇总失败不影响监控
                    print(f"{k} 失败：{type(e).__name__}")
        first = False
        if time.time() + 120 > stop or now.hour >= 20:
            print(f"结束，共发送 {sent} 条；失败次数 {fails}")
            out = os.getenv("GITHUB_OUTPUT")
            if out:                       # 19:45 前结束就叫下一班，不等 GitHub 定时（2026-12-22 换班空了 67 分钟）
                with open(out, "a", encoding="utf-8") as f:
                    f.write(f"relay={'true' if a.minutes and now.weekday() < 5 and (now.hour, now.minute) < (19, 45) else 'false'}\n")
            return 0
        time.sleep(120)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
