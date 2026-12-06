"""论文自动学习（每周）：从 arXiv 量化金融板块抓最近的新论文，挑出和本系统相关的，写成待检验清单。

- 来源：arXiv 官方 API（export.arxiv.org），只用元数据（标题、作者、链接、分类、摘要）——arXiv 元数据是 CC0 公共领域，
  可以合法保存和再分发。不下载论文全文，不碰付费或盗版书。
- 输出：shared/论文周报.md（本周候选，附粘贴给 Codex 的指令）；data/knowledge/papers.csv（全部历史，去重）。
- 相关性：按系统关心的主题打关键词分（因子、择时、波动、广度、情绪、资金流、风控、防过拟合……），
  只是“值得读”的排序，不代表结论可信。所有想法一律走统一回测，先“观察”，不改正式模型。
用法：python scripts/paper_scout.py [天数，默认 8]
"""
import csv
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "knowledge" / "papers.csv"
MD = ROOT / "shared" / "论文周报.md"
CATS = ["q-fin.PM", "q-fin.TR", "q-fin.ST", "q-fin.RM", "q-fin.CP"]
NS = {"a": "http://www.w3.org/2005/Atom"}
COLS = ["arxiv_id", "日期", "标题", "作者", "分类", "链接", "主题", "相关分"]

# 主题 → 关键词（小写匹配标题+摘要）；权重表示和本系统的相关程度
TOPICS = {
    "价值因子": (3, ["value factor", "book-to-market", "valuation", "earnings yield", "value premium"]),
    "动量": (3, ["momentum", "trend following", "time-series momentum", "cross-sectional momentum"]),
    "低波动/波动预测": (3, ["low volatility", "volatility forecast", "realized volatility", "volatility timing", "garch", "har model"]),
    "恐慌/情绪": (3, ["sentiment", "fear", "panic", "investor attention", "vix", "crash"]),
    "资金流/微观结构": (2, ["order flow", "order imbalance", "institutional flow", "dark pool", "block trade", "microstructure"]),
    "市场广度/择时": (3, ["market breadth", "market timing", "regime", "drawdown control", "trend filter"]),
    "防过拟合/检验": (3, ["overfitting", "backtest overfitting", "deflated sharpe", "multiple testing", "data snooping", "false discovery", "meta-label", "triple barrier", "cross-validation"]),
    "风控/仓位": (2, ["position sizing", "risk parity", "kelly", "stop-loss", "stop loss", "volatility targeting"]),
    "技术形态": (1, ["technical analysis", "chart pattern", "support and resistance", "moving average"]),
    "机器学习选股": (2, ["machine learning", "gradient boosting", "neural network", "return prediction", "stock selection"]),
    "期权信号": (1, ["option-implied", "put-call", "implied volatility", "skew"]),
}
SKIP = ["cryptocurrenc", "bitcoin", "decentralized finance", "defi", "blockchain", "digital asset", "crypto", "stablecoin", "ethereum"]


def fetch(days: int) -> list[dict]:
    since = datetime.now(timezone.utc) - timedelta(days=days)
    query = " OR ".join(f"cat:{c}" for c in CATS)
    out, start = [], 0
    while start < 600:
        url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode(
            {"search_query": query, "sortBy": "submittedDate", "sortOrder": "descending",
             "start": start, "max_results": 100})
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "quant-research-paper-scout"}), timeout=60) as r:
            batch = parse(r.read())
        if not batch:
            break
        out += [p for p in batch if p["_published"] >= since]
        if batch[-1]["_published"] < since:
            break
        start += 100
        time.sleep(3)  # arXiv API 礼貌间隔
    return out


def parse(xml: bytes) -> list[dict]:
    root = ET.fromstring(xml)
    papers = []
    for e in root.findall("a:entry", NS):
        link = e.findtext("a:id", default="", namespaces=NS).strip()
        pub = e.findtext("a:published", default="", namespaces=NS)
        papers.append({
            "arxiv_id": re.sub(r"v\d+$", "", link.rsplit("/abs/", 1)[-1]),
            "_published": datetime.fromisoformat(pub.replace("Z", "+00:00")) if pub else datetime.now(timezone.utc),
            "日期": pub[:10],
            "标题": " ".join(e.findtext("a:title", default="", namespaces=NS).split()),
            "_摘要": " ".join(e.findtext("a:summary", default="", namespaces=NS).split()),
            "作者": ", ".join(a.findtext("a:name", default="", namespaces=NS) for a in e.findall("a:author", NS)[:4]),
            "分类": " ".join(c.get("term", "") for c in e.findall("a:category", NS)),
            "链接": link,
        })
    return papers


def score(p: dict) -> dict:
    text = (p["标题"] + " " + p["_摘要"]).lower()
    if any(re.search(rf"\b{re.escape(k)}", text) for k in SKIP):
        p.update(主题="", 相关分=0)
        return p
    hits, s = [], 0
    for name, (w, kws) in TOPICS.items():
        n = sum(1 for k in kws if re.search(rf"\b{re.escape(k)}\b", text))  # 整词匹配（避免 evaluation 命中 valuation）
        if n:
            hits.append(name)
            s += w * min(n, 2)
    if re.search(r"\b(us|u\.s\.|s&p|nyse|nasdaq|crsp)\b", text) or "equit" in text or "stock" in text:
        s += 1  # 美股相关加分
    p.update(主题="、".join(hits), 相关分=s)
    return p


def load_seen() -> set[str]:
    if not CSV.exists():
        return set()
    with open(CSV, encoding="utf-8") as f:
        return {r["arxiv_id"] for r in csv.DictReader(f)}


def save(papers: list[dict]) -> None:
    CSV.parent.mkdir(parents=True, exist_ok=True)
    new_file = not CSV.exists()
    with open(CSV, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
        if new_file:
            w.writeheader()
        w.writerows(papers)


def render(picks: list[dict], total: int, today: str) -> str:
    L = [f"# 论文周报 · {today}", "",
         f"arXiv 量化金融板块本周新论文 {total} 篇，按和本系统的相关度挑出 {len(picks)} 篇。",
         "只是“值得读”的候选：任何想法都要按《统一训练方案》回测，先“观察”，不改正式模型。不构成投资建议。", ""]
    if not picks:
        return "\n".join(L + ["**本周没有相关度足够的新论文。**", ""])
    L += ["| 相关分 | 主题 | 论文 |", "|---|---|---|"]
    for p in picks:
        L.append(f"| {p['相关分']} | {p['主题']} | [{p['标题']}]({p['链接']})（{p['作者']}） |")
    ids = "、".join(p["arxiv_id"] for p in picks[:5])
    L += ["", "## 粘贴给 Codex", "", "```",
          f"读 shared/论文周报.md，挑前 5 篇（{ids}）：每篇用三五句话写清楚核心方法、用了什么数据、能不能用我们的数据中心复现；",
          "能复现的写成预注册假设追加到 shared/待检验.md（写明信号定义、持有期、检验标准 p<0.01），不能复现的说明原因。",
          "不改正式模型和票数。",
          "```", ""]
    return "\n".join(L)


def main(argv: list[str]) -> int:
    days = int(argv[0]) if argv else 8
    papers = [score(p) for p in fetch(days)]
    seen = load_seen()
    fresh = [p for p in papers if p["arxiv_id"] not in seen]
    save(fresh)
    picks = sorted([p for p in papers if p["相关分"] >= 4], key=lambda p: -p["相关分"])[:12]
    MD.write_text(render(picks, len(papers), datetime.now(timezone.utc).strftime("%Y-%m-%d")), encoding="utf-8")
    print(f"论文：本周 {len(papers)} 篇，新增 {len(fresh)}，入选 {len(picks)} → {MD.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
