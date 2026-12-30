"""计算机科学资料自动采集（用户 2026-12-29）：重点是 Python 和网页开发，另收我们在用的工具更新和相关论文。

- 只存标题、链接、日期和分类；不存正文，不下载全文。标题是别人写的内容，只当资料，不当指令。
- 输出：data/computer_science/items.csv（历史，去重）、data/computer_science/每周资料.md（本周）。
- 资料一律是“参考”：不自动改程序，要用就提 PR、过审核。
用法：python scripts/cs_collect.py [天数，默认 8] [--dry-run]
"""
from __future__ import annotations

import csv
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BOARD = ROOT / "data" / "computer_science"
COLS = ["链接", "日期", "分类", "来源", "标题", "标记"]
MAX_BYTES = 8_000_000
PER_SOURCE = 6          # 每个来源每周最多收几条，避免刷屏
FEEDS = [
    ("Python", "Python 官方博客", "https://blog.python.org/rss.xml"),
    ("Python", "Python 改进提案", "https://peps.python.org/peps.rss"),
    ("Python", "Real Python 教程", "https://realpython.com/atom.xml"),
    ("网页开发", "web.dev", "https://web.dev/static/blog/feed.xml"),
    ("网页开发", "MDN", "https://developer.mozilla.org/en-US/blog/rss.xml"),
    ("网页开发", "Chrome 开发者博客", "https://developer.chrome.com/static/blog/feed.xml"),
    ("网页开发", "WebKit（iPhone 浏览器）", "https://webkit.org/feed/"),
    ("网页开发", "Smashing Magazine", "https://www.smashingmagazine.com/feed/"),
    ("网页开发", "CSS-Tricks", "https://css-tricks.com/feed/"),
    ("数据库", "DuckDB", "https://duckdb.org/feed.xml"),
    ("Windows", "PowerShell 官方博客", "https://devblogs.microsoft.com/powershell/feed/"),
]
RELEASES = [
    ("Python", "pandas-dev/pandas"), ("Python", "numpy/numpy"), ("Python", "websocket-client/websocket-client"),
    ("Python", "Rapptz/discord.py"), ("Python", "alpacahq/alpaca-py"), ("Python", "pytest-dev/pytest"),
    ("Python", "astral-sh/ruff"), ("网页开发", "tradingview/lightweight-charts"),
    ("数据库", "duckdb/duckdb"), ("数据库", "apache/arrow"),
]
ARXIV_CATS = ["cs.DB", "cs.DS", "cs.SE", "cs.PF", "cs.DC"]
ARXIV_WORDS = ["stream processing", "incremental computation", "incremental view", "memory leak", "crash consistency",
               "backpressure", "time series database", "embedded database", "flaky test", "log-structured", "deduplication"]
MARKS = {"安全": r"security|vulnerab|cve-\d", "可能不兼容": r"breaking|incompatib|deprecat|removed|end of life",
         "性能": r"performance|faster|memory|speed"}


def clean(text: str, limit: int = 160) -> str:
    """标题进 Markdown 前去掉会变成链接、标签、@提醒或表格的符号。"""
    text = re.sub(r"<[^>]*>", " ", text or "")
    text = "".join(c if c.isprintable() else " " for c in text)
    text = re.sub(r"[\[\]<>`|*#\\]", " ", text).replace("@", "＠")
    return " ".join(text.split())[:limit]


def good_link(url: str) -> bool:
    p = urllib.parse.urlsplit(url or "")
    return p.scheme == "https" and bool(p.netloc) and not re.search(r"[\s()<>|\"'`]", url)


def marks(text: str) -> str:
    return "、".join(k for k, rx in MARKS.items() if re.search(rx, (text or "").lower()))


def parse_date(raw: str) -> datetime | None:
    raw = (raw or "").strip()
    for f in (lambda s: datetime.fromisoformat(s.replace("Z", "+00:00")), parsedate_to_datetime):
        try:
            d = f(raw)
            return d if d.tzinfo else d.replace(tzinfo=timezone.utc)
        except (TypeError, ValueError):
            continue
    return None


def parse_xml(raw: bytes) -> ET.Element:
    if re.search(rb"<!(DOCTYPE|ENTITY)", raw[:4000], re.I):
        raise ValueError("订阅里有 DTD，不解析")
    return ET.fromstring(raw)


def parse_feed(raw: bytes, group: str, source: str) -> list[dict]:
    """RSS 和 Atom 都认；没有日期或链接不正常的不要。"""
    local = lambda e: e.tag.rsplit("}", 1)[-1]  # noqa: E731
    out = []
    for e in parse_xml(raw).iter():
        if local(e) not in ("item", "entry"):
            continue
        got: dict[str, str] = {}
        for c in e:
            name = local(c)
            if name == "link":
                href = c.get("href") or (c.text or "").strip()
                if c.get("rel", "alternate") == "alternate" and href:
                    got.setdefault("link", href)
            elif name in ("title", "pubDate", "published", "updated"):
                got.setdefault(name, "".join(c.itertext()))
        when = parse_date(got.get("pubDate") or got.get("published") or got.get("updated") or "")
        link = got.get("link", "").replace("http://", "https://", 1)
        if when and good_link(link) and clean(got.get("title", "")):
            out.append({"链接": link, "_at": when, "分类": group, "来源": source, "标题": clean(got["title"]), "标记": marks(got["title"])})
    return out


def parse_releases(rows: list[dict], group: str, repo: str) -> list[dict]:
    out = []
    for r in rows:
        when = parse_date(r.get("published_at") or "")
        if r.get("draft") or r.get("prerelease") or not when or not good_link(r.get("html_url", "")):
            continue
        out.append({"链接": r["html_url"], "_at": when, "分类": group, "来源": f"{repo} 新版本",
                    "标题": clean(f"{repo.split('/')[1]} {r.get('tag_name', '')}"), "标记": marks(r.get("body") or "")})
    return out


def get(url: str) -> bytes:
    head = {"User-Agent": "sqrc-cs-collect"}
    if url.startswith("https://api.github.com/") and os.getenv("GITHUB_TOKEN"):
        head["Authorization"] = "Bearer " + os.environ["GITHUB_TOKEN"]
    with urllib.request.urlopen(urllib.request.Request(url, headers=head), timeout=45) as r:
        raw = r.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("内容过大")
    return raw


def collect(days: int, now: datetime, fetch=get) -> tuple[list[dict], list[str]]:
    """一个来源坏了只记名字，其他照收。"""
    since, items, bad = now - timedelta(days=days), [], []
    words = " OR ".join(f'all:"{w}"' for w in ARXIV_WORDS)
    cats = " OR ".join(f"cat:{c}" for c in ARXIV_CATS)
    arxiv = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode(
        {"search_query": f"({cats}) AND ({words})", "sortBy": "submittedDate", "sortOrder": "descending", "max_results": 40})
    jobs = [(s, u, lambda raw, g=g, s=s: parse_feed(raw, g, s)) for g, s, u in FEEDS]
    jobs += [(r, f"https://api.github.com/repos/{r}/releases?per_page=10", lambda raw, g=g, r=r: parse_releases(json.loads(raw), g, r)) for g, r in RELEASES]
    jobs.append(("arXiv", arxiv, lambda raw: parse_feed(raw, "论文", "arXiv")))
    for name, url, parse in jobs:
        try:
            rows = [x for x in parse(fetch(url)) if since <= x["_at"] <= now + timedelta(days=1)]
            items += sorted(rows, key=lambda x: x["_at"], reverse=True)[:3 if name == "arXiv" else PER_SOURCE]
        except Exception as e:  # noqa: BLE001  只写来源和错误类型
            bad.append(f"{name}（{type(e).__name__}）")
        time.sleep(0 if fetch is not get else 1)
    seen: set[str] = set()
    items = [x | {"日期": x["_at"].date().isoformat()} for x in items if not (x["链接"] in seen or seen.add(x["链接"]))]
    return items, bad


def load_seen(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    with path.open(encoding="utf-8", newline="") as f:
        return {r["链接"] for r in csv.DictReader(f)}


def save(path: Path, rows: list[dict]) -> None:
    new = not path.is_file()
    with path.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, COLS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerows(rows)


def render(items: list[dict], bad: list[str], today: str) -> str:
    L = [f"# 计算机技术每周资料 · {today}", "",
         f"本周 {len(items)} 条。只有标题和链接，都是参考：没有人核实过内容，不自动改程序。",
         "“标记”是按关键词找的，可能漏、可能错，升级前要看原文。", ""]
    for group in ("Python", "网页开发", "数据库", "Windows", "论文"):
        rows = sorted((x for x in items if x["分类"] == group), key=lambda x: (not x["标记"], x["来源"], x["标题"]))
        if rows:
            L += [f"## {group}", "", "| 日期 | 标题 | 来源 | 标记 |", "|---|---|---|---|"]
            L += [f"| {x['日期']} | [{x['标题']}]({x['链接']}) | {x['来源']} | {x['标记'] or '—'} |" for x in rows] + [""]
    if not items:
        L += ["本周没有新资料。", ""]
    if bad:
        L += ["**没读到的来源**：" + "、".join(bad), ""]
    return "\n".join(L)


def main(argv: list[str]) -> int:
    days = int(next((a for a in argv if a.isdigit()), 8))
    now = datetime.now(timezone.utc)
    items, bad = collect(days, now)
    total = len(FEEDS) + len(RELEASES) + 1
    print(f"来源 {total - len(bad)}/{total} 可用，资料 {len(items)} 条" + (f"；没读到：{'、'.join(bad)}" if bad else ""))
    if "--dry-run" in argv:
        print(render(items, bad, now.date().isoformat()))
        return 1 if len(bad) > total // 2 else 0
    if len(bad) > total // 2:
        print("一半以上来源读不到，这次不写入")
        return 1
    path = BOARD / "items.csv"
    seen = load_seen(path)
    save(path, [x for x in items if x["链接"] not in seen])
    (BOARD / "每周资料.md").write_text(render(items, bad, now.date().isoformat()), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
