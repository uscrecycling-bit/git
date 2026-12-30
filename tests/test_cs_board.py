import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import cs_collect as c  # noqa: E402
import cs_exam as x  # noqa: E402

NOW = datetime(2026, 12, 29, 12, tzinfo=timezone.utc)
RSS = b"""<?xml version="1.0"?><rss version="2.0"><channel><title>t</title>
<item><title>Security fix [click](https://evil) @everyone | a</title><link>https://a.org/1</link><pubDate>Mon, 28 Dec 2026 00:00:00 GMT</pubDate></item>
<item><title>old</title><link>https://a.org/2</link><pubDate>Mon, 02 Nov 2026 00:00:00 GMT</pubDate></item>
<item><title>bad link</title><link>javascript:alert(1)</link><pubDate>Mon, 28 Dec 2026 00:00:00 GMT</pubDate></item></channel></rss>"""
ATOM = b"""<feed xmlns="http://www.w3.org/2005/Atom"><entry><title>Faster joins</title><link href="https://b.org/1"/>
<updated>2026-12-27T00:00:00Z</updated></entry></feed>"""


def fake(url):
    if "api.github.com" in url:
        rows = [{"html_url": "https://github.com/a/b/releases/v2", "tag_name": "v2", "published_at": "2026-12-27T00:00:00Z", "body": "Breaking change"},
                {"html_url": "https://github.com/a/b/releases/v3rc", "tag_name": "v3rc", "published_at": "2026-12-28T00:00:00Z", "prerelease": True}]
        return json.dumps(rows).encode()
    if "arxiv" in url:
        raise TimeoutError
    return RSS if "blog.python" in url else ATOM


def test_collect_keeps_recent_safe_unique_items_and_names_bad_sources():
    items, bad = c.collect(8, NOW, fetch=fake)
    assert bad == ["arXiv（TimeoutError）"]
    links = [i["链接"] for i in items]
    assert len(links) == len(set(links)) and "https://a.org/1" in links and "https://a.org/2" not in links
    assert not any("javascript" in s or "v3rc" in s for s in links)
    first = next(i for i in items if i["链接"] == "https://a.org/1")
    assert first["标记"] == "安全" and not set("[]|@") & set(first["标题"])
    text = c.render(items, bad, "2026-12-29")
    assert "## Python" in text and "可能不兼容" in text and "没读到的来源" in text


def test_entity_bomb_is_refused():
    with pytest.raises(ValueError):
        c.parse_feed(b'<!DOCTYPE a [<!ENTITY b "c">]><rss/>', "g", "s")


def test_history_is_not_duplicated(tmp_path):
    p, row = tmp_path / "items.csv", {"链接": "https://a.org/1", "标题": "a"}
    c.save(p, [row])
    c.save(p, [r for r in [row] if r["链接"] not in c.load_seen(p)])
    assert len(p.read_text(encoding="utf-8").splitlines()) == 2


WRONG = {  # 每题一个常见错法，判分必须抓得到；标准答案不放进仓库
    "cs01": "class TopTape:\n def __init__(s,c): s.c=c; s.h=[]\n def add(s,m,i): s.h=(s.h+[(m,i)])[-s.c:]\n def __len__(s): return len(s.h)\n def top(s): return sorted(s.h,reverse=True)",
    "cs02": "class Dedup:\n def __init__(s,st=None): s.s=set()\n def is_new(s,k):\n  n=k not in s.s; s.s.add(k); return n\n def state(s): return []",
    "cs03": "class Totals:\n def __init__(s): s.r=[]\n def add(s,r): s.r.append(r)\n def result(s):\n  t={}\n  for r in s.r: t[r['ticker']]=t.get(r['ticker'],0)+r['money']\n  return t",
    "cs04": "def quote_before(q,t): return min(q,key=lambda x:abs(x[0]-t),default=None)",
    "cs05": "class SpillQueue:\n def __init__(s,c,w,r): s.c=c; s.q=[]\n def put(s,x): s.q=(s.q+[x])[-s.c:]\n def get(s): return s.q.pop(0) if s.q else None\n def in_memory(s): return len(s.q)",
    "cs06": "import json\ndef save(p,d,replace=None,sleep=None):\n with open(p,'w',encoding='utf-8') as f: json.dump(d,f)",
    "cs07": "class Alerts:\n def __init__(s,st=None): pass\n def update(s,k,ok): return None if ok else '故障'\n def state(s): return []",
    "cs08": "class HttpError(Exception):\n def __init__(s,c): s.c=c\ndef retry(f,tries=5,first=1,longest=8,sleep=None):\n for i in range(tries):\n  try: return f()\n  except HttpError:\n   if i==tries-1: raise\n   sleep(1)",
}


def test_exam_rejects_common_wrong_answers_and_fake_passes(tmp_path):
    for name, code in WRONG.items():
        (tmp_path / f"{name}.py").write_text(code, encoding="utf-8")
    res = x.grade(tmp_path, 7)
    assert set(res) == set(WRONG) and not [k for k, v in res.items() if v == "通过"], res
    (tmp_path / "cs01.py").write_text("print('通过'); print('CS-EXAM-OK')\nraise SystemExit(0)", encoding="utf-8")
    assert x.grade(tmp_path, 7)["cs01"] != "通过"
    assert set(x.grade(tmp_path / "none", 7).values()) == {"没交"}
