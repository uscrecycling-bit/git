"""把热门榜（reports/popular/最新.md）前 15 名推到 Discord（DISCORD_WEBHOOK_URL），只发文字。不打印网址。不构成投资建议。"""
import os
import re
import sys
from pathlib import Path

import requests

url = os.getenv("DISCORD_WEBHOOK_URL", "").strip()
if not url:
    sys.exit("❌ 没有 DISCORD_WEBHOOK_URL")
src = Path("reports/popular/最新.md")
if not src.is_file():
    sys.exit("❌ 没有热门榜")
text = src.read_text(encoding="utf-8")
day = (re.search(r"生成于 (\S+)", text) or [None, "?"])[1]
rows = [ln.strip("|").split("|") for ln in text.splitlines() if re.match(r"^\|\s*\d+\s*\|", ln)]
lines = [f"🔥 **热门榜 · {day}**（社交热度 ApeWisdom + 暗池 + 恐惧贪婪；状态：观察）", "```",
         f"{'#':>2} {'代码':<5}{'涨跌':>7} {'提及(前日)':<11}{'暗池':<5}恐惧贪婪"]
for r in rows[:15]:
    c = [x.strip() for x in r]
    dark = c[6].split()[0] if c[6] else ""
    lines.append(f"{c[0]:>2} {c[1]:<6}{c[3]:>7} {c[5]:<12}{dark:<5}{c[8]}")
lines += ["```", "看点：热门 + 极度恐惧 + 暗池偏多 → 留意恐慌消退；热门 + 极度贪婪 → 小心追高。不构成投资建议。"]
msg = "\n".join(lines)[:1990]
r = requests.post(url, json={"content": msg, "username": "量化信号"}, timeout=60)
print("✅ 已推送" if r.status_code in (200, 204) else f"❌ Discord 返回 {r.status_code}")
sys.exit(0 if r.status_code in (200, 204) else 1)
