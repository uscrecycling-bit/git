"""检查 FINNHUB_API_KEY 是否已在 GitHub Secrets 里接通（不打印 key）。"""
import os
import sys

import requests

key = os.getenv("FINNHUB_API_KEY", "").strip()
if not key:
    print("❌ 没有读到 FINNHUB_API_KEY（GitHub Secrets 里还没有，或名字不对）")
    sys.exit(1)
r = requests.get("https://finnhub.io/api/v1/calendar/earnings",
                 params={"from": "2026-12-01", "to": "2027-02-28", "symbol": "AAPL"},
                 headers={"X-Finnhub-Token": key}, timeout=30)
if r.status_code != 200:
    print(f"❌ Finnhub 返回 {r.status_code}（key 可能填错或未生效）")
    sys.exit(1)
cal = r.json().get("earningsCalendar") or []
print(f"✅ Finnhub 已接通。示例：AAPL 未来财报 {[c.get('date') for c in cal][:3] or '暂无公布日期'}")
rec = requests.get("https://finnhub.io/api/v1/stock/recommendation", params={"symbol": "NVDA"},
                   headers={"X-Finnhub-Token": key}, timeout=30)
if rec.status_code == 200 and rec.json():
    x = rec.json()[0]
    print(f"✅ 分析师推荐（NVDA，{x.get('period')}）：强买 {x.get('strongBuy')} 买 {x.get('buy')} 持有 {x.get('hold')} 卖 {x.get('sell')} 强卖 {x.get('strongSell')}")
