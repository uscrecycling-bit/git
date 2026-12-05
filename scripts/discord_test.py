"""向 DISCORD_WEBHOOK_URL 发一条测试消息（不打印网址）。"""
import os
import sys

import requests

url = os.getenv("DISCORD_WEBHOOK_URL", "").strip()
if not url:
    print("❌ 没有读到 DISCORD_WEBHOOK_URL")
    sys.exit(1)
msg = ("✅ **信号推送已接通**\n"
       "以后这里会收到：🚀 Gamma Squeeze 突破、🎯 交易计划触发、📍 关键价位突破/跌破、"
       "🔥 异常期权大单、🥶/🤑 恐惧贪婪极端、🌊 广度冲洗、📊 每日 6A 摘要。\n"
       "每条都会标注 ✅ 已验证 或 观察。不构成投资建议。")
r = requests.post(url, json={"content": msg, "username": "量化信号"}, timeout=30)
print("✅ 已发送" if r.status_code in (200, 204) else f"❌ Discord 返回 {r.status_code}")
sys.exit(0 if r.status_code in (200, 204) else 1)
