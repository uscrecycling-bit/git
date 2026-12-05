"""信号推送（对应 Megapro 的 Discord-Bots）。

和原示例的区别：webhook 地址从环境变量 DISCORD_WEBHOOK_URL 读取，绝不写进代码。
原示例把真实的 webhook 地址直接提交到了公开仓库，任何人都能用它往频道里发消息。
如果你不小心提交过 webhook，请到 Discord 频道设置里删除并重建它。

默认 dry_run=True，只打印不发送，确认无误后再改成 False。
"""
from __future__ import annotations

import json
import os
import urllib.request

import pandas as pd


def format_signals(prev: pd.Series, curr: pd.Series, date) -> list[str]:
    """比较前后两次的目标仓位，生成"买入/卖出/调仓"消息。"""
    msgs = []
    for tk in sorted(set(prev.index) | set(curr.index)):
        a, b = float(prev.get(tk, 0.0)), float(curr.get(tk, 0.0))
        if abs(a - b) < 1e-9:
            continue
        if a == 0:
            action = "买入"
        elif b == 0:
            action = "卖出"
        else:
            action = "调仓"
        msgs.append(f"{pd.Timestamp(date).date()} {action} {tk}: {a:.0%} → {b:.0%}")
    return msgs


def send_discord(text: str, dry_run: bool = True, webhook_url: str | None = None) -> bool:
    if dry_run:
        print("[dry-run]", text)
        return True
    url = webhook_url or os.environ.get("DISCORD_WEBHOOK_URL")
    if not url:
        raise RuntimeError("请设置环境变量 DISCORD_WEBHOOK_URL")
    body = json.dumps({"content": text[:2000]}).encode("utf-8")  # Discord 单条上限 2000 字符
    # Discord 前面的 Cloudflare 会拒绝默认的 Python-urllib 标识（403），所以带上自己的 User-Agent
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json",
                                                          "User-Agent": "DiscordBot (https://github.com/uscrecycling-bit/git, 1.0)"})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return 200 <= resp.status < 300
    except Exception as e:  # noqa: BLE001  推送失败不让整个日报任务中断；不打印网址
        print(f"Discord 推送失败：{type(e).__name__} {getattr(e, 'code', '')}")
        return False
