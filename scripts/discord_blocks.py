"""把最新的“大宗交易日报”（股票大单）摘要推到 Discord。读 shared/大宗日报.md，只发文字。默认只打印，--send 才真发；同一天只该由日常任务发一次。
场外成交看不出买卖方向；高于 / 低于 VWAP 只是成交位置，不是买卖方向。不构成投资建议。"""
from __future__ import annotations

import json
import os
import re
import sys
import urllib.request
from pathlib import Path

REPORT = Path(__file__).resolve().parents[1] / "shared" / "大宗日报.md"


def cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def build(text: str) -> str:
    """日报 Markdown → Discord 文字：七大科技股汇总 + 全场最大的 8 笔。"""
    day = re.search(r"# 大宗交易日报 (\d{4}-\d{2}-\d{2})", text)
    if not day:
        raise ValueError("日报没有日期")
    rows, big, tk = [], [], None
    for ln in text.splitlines():
        m = re.match(r"\*\*([A-Z.\-]+)\*\*（", ln)
        if m:
            tk = m.group(1)
        c = cells(ln) if ln.startswith("|") else []
        if len(c) == 8 and re.fullmatch(r"[A-Z.\-]+", c[0]) and c[1].isdigit():
            rows.append(c)
        elif len(c) == 6 and tk and re.fullmatch(r"\d\d:\d\d:\d\d", c[0]):
            big.append((float(c[3].replace(",", "")), tk, c))
    if not rows:
        raise ValueError("日报没有汇总表")
    L = [f"💰 **交易大单 · {day.group(1)} 收盘**（七大科技股；单笔 ≥1 万股且 ≥200 万美元，或 ≥1000 万美元）", "```", "代码   笔数  金额(百万$)  占成交  场外   大宗均价"]
    L += [f"{c[0]:<6}{c[1]:>4}{c[2]:>10}{c[3]:>9}{c[4]:>6}{c[5]:>10}" for c in rows]
    L += ["```", "**最大的单笔**"]
    L += [f"• {t} {c[0][:5]}　{c[2]} 股 @ {c[1]}　{v:,.1f} 百万　{c[4]}　VWAP {c[5]}" for v, t, c in sorted(big, key=lambda x: -x[0])[:8]]
    L.append("场外成交看不出买卖方向。状态：观察，没有回测过预测力。不构成投资建议。")
    return "\n".join(L)[:1990]


def main(argv: list[str]) -> int:
    msg = build(REPORT.read_text(encoding="utf-8"))
    if "--send" not in argv:
        print(msg)
        return 0
    url = os.environ.get("DISCORD_WEBHOOK_URL", "").strip()
    if not url:
        print("❌ 没有 DISCORD_WEBHOOK_URL")
        return 1
    body = json.dumps({"content": msg, "username": "量化信号", "allowed_mentions": {"parse": []}}).encode()
    q = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json", "User-Agent": "DiscordBot (https://github.com/uscrecycling-bit/git, 1.0)"})
    try:
        with urllib.request.urlopen(q, timeout=30):
            print("✅ 已推送")
            return 0
    except Exception as e:  # noqa: BLE001  不打印网址
        print(f"❌ 推送失败：{type(e).__name__} {getattr(e, 'code', '')}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
