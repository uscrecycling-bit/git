"""把一段文字发到 DISCORD_WEBHOOK_URL 对应的频道。文字从环境变量 MESSAGE 读取；不会 @ 任何人；默认只打印，--send 才真发。"""
from __future__ import annotations

import json
import os
import sys
import urllib.request

LIMIT = 1900                                     # Discord 单条上限 2000 字符


def chunks(text: str, limit: int = LIMIT) -> list[str]:
    """按行切分，尽量不把一行切断。"""
    out, cur = [], ""
    for ln in text.replace("\\n", "\n").strip().splitlines():
        while len(ln) > limit:
            out, cur, ln = out + ([cur] if cur else []) + [ln[:limit]], "", ln[limit:]
        if len(cur) + len(ln) + 1 > limit:
            out.append(cur)
            cur = ln
        else:
            cur = f"{cur}\n{ln}" if cur else ln
    return out + ([cur] if cur else [])


def main(argv: list[str]) -> int:
    parts = chunks(os.environ.get("MESSAGE", ""))
    if not parts:
        print("没有内容，不发送")
        return 1
    if "--send" not in argv:
        print("\n---\n".join(parts))
        return 0
    url = os.environ.get("DISCORD_WEBHOOK_URL")
    if not url:
        print("没有设置 DISCORD_WEBHOOK_URL")
        return 1
    for p in parts:
        body = json.dumps({"content": p, "username": "SQRC 报告", "allowed_mentions": {"parse": []}}).encode()
        r = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json", "User-Agent": "DiscordBot (https://github.com/uscrecycling-bit/git, 1.0)"})
        try:
            with urllib.request.urlopen(r, timeout=15):
                pass
        except Exception as e:  # noqa: BLE001  不打印网址
            print(f"Discord 推送失败：{type(e).__name__} {getattr(e, 'code', '')}")
            return 1
    print(f"已发送 {len(parts)} 条")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
