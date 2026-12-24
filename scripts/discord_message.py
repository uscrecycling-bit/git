"""把一段文字发到 DISCORD_WEBHOOK_URL 对应的频道。文字从环境变量 MESSAGE 读取；参数里的 .png 作附件跟在最后一条（一次最多 10 张）；不会 @ 任何人；默认只打印，--send 才真发。"""
from __future__ import annotations

import json
import os
import sys
import urllib.request
import uuid
from pathlib import Path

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


def package(text: str, images: list[Path]) -> tuple[bytes, str]:
    """(请求内容, Content-Type)。有图时用 multipart；附件名不带私库里的文件名。"""
    body = json.dumps({"content": text, "username": "SQRC 报告", "allowed_mentions": {"parse": []}}).encode()
    if not images:
        return body, "application/json"
    mark = uuid.uuid4().hex
    out = f'--{mark}\r\nContent-Disposition: form-data; name="payload_json"\r\nContent-Type: application/json\r\n\r\n'.encode() + body + b"\r\n"
    for i, p in enumerate(images):
        out += f'--{mark}\r\nContent-Disposition: form-data; name="files[{i}]"; filename="chart{i + 1}.png"\r\nContent-Type: image/png\r\n\r\n'.encode() + p.read_bytes() + b"\r\n"
    return out + f"--{mark}--\r\n".encode(), f"multipart/form-data; boundary={mark}"


def main(argv: list[str]) -> int:
    parts = chunks(os.environ.get("MESSAGE", ""))
    images = [Path(a) for a in argv if a.endswith(".png")]
    if len(images) > 10:
        print("一次最多 10 张图")
        return 1
    if images and not parts:
        parts = [""]
    if not parts:
        print("没有内容，不发送")
        return 1
    if "--send" not in argv:
        print("\n---\n".join(parts) + (f"\n（附图 {len(images)} 张）" if images else ""))
        return 0
    url = os.environ.get("DISCORD_WEBHOOK_URL")
    if not url:
        print("没有设置 DISCORD_WEBHOOK_URL")
        return 1
    for n, p in enumerate(parts, 1):
        body, kind = package(p, images if n == len(parts) else [])
        r = urllib.request.Request(url, data=body, headers={"Content-Type": kind, "User-Agent": "DiscordBot (https://github.com/uscrecycling-bit/git, 1.0)"})
        try:
            with urllib.request.urlopen(r, timeout=60):
                pass
        except Exception as e:  # noqa: BLE001  不打印网址
            print(f"Discord 推送失败：{type(e).__name__} {getattr(e, 'code', '')}")
            return 1
    print(f"已发送 {len(parts)} 条，附图 {len(images)} 张")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
