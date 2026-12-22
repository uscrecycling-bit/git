"""把图片卡发到 Discord（DISCORD_WEBHOOK_URL）：大盘面板 + 个股趋势卡两张图。不 @ 任何人，不打印网址。"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = [ROOT / "reports" / "cards" / "大盘面板.png", ROOT / "reports" / "cards" / "个股趋势卡.png"]


def main() -> int:
    url = os.environ.get("DISCORD_WEBHOOK_URL")
    files = [p for p in FILES if p.exists()]
    if not files:
        print("没有图片卡，不发送")
        return 1
    if not url:
        print("没有 DISCORD_WEBHOOK_URL，只生成不发送")
        return 0
    import requests
    payload = {"content": "📊 收盘图片卡：大盘面板 + 个股趋势卡（趋势 = 收盘相对 200 日线；EWT 为观察）。不构成投资建议。",
               "allowed_mentions": {"parse": []}}
    handles = [p.open("rb") for p in files]
    try:
        r = requests.post(url, data={"payload_json": json.dumps(payload, ensure_ascii=False)},
                          files={f"files[{i}]": (p.name, h, "image/png") for i, (p, h) in enumerate(zip(files, handles))}, timeout=60)
    finally:
        for h in handles:
            h.close()
    print(f"图片卡推送：HTTP {r.status_code}")
    return 0 if r.ok else 1


if __name__ == "__main__":
    sys.exit(main())
