"""Alpaca 盘中监控（GitHub Actions 里跑）：python scripts/alpaca_live_monitor.py

公开仓库的日志人人可见，所以行情只以加密形式输出：LIVE_CERT = 本次会话新生成的公钥证书（base64），
没有它就不运行。私钥只在会话里，不进仓库。解密见 scripts/alpaca_live_client.py。
"""
from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from darkpool_board import EXTRA  # noqa: E402
from live_board_image import draw  # noqa: E402

from quant_lab import alpaca_data as ad  # noqa: E402
from quant_lab import live_monitor as lm  # noqa: E402
from quant_lab import sip_sessions as ss  # noqa: E402


def encrypt(data: bytes, cert_b64: str) -> list[str]:
    with tempfile.TemporaryDirectory() as tmp:
        pem = Path(tmp) / "cert.pem"
        pem.write_bytes(base64.b64decode(cert_b64, validate=True))
        out = subprocess.run(["openssl", "cms", "-encrypt", "-aes256", "-binary", "-outform", "DER", str(pem)],
                             input=data, capture_output=True, check=True).stdout
    text = base64.b64encode(out).decode()
    return [text[i:i + 100] for i in range(0, len(text), 100)]


def names() -> list[str]:
    focus = [w for line in (ROOT / "focus.txt").read_text(encoding="utf-8").splitlines()
             for w in re.findall(r"[A-Z.]+", line.split("#")[0])]
    return list(dict.fromkeys(lm.INDEXES + lm.OPTIONS + focus + EXTRA))


def main() -> int:
    cert = os.environ.get("LIVE_CERT", "").strip()
    if not cert:
        print("缺少公钥，不运行")
        return 1
    encrypt(b"test", cert)  # 先确认公钥可用，再取数据
    now = pd.Timestamp.now(tz=ad.NY)
    try:
        raw = lm.collect(now, names(), os.environ.get("LIVE_MODE") == "now")
        got = lm.render(raw)
        if raw["status"] == "ok":
            bad = [f[3:] for f in raw["failed"] if f.startswith("暗池 ")]
            got["png"] = base64.b64encode(draw(raw["board"], raw["day"], raw["end"], bad)).decode()
    except Exception as exc:  # 日志公开，不打印错误细节
        got = {"push": True, "push_text": "Alpaca 盘中监控运行失败", "text": f"运行失败：{ss.fetch_error(exc)}"}
    for line in encrypt(json.dumps(got, ensure_ascii=False).encode(), cert):
        print("ENC", line)
    print("完成（结果已加密）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
