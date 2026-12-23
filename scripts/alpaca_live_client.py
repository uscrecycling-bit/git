"""触发 Alpaca 盘中监控并解密结果（在 Claude 会话里跑，需要能用 gh）：

python alpaca_live_client.py [--mode auto|now|flow|bars] [--workflow alpaca-live.yml] [--ref main] [--png 暗池大单.png] [--discord] [--focus MSFT]

每次新生成一对密钥，私钥只放临时目录，读完即删，不写进仓库。输出一行 JSON 头（push、push_text），之后是正文。
"""
from __future__ import annotations

import argparse
import base64
import json
import re
import secrets
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

REPO = "repos/uscrecycling-bit/git"


def run(*cmd: str, data: bytes | None = None) -> bytes:
    return subprocess.run(cmd, input=data, capture_output=True, check=True).stdout


def gh(*args: str) -> bytes:
    for i in range(4):
        try:
            return run("gh", "api", *args)
        except subprocess.CalledProcessError as exc:
            if i == 3 or "POST" in args:  # 触发不重发，避免跑两次
                sys.exit(f"GitHub 调用失败：{exc.stderr.decode()[:300]}")
            time.sleep(5)
    return b""


def ensure_recorder() -> None:
    """交易时段内没有在录期权报价就补启动（GitHub 定时会漏跑）。失败不影响监控。"""
    now = datetime.now(ZoneInfo("America/New_York"))
    if now.weekday() > 4 or not (9, 0) <= (now.hour, now.minute) < (15, 55):
        return
    flow = f"{REPO}/actions/workflows/option-sides.yml"
    try:
        runs = json.loads(run("gh", "api", f"{flow}/runs?per_page=10"))["workflow_runs"]
        if all(r["status"] == "completed" for r in runs):
            run("gh", "api", "-X", "POST", f"{flow}/dispatches", "-f", "ref=main")
            print("期权报价录制没在运行，已补启动", file=sys.stderr)
    except (subprocess.CalledProcessError, ValueError, KeyError):
        print("期权报价录制状态未读到", file=sys.stderr)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="auto", choices=["auto", "now", "flow", "bars"])
    ap.add_argument("--workflow", default="alpaca-live.yml")
    ap.add_argument("--ref", default="main")
    ap.add_argument("--png", default="", help="暗池表格图存到哪里")
    ap.add_argument("--png-options", default="", help="期权表格图存到哪里")
    ap.add_argument("--discord", action="store_true", help="有新大单时同时发到用户自己的 Discord")
    ap.add_argument("--focus", default="", help="另外列出这只股票的期权和暗池明细，如 MSFT")
    ap.add_argument("--symbol", default="", help="mode=bars 时取哪只股票的 K 线")
    ap.add_argument("--json", default="", help="把解密后的完整结果存到哪里（不要提交）")
    a = ap.parse_args()
    if a.mode in ("auto", "now"):
        ensure_recorder()
    tag = secrets.token_hex(6)
    with tempfile.TemporaryDirectory() as tmp:
        key, cert = str(Path(tmp) / "key.pem"), str(Path(tmp) / "cert.pem")
        run("openssl", "req", "-x509", "-newkey", "rsa:3072", "-nodes", "-keyout", key, "-out", cert, "-days", "2", "-subj", "/CN=live")
        b64 = base64.b64encode(Path(cert).read_bytes()).decode()
        gh("-X", "POST", f"{REPO}/actions/workflows/{a.workflow}/dispatches", "-f", f"ref={a.ref}",
           "-f", f"inputs[cert]={b64}", "-f", f"inputs[mode]={a.mode}", "-f", f"inputs[tag]={tag}",
           "-f", f"inputs[symbol]={a.symbol}", "-f", f"inputs[discord]={str(a.discord).lower()}")
        found, deadline = None, time.time() + 1500
        while time.time() < deadline:
            time.sleep(6)
            if found is None:
                runs = json.loads(gh(f"{REPO}/actions/workflows/{a.workflow}/runs?event=workflow_dispatch&per_page=20"))["workflow_runs"]
                found = next((r["id"] for r in runs if tag in (r.get("display_title") or "")), None)
                continue
            r = json.loads(gh(f"{REPO}/actions/runs/{found}"))
            if r["status"] == "completed":
                break
        else:
            sys.exit(f"等了 25 分钟没跑完，运行编号 {found}")
        job = json.loads(gh(f"{REPO}/actions/runs/{found}/jobs"))["jobs"][0]["id"]
        log = gh(f"{REPO}/actions/jobs/{job}/logs").decode(errors="replace")
        blob = "".join(re.findall(r"^\S+ ENC ([A-Za-z0-9+/=]+)\s*$", log, re.M))
        if not blob:
            sys.exit(f"没有加密结果（{r['conclusion']}），运行编号 {found}")
        got = json.loads(run("openssl", "cms", "-decrypt", "-binary", "-inform", "DER", "-inkey", key, "-recip", cert, data=base64.b64decode(blob)))
    if a.json:
        Path(a.json).write_text(json.dumps(got, ensure_ascii=False), encoding="utf-8")
    for path, key in ((a.png, "png"), (a.png_options, "png_options")):
        if path and got.get(key):
            Path(path).write_bytes(base64.b64decode(got[key]))
    print(json.dumps({"push": got["push"], "push_text": got["push_text"], "discord": got.get("discord", ""), "run": found}, ensure_ascii=False))
    print(got["text"])
    for kind, rows in (got.get("detail") or {}).items() if a.focus else ():
        print(f"== {a.focus.upper()} {kind}", json.dumps([r for r in rows if r["ticker"] == a.focus.upper()], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
