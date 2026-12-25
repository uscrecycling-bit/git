"""期权大单方向：盘中录下成交那一刻的买卖价，再判断是主动买还是主动卖。观察用，0 票。

- Alpaca 没有历史期权报价，事后补不回来，所以由 scripts/option_side_recorder.py 在盘中录。
- 看多（绿）= 主动买看涨或主动卖看跌；看空（红）= 主动买看跌或主动卖看涨；白 = 成交在买卖价中间；❓ = 没录到有效报价。
- 组合单的每一腿单独判断，不代表整个组合的方向；大单也可能是对冲或调仓，方向只是推断。
- 录到的内容加密后放 Actions 临时文件（保留 1 天），不进仓库、不进日志。
"""
from __future__ import annotations

import hashlib
import hmac
import io
import json
import os
import subprocess
import zipfile

import pandas as pd

SNAPS = ("0952", "1012", "1032", "1052", "1112", "1132", "1152", "1212", "1232", "1250",
         "1312", "1332", "1352", "1412", "1432", "1452", "1512", "1532", "1552", "1612", "1617", "1632", "1702")  # 和 option-sides.yml 一致
MAX_AFTER_NS = 1_500_000_000  # 报价最多晚于成交 1.5 秒
MID = 0.1  # 离中间价不到价差的 10% 算中间
OUTSIDE = 0.5  # 超出买卖价半个价差以上，说明报价已经变了，不硬分


def artifact(day: str, snap: str) -> str:
    return f"option-sides-{day}-{snap}"


def key(symbol: str, ns: int, price: float, size: float) -> str:
    return f"{symbol}|{ns}|{float(price):g}|{int(size)}"


def direction(right: str, price: float, trade_ns: int, quote: list | None) -> str:
    """quote = [bid, ask, 报价时间 ns]。返回 bull / bear / mid / unk。"""
    if not quote:
        return "unk"
    bid, ask, at = quote
    if not (bid and ask and 0 < bid < ask) or at - trade_ns > MAX_AFTER_NS:
        return "unk"
    where = (price - bid) / (ask - bid)
    if not -OUTSIDE <= where <= 1 + OUTSIDE:
        return "unk"
    if abs(where - 0.5) < MID:
        return "mid"
    return "bull" if (where > 0.5) == (right == "C") else "bear"


def _env() -> dict:
    secret = os.environ["APCA_API_SECRET_KEY"].encode()
    return {**os.environ, "SIDE_KEY": hmac.new(secret, b"option-sides-v1", hashlib.sha256).hexdigest()}


def _openssl(data: bytes, *flags: str) -> bytes:
    cmd = ["openssl", "enc", "-aes-256-cbc", "-pbkdf2", "-iter", "100000", "-pass", "env:SIDE_KEY", *flags]
    return subprocess.run(cmd, input=data, capture_output=True, check=True, env=_env()).stdout


def seal(state: dict) -> bytes:
    return _openssl(json.dumps(state).encode(), "-salt")


def unseal(blob: bytes) -> dict:
    return json.loads(_openssl(blob, "-d"))


def load(day: str) -> dict:
    """{quotes: {成交: [bid, ask, ns]}, spans: [[起, 止]], market: [名单以外的大单合约]}。没有录到就是空的，图上全部是 ❓。"""
    import requests

    out = {"quotes": {}, "spans": [], "market": [], "meta": {}}
    token, repo = os.environ.get("GITHUB_TOKEN"), os.environ.get("GITHUB_REPOSITORY")
    if not token or not repo:
        return out
    head = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"}
    done = set()  # 同一次录制的同一班，最新一份已包含前面的，只下载最新的
    for snap in reversed(SNAPS):
        r = requests.get(f"https://api.github.com/repos/{repo}/actions/artifacts", params={"name": artifact(day, snap)}, headers=head, timeout=30)
        r.raise_for_status()
        for a in r.json().get("artifacts", []):
            if a["expired"] or (a.get("workflow_run") or {}).get("head_branch") != "main":
                continue
            if (shift := (a["workflow_run"].get("id"), snap <= "1250")) in done:
                continue
            z = requests.get(a["archive_download_url"], headers=head, timeout=60)
            z.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(z.content)) as f:
                got = unseal(f.read("sides.enc"))
            if shift[0]:
                done.add(shift)
            out["quotes"] = got["quotes"] | out["quotes"]
            out["spans"] += got["spans"]
            out["market"] = sorted({*out["market"], *got.get("market", [])})
            out["meta"] = dict(got.get("meta") or {}) | out["meta"]  # 旧的 sides.enc 没有 meta
    return out


def trade_ns(t) -> int:
    ts = pd.Timestamp(t)
    return int(ts.as_unit("ns").value)
