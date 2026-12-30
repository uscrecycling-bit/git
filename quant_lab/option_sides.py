"""期权大单方向：盘中录下成交那一刻的买卖价，再判断是主动买还是主动卖。观察用，0 票。

- Alpaca 没有历史期权报价，事后补不回来，所以由 scripts/option_side_recorder.py 在盘中录。
- 看多（绿）= 主动买看涨或主动卖看跌；看空（红）= 主动买看跌或主动卖看涨；白 = 成交在买卖价中间；❓ = 没录到有效报价。
- 组合单的每一腿单独判断，不代表整个组合的方向；大单也可能是对冲或调仓，方向只是推断。
- 录到的内容先 gzip 再加密，放 Actions 临时文件（保留 1 天），不进仓库、不进日志。
- 解密后若是 gzip（魔数 1f 8b）就解开；旧的未压缩 JSON 快照仍按原文读取。
"""
from __future__ import annotations

import gzip
import hashlib
import hmac
import json
import os
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

import pandas as pd

SNAPS = ("0952", "1012", "1032", "1052", "1112", "1132", "1152", "1212", "1232", "1250",
         "1312", "1332", "1352", "1412", "1432", "1452", "1512", "1532", "1552", "1612", "1617", "1632", "1702")  # 和 option-sides.yml 一致
MAX_AFTER_NS = 1_500_000_000  # 仅用于事后诊断窗口；实时方向不再使用成交后报价
MAX_QUOTE_AGE_NS = 1_500_000_000  # 成交前报价超过 1.5 秒视为过期，实时方向不明
MID = 0.1  # 离中间价不到价差的 10% 算中间
OUTSIDE = 0.5  # 超出买卖价半个价差以上，说明报价已经变了，不硬分


def artifact(day: str, snap: str) -> str:
    return f"option-sides-{day}-{snap}"


def key(symbol: str, ns: int, price: float, size: float) -> str:
    """Legacy CSV join key. Collides on identical same-ns prints; OCIM-01 uses event_key()."""
    return f"{symbol}|{ns}|{float(price):g}|{int(size)}"


def event_key(
    symbol: str,
    ns: int,
    price: float,
    size: float,
    *,
    exchange: str | None = None,
    source: str | None = None,
    sequence: str | int | None = None,
    occurrence: int = 0,
    trade_id: str | None = None,
) -> str:
    """Collision-free raw event key. Native trade_id wins; otherwise venue/source/sequence/occurrence."""
    if trade_id not in (None, ""):
        return f"id|{source or ''}|{symbol}|{trade_id}"
    return (
        f"{symbol}|{int(ns)}|{float(price):g}|{int(size)}|"
        f"{exchange or ''}|{source or ''}|{'' if sequence is None else sequence}|{int(occurrence)}"
    )


def causal_quote_reason(
    trade_ns: int,
    quote: list | None,
    *,
    quote_received_at: int | None = None,
    trade_received_at: int | None = None,
    max_age_ns: int = MAX_QUOTE_AGE_NS,
) -> str | None:
    """None if the quote may be used for real-time causal direction; otherwise a block reason."""
    if not quote:
        return "MISSING_QUOTE"
    bid, ask, at = quote[0], quote[1], quote[2] if len(quote) > 2 else None
    if bid is None or ask is None or at is None:
        return "MISSING_QUOTE"
    try:
        bid_f, ask_f, q_ns, t_ns = float(bid), float(ask), int(at), int(trade_ns)
    except (TypeError, ValueError):
        return "MISSING_QUOTE"
    if not (bid_f >= 0 and ask_f > bid_f):
        return "MISSING_QUOTE"
    if q_ns > t_ns:
        return "FUTURE_QUOTE"
    if t_ns - q_ns > int(max_age_ns):
        return "STALE_QUOTE"
    if bid_f > ask_f:
        return "CROSSED_QUOTE"
    if bid_f == ask_f:
        return "LOCKED_QUOTE"
    if (
        quote_received_at is not None
        and trade_received_at is not None
        and int(quote_received_at) > int(trade_received_at)
    ):
        return "EARLY_QUOTE_LATE_RECEIVE"
    return None


def direction(
    right: str,
    price: float,
    trade_ns: int,
    quote: list | None,
    *,
    quote_received_at: int | None = None,
    trade_received_at: int | None = None,
) -> str:
    """Causal NBBO direction. Post-trade, stale, locked, crossed, or late-received quotes stay unk."""
    if causal_quote_reason(
        trade_ns, quote, quote_received_at=quote_received_at, trade_received_at=trade_received_at
    ):
        return "unk"
    bid, ask, _at = quote
    where = (price - bid) / (ask - bid)
    if not -OUTSIDE <= where <= 1 + OUTSIDE:
        return "unk"
    if abs(where - 0.5) < MID:
        return "mid"
    return "bull" if (where > 0.5) == (right == "C") else "bear"


def _env() -> dict:
    secret = os.environ["APCA_API_SECRET_KEY"].encode()
    return {**os.environ, "SIDE_KEY": hmac.new(secret, b"option-sides-v1", hashlib.sha256).hexdigest()}


def _openssl_cmd(*flags: str) -> list[str]:
    return ["openssl", "enc", "-aes-256-cbc", "-pbkdf2", "-iter", "100000", "-pass", "env:SIDE_KEY", *flags]


def _openssl(data: bytes, *flags: str) -> bytes:
    return subprocess.run(_openssl_cmd(*flags), input=data, capture_output=True, check=True, env=_env()).stdout


def _openssl_file(src: Path, dst: Path, *flags: str) -> None:
    """Stream openssl between files so ciphertext and plaintext are not both held as Python bytes."""
    src, dst = Path(src), Path(dst)
    with src.open("rb") as inf, dst.open("wb") as outf:
        subprocess.run(_openssl_cmd(*flags), stdin=inf, stdout=outf, check=True, env=_env())


GZIP_MAGIC = b"\x1f\x8b"
# 录制每 5 秒整份重写 sides.enc；level 1 换速度，JSON 明细仍能压到大约原来的 1/5–1/10。
GZIP_LEVEL = 1


def pack_plain(state: dict) -> bytes:
    """JSON 快照 → gzip。字段与 json.dumps(state) 完全一致，只缩小体积。"""
    return gzip.compress(json.dumps(state).encode(), compresslevel=GZIP_LEVEL, mtime=0)


def decode_plain(plain: bytes) -> dict:
    """解密后的明文：新快照是 gzip，旧快照是未压缩 JSON。截断或损坏的 gzip 直接报错，不返回半份。"""
    if plain.startswith(GZIP_MAGIC):
        plain = gzip.decompress(plain)
    return json.loads(plain)


def decode_plain_file(path: str | Path) -> dict:
    """Parse a decrypted snapshot from disk, then delete the plaintext file immediately."""
    path = Path(path)
    try:
        with path.open("rb") as fh:
            magic = fh.read(2)
        if magic == GZIP_MAGIC:
            with gzip.open(path, "rt", encoding="utf-8") as fh:
                return json.load(fh)
        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh)
    finally:
        try:
            path.unlink()
        except FileNotFoundError:
            pass


def seal(state: dict) -> bytes:
    return _openssl(pack_plain(state), "-salt")


def unseal_file(enc_path: str | Path) -> dict:
    """Decrypt sides.enc on disk, parse, and unlink ciphertext + plaintext as soon as possible."""
    enc_path = Path(enc_path)
    plain_path = enc_path.with_name(enc_path.name + ".plain")
    try:
        _openssl_file(enc_path, plain_path, "-d")
        try:
            enc_path.unlink()
        except FileNotFoundError:
            pass
        return decode_plain_file(plain_path)
    finally:
        for leftover in (enc_path, plain_path):
            try:
                leftover.unlink()
            except FileNotFoundError:
                pass


def unseal(blob: bytes) -> dict:
    """Decrypt via temp files so a ~2 GB sides.enc is not held as ciphertext + plaintext + dict together."""
    tmpdir = Path(tempfile.mkdtemp(prefix="sides-unseal-"))
    enc_path = tmpdir / "sides.enc"
    try:
        enc_path.write_bytes(blob)
        del blob
        return unseal_file(enc_path)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def load(day: str) -> dict:
    """{quotes: {成交: [bid, ask, ns]}, spans: [[起, 止]], market: [名单以外的大单合约]}。没有录到就是空的，图上全部是 ❓。"""
    import requests

    out = {"quotes": {}, "spans": [], "market": [], "meta": {}, "ocim01": [], "quote_events": [], "coverage": {}}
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
            z = requests.get(a["archive_download_url"], headers=head, timeout=60, stream=True)
            z.raise_for_status()
            tmpdir = Path(tempfile.mkdtemp(prefix="sides-load-"))
            zip_path = tmpdir / "artifact.zip"
            enc_path = tmpdir / "sides.enc"
            try:
                with zip_path.open("wb") as zh:
                    chunks = z.iter_content(1 << 20) if hasattr(z, "iter_content") else (z.content,)
                    for chunk in chunks:
                        if chunk:
                            zh.write(chunk)
                del z
                with zipfile.ZipFile(zip_path) as f, f.open("sides.enc") as src, enc_path.open("wb") as dst:
                    shutil.copyfileobj(src, dst, length=1 << 20)
                zip_path.unlink(missing_ok=True)
                got = unseal_file(enc_path)
            finally:
                shutil.rmtree(tmpdir, ignore_errors=True)
            if shift[0]:
                done.add(shift)
            out["quotes"] = got["quotes"] | out["quotes"]
            out["spans"] += got["spans"]
            out["market"] = sorted({*out["market"], *got.get("market", [])})
            out["meta"] = dict(got.get("meta") or {}) | out["meta"]  # 旧的 sides.enc 没有 meta
            if got.get("ocim01"):
                incoming = got.get("ocim01") or []
                got["ocim01"] = []
                out["ocim01"] = incoming if not out.get("ocim01") else incoming + list(out.get("ocim01") or [])
            if got.get("quote_events"):
                incoming_q = got.get("quote_events") or []
                got["quote_events"] = []
                out["quote_events"] = incoming_q if not out.get("quote_events") else incoming_q + list(out.get("quote_events") or [])
            if got.get("coverage"):
                out["coverage"] = dict(got.get("coverage") or {})
            del got
    return out


def trade_ns(t) -> int:
    ts = pd.Timestamp(t)
    return int(ts.as_unit("ns").value)
