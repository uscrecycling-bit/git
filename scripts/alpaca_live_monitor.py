"""Alpaca 盘中监控（GitHub Actions 里跑）：python scripts/alpaca_live_monitor.py

公开仓库的日志人人可见，所以行情只以加密形式输出：LIVE_CERT = 本次会话新生成的公钥证书（base64），
没有它就不运行。私钥只在会话里，不进仓库。解密见 scripts/alpaca_live_client.py。
LIVE_DISCORD=true 时，有新大单就把正文和暗池图发到用户自己的 Discord 频道（用户 2026-12-23 确认频道只有本人）。
Alpaca 数据不能转发给别人：频道加了其他人就要关掉。日志只写成功或失败。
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
from discord_message import chunks  # noqa: E402
from live_board_image import draw, draw_options  # noqa: E402

from quant_lab import alpaca_data as ad  # noqa: E402
from quant_lab import live_flow as lf  # noqa: E402
from quant_lab import live_monitor as lm  # noqa: E402
from quant_lab import sip_sessions as ss  # noqa: E402

EXCLUDE = {"BIL", "PANW"}  # 用户 2026-12-23：盘中监控不看这两只（收盘后的看板不受影响）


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
    return [s for s in dict.fromkeys(lm.INDEXES + lm.OPTIONS + focus + EXTRA) if s not in EXCLUDE]


def share(got: dict) -> str:
    """发到 Discord；返回状态，不带网址和内容。"""
    import requests

    url = os.environ.get("DISCORD_WEBHOOK_URL")
    if not url:
        return "没有设置 webhook"
    parts = chunks(f"📣 {got['text']}")
    for i, part in enumerate(parts):
        body = {"payload_json": json.dumps({"content": part, "username": "SQRC 报告", "allowed_mentions": {"parse": []}})}
        files = {}
        if i == len(parts) - 1:
            for j, (key, name) in enumerate((("png", "Big_Dark_Pool_Trades.png"), ("png_options", "Big_Option_Trades.png"))):
                if got.get(key):
                    files[f"files[{j}]"] = (name, base64.b64decode(got[key]), "image/png")
        try:
            code = requests.post(url, data=body, files=files or None, timeout=30).status_code
        except requests.RequestException as exc:
            return f"失败（{type(exc).__name__}）"
        if code >= 300:
            return f"失败（HTTP {code}）"
    return "已发送"


def stock_bars(symbol: str, now: pd.Timestamp) -> dict:
    """单只股票的日线和今天 5 分钟线，加密后给会话里做技术分析。"""
    if not re.fullmatch(r"[A-Z]{1,5}(\.[A-Z])?", symbol):
        return {"push": False, "push_text": "", "text": "股票代码不对"}
    out = {"push": False, "push_text": "", "text": f"{symbol} 截至 {now:%m-%d %H:%M} ET"}
    for key, tf, start in (("daily", "1Day", now - pd.Timedelta(days=800)), ("m5", "5Min", now.normalize() + pd.Timedelta(hours=4))):
        d = ad.bars(symbol, start, now, timeframe=tf, session=lm.session()).get(symbol, pd.DataFrame())
        out[key] = d.reset_index(names="time").assign(time=lambda x: x["time"].astype(str)).values.tolist() if len(d) else []
    # 同一时刻的累计成交量：[日期, 到此刻, 全天]，只算常规时段和已走完的 5 分钟
    m = ad.bars(symbol, now.normalize() - pd.Timedelta(days=32), now, timeframe="5Min", session=lm.session()).get(symbol, pd.DataFrame())
    if len(m):
        m = m.between_time("09:30", "15:59")
        done = m[(m.index - m.index.normalize()) + pd.Timedelta(minutes=5) <= now - now.normalize()]
        full, part = m["Volume"].groupby(m.index.date).sum(), done["Volume"].groupby(done.index.date).sum()
        out["pace"] = [[str(k), float(part.get(k, 0)), float(v)] for k, v in full.items()][-21:]
    return out


LABELS = [('META270319P00740000', '12:20:57'), ('META270617C00750000', '12:51:39'), ('META270115C00750000', '12:51:39'), ('SPCX280616C00150000', '09:55:52'), ('SPCX270917C00235000', '10:08:10'), ('SPCX270917P00150000', '10:30:19'), ('SPCX270617P00140000', '12:03:52'), ('TSLA271217P00390000', '11:41:13'), ('TSLA270617P00370000', '12:06:42'), ('TSLA270617P00350000', '12:10:14'), ('TSLA290119C00440000', '10:09:43'), ('TSLA270617P00400000', '12:09:12'), ('TSLA261224C00377500', '10:16:04'), ('SPY280121P00705000', '11:41:27'), ('SPY270115P00720000', '11:47:51'), ('SPY261229P00724000', '09:33:13'), ('SPY270528P00715000', '09:50:07'), ('SPY270528P00705000', '09:50:07'), ('SPY270115P00715000', '10:05:23'), ('SPY270108C00735000', '10:59:26'), ('SPY261224C00725000', '12:50:44'), ('SPY261224C00730000', '12:50:44'), ('SPY261224C00728000', '12:54:08'), ('SPY261224C00729000', '12:54:08'), ('SPY261224C00733000', '12:54:08'), ('IWM270917P00260000', '10:27:32'), ('IWM271217P00260000', '12:35:14'), ('IWM271217P00250000', '12:35:14'), ('IWM271217P00240000', '12:35:14'), ('IWM281215C00285000', '12:49:59'), ('IWM270917P00250000', '12:53:48'), ('IWM281215C00285000', '13:10:20'), ('IWM270319P00255000', '13:22:52'), ('QQQ270319P00650000', '09:42:40'), ('QQQ270319P00650000', '10:28:43')]


def probe(now) -> dict:
    ses, out = lm.session(), {}
    for sym, t in LABELS:
        at = pd.Timestamp(f"{now.date()} {t}", tz=ad.NY)
        rows = []
        for page in ad._paged("https://data.alpaca.markets/v1beta1/options/trades", {"symbols": sym, "start": ad._iso(at - pd.Timedelta(minutes=30)), "end": ad._iso(at + pd.Timedelta(minutes=10)), "limit": 10000}, "trades", ses):
            rows += [[r["t"], r["p"], r["s"], r.get("c")] for r in (page or {}).get(sym, [])]
        und = re.match("[A-Z]+", sym)[0]
        stk = ad.bars(und, at - pd.Timedelta(minutes=31), at + pd.Timedelta(minutes=10), timeframe="1Min", session=ses)[und]
        out[f"{sym} {t}"] = {"trades": rows[-3000:], "stock": [[str(i), float(v)] for i, v in stk["VWAP"].items()]}
    return {"push": False, "push_text": "", "text": "ok", "probe": out}


def main() -> int:
    cert = os.environ.get("LIVE_CERT", "").strip()
    if not cert:
        print("缺少公钥，不运行")
        return 1
    encrypt(b"test", cert)  # 先确认公钥可用，再取数据
    now = pd.Timestamp.now(tz=ad.NY)
    try:
        mode = os.environ.get("LIVE_MODE")
        if os.environ.get("LIVE_SYMBOL") == "PROBE":
            raw, got = {"status": "bars"}, probe(now)
        elif mode == "bars":
            raw, got = {"status": "bars"}, stock_bars(os.environ.get("LIVE_SYMBOL", "").upper(), now)
        elif mode == "flow":
            raw = lf.collect(now)
            got = lf.render(raw)
        else:
            raw = lm.collect(now, names(), mode == "now")
            got = lm.render(raw)
        if raw["status"] == "ok" and mode != "flow":
            got["detail"] = {"options": raw["options"], "board": raw["board"]}  # 供会话里看单只股票
            bad = [f[3:] for f in raw["failed"] if f.startswith("暗池 ")]
            got["png"] = base64.b64encode(draw(raw["board"], raw["day"], raw["end"], bad)).decode()
            boards = sorted((o["board"] for o in raw["options"] if o["board"]["trades"]), key=lambda b: -b["trades"])
            bad = [f[3:] for f in raw["failed"] if f.startswith("期权 ")]
            got["png_options"] = base64.b64encode(draw_options(boards, raw["day"], raw["end"], bad)).decode()
    except Exception as exc:  # 日志公开，不打印错误细节
        got = {"push": True, "push_text": "Alpaca 盘中监控运行失败", "text": f"运行失败：{ss.fetch_error(exc)}"}
    got["discord"] = share(got) if os.environ.get("LIVE_DISCORD") == "true" and got["push"] else "未发送"
    for line in encrypt(json.dumps(got, ensure_ascii=False).encode(), cert):
        print("ENC", line)
    print(f"完成（结果已加密）；Discord：{got['discord']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
