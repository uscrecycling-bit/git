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

from dark_trades_store import rows as dark_rows  # noqa: E402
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
    """单只股票的日线、今天 5 分钟线，和昨晚夜盘到现在的场外大单（≥100 万，含盘前），加密后给会话里分析。"""
    if not re.fullmatch(r"[A-Z]{1,5}(\.[A-Z])?", symbol):
        return {"push": False, "push_text": "", "text": "股票代码不对"}
    out = {"push": False, "push_text": "", "text": f"{symbol} 截至 {now:%m-%d %H:%M} ET"}
    for key, tf, start in (("daily", "1Day", now - pd.Timedelta(days=800)), ("m5", "5Min", now.normalize() + pd.Timedelta(hours=4))):
        d = ad.bars(symbol, start, now, timeframe=tf, session=lm.session()).get(symbol, pd.DataFrame())
        out[key] = d.reset_index(names="time").assign(time=lambda x: x["time"].astype(str)).values.tolist() if len(d) else []
    # 近 60 个交易日的 30 分钟线（算筹码分布和锚定均价）；SPY 日线（算相对强弱）
    for key, name, tf, back in (("m30", symbol, "30Min", 92), ("spy", "SPY", "1Day", 130)):
        d = ad.bars(name, now - pd.Timedelta(days=back), now, timeframe=tf, session=lm.session()).get(name, pd.DataFrame())
        out[key] = d.reset_index(names="time").assign(time=lambda x: x["time"].astype(str)).iloc[:, :6].values.tolist() if len(d) else []
    # 同一时刻的累计成交量：[日期, 到此刻, 全天]，只算常规时段和已走完的 5 分钟
    m = ad.bars(symbol, now.normalize() - pd.Timedelta(days=32), now, timeframe="5Min", session=lm.session()).get(symbol, pd.DataFrame())
    if len(m):
        m = m.between_time("09:30", "15:59")
        done = m[(m.index - m.index.normalize()) + pd.Timedelta(minutes=5) <= now - now.normalize()]
        full, part = m["Volume"].groupby(m.index.date).sum(), done["Volume"].groupby(done.index.date).sum()
        out["pace"] = [[str(k), float(part.get(k, 0)), float(v)] for k, v in full.items()][-21:]
    try:
        bounds = next(iter(ss.session_schedule(str(now.date()), str(now.date())).values()), None)
        out["dark"] = dark_rows(symbol, str(now.date()), bounds) if bounds is not None else []
    except Exception as exc:  # 大单没取到不影响 K 线
        out["dark_error"] = type(exc).__name__
    return out


def attach(raw: dict, got: dict) -> None:
    """附上单只明细和两张表格图。"""
    got["detail"] = {"options": raw["options"], "board": raw["board"]}  # 供会话里看单只股票
    bad = [f[3:] for f in raw["failed"] if f.startswith("暗池 ")]
    got["png"] = base64.b64encode(draw(raw["board"], raw["day"], raw["end"], bad)).decode()
    boards = sorted((o["board"] for o in raw["options"] if o["board"]["trades"]), key=lambda b: -b["trades"])
    bad = [f[3:] for f in raw["failed"] if f.startswith("期权 ")]
    got["png_options"] = base64.b64encode(draw_options(boards, raw["day"], raw["end"], bad)).decode()


def main() -> int:
    cert = os.environ.get("LIVE_CERT", "").strip()
    if not cert:
        print("缺少公钥，不运行")
        return 1
    encrypt(b"test", cert)  # 先确认公钥可用，再取数据
    now = pd.Timestamp.now(tz=ad.NY)
    try:
        mode = os.environ.get("LIVE_MODE")
        if mode == "bars":
            raw, got = {"status": "bars"}, stock_bars(os.environ.get("LIVE_SYMBOL", "").upper(), now)
        elif mode == "flow":
            raw = lf.collect(now)
            got = lf.render(raw)
        else:
            raw = lm.collect(now, names(), mode == "now")
            got = lm.render(raw)
        if raw["status"] == "ok" and mode != "flow":
            attach(raw, got)
    except Exception as exc:  # 日志公开，不打印错误细节
        got = {"push": True, "push_text": "Alpaca 盘中监控运行失败", "text": f"运行失败：{ss.fetch_error(exc)}"}
    got["discord"] = share(got) if os.environ.get("LIVE_DISCORD") == "true" and got["push"] else "未发送"
    for line in encrypt(json.dumps(got, ensure_ascii=False).encode(), cert):
        print("ENC", line)
    print(f"完成（结果已加密）；Discord：{got['discord']}")
    return 0



def probe() -> dict:
    from collections import Counter, defaultdict
    from datetime import date

    from quant_lab import option_combo_names as cn
    from quant_lab import option_flow as of
    from quant_lab import option_sides as sd
    day = "2026-12-24"
    b = next(iter(ss.session_schedule(day, day).values()))
    seen = sd.load(day)["quotes"]
    multi, void = of.condition_sets(ad._get(f"{of.BASE}/meta/conditions/trade", {}, lm.session()))
    meta = ad._get(f"{of.BASE}/meta/conditions/trade", {}, lm.session())
    rows, spots, errs = [], {}, []
    for t in lm.OPTIONS:
        try:
            ch = {}
            for root in lm.ROOTS.get(t, (t,)):
                ch |= of.chain(root, day, lm.session(), feed="opra")
            hot = [c for c, v in ch.items() if v["premium"] >= of.BIG]
            proxy, k = lm.INDEX_PROXY.get(t, (t, 1.0))
            path = lm.spot_path(proxy, b, b[1])
            spots[t] = (path, lm.index_ratio(t, day, float(path.iloc[-1])) if t in lm.INDEX_PROXY else 1.0)
            for x in of.big_trades(hot, b, multi, void, lm.session()):
                ns = sd.trade_ns(x["time"])
                q = seen.get(sd.key(x["symbol"], ns, x["price"], x["size"]))
                r = of.parse(x["symbol"])["right"]
                rows.append({"ticker": t, "ns": ns, "symbol": x["symbol"], "size": x["size"], "money": x["premium"], "multi": x["multi"], "side": sd.direction(r, x["price"], ns, q),
                             "bid": q[0] if q else None, "ask": q[1] if q else None, "stock": any("stock" in str(meta.get(c, "")).lower() for c in x["codes"])})
        except Exception as e:
            errs.append(f"{t}:{type(e).__name__}")
    stock = {(x["ticker"], x["ns"]) for x in rows if x["stock"]}
    out = {"n": len(rows), "quoted": sum(x["bid"] is not None for x in rows), "errs": errs, "single": Counter(), "types": defaultdict(Counter), "net": Counter(), "pos": []}
    for o in cn.group(rows):
        if o["money"] < 1e6:
            continue
        if len(o["legs"]) == 1 and o["name"] in ("Call", "Put"):
            out["single"][o["lean"]] += 1
            continue
        path, ratio = spots[o["ticker"]]
        at = pd.Timestamp(o["ns"], tz="UTC").tz_convert(ad.NY)
        final = o["lean"]
        if final == "Unclear" and (g := cn.tilt(o, lm.spot_at(path, at, float(path.iloc[-1])) * ratio, date.fromisoformat(day))):
            final = "T-" + g
        L, n = o["legs"], o["name"]
        why = ""
        if final == "Unclear":
            quoted = all(x["bid"] is not None for x in L)
            if (o["ticker"], o["ns"]) in stock:
                why = "带股票"
            elif len(L) == 1:
                why = "其他腿没看到"
            elif not quoted:
                why = "有腿没报价"
            else:
                w = {"Call Calendar": [1, -1], "Put Calendar": [1, -1], "Call Diagonal / Roll": [1, -1], "Put Diagonal / Roll": [1, -1]}.get(n)
                w = w or ([1, -1] if n in ("Call Spread", "Put Spread") else [1, -2, 1] if "Butterfly" in n and len(L) == 3 else None)
                if w and len(w) == len(L) and len({x["size"] for x in L}) == 1 or (w and len(L) == 3):
                    s = cn.net_side(L, w)
                    why = "净价在中间" if s == 0 else "净价对不上" if s is None else "净价可判买卖，但移仓或跨期"
                else:
                    why = "结构不确定（正负号未知）"
        out["types"][n][final if not why else "U:" + why] += 1
        out["net"][final.replace("T-", "") if not why else "U:" + why] += 1
        out["net"]["_money_" + ("known" if not why else "unclear")] += o["money"]
        if n in ("Call Spread", "Put Spread") and L[0]["size"] == L[1]["size"] and all(x["bid"] is not None for x in L):
            lo, hi = L[0]["bid"] - L[1]["ask"], L[0]["ask"] - L[1]["bid"]
            if hi > lo:
                out["pos"].append(round((cn.price(L[0]) - cn.price(L[1]) - lo) / (hi - lo), 3))
    out["types"] = {k: dict(v) for k, v in out["types"].items()}
    return {"push": False, "push_text": "", "text": json.dumps(out, ensure_ascii=False), "discord": ""}


if __name__ == "__main__":
    try:
        got = probe()
    except Exception as e:
        got = {"push": False, "push_text": "", "text": repr(e)[:500], "discord": ""}
    for line in encrypt(json.dumps(got, ensure_ascii=False).encode(), os.environ["LIVE_CERT"].strip()):
        print("ENC", line)
