"""反推 W3Data 个股仪表盘期权三格的算法（用户 2026-12-06：“图片我已经给你”）。

目标值来自用户截图（W3Data TSLA，2026-12-04 收盘）：看涨成交 1.1M、P/C 0.85、IV 100.71。
用 Alpaca 全链合约日线，按几种候选口径计算同一天的数值，写到 data/options_full/_反推.json，看哪种最接近。
只存派生数字。用法：python scripts/w3_reverse.py [代码 日期]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quant_lab import alpaca_data as ad  # noqa: E402
from quant_lab import alpaca_options as ao  # noqa: E402

TARGET = {"TSLA": {"日期": "2026-12-04", "看涨成交": 1_100_000, "PC": 0.85, "IV": 100.71,
                   "看涨均值": 1_300_000, "PC均值": 0.74, "IV均值": 69.65}}


def probe(t: str, day: str) -> dict:
    d = pd.Timestamp(day)
    raw = ad.bars([t], d - pd.Timedelta(days=5), d + pd.Timedelta(days=1), adjustment="raw")[t]
    raw.index = raw.index.tz_convert(ad.NY).tz_localize(None).normalize()
    S = float(raw["Close"].loc[:d].iloc[-1])
    ch = ao.contracts(t, d, d + pd.Timedelta(days=800))
    ch = ch[ch["symbol"].str.fullmatch(ao.OPTION_BAR_SYMBOL, na=False)]
    b = ao.option_bars(ch["symbol"].tolist(), d, d + pd.Timedelta(days=1, seconds=-1))
    b = b[b["date"] == d].merge(ch, on="symbol")
    b["dte"] = (b["expiration"] - d).dt.days
    out = {"代码": t, "日期": day, "现价": S, "合约数": int(len(b))}

    def vol(mask):
        c, p = b.loc[mask & (b["type"] == "call"), "volume"].sum(), b.loc[mask & (b["type"] == "put"), "volume"].sum()
        return int(c), int(p), round(p / c, 3) if c else None

    allm = pd.Series(True, index=b.index)
    for name, m in {"全部到期": allm, "0-60天": b["dte"] <= 60, "0-45天": b["dte"] <= 45, "1-45天近价": b["dte"].between(1, 45) & b["strike"].between(.75 * S, 1.25 * S),
                    "0-7天": b["dte"] <= 7}.items():
        c, p, pc = vol(m)
        out[f"看涨成交_{name}"], out[f"看跌成交_{name}"], out[f"PC_{name}"] = c, p, pc
    # IV 候选
    b["T"] = (b["dte"].clip(lower=0) + 0.5) / 365
    b["iv"] = [ao.implied_vol(r.close, S, r.strike, r.T, r.type == "call") for r in b.itertuples()]
    ok = b[np.isfinite(b["iv"]) & (b["volume"] > 0) & (b["iv"] < 5)]
    if len(ok):
        out["IV_成交加权_全部"] = round(float(np.average(ok["iv"], weights=ok["volume"])) * 100, 2)
        near = ok[ok["strike"].between(.8 * S, 1.2 * S)]
        if len(near):
            out["IV_成交加权_近价"] = round(float(np.average(near["iv"], weights=near["volume"])) * 100, 2)
        out["IV_简单平均_全部"] = round(float(ok["iv"].mean()) * 100, 2)
        for lo, hi, nm in ((0, 3, "最近到期"), (4, 10, "约1周"), (20, 45, "约30天")):
            g = ok[ok["dte"].between(lo, hi)]
            if len(g):
                e = g.loc[g["dte"].idxmin(), "expiration"]
                h = g[g["expiration"] == e]
                atm = h.iloc[(h["strike"] - S).abs().argsort()[:2]]
                out[f"IV_平值_{nm}"] = round(float(atm["iv"].mean()) * 100, 2)
    return out


if __name__ == "__main__":
    t, day = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ("TSLA", TARGET["TSLA"]["日期"])
    r = probe(t.upper(), day)
    r["W3Data目标"] = TARGET.get(t.upper())
    p = ROOT / "data" / "options_full" / "_反推.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    allr = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
    allr[f"{t.upper()}_{day}"] = r
    p.write_text(json.dumps(allr, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(r, ensure_ascii=False, indent=1))
