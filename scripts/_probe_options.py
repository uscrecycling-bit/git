"""临时：实测 Alpaca 期权逐笔权限。只打印状态码和汇总，不打印逐笔。不合并。"""
import os, sys, collections, requests, pandas as pd
sys.path.insert(0, ".")
from quant_lab import alpaca_data as ad
D = os.getenv("TARGET_DATE") or "2026-12-22"
B = "https://data.alpaca.markets/v1beta1/options"
def st(name, url, p):
    r = requests.get(url, params=p, headers=ad._headers(), timeout=60)
    try: code = r.json().get("code") if r.status_code != 200 else ""
    except ValueError: code = "?"
    print(name, r.status_code, code, flush=True); return r
st("股票实时SIP", f"{ad.BASE}/SPY/trades/latest", {"feed": "sip"})
for f in ("opra", "indicative"):
    st(f"期权快照 {f}", f"{B}/snapshots/MU", {"feed": f, "limit": 1})
for u in ("VST", "MU", "NVDA"):
    vol = {}; n = 0
    for page in ad._paged(f"{B}/snapshots/{u}", {"feed": "indicative", "limit": 1000}, "snapshots"):
        for s, v in (page or {}).items():
            n += 1; b = (v or {}).get("dailyBar") or {}
            if str(b.get("t", ""))[:10] == D and b.get("v", 0) * b.get("vw", b.get("c", 0)) * 100 >= 2e5: vol[s] = b["v"]
    print(u, "合约", n, "当日成交额≥20万的", len(vol), flush=True)
    syms = list(vol); c = collections.Counter(); prem = 0; last = ""; conds = collections.Counter()
    try:
        for i in range(0, len(syms), 100):
            for page in ad._paged(f"{B}/trades", {"symbols": ",".join(syms[i:i+100]), "start": f"{D}T14:30:00Z", "end": f"{D}T21:15:00Z", "limit": 10000}, "trades"):
                for s, rows in (page or {}).items():
                    for r in rows:
                        c["n"] += 1; a = r["p"] * r["s"] * 100; last = max(last, r["t"])
                        for k, m in (("≥20万", 2e5), ("≥50万", 5e5), ("≥200万", 2e6)):
                            c[k] += a >= m
                        if a >= 2e5: prem += a; conds[str(r.get("c"))] += 1
        print(u, dict(c), "大单额 %.1fM" % (prem / 1e6), "最后", last[:19], "条件", conds.most_common(8), flush=True)
    except requests.HTTPError as e:
        print(u, "期权逐笔失败", e.response.status_code, flush=True)
    if syms:
        st(f"{u} 历史期权报价", f"{B}/quotes", {"symbols": syms[0], "start": f"{D}T15:00:00Z", "end": f"{D}T15:01:00Z", "limit": 1})
