"""临时：与看板截图对账。只打印汇总。不合并。"""
import sys, collections, pandas as pd
sys.path.insert(0, ".")
from quant_lab import alpaca_data as ad, darkpool_board as db
D = "2026-12-22"; ts = lambda s: pd.Timestamp(f"{D} {s}", tz=ad.NY)
for tape in "AC":
    m = ad._get(f"{ad.BASE}/meta/conditions/trade", {"tape": tape})
    print("COND", tape, {k: m.get(k) for k in ("7", "V", "4", "B", "W", "Z", "M", "6", "T", "U", "@", " ")}, flush=True)
L = dict(SPY="16:02:59", QQQ="16:01:10", NVDA="16:00:25", BIL="15:25:28", MU="16:03:59", AMZN="16:01:20", META="16:03:59", IWM="16:03:17", AVGO="16:05:53", PANW="16:00:17", GLD="16:00:11", SGOV="15:30:51", IVE="15:27:02", MSFT="16:00:22", SPCX="16:05:13", GOOGL="16:00:23")
close = ts("16:00")
for s, t in L.items():
    P = db.big_prints(s, (ts("09:30"), close)); cut = ts(t) + pd.Timedelta(seconds=1)
    f = lambda x: f"{len(x)}/{sum(p['notional'] for p in x)/1e6:.1f}M/U{sum(p['notional']>=5e7 for p in x)}"
    pre = [p for p in P if p["time"] < ts("09:30")]; day = [p for p in P if ts("09:30") <= p["time"] < close]
    af = [p for p in P if close <= p["time"] < cut]; hit = [p for p in P if ts(t) <= p["time"] < cut]
    con = [p for p in day if {"7", "V"} & set(p["conditions"])]
    pc = collections.Counter(p["price"] for p in af).most_common(1)
    q = f"{sum(p['notional'] for p in af if p['price']==pc[0][0])/max(1,sum(p['notional'] for p in af)):.0%}" if pc else "-"
    print("CMP", s, "截止", t, "同秒有成交", bool(hit), "| 盘前", f(pre), "| 盘中", f([p for p in day if p['time'] < cut]), "| 其中组合", f(con), "| 收后至截止", f(af), "同一价占", q, "| 收后条件", collections.Counter("".join(sorted(p["conditions"])) for p in af).most_common(4), flush=True)
