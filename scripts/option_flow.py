"""临时：用 Lee-Ready 重算截图的 B/S。只打印汇总。不合并。"""
import sys, collections, pandas as pd; sys.path.insert(0, ".")
from quant_lab import alpaca_data as ad, darkpool_board as db
D="2026-12-22"; ts=lambda s: pd.Timestamp(f"{D} {s}", tz=ad.NY); C=ts("16:00")
B=dict(SPY=(41,17,2500,573,25,5,"16:02:59"),QQQ=(35,14,4300,695.7,19,2,"16:01:10"),NVDA=(16,10,263.3,163.3,2,1,"16:00:25"),BIL=(1,16,5.1,415.8,0,1,"15:25:28"),MU=(9,6,689.7,64.5,3,0,"16:03:59"),AMZN=(9,4,303.6,50,3,0,"16:01:20"),META=(6,6,443.1,107.5,1,1,"16:03:59"),IWM=(8,4,196.1,96.6,1,1,"16:03:17"),AVGO=(7,4,185.4,107.3,1,1,"16:05:53"),PANW=(4,7,56.9,81.5,0,0,"16:00:17"),GLD=(3,7,38.2,101.6,0,0,"16:00:11"),SGOV=(2,8,11.4,71.3,0,0,"15:30:51"),IVE=(8,1,338.8,8.9,3,0,"15:27:02"),MSFT=(4,5,102.3,59.6,1,0,"16:00:22"),SPCX=(4,4,58.9,411.9,0,3,"16:05:13"),GOOGL=(5,3,120.4,26.6,1,0,"16:00:23"))
hits=collections.Counter(); amt=collections.Counter()
for s,(nb,ns,mb,ms,ub,us,l) in B.items():
    last=prev=None; big=[]; cut=ts(l)+pd.Timedelta(seconds=1)
    for page in ad._paged(f"{ad.BASE}/{s}/trades",{"start":ad._iso(ts("09:30")),"end":ad._iso(cut),"limit":10000,"feed":"sip"},"trades"):
        for r in page:
            p=r["p"]
            if last is not None and p!=last: prev=last
            last=p
            if r["x"]=="D" and p*r["s"]>=5e6:
                big.append((pd.Timestamp(r["t"]).tz_convert(ad.NY),p,p*r["s"]/1e6,set(r.get("c") or []),prev))
    out={}
    for name in ("LR","TICK"):
        c=collections.Counter(); m=collections.Counter(); u=collections.Counter()
        for t,p,n,cond,pv in big:
            if t>=cut: continue
            side=None
            if name=="LR":
                k=(s,t,p)
                q=db.prior_quote(s,t)
                b,a=(q or {}).get("bp") or 0,(q or {}).get("ap") or 0
                if 0<b<=a and abs(p-(a+b)/2)>1e-9: side="B" if p>(a+b)/2 else "S"; c["quote"]+=1
                else: c["tickfallback"]+=1
                amt["LR_"+("after" if t>=C else "comb" if cond&{"7","V"} else "other")]+=n
            if side is None: side="?" if pv is None else "B" if p>pv else "S"
            c[side]+=1; m[side]+=n; u[side]+=n>=50
        same=(m["B"]>m["S"])==(mb>ms); hits[name]+=same
        out[name]=f"B{c['B']}/S{c['S']}/?{c['?']} {m['B']:.0f}/{m['S']:.0f}M U{u['B']}/{u['S']} {'同色' if same else '反色'} 报价{c['quote']} 兜底{c['tickfallback']}"
    print("LRX",s,f"图 B{nb}/S{ns} {mb:.0f}/{ms:.0f}M U{ub}/{us} |",out["LR"],"| 纯跳动",out["TICK"],flush=True)
print("LRX 同色",dict(hits),"金额构成",{k:round(v) for k,v in amt.items()})
