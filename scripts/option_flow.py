"""临时：NVDA 单日暗池分时汇总。只打印 15 分钟和价位汇总，不打印逐笔。不合并。"""
import sys, collections, pandas as pd; sys.path.insert(0, ".")
from quant_lab import alpaca_data as ad, darkpool_board as db
S="NVDA"; D="2026-12-22"; ts=lambda x: pd.Timestamp(f"{D} {x}",tz=ad.NY); O,C=ts("09:30"),ts("16:00")
db.BIG=1_000_000
P=[p for p in db.big_prints(S,(O,C)) if not p["void"] and p["time"]>=O]
print("N",len(P),flush=True)
rows=[]
for p in db.tag(P,C,lambda t: db.prior_quote(S,t)):
    kind="after" if p["after"] else "comb" if {"7","V"}&set(p["conditions"]) else "special" if p["special"] else "plain"
    b=min(p["time"].floor("15min"),C); rows.append((b.strftime("%H:%M"),p["ref"],p["side"],kind,p["price"],p["size"],p["notional"]))
d=pd.DataFrame(rows,columns="t ref side kind price size n".split())
for (t,r),g in d.groupby(["t","ref"]): print("T",t,r,len(g),round(g.n.sum()/1e6,2),round(g.n.sum()/g["size"].sum(),3))
for (k,r),g in d.groupby(["kind","ref"]): print("K",k,r,len(g),round(g.n.sum()/1e6,2))
for r,g in d[d.kind!="after"].groupby("side"): print("SD",r,len(g),round(g.n.sum()/1e6,2))
x=d.assign(l=(d.price*2).round()/2)
for (l,a),g in x.groupby(["l",x.kind.eq("after")]): print("L",l,"after" if a else "day",round(g[g.ref=="buy"].n.sum()/1e6,2),round(g[g.ref=="sell"].n.sum()/1e6,2))
m=d[d.kind!="after"]; print("V","day",round(m.n.sum()/m["size"].sum(),3),"all",round(d.n.sum()/d["size"].sum(),3))
for i,r in ad.bars(S,O,C,timeframe="5Min",adjustment="raw")[S].iterrows():
    if i<C: print("B",i.strftime("%H:%M"),r.Open,r.High,r.Low,r.Close,int(r.Volume))
