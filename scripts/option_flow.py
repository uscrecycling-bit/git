"""临时：GOOGL 暗池汇总。只打印汇总，不打印逐笔。不合并。"""
import sys, pandas as pd; sys.path.insert(0, ".")
from quant_lab import alpaca_data as ad, darkpool_board as db, sip_sessions as ss
S="GOOGL"; db.BIG=1_000_000
sch=ss.session_schedule("2026-12-14","2026-12-22")
for d in sorted(sch,reverse=True):
    O,C=sch[d]; day=str(d.date())
    P=[p for p in db.big_prints(S,(O,C)) if not p["void"] and p["time"]>=O]; rows=[]
    for p in db.tag(P,C,lambda t: db.prior_quote(S,t)):
        kind="after" if p["after"] else "comb" if {"7","V"}&set(p["conditions"]) else "special" if p["special"] else "plain"
        rows.append((p["time"],p["ref"],p["side"],kind,p["price"],p["size"],p["notional"]))
    x=pd.DataFrame(rows,columns="t ref side kind price size n".split()); m=x[x.kind!="after"]
    g=lambda q:f"{q.n.sum()/1e6:.1f}/{len(q)}"
    print("D",day,"买",g(x[x.ref=="buy"]),"卖",g(x[x.ref=="sell"]),"| 盘中普通 买",g(x[(x.kind=="plain")&(x.ref=="buy")]),"卖",g(x[(x.kind=="plain")&(x.ref=="sell")]),"| 组合",g(x[x.kind=="comb"]),"收后 买",g(x[(x.kind=="after")&(x.ref=="buy")]),"卖",g(x[(x.kind=="after")&(x.ref=="sell")]),"| 盘中均价 %.3f"%(m.n.sum()/m["size"].sum()),"严格 买",g(x[x.side=="buy"]),"卖",g(x[x.side=="sell"]),flush=True)
    if day=="2026-12-22":
        x["l"]=x.price.round(); 
        for l,q in m.assign(l=m.price.round()).groupby("l"): print("L",l,round(q[q.ref=="buy"].n.sum()/1e6,1),round(q[q.ref=="sell"].n.sum()/1e6,1))
        for h,q in m.groupby(m.t.dt.hour): print("H",h,round(q[q.ref=="buy"].n.sum()/1e6,1),round(q[q.ref=="sell"].n.sum()/1e6,1))
