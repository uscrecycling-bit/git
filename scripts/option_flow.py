"""临时：SPY/QQQ/IWM 实时汇总。只打印汇总，不打印逐笔。不合并。"""
import sys, time, requests, pandas as pd; sys.path.insert(0,".")
from quant_lab import alpaca_data as ad, darkpool_board as db
ad.MIN_INTERVAL=0.02; G=ad._get
def get(u,p,s=None):
    for i in range(30):
        try: return G(u,p,s)
        except requests.HTTPError as e:
            if e.response.status_code!=403 or i==29: raise
            time.sleep(.3)
ad._get=get
now=pd.Timestamp.now(tz=ad.NY); O=now.normalize()+pd.Timedelta(hours=9,minutes=30); C=now.normalize()+pd.Timedelta(hours=16)
print("LIVE 时间",now.strftime("%H:%M:%S"),flush=True)
for s in ("SPY","QQQ","IWM"):
    tr=ad.trades(s,O,now); t=ad.classify(tr,bounds=(O,C)); e=t[t.direction_eligible&~t.off_exchange]; big=e[e.dollars>=2e5]
    P=[{"time":i,"price":r.price,"size":r["size"],"notional":r.dollars,"conditions":r.conditions} for i,r in t[t.off_exchange&(t.dollars>=1e6)].iterrows()]
    dist=t.price[t.price!=t.price.shift()].shift().groupby(level=0).last()
    for p in P: q=dist[dist.index<=p["time"]]; p["prev_price"]=float(q.iloc[-1]) if len(q) and q.iloc[-1]==q.iloc[-1] else None
    x=db.tag(P,C,lambda k: db.prior_quote(s,k)); f=lambda k,lo:"%.2f亿/%d"%(sum(p["notional"] for p in x if p["ref"]==k and p["notional"]>=lo)/1e8,sum(p["ref"]==k and p["notional"]>=lo for p in x))
    reg=t[~t.conditions.apply(lambda c:bool(ad.SKIP_CONDITIONS.intersection(c)))]
    print("LIVE",s,"现价%.2f"%reg.price.iloc[-1],"最后一笔",t.index[-1].strftime("%H:%M:%S"),"开%.2f 高%.2f 低%.2f VWAP%.2f"%(reg.price.iloc[0],reg.price.max(),reg.price.min(),(reg.dollars.sum()/reg["size"].sum())),"成交%.1f亿"%(t.dollars.sum()/1e8),"场内主动净%.2f亿 大单净%.2f亿"%((e.side*e.dollars).sum()/1e8,(big.side*big.dollars).sum()/1e8),"| 暗池≥1M 买",f("buy",1e6),"卖",f("sell",1e6),"≥5M 买",f("buy",5e6),"卖",f("sell",5e6),"≥50M",sum(p["notional"]>=5e7 for p in x),"组合占%.0f%%"%(100*sum(p["notional"] for p in x if p["special"])/max(1,sum(p["notional"] for p in x))),"均价%.2f"%(db.vwap(x) or 0),flush=True)
