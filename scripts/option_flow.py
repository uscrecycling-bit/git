"""临时：实时暗池汇总。只打印按股票汇总，不打印逐笔。不合并。"""
import sys, time, requests, pandas as pd; sys.path[:0]=[".","scripts"]
from quant_lab import alpaca_data as ad, darkpool_board as db
ad.MIN_INTERVAL=0.02; G=ad._get
def get(u,p,s=None):  # 升级还在各服务器间生效，403 时重试
    for i in range(25):
        try: return G(u,p,s)
        except requests.HTTPError as e:
            if e.response.status_code!=403 or i==24: raise
            time.sleep(.4)
ad._get=get
now=pd.Timestamp.now(tz=ad.NY); O=now.normalize()+pd.Timedelta(hours=9,minutes=30); C=now.normalize()+pd.Timedelta(hours=16)
db.AFTER_CLOSE=pd.Timedelta(0); db.BIG=1_000_000
T=["SPY","QQQ","IWM","NVDA","MU","GOOGL","META","TSLA","AMD","AAPL","MSFT","AMZN","AVGO","SPCX","TSM","SOXX","GEV","VST","MP","USAR","CRML"]
print("LIVE 截止",now.strftime("%H:%M:%S"),flush=True)
for s in T:
    try:
        P=[p for p in db.big_prints(s,(O,now)) if not p["void"] and p["time"]>=O]
        x=db.tag(P,C,lambda t: db.prior_quote(s,t))
        last=get(f"{ad.BASE}/{s}/trades/latest",{"feed":"sip"})["trade"]["p"]
        f=lambda k,lo: (sum(p["notional"] for p in x if p["ref"]==k and p["notional"]>=lo)/1e6, sum(p["ref"]==k and p["notional"]>=lo for p in x))
        b,sl=f("buy",1e6),f("sell",1e6); B,S=f("buy",5e6),f("sell",5e6); c=sum(p["notional"] for p in x if p["special"])/1e6; n=sum(p["notional"] for p in x)/1e6; v=db.vwap(x)
        print("LIVE",s,"现价",last,"≥1M 买%.1f/%d 卖%.1f/%d"%(*b,*sl),"≥5M 买%.1f/%d 卖%.1f/%d"%(*B,*S),"超大",sum(p["notional"]>=5e7 for p in x),"组合占%.0f%%"%(100*c/n if n else 0),"均价",round(v,2) if v else None,flush=True)
    except Exception as e: print("LIVE",s,"失败",type(e).__name__,getattr(getattr(e,"response",None),"status_code",""),flush=True)
