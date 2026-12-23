"""临时：复测订阅档位。只打印状态码、限额和延迟，不打印行情。不合并。"""
import sys, requests, pandas as pd; sys.path.insert(0, ".")
from quant_lab import alpaca_data as ad
now=lambda: pd.Timestamp.now(tz="UTC")
def st(n,u,pick=None,**p):
    r=requests.get(u,params=p,headers=ad._headers(),timeout=60); age=""
    try:
        if r.status_code==200 and pick: age="%.1f秒前"%(now()-pd.Timestamp(pick(r.json()))).total_seconds()
    except Exception as e: age=type(e).__name__
    print("TIER",n,r.status_code,"上限",r.headers.get("X-RateLimit-Limit"),age,flush=True)
O="https://data.alpaca.markets/v1beta1/options"; day=pd.Timestamp.now(tz=ad.NY)
st("股票实时SIP成交",f"{ad.BASE}/SPY/trades/latest",lambda j:j["trade"]["t"],feed="sip")
st("股票实时SIP报价",f"{ad.BASE}/SPY/quotes/latest",lambda j:j["quote"]["t"],feed="sip")
st("SIP最近5分钟历史",f"{ad.BASE}/SPY/trades",lambda j:j["trades"][0]["t"],feed="sip",limit=1,sort="desc",start=ad._iso(day-pd.Timedelta(minutes=5)))
s="SPY270115C00730000"
st("期权OPRA快照",f"{O}/snapshots/SPY",None,feed="opra",limit=1)
st("期权OPRA最新报价",f"{O}/quotes/latest",lambda j:j["quotes"][s]["t"],symbols=s,feed="opra")
st("期权OPRA最新成交",f"{O}/trades/latest",lambda j:j["trades"][s]["t"],symbols=s,feed="opra")
st("期权历史报价",f"{O}/quotes",None,symbols=s,limit=1,start="2026-12-22T15:00:00Z",end="2026-12-22T15:01:00Z")
