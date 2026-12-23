"""临时：今天的期权大单。结果用一次性公钥加密后输出，不公开行情。不合并。"""
import sys, time, io, subprocess, requests, pandas as pd; sys.path.insert(0,".")
from concurrent.futures import ThreadPoolExecutor
from quant_lab import alpaca_data as ad, option_flow as of
ad.MIN_INTERVAL=0; G=ad._get; ses=requests.Session()
def get(u,p,s=None):
    for i in range(40):
        try: return G(u,p,ses)
        except requests.HTTPError as e:
            if e.response.status_code!=403 or i==39: raise
            time.sleep(.25)
ad._get=get; out=io.StringIO(); now=pd.Timestamp.now(tz=ad.NY); day=str(now.date()); O=now.normalize()+pd.Timedelta(hours=9,minutes=30)
multi,void=of.condition_sets(get(f"{of.BASE}/meta/conditions/trade",{}))
def one(u):
    try:
        ch=of.chain(u,day); hot=[s for s,v in ch.items() if v["premium"]>=2e5]; rows=[]
        for i in range(0,len(hot),100):
            for page in ad._paged(f"{of.BASE}/trades",{"symbols":",".join(hot[i:i+100]),"start":ad._iso(O),"end":ad._iso(now),"limit":10000},"trades"):
                for s,rs in (page or {}).items():
                    for r in rs:
                        c=r.get("c") or ""; c=set(c if isinstance(c,list) else [c]); a=r["p"]*r["s"]*100
                        if a>=2e5 and not c&void: rows.append((s,pd.Timestamp(r["t"]).tz_convert(ad.NY).strftime("%H:%M:%S"),r["p"],r["s"],a,bool(c&multi)))
        cv=sum(v["volume"] for s,v in ch.items() if of.parse(s)["right"]=="C"); pv=sum(v["volume"] for s,v in ch.items() if of.parse(s)["right"]=="P")
        L=[f"SUM {u} C {cv} P {pv} PC {pv/max(cv,1):.2f} 大单 {len(rows)} 笔 {sum(r[4] for r in rows)/1e6:.1f}M 组合 {sum(r[4] for r in rows if r[5])/max(1,sum(r[4] for r in rows)):.0%} 单腿看涨 {sum(r[4] for r in rows if not r[5] and of.parse(r[0])['right']=='C')/1e6:.1f}M 单腿看跌 {sum(r[4] for r in rows if not r[5] and of.parse(r[0])['right']=='P')/1e6:.1f}M"]
        for r in sorted(rows,key=lambda r:-r[4])[:9]: L.append(f"  {r[1]} {r[0]} 价{r[2]} 张{r[3]} 额{r[4]/1e6:.2f}M {'组合' if r[5] else '单腿'}")
        L.append("  单腿最大:"); L+= [f"  {r[1]} {r[0]} 价{r[2]} 张{r[3]} 额{r[4]/1e6:.2f}M" for r in sorted([r for r in rows if not r[5]],key=lambda r:-r[4])[:5]]
        return "\n".join(L)
    except Exception as e: return f"SUM {u} 失败 {type(e).__name__} {getattr(getattr(e,'response',None),'status_code','')}"
with ThreadPoolExecutor(5) as ex: res=list(ex.map(one,["SPY","QQQ","IWM","MU","NVDA","TSLA","SPCX","VST","GOOGL","META"]))
msg="截止 "+now.strftime("%H:%M:%S")+"\n"+"\n".join(res)
e=subprocess.run(["openssl","cms","-encrypt","-aes256","-outform","PEM","scripts/_pub.pem"],input=msg.encode(),capture_output=True,check=True)
for l in e.stdout.decode().splitlines(): print("ENC",l)
