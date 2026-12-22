"""临时：反推看板筛选规则。只打印汇总。不合并。"""
import sys, itertools, pandas as pd; sys.path.insert(0, ".")
from quant_lab import alpaca_data as ad
D="2026-12-22"; ts=lambda s: pd.Timestamp(f"{D} {s}", tz=ad.NY); O,C=ts("09:30"),ts("16:00")
# 代码: 笔数, 总额M, 超大笔数, 最后一笔
B=dict(SPY=(58,3100,30,"16:02:59"),QQQ=(49,5000,21,"16:01:10"),NVDA=(26,426.6,3,"16:00:25"),BIL=(17,420.8,1,"15:25:28"),MU=(15,754.2,3,"16:03:59"),AMZN=(13,353.6,3,"16:01:20"),META=(12,550.6,2,"16:03:59"),IWM=(12,292.6,2,"16:03:17"),AVGO=(11,292.7,2,"16:05:53"),PANW=(11,138.4,0,"16:00:17"),GLD=(10,139.8,0,"16:00:11"),SGOV=(10,82.7,0,"15:30:51"),IVE=(9,347.7,3,"15:27:02"),MSFT=(9,161.9,1,"16:00:22"),SPCX=(8,470.8,3,"16:05:13"),GOOGL=(8,147.0,1,"16:00:23"))
P={}
for s in B:
    rows=[]
    for page in ad._paged(f"{ad.BASE}/{s}/trades",{"start":ad._iso(ts("04:00")),"end":ad._iso(ts("16:21")),"limit":10000,"feed":"sip"},"trades"):
        for r in page:
            n=r["p"]*r["s"]/1e6
            if n>=2: rows.append((pd.Timestamp(r["t"]).tz_convert(ad.NY),n,r["s"],r["x"],frozenset(r.get("c") or []),r.get("u")))
    P[s]=rows
    cut=ts(B[s][3])+pd.Timedelta(seconds=1)
    g=lambda f: (lambda x:f"{len(x)}/{sum(p[1] for p in x):.1f}/U{sum(p[1]>=50 for p in x)}")([p for p in rows if p[1]>=5 and f(p)])
    print("CAT",s,"板",B[s][:3],"|D盘前",g(lambda p:p[3]=="D" and p[0]<O and not p[5]),"|D盘中",g(lambda p:p[3]=="D" and O<=p[0]<C and not p[5]),"|D收后到截止",g(lambda p:p[3]=="D" and C<=p[0]<cut and not p[5]),"|D截止后",g(lambda p:p[3]=="D" and p[0]>=cut and not p[5]),"|有更正标记",g(lambda p:p[3]=="D" and p[5]),"|场内≥5M",g(lambda p:p[3]!="D"),flush=True)
res=[]
codes=["W","Z","P","T","4","B","7","U"]
for T in [2,2.5,3,4,5,6,7,7.5,8,10]:
  for sh in (0,10000,50000,100000):
    for pre in (0,1):
      for k in range(0,4):
        for ex in itertools.combinations(codes,k):
          e=0; ok=0; det=[]
          for s,(n,m,u,l) in B.items():
            cut=ts(l)+pd.Timedelta(seconds=1)
            x=[p for p in P[s] if p[3]=="D" and not p[5] and p[1]>=T and p[2]>=sh and p[0]<cut and (pre or p[0]>=O) and not (p[4]&set(ex))]
            a,b,c=len(x),sum(p[1] for p in x),sum(p[1]>=50 for p in x)
            e+=min(1,abs(a-n)/n)+min(1,abs(b-m)/m); hit=a==n and abs(b-m)<=max(.6,(50 if m>=1000 else 0)); ok+=hit
            det.append(f"{s}:{a}/{b:.1f}/U{c}{'=' if hit else ''}")
          res.append((-ok,round(e,3),T,sh,pre,ex,det))
res.sort(key=lambda r:(r[1]))
for r in res[:6]: print("FIT",-r[0],r[1],"T",r[2],"股",r[3],"盘前",r[4],"剔除",r[5],flush=True)
print("DET"," ".join(res[0][6]))
res.sort(key=lambda r:(r[0],r[1]))
for r in res[:4]: print("HIT",-r[0],r[1],"T",r[2],"股",r[3],"盘前",r[4],"剔除",r[5],flush=True)
print("DET2"," ".join(res[0][6]))
