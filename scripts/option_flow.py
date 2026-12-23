"""临时：CRML 的 Alpaca 汇总。只打印汇总，不打印逐笔。不合并。"""
import sys, collections, pandas as pd; sys.path.insert(0, ".")
from quant_lab import alpaca_data as ad, sip_sessions as ss, darkpool_direction as dd, option_flow as of
S="CRML"; now=pd.Timestamp.now(tz=ad.NY)
sch=ss.completed_sessions(ss.session_schedule(now-pd.Timedelta(days=22),now)); days=sorted(sch)[-12:]
b=ad.bars(S,days[0]-pd.Timedelta(days=5),timeframe="1Day",adjustment="raw")[S]; b.index=b.index.tz_localize(None).normalize()
for d in days:
    t=ss.session_trades(S,sch[d]); e=t[t.direction_eligible]; tot=t.dollars.sum()
    big=e[(e.dollars>=1e5)&~e.off_exchange]; allon=e[~e.off_exchange]
    off=t[t.off_exchange&(t.dollars>=1e5)]
    k=b.loc[d]
    print("X",d.date(),"收%.3f VWAP%.3f 量%.1fM 额%.1fM"%(k.Close,k.VWAP,k.Volume/1e6,tot/1e6),"场内净%.2fM"%((allon.side*allon.dollars).sum()/1e6),"场内大单 买%.2f 卖%.2f"%(big[big.side>0].dollars.sum()/1e6,big[big.side<0].dollars.sum()/1e6),"场外占%.0f%%"%(100*t[t.off_exchange].dollars.sum()/tot),"场外大单%d笔 %.2fM 均价%s"%(len(off),off.dollars.sum()/1e6,"%.3f"%(off.dollars.sum()/off["size"].sum()) if len(off) else "-"),flush=True)
d=days[-1]; t=ss.session_trades(S,sch[d]); q=dd.quotes(S,sch[d][0]-pd.Timedelta(seconds=5),sch[d][1]+pd.Timedelta(seconds=1))
for lo in (5e4,1e5,2.5e5):
    o=t[t.off_exchange&(t.dollars>=lo)].copy(); prev=t.price.where(t.price.ne(t.price.shift())).ffill()
    chg=t.price.groupby((t.price!=t.price.shift()).cumsum()).transform("first"); 
    dist=t.price[t.price!=t.price.shift()].shift(); pv=dist.groupby(level=0).last().reindex(t.index.unique()).ffill()
    m=pd.merge_asof(o.reset_index(names="time").sort_values("time"),q.reset_index(names="qt"),left_on="time",right_on="qt",direction="backward",allow_exact_matches=False)
    mid=(m.bid+m.ask)/2; ok=m.bid.gt(0)&m.ask.ge(m.bid)&(m.price-mid).abs().gt(1e-9)
    base=mid.where(ok,pd.Series(pv.reindex(m.time).to_numpy()))
    side=(m.price>base).map({True:"买",False:"卖"}).where(m.price.ne(base)&base.notna(),"未知")
    spec=m.conditions.apply(lambda c: bool(ad.SKIP_CONDITIONS.intersection(c)))
    g=m.dollars.groupby(side).agg(["size","sum"]); print("LR",int(lo),{i:(int(r["size"]),round(r["sum"]/1e6,2)) for i,r in g.iterrows()},"特殊条件占%.0f%%"%(100*m.dollars[spec].sum()/max(1,m.dollars.sum())),"均价%.3f"%(m.dollars.sum()/m["size"].sum()) if len(m) else "",flush=True)
h=ad.bars(S,sch[d][0],sch[d][1],timeframe="30Min",adjustment="raw")[S]
print("H"," ".join(f"{i:%H:%M}={r.Close:.2f}/{r.Volume/1e6:.1f}M" for i,r in h.iterrows()))
try:
    p=ad.bars(S,now.normalize()+pd.Timedelta(hours=4),timeframe="5Min",adjustment="raw").get(S)
    if p is not None and len(p): print("PRE",p.index[-1].strftime("%m-%d %H:%M"),"最新%.3f 高%.3f 低%.3f 量%.2fM"%(p.Close.iloc[-1],p.High.max(),p.Low.min(),p.Volume.sum()/1e6))
except Exception as x: print("PRE 失败",ss.fetch_error(x))
of.BIG=20_000; of.ULTRA=100_000
meta=ad._get(f"{of.BASE}/meta/conditions/trade",{}); multi,void=of.condition_sets(meta)
r,c=of.build(S,str(d.date()),sch[d],multi,void); print("OPT",r)
for x in c[:8]: print("OC",x["expiration"],x["strike"],x["right"],"笔",x["big_trades"],"张",x["big_contracts"],"额",x["big_premium"],"多腿",x["multileg_share"],"全天量",x["day_volume"])
