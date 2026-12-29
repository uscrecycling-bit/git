"""BCM research-only OHLCV candidate. No production signals."""
import numpy as np
import pandas as pd

def features(frame):
    x = frame.copy()
    if not x.index.is_monotonic_increasing or x.index.has_duplicates:
        raise ValueError("Require sorted unique sessions")
    o,h,l,c,v = (x[k].astype(float) for k in ("Open","High","Low","Close","Volume"))
    if not np.isfinite(np.column_stack([o,h,l,c,v])).all() or (l<=0).any() or (v<0).any() or (h<pd.concat([o,c,l],axis=1).max(axis=1)).any() or (l>pd.concat([o,c,h],axis=1).min(axis=1)).any():
        raise ValueError("Invalid OHLCV")
    f=pd.DataFrame(index=x.index)
    f["range60"]=1-l.shift().rolling(60).min()/h.shift().rolling(60).max()
    f["pivot"]=h.shift().rolling(20).max()
    f["breakout"]=(c>f.pivot)&(f.range60>.2)
    f["volume_ratio"]=v/v.shift().rolling(20).mean().replace(0,np.nan)
    f["volume_confirm"]=f.volume_ratio>=1.4
    f["ma50"]=c.rolling(50).mean()
    f["ma_confirm"]=c>f.ma50
    f["ma20_rising"]=c.rolling(20).mean().diff(5)>0
    tr=pd.concat([h-l,(h-c.shift()).abs(),(l-c.shift()).abs()],axis=1).max(axis=1)
    f["atr14"]=tr.rolling(14).mean()
    delta=c.diff()
    gain=delta.clip(lower=0).ewm(alpha=1/14,adjust=False,min_periods=14).mean()
    loss=(-delta.clip(upper=0)).ewm(alpha=1/14,adjust=False,min_periods=14).mean()
    rsi=100*gain/(gain+loss).replace(0,np.nan)
    macd=c.ewm(span=12,adjust=False,min_periods=12).mean()-c.ewm(span=26,adjust=False,min_periods=26).mean()
    obv=(np.sign(delta).fillna(0)*v).cumsum()
    f["rsi"]=rsi
    f["macd"]=macd
    f["obv"]=obv
    f["second_test"]=False
    for key in ("higher_low","higher_high","rsi_div","macd_div","obv_div","avwap_reclaim","retest"):
        f[key]=False
    f["avwap"]=np.nan
    lows=[]; highs=[]; last_break=None
    for i in range(len(x)):
        if i>=6:
            j=i-3
            if l.iloc[j]==l.iloc[j-3:j+4].min(): lows.append(j)
            if h.iloc[j]==h.iloc[j-3:j+4].max(): highs.append(j)
        if i>=60:
            p=l.iloc[i-60:i].to_numpy()
            j=int(p.argmin())
            tail=p[j+5:]
            f.iloc[i,f.columns.get_loc("second_test")]=len(tail)>=5 and tail.min()<=p[j]*1.12
        if len(lows)>=2:
            a,b=lows[-2:]
            f.iloc[i,f.columns.get_loc("higher_low")]=l.iloc[b]>l.iloc[a]
            for key,s in (("rsi_div",rsi),("macd_div",macd),("obv_div",obv)):
                f.iloc[i,f.columns.get_loc(key)]=bool(l.iloc[b]<l.iloc[a] and s.iloc[b]>s.iloc[a] and i-b<=20)
        if len(highs)>=2:
            a,b=highs[-2:]
            f.iloc[i,f.columns.get_loc("higher_high")]=h.iloc[b]>h.iloc[a]
        if lows:
            j=lows[-1]; w=v.iloc[j:i+1]; price=(h+l+c).iloc[j:i+1]/3
            if w.sum()>0:
                av=(price*w).sum()/w.sum()
                f.iloc[i,f.columns.get_loc("avwap")]=av
                if i>0 and pd.notna(f.avwap.iloc[i-1]):
                    f.iloc[i,f.columns.get_loc("avwap_reclaim")]=c.iloc[i]>av and c.iloc[i-1]<=f.avwap.iloc[i-1]
        if last_break is not None:
            j,p=last_break
            if 1<=i-j<=10 and pd.notna(f.atr14.iloc[i]) and abs(l.iloc[i]-p)<=.5*f.atr14.iloc[i] and c.iloc[i]>=p and v.iloc[i]<v.iloc[j]:
                f.iloc[i,f.columns.get_loc("retest")]=True
        if f.breakout.iloc[i] and f.volume_confirm.iloc[i]:
            last_break=(i,f.pivot.iloc[i])
    f["combined"]=f.breakout&f.volume_confirm&f.ma_confirm&f.second_test
    f["dow_proxy"]=f.higher_low&f.higher_high
    return f

def backtest(frame, signal, horizon=20, cost=.001):
    if horizon<1 or not 0<=cost<1 or not signal.index.equals(frame.index):
        raise ValueError("Invalid backtest inputs")
    rows=[]; next_allowed=0
    for i in range(len(frame)-horizon):
        if i<next_allowed or pd.isna(signal.iloc[i]) or not bool(signal.iloc[i]): continue
        entry=float(frame.Open.iloc[i+1]); exit=float(frame.Close.iloc[i+horizon])
        rows.append(dict(signal_date=str(frame.index[i]),entry_date=str(frame.index[i+1]),exit_date=str(frame.index[i+horizon]),net_return=exit*(1-cost)/(entry*(1+cost))-1))
        next_allowed=i+horizon
    return pd.DataFrame(rows)
