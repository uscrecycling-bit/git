"""VIX 抄底信号检验：SPY 2007 起，信号后 20/60/120 日收益 vs 任意一天（自助法 p 值，事件去重 20 交易日）。"""
import yfinance as yf, pandas as pd, numpy as np
d=yf.download(["SPY","^VIX","^VIX3M"],start="2007-01-01",auto_adjust=True,progress=False)["Close"].dropna()
spy,v,v3=d["SPY"],d["^VIX"],d["^VIX3M"]
r=v/v3; f={h:spy.shift(-h)/spy-1 for h in (20,60,120)}
pct=v.rolling(252).rank(pct=True)
sig={
 "VIX>30":v>30,
 "VIX 一年分位>95%":pct>0.95,
 "期限倒挂 VIX/VIX3M>1":r>1,
 "倒挂结束（比值回到<0.95）":(r<0.95)&(r.rolling(10).max()>1.05),
 "恐慌回落（VIX较10日高点-25%，高点>30）":(v<0.75*v.rolling(10).max())&(v.rolling(10).max()>30),
}
def events(s,gap=20):
    idx=[];last=None
    for t in s[s].index:
        if last is None or (t-last).days>gap*1.4: idx.append(t); last=t
    return pd.DatetimeIndex(idx)
base={h:f[h].dropna() for h in f}
print(f"{d.index[0].date()}~{d.index[-1].date()}  基准（任意一天）:"," ".join(f"{h}日 均值{base[h].mean():+.1%} 胜率{(base[h]>0).mean():.0%}" for h in f))
rng=np.random.default_rng(0)
for n,s in sig.items():
    e=events(s.fillna(False)); out=[f"{n:<28} 次数{len(e):3d}"]
    for h in f:
        x=f[h].reindex(e).dropna()
        if len(x)<3: out.append(f"{h}日 n/a"); continue
        b=base[h].values; sims=np.array([rng.choice(b,len(x)).mean() for _ in range(3000)])
        p=(sims>=x.mean()).mean()
        out.append(f"{h}日 {x.mean():+.1%} 胜{(x>0).mean():.0%} 最差{x.min():+.0%} p={p:.2f}")
    print("  ".join(out))
print("现在: VIX",round(v.iloc[-1],2),"VIX3M",round(v3.iloc[-1],2),"比值",round(r.iloc[-1],3),"一年分位",round(pct.iloc[-1],2))
