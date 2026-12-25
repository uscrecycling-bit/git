"""O06 波动率分析：IV Rank/Percentile、Skew、25Δ RR、期限结构、SVI、IV vs RV、异常识别。"""
import math
import numpy as np
from .greeks import greeks

def iv_rank(current, history):
    h=[x for x in history if x is not None]
    if not h or max(h)==min(h): return None
    return (current-min(h))/(max(h)-min(h))*100
def iv_percentile(current, history):
    h=[x for x in history if x is not None]
    if not h: return None
    return sum(1 for x in h if x<current)/len(h)*100
def realized_vol(closes, window=20):
    c=np.asarray(closes,dtype=float)
    if len(c)<window+1: return None
    rets=np.diff(np.log(c[-(window+1):]))
    return float(np.std(rets,ddof=1)*math.sqrt(252))
def atm_iv(chain, spot):
    """chain: [{strike,iv,kind}]，取最接近现价的 call/put IV 均值。"""
    if not chain: return None
    k=min({c["strike"] for c in chain}, key=lambda x:abs(x-spot))
    ivs=[c["iv"] for c in chain if c["strike"]==k and c.get("iv")]
    return float(np.mean(ivs)) if ivs else None
def skew_and_rr(chain, spot, T, r=0.04):
    """25Δ Risk Reversal = IV(25Δ call) − IV(25Δ put)；Skew = IV(25Δ put) − IV(ATM)。"""
    def nearest(kind,target):
        best=None
        for c in chain:
            if c["kind"]!=kind or not c.get("iv"): continue
            d=abs(greeks(spot,c["strike"],T,r,c["iv"],kind)["delta"])
            if best is None or abs(d-target)<best[0]: best=(abs(d-target),c)
        return best[1] if best else None
    c25,p25=nearest("call",0.25),nearest("put",0.25); atm=atm_iv(chain,spot)
    if not c25 or not p25 or atm is None: return {"rr25":None,"skew":None}
    return {"rr25":c25["iv"]-p25["iv"],"skew":p25["iv"]-atm,
            "call25_strike":c25["strike"],"put25_strike":p25["strike"],"atm_iv":atm}
def term_structure(chains_by_expiry, spot):
    """chains_by_expiry: {expiry_str:(T,chain)} → 按期限排序的 ATM IV，及形态判定。"""
    pts=sorted((T,exp,atm_iv(ch,spot)) for exp,(T,ch) in chains_by_expiry.items())
    pts=[p for p in pts if p[2] is not None]
    shape="insufficient"
    if len(pts)>=2:
        shape="contango" if pts[-1][2]>pts[0][2] else "backwardation" if pts[-1][2]<pts[0][2] else "flat"
    return {"points":[{"expiry":e,"T":T,"atm_iv":iv} for T,e,iv in pts],"shape":shape}
def svi_total_variance(k,a,b,rho,m,sigma):
    return a+b*(rho*(k-m)+np.sqrt((k-m)**2+sigma**2))
def fit_svi(strikes, ivs, spot, T, r=0.04, q=0.0):
    """SVI 原始参数化最小二乘。远期坐标 k=log(K/F)，F=S·e^{(r-q)T}，w=IV²·T（V1.1）。"""
    K=np.asarray(strikes,float); iv=np.asarray(ivs,float)
    F=spot*math.exp((r-q)*T)
    k=np.log(K/F); w=iv**2*T
    best=None
    for rho in (-0.8,-0.5,-0.2,0.0,0.2):
        for m in (-0.1,0.0,0.1):
            for sg in (0.05,0.15,0.3):
                X=np.column_stack([np.ones_like(k), rho*(k-m)+np.sqrt((k-m)**2+sg**2)])
                coef,*_=np.linalg.lstsq(X,w,rcond=None)
                a,b=max(coef[0],0),max(coef[1],0)
                err=float(np.sum((svi_total_variance(k,a,b,rho,m,sg)-w)**2))
                if best is None or err<best[0]: best=(err,a,b,rho,m,sg)
    err,a,b,rho,m,sg=best
    # 无套利检查：w(k)≥0、蝶式 g(k)≥0（数值）、日历（单期限只查 w 单调于 T 需多期限，留接口）
    kk=np.linspace(k.min()-0.2,k.max()+0.2,200)
    wv=svi_total_variance(kk,a,b,rho,m,sg)
    dw=np.gradient(wv,kk); d2w=np.gradient(dw,kk)
    g=(1-kk*dw/(2*np.maximum(wv,1e-12)))**2-(dw**2/4)*(1/np.maximum(wv,1e-12)+0.25)+d2w/2
    fitted_iv=np.sqrt(np.maximum(svi_total_variance(k,a,b,rho,m,sg),0)/T)
    return {"a":a,"b":b,"rho":rho,"m":m,"sigma":sg,"forward":F,
            "rmse_iv":float(np.sqrt(np.mean((fitted_iv-iv)**2))),  # 真实 IV 拟合误差
            "max_abs_iv_error":float(np.max(np.abs(fitted_iv-iv))),
            "butterfly_ok":bool(np.all(g>=-1e-6)),"variance_nonneg":bool(np.all(wv>=0))}
def calendar_arbitrage(fits_by_T):
    """同 k 下 w 须随 T 不减。fits_by_T:{T:fit}"""
    Ts=sorted(fits_by_T); kk=np.linspace(-0.5,0.5,101); prev=None
    for T in Ts:
        f=fits_by_T[T]; w=svi_total_variance(kk,f["a"],f["b"],f["rho"],f["m"],f["sigma"])
        if prev is not None and np.any(w<prev-1e-9): return False
        prev=w
    return True
def vol_anomalies(current_iv, iv_history, rv, rr25=None, shape=None):
    """异常识别（观察层规则，非信号）：返回触发项列表。"""
    out=[]; rank=iv_rank(current_iv,iv_history) if current_iv else None
    if rank is not None and rank>=90: out.append("iv_rank_extreme_high")
    if rank is not None and rank<=10: out.append("iv_rank_extreme_low")
    if current_iv and rv and current_iv-rv>0.15: out.append("iv_rv_spread_wide")
    if rr25 is not None and rr25<-0.08: out.append("put_skew_steep")
    if shape=="backwardation": out.append("term_backwardation")
    return out


def fit_svi_surface(chains_by_expiry, spot, r=0.04, q=0.0):
    """多期限 SVI 曲面：逐期限拟合 + 日历无套利检查（同 k 总方差随 T 不减）。"""
    fits={}
    for exp,(T,chain) in sorted(chains_by_expiry.items()):
        pts=[c for c in chain if c.get("iv")]
        if len(pts)>=5:
            fits[exp]={"T":T,**fit_svi([c["strike"] for c in pts],[c["iv"] for c in pts],spot,T,r,q)}
    by_T={v["T"]:v for v in fits.values()}
    return {"fits":fits,"calendar_arbitrage_ok":calendar_arbitrage(by_T) if len(by_T)>=2 else None}
