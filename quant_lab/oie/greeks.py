"""Black-Scholes Greeks（欧式近似；美式提前行权未建模，见文档局限）。"""
import math
def _ncdf(x): return 0.5*(1+math.erf(x/math.sqrt(2)))
def _npdf(x): return math.exp(-x*x/2)/math.sqrt(2*math.pi)
def d1d2(S,K,T,r,sigma,q=0.0):
    if S<=0 or K<=0 or T<=0 or sigma<=0: raise ValueError("S,K,T,sigma 须为正")
    d1=(math.log(S/K)+(r-q+sigma*sigma/2)*T)/(sigma*math.sqrt(T))
    return d1, d1-sigma*math.sqrt(T)
def price(S,K,T,r,sigma,kind,q=0.0):
    d1,d2=d1d2(S,K,T,r,sigma,q)
    if kind=="call": return S*math.exp(-q*T)*_ncdf(d1)-K*math.exp(-r*T)*_ncdf(d2)
    return K*math.exp(-r*T)*_ncdf(-d2)-S*math.exp(-q*T)*_ncdf(-d1)
def implied_vol(target,S,K,T,r,kind,q=0.0,lo=1e-4,hi=5.0):
    """二分反推 IV；价格不在无套利区间内返回 None。"""
    intrinsic=max(S*math.exp(-q*T)-K*math.exp(-r*T),0) if kind=="call" else max(K*math.exp(-r*T)-S*math.exp(-q*T),0)
    if target<=intrinsic or target<=0: return None
    for _ in range(100):
        mid=(lo+hi)/2
        if price(S,K,T,r,mid,kind,q)<target: lo=mid
        else: hi=mid
    return (lo+hi)/2
def greeks(S,K,T,r,sigma,kind,q=0.0):
    d1,d2=d1d2(S,K,T,r,sigma,q); sq=math.sqrt(T)
    delta=math.exp(-q*T)*_ncdf(d1) if kind=="call" else -math.exp(-q*T)*_ncdf(-d1)
    gamma=math.exp(-q*T)*_npdf(d1)/(S*sigma*sq)
    vega=S*math.exp(-q*T)*_npdf(d1)*sq          # 每 1.00 IV
    vanna=-math.exp(-q*T)*_npdf(d1)*d2/sigma    # dDelta/dSigma
    charm=(-math.exp(-q*T)*(_npdf(d1)*(2*(r-q)*T-d2*sigma*sq)/(2*T*sigma*sq)
           + (q*_ncdf(d1) if kind=="call" else -q*_ncdf(-d1))))  # dDelta/dT，年化
    return {"delta":delta,"gamma":gamma,"vega":vega,"vanna":vanna,"charm":charm}
