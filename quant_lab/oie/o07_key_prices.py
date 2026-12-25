"""O07 关键价格：Max Pain、Call/Put Wall、OI 分布、迁移、隐含区间。仅观察，不视为必达价。"""
import math
from collections import defaultdict

def oi_by_strike(chain):
    out=defaultdict(lambda:{"call_oi":0,"put_oi":0})
    for c in chain: out[c["strike"]][c["kind"]+"_oi"]+=c.get("open_interest",0) or 0
    return dict(sorted(out.items()))
def max_pain(chain):
    """到期时使期权买方总内在价值最小（卖方总赔付最小）的价格，候选集=全部行权价。"""
    oi=oi_by_strike(chain)
    if not oi: return None
    best=None
    for P in oi:
        pain=sum(max(P-k,0)*v["call_oi"]+max(k-P,0)*v["put_oi"] for k,v in oi.items())*100
        if best is None or pain<best[1]: best=(P,pain)
    return {"max_pain":best[0],"total_pain_usd":best[1]}
def walls(chain):
    oi=oi_by_strike(chain)
    if not oi: return {"call_wall":None,"put_wall":None}
    return {"call_wall":max(oi,key=lambda k:oi[k]["call_oi"]),
            "put_wall":max(oi,key=lambda k:oi[k]["put_oi"]),
            "call_wall_oi":max(v["call_oi"] for v in oi.values()),
            "put_wall_oi":max(v["put_oi"] for v in oi.values())}
def implied_range(spot, atm_iv_value, T, sigmas=1.0):
    """对数正态隐含区间 spot·exp(±σ√T)（未含漂移，观察口径）。"""
    if not spot or not atm_iv_value or not T: return None
    move=atm_iv_value*math.sqrt(T)*sigmas
    return {"low":spot*math.exp(-move),"high":spot*math.exp(move),"move_pct":move*100}
def key_price_migration(today, yesterday):
    """today/yesterday: {expiry:{max_pain,call_wall,put_wall}} → 逐到期迁移量。"""
    out={}
    for exp in today:
        if exp not in yesterday: continue
        out[exp]={k:(today[exp][k]-yesterday[exp][k])
                  for k in ("max_pain","call_wall","put_wall")
                  if today[exp].get(k) is not None and yesterday[exp].get(k) is not None}
    return out
def analyze_expiries(chains_by_expiry, spot, atm_ivs=None):
    """未来三个月全部到期日（调用方负责按日期过滤 ≤92 天）。"""
    out={}
    for exp,(T,chain) in sorted(chains_by_expiry.items()):
        mp=max_pain(chain) or {}; w=walls(chain)
        iv=(atm_ivs or {}).get(exp)
        out[exp]={**mp,**w,"T":T,"oi_distribution":oi_by_strike(chain),
                  "implied_range":implied_range(spot,iv,T) if iv else None}
    return out
