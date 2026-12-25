"""O05 做市商风险敞口：GEX/VEX/DEX、Gamma Flip、Vanna/Charm、情景敞口。

持仓方向假设（必须明示）：假设做市商净卖出全部未平仓合约（call 与 put 均 short），
即 dealer 仓位 = −OI。此为业界常用近似，非真实库存；真实方向逐合约未知，
GEX 符号结论对该假设敏感。单位：GEX=现货变动 1% 时 delta 对冲金额（USD），
DEX=delta 名义敞口（USD），VEX=IV 变动 1 个百分点时 delta 对冲金额（USD）。
"""
from .greeks import greeks

SIGN_SCENARIOS={
 "dealer_short_all":{"call":-1,"put":-1},
 "dealer_long_all":{"call":1,"put":1},
 "dealer_short_call_long_put":{"call":-1,"put":1},
 "dealer_long_call_short_put":{"call":1,"put":-1},
}
def _sign(dealer_sign,kind):
    return dealer_sign[kind] if isinstance(dealer_sign,dict) else dealer_sign
def exposures(chain, spot, T, r=0.04, dealer_sign=-1):
    gex=vex=dex=vanna_exp=charm_exp=0.0; by_strike={}
    for c in chain:
        if not c.get("iv") or c.get("open_interest") is None: continue  # OI=0 是真零，计入；None 是缺失，跳过
        g=greeks(spot,c["strike"],T,r,c["iv"],c["kind"])
        n=_sign(dealer_sign,c["kind"])*c["open_interest"]*100
        g_gex=n*g["gamma"]*spot*spot*0.01
        gex+=g_gex; dex+=n*g["delta"]*spot
        vex+=n*g["vanna"]*spot*0.01
        vanna_exp+=n*g["vanna"]; charm_exp+=n*g["charm"]/365
        by_strike[c["strike"]]=by_strike.get(c["strike"],0)+g_gex
    return {"gex_usd_per_1pct":gex,"dex_usd":dex,"vex_usd_per_volpt":vex,
            "vanna_shares_per_vol":vanna_exp,"charm_shares_per_day":charm_exp,
            "gex_by_strike":dict(sorted(by_strike.items())),
            "assumption":f"dealer_sign={dealer_sign}"}
def gamma_flip(chain, spot, T, r=0.04, lo_mult=0.7, hi_mult=1.3, steps=121, dealer_sign=-1):
    """扫描现货假想价，找总 GEX 变号点（线性插值）。无变号返回 None。"""
    prev=None
    for i in range(steps):
        S=spot*(lo_mult+(hi_mult-lo_mult)*i/(steps-1))
        g=exposures(chain,S,T,r,dealer_sign)["gex_usd_per_1pct"]
        if prev and prev[1]==0: return prev[0]
        if prev and prev[1]*g<0:
            return prev[0]+(S-prev[0])*abs(prev[1])/(abs(prev[1])+abs(g))
        prev=(S,g)
    return None
def scenario_exposures(chain, spot, T, r=0.04, moves=(-0.05,-0.02,-0.01,0,0.01,0.02,0.05)):
    return [{"move_pct":m*100,"spot":spot*(1+m),
             **{k:v for k,v in exposures(chain,spot*(1+m),T,r).items()
                if k in ("gex_usd_per_1pct","dex_usd","vex_usd_per_volpt")}}
            for m in moves]


def sign_scenario_analysis(chain, spot, T, r=0.04):
    """四种做市商持仓方向假设下的 GEX 与 Gamma Flip（V1.1）。真实方向未知，结论须带假设。"""
    out={}
    for name,signs in SIGN_SCENARIOS.items():
        e=exposures(chain,spot,T,r,signs)
        out[name]={"gex_usd_per_1pct":e["gex_usd_per_1pct"],"dex_usd":e["dex_usd"],
                   "gamma_flip":gamma_flip(chain,spot,T,r,dealer_sign=signs)}
    return out

def gex_by_expiry_bucket(chains_by_expiry, spot, r=0.04, dealer_sign=-1):
    """0DTE（T≤1/365）、7日（≤7/365）、30日（≤30/365）、全覆盖 GEX 汇总（累计口径）。"""
    buckets={"0dte":1/365,"7d":7/365,"30d":30/365,"all":float("inf")}
    out={k:{"gex_usd_per_1pct":0.0,"expiries":[]} for k in buckets}
    for exp,(T,chain) in sorted(chains_by_expiry.items()):
        g=exposures(chain,spot,T,r,dealer_sign)["gex_usd_per_1pct"]
        for name,lim in buckets.items():
            if T<=lim:
                out[name]["gex_usd_per_1pct"]+=g; out[name]["expiries"].append(exp)
    return out
