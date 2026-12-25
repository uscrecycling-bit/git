"""O05 做市商风险敞口：GEX/VEX/DEX、Gamma Flip、Vanna/Charm、情景敞口。

持仓方向假设（必须明示）：假设做市商净卖出全部未平仓合约（call 与 put 均 short），
即 dealer 仓位 = −OI。此为业界常用近似，非真实库存；真实方向逐合约未知，
GEX 符号结论对该假设敏感。单位：GEX=现货变动 1% 时 delta 对冲金额（USD），
DEX=delta 名义敞口（USD），VEX=IV 变动 1 个百分点时 delta 对冲金额（USD）。
"""
from .greeks import greeks

def exposures(chain, spot, T, r=0.04, dealer_sign=-1):
    gex=vex=dex=vanna_exp=charm_exp=0.0; by_strike={}
    for c in chain:
        if not c.get("iv") or not c.get("open_interest"): continue
        g=greeks(spot,c["strike"],T,r,c["iv"],c["kind"])
        n=dealer_sign*c["open_interest"]*100
        g_gex=n*g["gamma"]*spot*spot*0.01
        gex+=g_gex; dex+=n*g["delta"]*spot
        vex+=n*g["vanna"]*spot*0.01
        vanna_exp+=n*g["vanna"]; charm_exp+=n*g["charm"]/365
        by_strike[c["strike"]]=by_strike.get(c["strike"],0)+g_gex
    return {"gex_usd_per_1pct":gex,"dex_usd":dex,"vex_usd_per_volpt":vex,
            "vanna_shares_per_vol":vanna_exp,"charm_shares_per_day":charm_exp,
            "gex_by_strike":dict(sorted(by_strike.items())),
            "assumption":"dealer net short all OI (sign=-1)" if dealer_sign<0 else "dealer net long all OI"}
def gamma_flip(chain, spot, T, r=0.04, lo_mult=0.7, hi_mult=1.3, steps=121):
    """扫描现货假想价，找总 GEX 变号点（线性插值）。无变号返回 None。"""
    prev=None
    for i in range(steps):
        S=spot*(lo_mult+(hi_mult-lo_mult)*i/(steps-1))
        g=exposures(chain,S,T,r)["gex_usd_per_1pct"]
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
