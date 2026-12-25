"""每日管线：读期权链 JSON（Alpaca 快照格式适配）→ O05/O06/O07 → 归档 JSON + 图。

输入格式（每标的一文件 data/options_chain/<SYM>.json）：
{"symbol","spot","as_of","source","closes":[...],
 "expiries":{"2027-01-15":{"T":0.06,"contracts":[
   {"strike":150,"kind":"call","iv":0.32,"open_interest":1200}, ...]}},
 "iv_history":[0.28,...]}
Alpaca option chain snapshot 的 greeks/impliedVolatility/openInterest 字段
由 fetch 层映射为上述字段；原始授权数据只进私库，公开库只放计算结果。
OCIM V2.3.1 接口预留：输出 dict 含 "ocim_interface" 占位，不改其封存代码。
"""
import json, os
from datetime import date
from . import WATCHLIST, STATUS, VOTE_WEIGHT
from .o06_volatility import iv_rank, iv_percentile, realized_vol, atm_iv, skew_and_rr, term_structure, fit_svi, fit_svi_surface, vol_anomalies
from .o07_key_prices import analyze_expiries, key_price_migration
from .o05_exposure import exposures, gamma_flip, scenario_exposures, sign_scenario_analysis, gex_by_expiry_bucket

def analyze_symbol(payload, yesterday=None):
    spot=payload["spot"]
    chains={e:(v["T"],v["contracts"]) for e,v in payload["expiries"].items() if v["T"]<=92/365}
    atm_ivs={e:atm_iv(ch,spot) for e,(T,ch) in chains.items()}
    front=min(chains,key=lambda e:chains[e][0]) if chains else None
    o06={}; o05={}
    if front:
        T,ch=chains[front]; cur=atm_ivs[front]; hist=payload.get("iv_history",[])
        rv=realized_vol(payload.get("closes",[]))
        sk=skew_and_rr(ch,spot,T); ts=term_structure(chains,spot)
        strikes=[c["strike"] for c in ch if c.get("iv")]; ivs=[c["iv"] for c in ch if c.get("iv")]
        o06={"atm_iv":cur,"iv_rank":iv_rank(cur,hist) if cur else None,
             "iv_percentile":iv_percentile(cur,hist) if cur else None,
             "realized_vol_20d":rv,"iv_minus_rv":(cur-rv) if cur and rv else None,
             **sk,"term_structure":ts,
             "svi_front":fit_svi(strikes,ivs,spot,T) if len(strikes)>=5 else None,
             "svi_surface":fit_svi_surface(chains,spot),
             "anomalies":vol_anomalies(cur,hist,rv,sk.get("rr25"),ts["shape"])}
        o05={**exposures(ch,spot,T),"gamma_flip":gamma_flip(ch,spot,T),
             "sign_scenarios":sign_scenario_analysis(ch,spot,T),
             "gex_buckets":gex_by_expiry_bucket(chains,spot),
             "scenarios":scenario_exposures(ch,spot,T)}
    o07=analyze_expiries(chains,spot,atm_ivs)
    for v in o07.values(): v.pop("oi_distribution",None)  # 明细单独归档，避免主报告膨胀
    return {"symbol":payload["symbol"],"spot":spot,"as_of":payload.get("as_of"),
            "source":payload.get("source"),"status":STATUS,"vote_weight":VOTE_WEIGHT,
            "o06_volatility":o06,"o07_key_prices":o07,"o05_exposure":o05,
            "migration_vs_yesterday":key_price_migration(o07,yesterday or {}),
            "ocim_interface":{"version":"OCIM V2.3.1","reserved":True}}

def coverage_report(payloads):
    rows={}
    for sym in WATCHLIST:
        p=payloads.get(sym)
        if not p: rows[sym]={"present":False}; continue
        n=sum(len(v["contracts"]) for v in p["expiries"].values())
        with_iv=sum(1 for v in p["expiries"].values() for c in v["contracts"] if c.get("iv"))
        with_oi=sum(1 for v in p["expiries"].values() for c in v["contracts"] if c.get("open_interest") is not None)
        oi_zero=sum(1 for v in p["expiries"].values() for c in v["contracts"] if c.get("open_interest")==0)
        oi_missing=sum(1 for v in p["expiries"].values() for c in v["contracts"] if c.get("open_interest") is None)
        rows[sym]={"present":True,"expiries":len(p["expiries"]),"contracts":n,
                   "iv_coverage":with_iv/n if n else 0,"oi_coverage":with_oi/n if n else 0,
                   "oi_zero":oi_zero,"oi_missing":oi_missing,
                   "as_of":p.get("as_of")}
    return rows

def run_daily(input_dir, archive_dir, today=None):
    today=today or date.today().isoformat()
    payloads={}
    for sym in WATCHLIST:
        path=os.path.join(input_dir,f"{sym}.json")
        if os.path.exists(path):
            with open(path) as f: payloads[sym]=json.load(f)
    yesterday=load_yesterday(archive_dir,today)
    for s,p in payloads.items():
        if not p.get("iv_history"):
            p["iv_history"]=iv_history_from_archives(archive_dir,s,today)
    results={}
    for s,p in payloads.items():
        y=(yesterday.get(s) or {}).get("o07_key_prices")
        results[s]={**analyze_symbol(p,yesterday=y),"data_issues":validate_payload(p,today)}
    os.makedirs(archive_dir,exist_ok=True)
    out={"date":today,"coverage":coverage_report(payloads),"results":results}
    with open(os.path.join(archive_dir,f"oie-{today}.json"),"w") as f:
        json.dump(out,f,ensure_ascii=False,indent=1,default=str)
    return out


def validate_payload(payload, today=None):
    """异常数据检查：过期合约、时间戳缺失/过期、IV/OI 异常值。返回问题列表，不静默吞。"""
    from datetime import date as _date
    issues=[]; today=today or _date.today().isoformat()
    if not payload.get("as_of"): issues.append("missing_timestamp")
    elif str(payload["as_of"])[:10]<today: issues.append("stale_timestamp")
    if not payload.get("spot") or payload["spot"]<=0: issues.append("invalid_spot")
    for exp,v in payload.get("expiries",{}).items():
        if exp<today: issues.append(f"expired_expiry:{exp}")
        if v.get("T",0)<=0: issues.append(f"nonpositive_T:{exp}")
        for c in v.get("contracts",[]):
            if c.get("iv") is not None and not (0<c["iv"]<5): issues.append(f"iv_out_of_range:{exp}:{c['strike']}")
            if c.get("open_interest") is not None and c["open_interest"]<0: issues.append(f"negative_oi:{exp}:{c['strike']}")
            if c.get("strike",0)<=0: issues.append(f"invalid_strike:{exp}")
    return issues

def load_yesterday(archive_dir, today):
    """读昨日（最近一份早于 today 的）归档，返回 {symbol: result}；无归档返回 {}。"""
    import glob
    files=sorted(glob.glob(os.path.join(archive_dir,"oie-*.json")))
    files=[f for f in files if os.path.basename(f)[4:14]<today]
    if not files: return {}
    with open(files[-1]) as f: return json.load(f).get("results",{})

def iv_history_from_archives(archive_dir, symbol, today, limit=252):
    """从历史归档提取 ATM IV 序列（严格早于 today），供 IV Rank/Percentile。"""
    import glob
    hist=[]
    for f in sorted(glob.glob(os.path.join(archive_dir,"oie-*.json"))):
        if os.path.basename(f)[4:14]>=today: continue
        with open(f) as fh: data=json.load(fh)
        iv=(data.get("results",{}).get(symbol,{}).get("o06_volatility",{}) or {}).get("atm_iv")
        if iv: hist.append(iv)
    return hist[-limit:]
