import math, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__),".."))
from quant_lab.oie.greeks import price, implied_vol, greeks
from quant_lab.oie.o06_volatility import iv_rank, iv_percentile, realized_vol, fit_svi, calendar_arbitrage, svi_total_variance
from quant_lab.oie.o07_key_prices import max_pain, walls, implied_range, key_price_migration
from quant_lab.oie.o05_exposure import exposures, gamma_flip, scenario_exposures
from quant_lab.oie.pipeline import analyze_symbol, coverage_report

def test_iv_roundtrip():
    p=price(100,105,0.25,0.04,0.30,"call")
    assert abs(implied_vol(p,100,105,0.25,0.04,"call")-0.30)<1e-4
def test_greeks_signs():
    g=greeks(100,100,0.25,0.04,0.30,"call")
    assert 0<g["delta"]<1 and g["gamma"]>0 and g["vega"]>0
    assert greeks(100,100,0.25,0.04,0.30,"put")["delta"]<0
def test_rank_percentile():
    h=[0.2,0.3,0.4,0.5]
    assert abs(iv_rank(0.35,h)-50)<1e-9 and iv_percentile(0.35,h)==50
def test_rv():
    closes=[100*math.exp(0.01*i) for i in range(30)]
    assert realized_vol(closes,20)<1e-9
def test_svi_recovers_surface():
    spot,T=100,0.25; strikes=[80,90,95,100,105,110,120]
    ivs=[math.sqrt(svi_total_variance(math.log(k/spot),0.01,0.1,-0.5,0.0,0.15)/T) for k in strikes]
    f=fit_svi(strikes,ivs,spot,T)
    assert f["variance_nonneg"] and abs(f["rho"]+0.5)<0.35
def test_calendar():
    f1={"a":0.01,"b":0.1,"rho":-0.5,"m":0,"sigma":0.15}
    f2=dict(f1,a=0.02)
    assert calendar_arbitrage({0.1:f1,0.25:f2})
CHAIN=[{"strike":90,"kind":"put","iv":0.35,"open_interest":500},
       {"strike":100,"kind":"call","iv":0.30,"open_interest":100},
       {"strike":100,"kind":"put","iv":0.32,"open_interest":100},
       {"strike":110,"kind":"call","iv":0.28,"open_interest":800}]
def test_max_pain_walls():
    assert walls(CHAIN)["call_wall"]==110 and walls(CHAIN)["put_wall"]==90
    assert max_pain(CHAIN)["max_pain"] in (90,100,110)
def test_implied_range():
    r=implied_range(100,0.2,0.25)
    assert r["low"]<100<r["high"] and abs(r["move_pct"]-10)<0.01
def test_migration():
    m=key_price_migration({"e":{"max_pain":105,"call_wall":110,"put_wall":95}},
                          {"e":{"max_pain":100,"call_wall":110,"put_wall":90}})
    assert m["e"]=={"max_pain":5,"call_wall":0,"put_wall":5}
def test_exposure_and_flip():
    e=exposures(CHAIN,100,0.1)
    assert "gex_usd_per_1pct" in e and "assumption" in e
    assert len(scenario_exposures(CHAIN,100,0.1))==7
    flip=gamma_flip(CHAIN,100,0.1)
    assert flip is None or 70<flip<130
def test_pipeline():
    payload={"symbol":"SPY","spot":100,"as_of":"2026-12-24","source":"synthetic-test",
             "closes":[100+i*0.1 for i in range(30)],"iv_history":[0.2,0.25,0.3],
             "expiries":{"2027-01-15":{"T":0.06,"contracts":CHAIN}}}
    r=analyze_symbol(payload)
    assert r["vote_weight"]==0.0 and r["o06_volatility"]["atm_iv"]
    assert coverage_report({"SPY":payload})["SPY"]["present"]
    assert not coverage_report({})["SPX"]["present"]

# ---- V1.1 整改测试 ----
from quant_lab.oie.o05_exposure import sign_scenario_analysis, gex_by_expiry_bucket, exposures as _exp
from quant_lab.oie.o06_volatility import fit_svi_surface
from quant_lab.oie.pipeline import validate_payload, load_yesterday, iv_history_from_archives, run_daily
import json, tempfile, os as _os

def test_charm_finite_difference():
    for kind in ("call","put"):
        for q in (0.0,0.02):
            h=1e-6; S,K,T,r,sig=100,105,0.25,0.04,0.3
            fd=(greeks(S,K,T-h,r,sig,kind,q)["delta"]-greeks(S,K,T+h,r,sig,kind,q)["delta"])/(2*h)
            assert abs(greeks(S,K,T,r,sig,kind,q)["charm"]-fd)<1e-5
def test_iv_no_arbitrage_bounds():
    assert implied_vol(150,100,90,0.25,0.04,"call") is None   # 超上界 S
    assert implied_vol(95,100,90,0.25,0.04,"put") is None      # 超上界 K e^{-rT}
    assert implied_vol(5,100,90,0.25,0.04,"call") is None      # 低于内在价值
    assert implied_vol(-1,100,90,0.25,0.04,"call") is None
def test_sign_scenarios_flip_sign():
    sc=sign_scenario_analysis(CHAIN,100,0.1)
    assert abs(sc["dealer_short_all"]["gex_usd_per_1pct"]+sc["dealer_long_all"]["gex_usd_per_1pct"])<1e-6
    assert set(sc)== {"dealer_short_all","dealer_long_all","dealer_short_call_long_put","dealer_long_call_short_put"}
def test_gex_buckets():
    chains={"2026-12-25":(0.5/365,CHAIN),"2027-01-01":(6/365,CHAIN),
            "2027-01-20":(25/365,CHAIN),"2027-03-19":(80/365,CHAIN)}
    b=gex_by_expiry_bucket(chains,100)
    assert len(b["0dte"]["expiries"])==1 and len(b["7d"]["expiries"])==2
    assert len(b["30d"]["expiries"])==3 and len(b["all"]["expiries"])==4
def test_oi_zero_vs_missing():
    zero=[dict(c,open_interest=0) for c in CHAIN]
    missing=[dict(c,open_interest=None) for c in CHAIN]
    assert _exp(zero,100,0.1)["gex_usd_per_1pct"]==0
    assert _exp(missing,100,0.1)["gex_usd_per_1pct"]==0
    cov=coverage_report({"SPY":{"symbol":"SPY","spot":100,"as_of":"2026-12-24",
        "expiries":{"2027-01-15":{"T":0.06,"contracts":zero+missing}}}})["SPY"]
    assert cov["oi_zero"]==4 and cov["oi_missing"]==4
def test_svi_surface_forward_rmse():
    chains={}
    for exp,T in (("2027-01-15",0.06),("2027-02-19",0.15)):
        ch=[{"strike":k,"kind":"call","iv":0.25+0.001*abs(k-100),"open_interest":10}
            for k in (85,90,95,100,105,110,115)]
        chains[exp]=(T,ch)
    surf=fit_svi_surface(chains,100)
    assert len(surf["fits"])==2 and surf["calendar_arbitrage_ok"] is not None
    f=surf["fits"]["2027-01-15"]
    assert f["forward"]>100 and f["rmse_iv"]>=0 and "max_abs_iv_error" in f
def test_validate_anomalies():
    p={"symbol":"SPY","spot":-1,"expiries":{"2020-01-01":{"T":-1,"contracts":[
        {"strike":100,"kind":"call","iv":9,"open_interest":-5}]}}}
    issues=validate_payload(p,today="2026-12-25")
    assert "missing_timestamp" in issues and "invalid_spot" in issues
    assert any(i.startswith("expired_expiry") for i in issues)
    assert any(i.startswith("iv_out_of_range") for i in issues)
    assert any(i.startswith("negative_oi") for i in issues)
    stale=validate_payload({"spot":100,"as_of":"2026-12-20","expiries":{}},today="2026-12-25")
    assert "stale_timestamp" in stale
def test_yesterday_archive_and_iv_history():
    with tempfile.TemporaryDirectory() as d:
        inp=_os.path.join(d,"in"); arc=_os.path.join(d,"arc"); _os.makedirs(inp)
        payload={"symbol":"SPY","spot":100,"as_of":"2026-12-24","source":"test",
                 "closes":[100+i*0.1 for i in range(30)],"iv_history":[],
                 "expiries":{"2027-01-15":{"T":0.06,"contracts":CHAIN}}}
        json.dump(payload,open(_os.path.join(inp,"SPY.json"),"w"))
        run_daily(inp,arc,today="2026-12-24")
        y=load_yesterday(arc,"2026-12-25")
        assert "SPY" in y and y["SPY"]["o07_key_prices"]
        hist=iv_history_from_archives(arc,"SPY","2026-12-25")
        assert len(hist)==1 and hist[0]>0
        out=run_daily(inp,arc,today="2026-12-25")
        assert out["results"]["SPY"]["migration_vs_yesterday"] is not None
