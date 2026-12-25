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
