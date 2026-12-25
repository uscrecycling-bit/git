import os, sys, tempfile, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__),".."))
from quant_lab.m01_m02_report import (load_universe, breadth_series, weinstein_stage,
    stage_distribution, divergence_scan, signal_correlation, build_report)

def _mk(dirpath, sym, closes):
    dates=pd.bdate_range("2025-01-01",periods=len(closes))
    pd.DataFrame({"日期":dates,"Open":closes,"High":closes,"Low":closes,
                  "Close":closes,"Volume":[1e6]*len(closes)}).to_csv(
        os.path.join(dirpath,f"{sym}.csv"),index=False)

def test_load_and_quality():
    with tempfile.TemporaryDirectory() as d:
        _mk(d,"AAA",list(np.linspace(100,150,300)))
        _mk(d,"BBB",list(np.linspace(150,100,300)))
        open(os.path.join(d,"BAD.csv"),"w").write("x\n1\n")
        u,q=load_universe(d)
        assert q["loaded"]==2 and "BAD" in q["skipped"] and q["latest_date"]
def test_breadth_bounds():
    with tempfile.TemporaryDirectory() as d:
        _mk(d,"AAA",list(np.linspace(100,150,300)))
        _mk(d,"BBB",list(np.linspace(100,160,300)))
        u,_=load_universe(d); b=breadth_series(u)
        last=b.iloc[-1]
        assert last["above_ma50_pct"]==100 and last["coverage"]==1
def test_weinstein_stages():
    up=pd.DataFrame({"Close":np.linspace(100,200,300)})
    down=pd.DataFrame({"Close":np.linspace(200,100,300)})
    assert weinstein_stage(up)=="stage2_uptrend"
    assert weinstein_stage(down)=="stage4_downtrend"
    assert weinstein_stage(pd.DataFrame({"Close":[1,2,3]}))=="unknown"
def test_divergence_and_correlation():
    with tempfile.TemporaryDirectory() as d:
        for i in range(5): _mk(d,f"S{i}",list(np.linspace(100,150+i,300)))
        u,_=load_universe(d); b=breadth_series(u)
        idx=u["S0"].set_index("date")["Close"]
        dv=divergence_scan(b,idx)
        assert "bearish_divergence" in dv
        sc=signal_correlation(b)
        assert "matrix" in sc and "redundant_pairs" in sc
def test_build_report_outputs():
    with tempfile.TemporaryDirectory() as d:
        kd=os.path.join(d,"kline"); os.makedirs(kd)
        _mk(kd,"SPY",list(np.linspace(500,700,300)))
        _mk(kd,"AAA",list(np.linspace(100,90,300)))
        out=os.path.join(d,"out")
        r=build_report(kd,os.path.join(d,"no-flow"),out)
        assert r["meta"]["vote_weight"]==0.0
        assert r["flow_mining"]["status"]=="flow_dir_missing"
        for fn in ("m01-m02-report.json","m01-m02-report.md","m01-m02-charts.png"):
            assert os.path.exists(os.path.join(out,fn))
        md=open(os.path.join(out,"m01-m02-report.md")).read()
        assert "算法版本" in md and "数据质量" in md
