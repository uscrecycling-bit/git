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
        assert "matrix" in sc and "high_correlation_pairs" in sc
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

# ---- V1.1 边界测试 ----
from quant_lab.m01_m02_report import freshness_check, stage_migration_matrix, flow_anomalies, _clean
from datetime import date
import math as _math
def test_denominator_coverage():
    # 一只历史不足200日：MA200 分母只算有效样本，覆盖率单独报
    with tempfile.TemporaryDirectory() as d:
        for i in range(4): _mk(d,f"L{i}",list(np.linspace(100,150,300)))
        _mk(d,"SHORT",list(np.linspace(100,120,100)))
        u,_=load_universe(d); b=breadth_series(u)
        last=b.iloc[-1]
        assert abs(last["above_ma200_coverage"]-0.8)<1e-9
        assert last["above_ma200_pct"]==100  # 分母=4只有效，全在均线上
def test_freshness():
    f=freshness_check(date(2026,12,4),today=date(2026,12,24))
    assert not f["is_fresh"] and f["lag_trading_days"]>1 and f["stale_warning"]
    f2=freshness_check(date(2026,12,24),today=date(2026,12,24))
    assert f2["is_fresh"] and f2["stale_warning"] is None
def test_migration_matrix():
    with tempfile.TemporaryDirectory() as d:
        _mk(d,"AAA",list(np.linspace(100,200,300)))
        _mk(d,"BBB",list(np.linspace(200,100,300)))
        u,_=load_universe(d); m=stage_migration_matrix(u,20)
        total=sum(sum(v.values()) for v in m["matrix"].values())
        assert total==2
def test_flow_missing_not_zero_and_zscore():
    with tempfile.TemporaryDirectory() as d:
        dates=pd.bdate_range("2026-01-01",periods=60)
        pd.DataFrame({"日期":dates,"成交额":[1e8]*60,
                      "主动净流入":[0]*59+[5e7]}).to_csv(os.path.join(d,"AAA.csv"),index=False)
        pd.DataFrame({"日期":dates,"成交额":[None]*60,
                      "主动净流入":[None]*60}).to_csv(os.path.join(d,"MISS.csv"),index=False)
        r=flow_anomalies(d)
        assert "MISS" in r["unreadable"]
        top=r["top_anomalies"][0]
        assert top["symbol"]=="AAA" and top["z_score"] is None and top["history_percentile"]>=98 and top["anomaly_state"]=="extreme"
def test_json_nan_and_empty_universe():
    assert _clean({"a":float("nan"),"b":[float("inf")]})=={"a":None,"b":[None]}
    with tempfile.TemporaryDirectory() as d:
        kd=os.path.join(d,"empty"); os.makedirs(kd)
        r=build_report(kd,os.path.join(d,"f"),os.path.join(d,"out"))
        assert r["meta"]["error"]=="empty_universe"
        txt=open(os.path.join(d,"out","m01-m02-report.json")).read()
        assert "NaN" not in txt


# ---- V1.1.1 真整改边界测试 ----
from quant_lab.m01_m02_report import last_completed_trading_day
from datetime import datetime
def test_pool_denominator_counts_failures():
    with tempfile.TemporaryDirectory() as d:
        for i in range(3): _mk(d,f"L{i}",list(np.linspace(100,150,300)))
        open(os.path.join(d,"BAD.csv"),"w").write("x\n1\n")
        u,q=load_universe(d)
        assert q["pool_size"]==4 and q["loaded"]==3
        b=breadth_series(u,pool_size=q["pool_size"])
        # 覆盖率 3/4=75% <80% → 缺失
        assert pd.isna(b.iloc[-1]["above_ma50_pct"])
        assert abs(b.iloc[-1]["above_ma50_coverage"]-0.75)<1e-9
def test_trading_calendar_holiday():
    # 2026-12-25 圣诞休市，12-25 17:00 ET 最近已完成交易日=12-24
    from zoneinfo import ZoneInfo
    now=datetime(2026,12,25,17,0,tzinfo=ZoneInfo("America/New_York"))
    assert str(last_completed_trading_day(now))=="2026-12-24"
    now2=datetime(2026,12,24,10,0,tzinfo=ZoneInfo("America/New_York"))
    assert str(last_completed_trading_day(now2))=="2026-12-23"  # 收盘前
def test_correlation_pairwise_and_min_samples():
    with tempfile.TemporaryDirectory() as d:
        for i in range(3): _mk(d,f"S{i}",list(np.linspace(100,150,80)))
        u,_=load_universe(d); b=breadth_series(u)
        sc=signal_correlation(b)
        assert "pairwise_samples" in sc and sc["min_samples_required"]==30
def test_flow_history_strictly_before():
    with tempfile.TemporaryDirectory() as d:
        dates=pd.bdate_range("2026-01-01",periods=60)
        vals=list(np.random.default_rng(1).normal(0,0.01,59))+[0.5]
        pd.DataFrame({"日期":dates,"成交额":[1e8]*60,
                      "主动净流入":[v*1e8 for v in vals]}).to_csv(os.path.join(d,"AAA.csv"),index=False)
        r=flow_anomalies(d); top=r["top_anomalies"][0]
        assert top["history_days"]==59 and top["z_score"]>3
