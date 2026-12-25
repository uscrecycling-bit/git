"""SQRC V3.1 #284 Muse M01-M02：数据挖掘与机构级分析图表报告 V1.0。

M01 市场环境（广度）+ M02 趋势（温斯坦阶段分布）数据挖掘：
- 广度：均线上方比例、52周新高/新低、涨跌家数、McClellan（比率调整）
- 趋势：全池温斯坦四阶段分布、阶段迁移（与 N 日前对比）
- 挖掘：广度与指数背离扫描、M01/M02 信号相关性去冗余、资金流异常标的
- 报告：机构级图表（PNG）+ Markdown，强制记录来源/时间/质量/缺失/算法版本
观察层，正式权重 0.0。不做历史回测（未经批准），不真实交易。
"""
import os, json, math
from datetime import datetime, timezone
import numpy as np
import pandas as pd

ALGO_VERSION = "m01_m02_report v1.0.0"
STATUS, VOTE_WEIGHT = "observation", 0.0

def load_universe(kline_dir):
    """读 data/kline/*.csv（中文日期列）。返回 {sym: DataFrame} 与质量报告。"""
    universe, quality = {}, {"files":0,"loaded":0,"skipped":{},"stale":{},"rows_min":None,"rows_max":0}
    for fn in sorted(os.listdir(kline_dir)):
        if not fn.endswith(".csv"): continue
        quality["files"] += 1
        sym = fn[:-4]
        try:
            df = pd.read_csv(os.path.join(kline_dir,fn))
            date_col = df.columns[0]
            df = df.rename(columns={date_col:"date"})
            df["date"] = pd.to_datetime(df["date"])
            df = df.sort_values("date").drop_duplicates("date")
            for c in ("Open","High","Low","Close","Volume"):
                if c not in df: raise ValueError(f"missing column {c}")
            df = df.dropna(subset=["Close"])
            if len(df) < 60: raise ValueError(f"only {len(df)} rows")
            universe[sym] = df; quality["loaded"] += 1
            quality["rows_max"] = max(quality["rows_max"], len(df))
            quality["rows_min"] = len(df) if quality["rows_min"] is None else min(quality["rows_min"], len(df))
        except Exception as e:
            quality["skipped"][sym] = str(e)
    if universe:
        latest = max(df["date"].max() for df in universe.values())
        quality["latest_date"] = str(latest.date())
        for sym,df in universe.items():
            lag = (latest - df["date"].max()).days
            if lag > 7: quality["stale"][sym] = f"lag {lag}d"
    return universe, quality

def breadth_series(universe, windows=(20,50,200)):
    """逐日广度：均线上方比例、涨跌家数比、McClellan。覆盖率<80% 置 NaN 不填零。"""
    closes = pd.DataFrame({s:df.set_index("date")["Close"] for s,df in universe.items()}).sort_index()
    out = pd.DataFrame(index=closes.index)
    coverage = closes.notna().mean(axis=1)
    for w in windows:
        ma = closes.rolling(w).mean()
        out[f"above_ma{w}_pct"] = (closes > ma).sum(axis=1) / closes.notna().sum(axis=1) * 100
    chg = closes.diff()
    adv, dec = (chg>0).sum(axis=1), (chg<0).sum(axis=1)
    out["ad_ratio"] = adv / dec.replace(0,np.nan)
    ratio = (adv-dec) / (adv+dec).replace(0,np.nan)
    out["mcclellan"] = ratio.ewm(span=19).mean() - ratio.ewm(span=39).mean()
    hi = closes.rolling(252).max(); lo = closes.rolling(252).min()
    out["nh_pct"] = (closes >= hi).sum(axis=1) / closes.notna().sum(axis=1) * 100
    out["nl_pct"] = (closes <= lo).sum(axis=1) / closes.notna().sum(axis=1) * 100
    out["coverage"] = coverage
    out.loc[coverage < 0.8, [c for c in out.columns if c != "coverage"]] = np.nan
    return out

def weinstein_stage(df):
    """温斯坦阶段：150日均线斜率+价格位置（与 M02 文档口径一致）。"""
    c = df["Close"]
    if len(c) < 170: return "unknown"
    sma150 = c.rolling(150).mean(); sma50 = c.rolling(50).mean()
    slope = sma150.iloc[-1]/sma150.iloc[-21]-1
    price, m150, m50 = c.iloc[-1], sma150.iloc[-1], sma50.iloc[-1]
    if price > m150 and slope > 0.002: return "stage2_uptrend"
    if price < m150 and slope < -0.002: return "stage4_downtrend"
    if abs(slope) <= 0.005 and price <= m50: return "stage3_top_or_base"
    return "stage1_base"

def stage_distribution(universe, asof_offset=0):
    dist = {}
    for sym,df in universe.items():
        d = df.iloc[:len(df)-asof_offset] if asof_offset else df
        st = weinstein_stage(d)
        dist.setdefault(st,[]).append(sym)
    return {k:{"count":len(v),"symbols":sorted(v)} for k,v in sorted(dist.items())}

def divergence_scan(breadth, index_close, lookback=63):
    """指数创新高而广度不创新高（或反之）背离扫描。观察层描述，非信号。"""
    b = breadth["above_ma50_pct"].dropna(); idx = index_close.reindex(b.index).dropna()
    common = b.index.intersection(idx.index)
    if len(common) < lookback: return {"status":"insufficient_data","days":len(common)}
    b, idx = b.loc[common], idx.loc[common]
    return {"lookback_days":lookback,
            "index_at_high": bool(idx.iloc[-1] >= idx.iloc[-lookback:].max()*0.999),
            "breadth_at_high": bool(b.iloc[-1] >= b.iloc[-lookback:].max()*0.999),
            "index_change_pct": float(idx.iloc[-1]/idx.iloc[-lookback]-1)*100,
            "breadth_change_pts": float(b.iloc[-1]-b.iloc[-lookback]),
            "bearish_divergence": bool(idx.iloc[-1] >= idx.iloc[-lookback:].max()*0.999
                                       and b.iloc[-1] < b.iloc[-lookback:].max()-5)}

def signal_correlation(breadth):
    """M01 内部信号相关性矩阵（去冗余依据）：|r|>0.7 视为同源。"""
    cols = [c for c in ("above_ma20_pct","above_ma50_pct","above_ma200_pct","mcclellan","nh_pct") if c in breadth]
    corr = breadth[cols].corr()
    redundant = []
    for i,a in enumerate(cols):
        for b in cols[i+1:]:
            if abs(corr.loc[a,b]) > 0.7: redundant.append({"pair":[a,b],"r":round(float(corr.loc[a,b]),3)})
    return {"matrix":{a:{b:round(float(corr.loc[a,b]),3) for b in cols} for a in cols},
            "redundant_pairs":redundant}

def flow_anomalies(flow_dir, top=10):
    """资金流异常挖掘：最新一日主动净流入/成交额极端标的。缺失明示。"""
    rows, missing = [], []
    if not os.path.isdir(flow_dir): return {"status":"flow_dir_missing","rows":[]}
    for fn in sorted(os.listdir(flow_dir)):
        if not fn.endswith(".csv"): continue
        try:
            df = pd.read_csv(os.path.join(flow_dir,fn))
            last = df.iloc[-1]
            amt = float(last.get("成交额",0) or 0)
            net = float(last.get("主动净流入",0) or 0)
            if amt > 0: rows.append({"symbol":fn[:-4],"date":str(last.iloc[0]),
                                     "net_inflow_ratio":net/amt,"net_inflow":net})
        except Exception:
            missing.append(fn[:-4])
    rows.sort(key=lambda r:abs(r["net_inflow_ratio"]),reverse=True)
    return {"top_anomalies":rows[:top],"unreadable":missing,"scanned":len(rows)}

def build_report(kline_dir, flow_dir, out_dir, index_symbol="SPY"):
    universe, quality = load_universe(kline_dir)
    breadth = breadth_series(universe)
    stages_now = stage_distribution(universe)
    stages_prev = stage_distribution(universe, asof_offset=20)
    idx_close = universe[index_symbol].set_index("date")["Close"] if index_symbol in universe else pd.Series(dtype=float)
    report = {
        "meta":{"algo_version":ALGO_VERSION,"status":STATUS,"vote_weight":VOTE_WEIGHT,
                "generated_at_utc":datetime.now(timezone.utc).isoformat(),
                "source":{"kline_dir":kline_dir,"flow_dir":flow_dir,
                          "note":"仓库 data/kline + data/flow（Alpaca 管线落盘）；本地副本可能落后，以 latest_date 为准"},
                "data_quality":quality},
        "m01_breadth_latest":{k:(None if pd.isna(v) else round(float(v),3))
                              for k,v in breadth.iloc[-1].items()},
        "m01_breadth_date":str(breadth.index[-1].date()),
        "m02_stage_distribution":stages_now,
        "m02_stage_distribution_20d_ago":{k:v["count"] for k,v in stages_prev.items()},
        "divergence":divergence_scan(breadth, idx_close),
        "signal_correlation":signal_correlation(breadth),
        "flow_mining":flow_anomalies(flow_dir),
    }
    os.makedirs(out_dir,exist_ok=True)
    with open(os.path.join(out_dir,"m01-m02-report.json"),"w") as f:
        json.dump(report,f,ensure_ascii=False,indent=1,default=str)
    _charts(breadth, stages_now, idx_close, out_dir)
    _markdown(report, out_dir)
    return report

def _charts(breadth, stages, idx_close, out_dir):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(2,2,figsize=(13,8))
    b = breadth.tail(252)
    axes[0,0].plot(b.index,b["above_ma50_pct"],label="% above MA50")
    axes[0,0].plot(b.index,b["above_ma200_pct"],label="% above MA200")
    axes[0,0].axhline(50,color="gray",ls="--"); axes[0,0].legend(); axes[0,0].set_title("M01 Breadth")
    axes[0,1].plot(b.index,b["mcclellan"]); axes[0,1].axhline(0,color="gray",ls="--")
    axes[0,1].set_title("McClellan (ratio-adjusted)")
    labels=list(stages); counts=[stages[k]["count"] for k in labels]
    axes[1,0].bar(labels,counts); axes[1,0].set_title("M02 Weinstein stage distribution")
    axes[1,0].tick_params(axis="x",rotation=20)
    if len(idx_close):
        ic = idx_close.tail(252)
        axes[1,1].plot(ic.index,ic/ic.iloc[0]*100,label="Index (rebased)")
        bb = b["above_ma50_pct"]
        axes[1,1].plot(bb.index,bb,label="Breadth %MA50")
        axes[1,1].legend(); axes[1,1].set_title("Index vs breadth (divergence check)")
    fig.suptitle(f"SQRC M01-M02 institutional report · {ALGO_VERSION} · observation, weight 0")
    plt.tight_layout(); plt.savefig(os.path.join(out_dir,"m01-m02-charts.png"),dpi=130); plt.close()

def _markdown(report, out_dir):
    m=report["meta"]; q=m["data_quality"]
    lines=[f"# SQRC M01–M02 数据挖掘与机构级分析报告","",
           f"- 算法版本：{m['algo_version']}；状态：{m['status']}；正式权重：{m['vote_weight']}",
           f"- 生成时间（UTC）：{m['generated_at_utc']}",
           f"- 数据来源：{m['source']['note']}",
           f"- 数据质量：文件 {q['files']}，载入 {q['loaded']}，跳过 {len(q['skipped'])}，"
           f"最新日期 {q.get('latest_date')}，过期标的 {len(q['stale'])} 个",
           f"- 缺失/跳过：{q['skipped'] or '无'}；过期：{q['stale'] or '无'}","",
           f"## M01 广度（{report['m01_breadth_date']}）",
           "```json",json.dumps(report["m01_breadth_latest"],ensure_ascii=False,indent=1),"```","",
           "## M02 温斯坦阶段分布"]
    for k,v in report["m02_stage_distribution"].items():
        lines.append(f"- {k}：{v['count']} 只（20 日前 {report['m02_stage_distribution_20d_ago'].get(k,0)}）")
    lines += ["","## 背离扫描","```json",json.dumps(report["divergence"],ensure_ascii=False,indent=1),"```",
              "","## 信号相关性去冗余",
              f"同源对（|r|>0.7）：{report['signal_correlation']['redundant_pairs'] or '无'}",
              "","## 资金流异常挖掘（最新一日）"]
    for r in report["flow_mining"].get("top_anomalies",[]):
        lines.append(f"- {r['symbol']} {r['date']} 主动净流入比 {r['net_inflow_ratio']:+.2%}")
    lines += ["","图表：m01-m02-charts.png；明细：m01-m02-report.json。观察层，不构成交易指令。"]
    with open(os.path.join(out_dir,"m01-m02-report.md"),"w") as f: f.write("\n".join(lines))
