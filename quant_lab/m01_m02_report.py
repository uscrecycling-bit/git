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

ALGO_VERSION = "m01_m02_report v1.1.1"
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
    quality["pool_size"]=quality["files"]  # 预定股票池=目录内全部标的，载入失败计入覆盖率损失
    return universe, quality

def breadth_series(universe, windows=(20,50,200), pool_size=None):
    """逐日广度。每个指标用自己的有效样本分母（有足够历史算均线/52周的标的），
    分别算覆盖率=有效样本/股票池，<80% 置 NaN（V1.1 P0-1）。
    McClellan：低覆盖日 ratio 置 NaN，EMA 用 adjust=False 且跳过 NaN 不污染（P0-3）。"""
    if not universe: return pd.DataFrame()
    closes = pd.DataFrame({s:df.set_index("date")["Close"] for s,df in universe.items()}).sort_index()
    n_pool = pool_size or closes.shape[1]  # 分母=预定股票池，缺失/失败计入损失
    out = pd.DataFrame(index=closes.index)
    for w in windows:
        ma = closes.rolling(w).mean()
        valid = ma.notna() & closes.notna()
        cov = valid.sum(axis=1)/n_pool
        pct = (closes > ma).where(valid).sum(axis=1)/valid.sum(axis=1).replace(0,np.nan)*100
        out[f"above_ma{w}_pct"] = pct.where(cov>=0.8)
        out[f"above_ma{w}_coverage"] = cov
    chg = closes.diff()
    adv, dec = (chg>0).sum(axis=1), (chg<0).sum(axis=1)
    valid_chg = chg.notna().sum(axis=1)
    cov_chg = valid_chg/n_pool
    out["ad_ratio"] = (adv/dec.replace(0,np.nan)).where(cov_chg>=0.8)
    ratio = ((adv-dec)/(adv+dec).replace(0,np.nan)).where(cov_chg>=0.8)
    # EMA 跳过 NaN：逐点递推，NaN 日保持上一 EMA 值但当日输出 NaN
    def ema_skip(x, span):
        alpha=2/(span+1); out_v=[]; cur=None
        for v in x:
            if pd.isna(v):
                out_v.append(np.nan); continue
            cur=v if cur is None else alpha*v+(1-alpha)*cur
            out_v.append(cur)
        return pd.Series(out_v,index=x.index)
    out["mcclellan"] = ema_skip(ratio,19)-ema_skip(ratio,39)
    for name,roll,op in (("nh",closes.rolling(252).max(),">="),("nl",closes.rolling(252).min(),"<=")):
        valid = roll.notna() & closes.notna()
        cov = valid.sum(axis=1)/n_pool
        hit = (closes>=roll) if op==">=" else (closes<=roll)
        pct = hit.where(valid).sum(axis=1)/valid.sum(axis=1).replace(0,np.nan)*100
        out[f"{name}_pct"] = pct.where(cov>=0.8)
        out[f"{name}_coverage"] = cov
    out["coverage"] = closes.notna().sum(axis=1)/n_pool
    return out

NYSE_HOLIDAYS={"2025-01-01","2025-01-20","2025-02-17","2025-04-18","2025-05-26","2025-06-19","2025-07-04","2025-09-01","2025-11-27","2025-12-25",
"2026-01-01","2026-01-19","2026-02-16","2026-04-03","2026-05-25","2026-06-19","2026-07-03","2026-09-07","2026-11-26","2026-12-25",
"2027-01-01","2027-01-18","2027-02-15","2027-03-26","2027-05-31","2027-06-18","2027-07-05","2027-09-06","2027-11-25","2027-12-24"}
def _is_trading_day(d):
    return d.weekday()<5 and str(d) not in NYSE_HOLIDAYS
def last_completed_trading_day(now_et=None):
    """美东16:00收盘后当日算已完成；收盘前取上一交易日。"""
    from datetime import datetime, timedelta
    try:
        from zoneinfo import ZoneInfo
        now_et = now_et or datetime.now(ZoneInfo("America/New_York"))
    except Exception:
        now_et = now_et or datetime.now()
    d = now_et.date()
    if not (_is_trading_day(d) and now_et.hour>=16):
        d -= timedelta(days=1)
        while not _is_trading_day(d): d -= timedelta(days=1)
    return d
def freshness_check(latest_date, today=None, now_et=None):
    """全局新鲜度：NYSE交易日历+美东收盘为基准（V1.1.1）。"""
    ref = last_completed_trading_day(now_et) if today is None else today
    lag=None
    if latest_date:
        lag=0; d=latest_date
        from datetime import timedelta
        while d<ref:
            d+=timedelta(days=1)
            if _is_trading_day(d): lag+=1
    fresh = bool(lag is not None and lag==0)
    return {"reference_trading_day":str(ref),
            "latest_data_date":str(latest_date) if latest_date else None,
            "lag_trading_days":lag,"is_fresh":fresh,
            "stale_warning":None if fresh else f"⚠ 数据过期：最新 {latest_date}，最近已完成交易日 {ref}，滞后 {lag} 个交易日，不得当最新行情",
            "note":"NYSE节假日表+美东16:00收盘"}

def weinstein_stage(df):
    """温斯坦阶段：150日均线斜率+价格位置（与 M02 文档口径一致）。"""
    c = df["Close"]
    if len(c) < 170: return "unknown"
    sma150 = c.rolling(150).mean(); sma50 = c.rolling(50).mean()
    slope = sma150.iloc[-1]/sma150.iloc[-21]-1
    price, m150, m50 = c.iloc[-1], sma150.iloc[-1], sma50.iloc[-1]
    if price > m150 and slope > 0.002: return "stage2_uptrend"
    if price < m150 and slope < -0.002: return "stage4_downtrend"
    # 一/三阶段区分：看 6 个月前是否在二阶段（高位横盘=三，低位横盘=一）
    prior = c.iloc[-126] if len(c)>=126 else c.iloc[0]
    was_up = prior > sma150.iloc[-126] if len(c)>=126 else False
    if abs(slope) <= 0.005:
        return "stage3_top" if (was_up or price>=m150) else "stage1_base"
    return "stage1_base" if price<m150 else "stage3_top"

def stage_distribution(universe, asof_offset=0, asof_date=None):
    """统一数据日期：只用 asof_date（含）之前数据；默认全池共同最新日期（V1.1 P1-4）。"""
    if asof_date is None and universe:
        asof_date = min(df["date"].max() for df in universe.values())
    dist = {}
    for sym,df in universe.items():
        d = df[df["date"]<=asof_date] if asof_date is not None else df
        if asof_offset: d = d.iloc[:len(d)-asof_offset]
        st = weinstein_stage(d)
        dist.setdefault(st,[]).append(sym)
    return {k:{"count":len(v),"symbols":sorted(v)} for k,v in sorted(dist.items())}

def stage_migration_matrix(universe, offset=20):
    """逐股票阶段迁移矩阵：offset 交易日前阶段 → 当前阶段计数。"""
    def stages(off):
        asof = min(df["date"].max() for df in universe.values()) if universe else None
        out={}
        for sym,df in universe.items():
            d=df[df["date"]<=asof]
            if off: d=d.iloc[:len(d)-off]
            out[sym]=weinstein_stage(d)
        return out
    prev, now = stages(offset), stages(0)
    matrix={}
    for sym in now:
        matrix.setdefault(prev[sym],{}).setdefault(now[sym],0)
        matrix[prev[sym]][now[sym]]+=1
    dates=sorted({d for df in universe.values() for d in df["date"]})
    return {"offset_trading_days":offset,"matrix":matrix,
            "current_date":str(dates[-1].date()) if dates else None,
            "previous_date":str(dates[-1-offset].date()) if len(dates)>offset else None}

def divergence_scan(breadth, index_close, lookback=63):
    """指数创新高而广度不创新高（或反之）背离扫描。观察层描述，非信号。"""
    b = breadth["above_ma50_pct"].dropna(); idx = index_close.reindex(b.index).dropna()
    common = b.index.intersection(idx.index)
    if len(common) < lookback: return {"status":"insufficient_data","days":len(common)}
    b, idx = b.loc[common], idx.loc[common]
    return {"lookback_days":lookback,"window_start":str(common[-lookback].date()),
            "window_end":str(common[-1].date()),
            "index_at_high": bool(idx.iloc[-1] >= idx.iloc[-lookback:].max()*0.999),
            "breadth_at_high": bool(b.iloc[-1] >= b.iloc[-lookback:].max()*0.999),
            "index_change_pct": float(idx.iloc[-1]/idx.iloc[-lookback]-1)*100,
            "breadth_change_pts": float(b.iloc[-1]-b.iloc[-lookback]),
            "bearish_divergence": bool(idx.iloc[-1] >= idx.iloc[-lookback:].max()*0.999
                                       and b.iloc[-1] < b.iloc[-lookback:].max()-5)}

def signal_correlation(breadth):
    """M01 内部信号相关性矩阵（去冗余依据）：|r|>0.7 视为同源。"""
    cols = [c for c in ("above_ma20_pct","above_ma50_pct","above_ma200_pct","mcclellan","nh_pct") if c in breadth]
    sub = breadth[cols].dropna()
    pair_n={a:{b:int(breadth[[a,b]].dropna().shape[0]) for b in cols} for a in cols}
    corr = sub.corr() if len(sub)>=30 else pd.DataFrame(np.nan,index=cols,columns=cols)
    redundant = []
    for i,a in enumerate(cols):
        for b in cols[i+1:]:
            if abs(corr.loc[a,b]) > 0.7: redundant.append({"pair":[a,b],"r":round(float(corr.loc[a,b]),3)})
    return {"matrix":{a:{b:(None if pd.isna(corr.loc[a,b]) else round(float(corr.loc[a,b]),3)) for b in cols} for a in cols},
            "effective_samples":int(len(sub)),"pairwise_samples":pair_n,
            "min_samples_required":30,
            "window":{"start":str(sub.index[0].date()) if len(sub) else None,
                      "end":str(sub.index[-1].date()) if len(sub) else None},
            "high_correlation_pairs":redundant,
            "note":"高相关仅提示可能同源，不直接认定因子冗余；须结合增量信息检验"}

def flow_anomalies(flow_dir, top=10):
    """资金流异常：缺失不填零（跳过并计数）；统一到全池共同最新交易日；
    历史分位数+z-score 标准化异常（V1.1 P1-5）。"""
    if not os.path.isdir(flow_dir): return {"status":"flow_dir_missing","rows":[]}
    series, missing = {}, []
    for fn in sorted(os.listdir(flow_dir)):
        if not fn.endswith(".csv"): continue
        try:
            df = pd.read_csv(os.path.join(flow_dir,fn))
            df = df.rename(columns={df.columns[0]:"date"})
            df["date"] = pd.to_datetime(df["date"])
            amt = pd.to_numeric(df.get("成交额"),errors="coerce")
            net = pd.to_numeric(df.get("主动净流入"),errors="coerce")
            ratio = (net/amt.replace(0,np.nan)).where(amt.notna() & net.notna())
            s = pd.Series(ratio.values,index=df["date"])
            s = s[np.isfinite(s)].sort_index()
            s = s[~s.index.duplicated(keep="last")].dropna()
            if len(s): series[fn[:-4]] = s
            else: missing.append(fn[:-4])
        except Exception:
            missing.append(fn[:-4])
    if not series: return {"status":"no_valid_flow","unreadable":missing,"rows":[]}
    common_date = min(s.index.max() for s in series.values())
    rows=[]
    for sym,s in series.items():
        hist = s[s.index<=common_date]
        if common_date not in hist.index or len(hist)<20: continue
        cur = float(hist.loc[common_date]); h = hist[hist.index<common_date]  # 严格早于观察日
        pct = float((h<cur).mean()*100)
        sd=h.std(ddof=1)
        z = float((cur-h.mean())/sd) if sd>0 else None  # 零方差不人为赋z
        rows.append({"symbol":sym,"date":str(common_date.date()),"net_inflow_ratio":cur,
                     "history_percentile":round(pct,1),"z_score":round(z,2) if z is not None else None,
                     "history_days":int(len(h)),
                     "anomaly_state":("extreme" if (z is not None and abs(z)>=3) or pct>=99 or pct<=1
                                      else "elevated" if (z is not None and abs(z)>=2) else "normal")})
    rows.sort(key=lambda r:abs(r["z_score"] or 0),reverse=True)
    return {"common_date":str(common_date.date()),"top_anomalies":rows[:top],
            "unreadable":missing,"scanned":len(rows),
            "note":"缺失不填零；异常按历史 z-score 排序"}

def _clean(obj):
    """JSON 安全：NaN/Inf→None，numpy 类型转原生（P1-8）。"""
    if isinstance(obj,dict): return {k:_clean(v) for k,v in obj.items()}
    if isinstance(obj,(list,tuple)): return [_clean(v) for v in obj]
    if isinstance(obj,float) and (math.isnan(obj) or math.isinf(obj)): return None
    if isinstance(obj,(np.integer,)): return int(obj)
    if isinstance(obj,(np.floating,)): return None if np.isnan(obj) else float(obj)
    return obj

def build_report(kline_dir, flow_dir, out_dir, index_symbol="SPY"):
    universe, quality = load_universe(kline_dir)
    if not universe:
        report={"meta":{"algo_version":ALGO_VERSION,"status":STATUS,"vote_weight":VOTE_WEIGHT,
                        "generated_at_utc":datetime.now(timezone.utc).isoformat(),
                        "data_quality":quality,"error":"empty_universe"}}
        os.makedirs(out_dir,exist_ok=True)
        with open(os.path.join(out_dir,"m01-m02-report.json"),"w") as f:
            json.dump(_clean(report),f,ensure_ascii=False,indent=1,allow_nan=False)
        return report
    breadth = breadth_series(universe, pool_size=quality.get("pool_size"))
    stages_now = stage_distribution(universe)
    stages_prev = stage_distribution(universe, asof_offset=20)
    idx_close = universe[index_symbol].set_index("date")["Close"] if index_symbol in universe else pd.Series(dtype=float)
    report = {
        "meta":{"algo_version":ALGO_VERSION,"status":STATUS,"vote_weight":VOTE_WEIGHT,
                "generated_at_utc":datetime.now(timezone.utc).isoformat(),
                "source":{"kline_dir":kline_dir,"flow_dir":flow_dir,
                          "note":"仓库 data/kline + data/flow（Alpaca 管线落盘）；本地副本可能落后，以 latest_date 为准"},
                "data_quality":quality,
                "freshness":freshness_check(
                    pd.Timestamp(quality["latest_date"]).date() if quality.get("latest_date") else None)},
        "m01_breadth_latest":{k:(None if pd.isna(v) else round(float(v),3))
                              for k,v in breadth.iloc[-1].items()},
        "m01_breadth_date":str(breadth.index[-1].date()),
        "m02_stage_distribution":stages_now,
        "m02_stage_distribution_20d_ago":{k:v["count"] for k,v in stages_prev.items()},
        "m02_stage_migration":stage_migration_matrix(universe,20),
        "divergence":divergence_scan(breadth, idx_close),
        "signal_correlation":signal_correlation(breadth),
        "flow_mining":flow_anomalies(flow_dir),
    }
    os.makedirs(out_dir,exist_ok=True)
    with open(os.path.join(out_dir,"m01-m02-report.json"),"w") as f:
        json.dump(_clean(report),f,ensure_ascii=False,indent=1,default=str,allow_nan=False)
    _charts(breadth, stages_now, idx_close, out_dir,
            stale_warning=report["meta"]["freshness"].get("stale_warning"))
    _markdown(report, out_dir)
    return report

def _charts(breadth, stages, idx_close, out_dir, stale_warning=None):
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
    title=f"SQRC M01-M02 institutional report · {ALGO_VERSION} · observation, weight 0"
    if stale_warning: title += "\nSTALE DATA - not latest market data"
    fig.suptitle(title)
    plt.tight_layout(); plt.savefig(os.path.join(out_dir,"m01-m02-charts.png"),dpi=130); plt.close()

def _markdown(report, out_dir):
    m=report["meta"]; q=m["data_quality"]
    lines=[f"# SQRC M01–M02 数据挖掘与机构级分析报告","",
           f"- 算法版本：{m['algo_version']}；状态：{m['status']}；正式权重：{m['vote_weight']}",
           f"- 生成时间（UTC）：{m['generated_at_utc']}",
           f"- 数据来源：{m['source']['note']}",
           f"- 数据质量：文件 {q['files']}，载入 {q['loaded']}，跳过 {len(q['skipped'])}，"
           f"最新日期 {q.get('latest_date')}，过期标的 {len(q['stale'])} 个",
           f"- 缺失/跳过：{q['skipped'] or '无'}；过期：{q['stale'] or '无'}",
           f"- {m['freshness'].get('stale_warning') or '数据新鲜'}","",
           f"## M01 广度（{report['m01_breadth_date']}）",
           "```json",json.dumps(report["m01_breadth_latest"],ensure_ascii=False,indent=1),"```","",
           "## M02 温斯坦阶段分布"]
    for k,v in report["m02_stage_distribution"].items():
        lines.append(f"- {k}：{v['count']} 只（20 日前 {report['m02_stage_distribution_20d_ago'].get(k,0)}）")
    lines += ["","## 背离扫描","```json",json.dumps(report["divergence"],ensure_ascii=False,indent=1),"```",
              "","## 信号相关性去冗余",
              f"高相关对（|r|>0.7，仅提示可能同源）：{report['signal_correlation']['high_correlation_pairs'] or '无'}"
            f"；有效样本 {report['signal_correlation']['effective_samples']}，窗口 {report['signal_correlation']['window']}",
              "","## 资金流异常挖掘（最新一日）"]
    for r in report["flow_mining"].get("top_anomalies",[]):
        lines.append(f"- {r['symbol']} {r['date']} 主动净流入比 {r['net_inflow_ratio']:+.2%}")
    lines += ["","图表：m01-m02-charts.png；明细：m01-m02-report.json。观察层，不构成交易指令。"]
    with open(os.path.join(out_dir,"m01-m02-report.md"),"w") as f: f.write("\n".join(lines))


def automation_entry(kline_dir="data/kline", flow_dir="data/flow",
                     out_dir="reports/m01-m02"):
    """接入现有自动化报告流程的入口（P1-9）：供现有每日报告脚本/Actions 调用，
    不新建独立调度。返回报告 dict，产物落 out_dir。"""
    return build_report(kline_dir, flow_dir, out_dir)

if __name__ == "__main__":
    import sys
    r = automation_entry(*(sys.argv[1:4] or []))
    print(json.dumps(_clean({"meta":r["meta"],
        "breadth_date":r.get("m01_breadth_date")}),ensure_ascii=False))
