"""示例 6：机构式多因子模型，S&P 500 股票池。

运行：
    export SEC_USER_AGENT="你的名字 你的邮箱"   # 可选；不设置则只用价格类因子（动量、低风险）
    python examples/06_institutional_model.py

输出：
  1. 每个指标和每类因子的月度 IC（t 值 > 2 才算有统计意义）
  2. 每类因子的五分位分组收益（行业内分组），看多空收益和单调性
  3. 组合表现：五类等权 / 前进式 IC 加权 / 加波动率目标，对比等权基准和 SPY
     分全期、2019 年前、2019 年后
  4. 分年度收益、年换手率、平均持股数
  5. 最新持仓

重要提醒：股票池是今天的 S&P 500 成分股，不含被剔除和退市的公司，回测结果会偏高。
"""
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant_lab import fama_french, pro_model as pm, sec_edgar  # noqa: E402

pd.set_option("display.float_format", lambda x: f"{x:,.4f}")
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 20)

START = "2012-01-01"
SPLIT = "2019-01-01"
t0 = time.time()

# ---------- 数据 ----------
uni = pm.load_universe()
print(f"股票池：{len(uni)} 只（S&P 500 当前成分股），{uni['sector'].nunique()} 个行业")
px = pm.download_prices(uni["yf"].tolist() + ["SPY"], START)
spy_open = px["Open"].pop("SPY") if "SPY" in px["Open"] else None
spy_close = px["Close"].pop("SPY")
for k in ("Volume", "RawClose", "Dividends", "High", "Low"):
    if k in px:
        px[k] = px[k].drop(columns=["SPY"], errors="ignore")
got = px["Close"].notna().any()
print(f"拿到价格：{int(got.sum())} 只，{px['Close'].index[0].date()} ~ {px['Close'].index[-1].date()}"
      f"（用时 {time.time() - t0:.0f} 秒）")

sectors = uni.set_index("yf")["sector"]

annual = {}
if os.environ.get("SEC_USER_AGENT"):
    t1 = time.time()
    for _, row in uni.iterrows():
        try:
            facts = sec_edgar.fetch_company_facts_by_cik(int(row["cik"]))
            annual[row["yf"]] = sec_edgar.annual_fundamentals(facts)
        except Exception as e:
            print(f"  {row['ticker']} 财报失败: {str(e)[:60]}")
    print(f"拿到财报：{len(annual)} 家（用时 {time.time() - t1:.0f} 秒）")
else:
    print("没有设置 SEC_USER_AGENT：跳过价值、质量、成长三类因子，只用动量和低风险")

# ---------- 模型 ----------
variants = {
    "五类等权": pm.ProConfig(),
    "不含资金流(对照)": pm.ProConfig(composite_weights={k: 1.0 for k in pm.COMPOSITES if k != "MONEYFLOW"}),
    "前进式IC加权": pm.ProConfig(walk_forward=True),
    "等权+波动目标15%": pm.ProConfig(vol_target=0.15),
}
results = {k: pm.run(px, spy_close, sectors, annual, cfg) for k, cfg in variants.items()}
base = results["五类等权"]
bench = pm.equal_weight_benchmark(px["Open"][base.targets.columns], base.eligible)
spy_ret = (spy_open.shift(-1) / spy_open - 1) if spy_open is not None else spy_close.pct_change()
spy_ret = spy_ret.reindex(bench.index)

# ---------- 1. IC ----------
print("\n" + "=" * 20 + " 1. 月度 IC（下个月收益，行业中性前的原始指标）" + "=" * 20)
print(pm.ic_summary({k: v for k, v in base.raw.items()}, base.fwd))
print("\n" + "=" * 20 + " 1b. 月度 IC（每类综合因子，行业中性后）" + "=" * 20)
print(pm.ic_summary(base.composites, base.fwd))

# ---------- 2. 五分位 ----------
print("\n" + "=" * 20 + " 2. 五分位分组（行业内分组，每月等权）" + "=" * 20)
qs = {k: pm.quintile_summary(pm.quintile_returns(v, base.fwd, sectors)) for k, v in base.composites.items()}
qs["总分ALPHA"] = pm.quintile_summary(pm.quintile_returns(base.alpha, base.fwd, sectors))
print(pd.DataFrame(qs).T)

# ---------- 3. 组合表现 ----------
series = {k: r.returns for k, r in results.items()}
series["等权基准"] = bench
series["SPY"] = spy_ret
for label, sl in {"全期": slice(None, None), "2019年前": slice(None, SPLIT), "2019年后": slice(SPLIT, None)}.items():
    print("\n" + "=" * 20 + f" 3. 组合表现：{label}（超额、IR 相对等权基准）" + "=" * 20)
    tab = {k: pm.performance(v.loc[sl].dropna(), bench.loc[sl] if k != "等权基准" else None) for k, v in series.items()}
    print(pd.DataFrame(tab))

# ---------- 4. 分年度 / 换手 ----------
print("\n" + "=" * 20 + " 4. 分年度收益 " + "=" * 20)
print(pm.yearly({k: v.dropna() for k, v in series.items()}))
print("\n年化单边换手率：", {k: round(float(r.turnover.mean() * 12), 2) for k, r in results.items()})
print("平均持股数：", {k: round(float((r.targets > 0).sum(axis=1)[lambda s: s > 0].mean()), 1)
                    for k, r in results.items()})
wf = pd.DataFrame(results["前进式IC加权"].weights_used)
if isinstance(wf, pd.DataFrame) and not wf.empty:
    print("\n前进式 IC 加权：各类因子权重（每年年底）")
    print(wf.resample("YE").last())

# ---------- 4b. Fama-French 归因 ----------
try:
    ffac = fama_french.load_all()
    print("\n" + "=" * 20 + f" 4b. Fama-French 五因子 + 动量归因（月度，至 {ffac.index[-1].date()}）" + "=" * 20)
    print("alpha = 扣掉市场、规模、价值、盈利、投资、动量这些常见风格后，剩下的超额收益")
    reg = {k: fama_french.regress(v.dropna(), ffac)["系数"] for k, v in series.items() if k != "SPY"}
    tvals = {k: fama_french.regress(v.dropna(), ffac)["t值"] for k, v in series.items() if k != "SPY"}
    ff_coef, ff_t = pd.DataFrame(reg), pd.DataFrame(tvals)
    print("系数：")
    print(pd.DataFrame(reg))
    print("t 值（|t| > 2 才算显著）：")
    print(pd.DataFrame(tvals).drop(index=["R²", "月数", "天数"], errors="ignore"))
except Exception as e:
    ff_coef = ff_t = None
    print(f"\nFama-French 数据获取失败，跳过归因: {e}")

# ---------- 5. 最新持仓 ----------
d = base.targets.index[-1]
w = base.targets.loc[d]
w = w[w > 0].sort_values(ascending=False)
latest = pd.DataFrame({"权重": w, "行业": sectors.reindex(w.index),
                       **{k: v.loc[d].reindex(w.index) for k, v in base.composites.items()},
                       "总分": base.alpha.loc[d].reindex(w.index)})
print("\n" + "=" * 20 + f" 5. 最新持仓 {d.date()}（五类等权，共 {len(w)} 只，前 25 只）" + "=" * 20)
print(latest.head(25).to_string())
print("\n行业权重：")
print(latest.groupby("行业")["权重"].sum().sort_values(ascending=False).to_string())
print(f"\n总用时 {time.time() - t0:.0f} 秒")

# ---------- 6. 导出结果数据（给结果页面用） ----------
out = Path(os.environ.get("RESULT_DIR", "pro_model"))
out.mkdir(parents=True, exist_ok=True)
names = list(series)
daily = pd.DataFrame({k: v for k, v in series.items()}).dropna(how="all")
daily = daily.loc[daily[names[0]].first_valid_index():].fillna(0.0)
monthly = (1 + daily).resample("ME").prod() - 1
equity = (1 + monthly).cumprod()
equity.index = equity.index.strftime("%Y-%m")
equity.round(4).rename_axis("月份").to_csv(out / "净值_月度.csv")
pm.yearly({k: v.dropna() for k, v in series.items()}).round(4).rename_axis("年份").to_csv(out / "年度收益.csv")
perf_rows = []
for label, sl in {"全期": slice(None, None), "2019年前": slice(None, SPLIT), "2019年后": slice(SPLIT, None)}.items():
    for k, v in series.items():
        p_ = pm.performance(v.loc[sl].dropna(), bench.loc[sl] if k != "等权基准" else None)
        perf_rows.append({"区间": label, "组合": k, **p_.round(4).to_dict()})
pd.DataFrame(perf_rows).to_csv(out / "绩效.csv", index=False)
ic_tab = pd.concat([pm.ic_summary(base.raw, base.fwd).assign(层级="原始指标"),
                    pm.ic_summary(base.composites, base.fwd).assign(层级="综合因子")])
ic_tab.round(4).rename_axis("因子").to_csv(out / "因子IC.csv")
pd.DataFrame(qs).T.round(4).rename_axis("因子").to_csv(out / "五分位.csv")
if ff_coef is not None:
    pd.concat({"系数": ff_coef, "t值": ff_t}, axis=0).round(4).rename_axis(["项目", "因子"]).to_csv(out / "FF归因.csv")
latest.round(4).rename_axis("代码").to_csv(out / "最新持仓.csv")
latest.groupby("行业")["权重"].sum().sort_values(ascending=False).round(4).to_csv(out / "行业权重.csv")
meta = {
    "运行时间UTC": pd.Timestamp.utcnow().strftime("%Y-%m-%d %H:%M"),
    "股票池": "S&P 500 当前成分股",
    "股票数": int(got.sum()),
    "价格区间": [str(px["Close"].index[0].date()), str(px["Close"].index[-1].date())],
    "回测起点": str(daily.index[0].date()),
    "最新调仓日": str(d.date()),
    "持股数": int(len(w)),
    "使用财报": bool(annual),
    "因子类别": list(base.composites),
    "年化换手": {k: round(float(r.turnover.mean() * 12), 2) for k, r in results.items()},
    "说明": "股票池为今天的成分股，存在幸存者偏差；仅供学习，不构成投资建议",
}
(out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"\n结果数据已导出到 {out}/：" + "、".join(sorted(p.name for p in out.iterdir())))
