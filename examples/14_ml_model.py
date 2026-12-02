"""我们自己的机器学习模型 v1：LightGBM 前进式训练（每年重训一次，永不偷看未来）。

特征：现有因子 + TA/MA 候选因子（行业中性 z 值，每月末）
目标：下个月收益在全市场中的排名（0–1）
训练：对每个测试年份 Y，只用 Y 之前的数据训练（并空出最后 1 个月，防止标签重叠），预测 Y 全年每个月
组合：预测分数 → 行业中性 → 与旧模型相同的选股、权重、交易成本规则
比较：旧模型（等权因子）、等权基准、SPY；重点看 2021 年起（验证期）
注意：当前成分股名单有幸存者偏差；不构成投资建议。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quant_lab import candidate_factors as cf  # noqa: E402
from quant_lab import pro_model as pm  # noqa: E402

START, SPLIT = "2010-01-01", "2021-01-01"
FIRST_TEST_YEAR = 2015
PARAMS = dict(objective="regression", learning_rate=0.03, num_leaves=31, min_data_in_leaf=300,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, seed=7)
ROUNDS = 300


def main():
    import lightgbm as lgb

    uni = pm.load_universe()
    sectors = uni.set_index("yf")["sector"]
    px = pm.download_prices(uni["yf"].tolist() + ["SPY"], START)
    spy = px["Close"].pop("SPY")
    for k in ("Open", "Volume", "RawClose", "Dividends", "High", "Low"):
        if k in px:
            px[k] = px[k].drop(columns=["SPY"], errors="ignore")
    cols = [c for c in px["Close"].columns if c in sectors.index]
    close, open_px, vol = px["Close"][cols], px["Open"][cols], px["Volume"][cols]
    raw_close, high, low = px["RawClose"][cols], px["High"][cols], px["Low"][cols]
    sec = sectors.reindex(cols)

    f = {}
    f.update(pm.price_factors(close, spy, vol, raw_close, px["Dividends"].reindex(columns=cols) if "Dividends" in px else None))
    f.update(pm.money_flow_factors(close, vol, high, low, raw_close))
    f.update(cf.ta_factors(close))
    f.update(cf.ma_factors(close, vol))

    last_day = close.index.to_series().groupby(close.index.to_period("M")).max()
    rebal = pd.DatetimeIndex(last_day.values)
    rebal = rebal[rebal >= close.index[0] + pd.Timedelta(days=380)]
    elig = pm.eligible_mask(raw_close, vol, rebal, pm.ProConfig())
    fwd = pm.period_returns(open_px, rebal)

    Z = {k: pm.sector_neutral_z(pm.winsorize(v.reindex(rebal).where(elig)), sec) for k, v in f.items()}
    X = pd.concat({k: z.stack(future_stack=True) for k, z in Z.items()}, axis=1)
    y = fwd.where(elig).rank(axis=1, pct=True).stack(future_stack=True).rename("y")
    data = X.join(y, how="left")
    data = data[data[list(Z)].notna().sum(axis=1) >= len(Z) // 2]
    feats = list(Z)
    dates = data.index.get_level_values(0)

    preds, imps = [], []
    for year in range(FIRST_TEST_YEAR, rebal[-1].year + 1):
        test_mask = dates.year == year
        cutoff = pd.Timestamp(f"{year}-01-01") - pd.offsets.MonthEnd(1)  # 空出最后 1 个月
        train = data[(dates < cutoff) & data["y"].notna()]
        test = data[test_mask]
        if len(train) < 20000 or test.empty:
            continue
        m = lgb.train(PARAMS, lgb.Dataset(train[feats], train["y"]), num_boost_round=ROUNDS)
        preds.append(pd.Series(m.predict(test[feats]), index=test.index))
        imps.append(pd.Series(m.feature_importance("gain"), index=feats, name=year))
        print(f"  {year}: 训练样本 {len(train):,}，预测 {test_mask.sum():,}", flush=True)
    P = pd.concat(preds).unstack()
    alpha = pm.sector_neutral_z(P.reindex(columns=cols), sec)

    ic = pm.monthly_ic(alpha, fwd)
    tt = lambda s: s.mean() / s.std(ddof=1) * np.sqrt(len(s))  # noqa: E731
    print("\n一、预测能力（月度 IC：预测排名与下月收益排名的相关）")
    for label, s in {"全部测试期": ic, "2021 前": ic[ic.index < SPLIT], "2021 起（验证期）": ic[ic.index >= SPLIT]}.items():
        print(f"  {label:<14} 月数 {len(s):3d}  平均 IC {s.mean():+.4f}  t = {tt(s):.2f}  IC>0 比例 {(s > 0).mean()*100:.0f}%")

    cfg = pm.ProConfig()
    vola = (-f["低波动"]).reindex(rebal)
    targets = pm.target_weights(alpha.reindex(rebal), elig, vola, sec, cfg)
    costs = pm.cost_bps_table(raw_close, vol, rebal)
    ml_ret, turnover, _ = pm.simulate(open_px, targets, costs, None)
    old = pm.run(px, spy, sectors, None, cfg)
    bench = pm.equal_weight_benchmark(px["Open"][old.targets.columns], old.eligible)
    start = alpha.dropna(how="all").index[0]
    series = {"ML 模型": ml_ret, "旧模型": old.returns, "等权基准": bench, "SPY": spy.pct_change()}
    for label, sl in {"测试期全部": slice(start, None), f"{start.year}–2020": slice(start, SPLIT), "2021 起（验证期）": slice(SPLIT, None)}.items():
        tab = {k: pm.performance(v.loc[sl].dropna(), bench.loc[sl] if k != "等权基准" else None) for k, v in series.items()}
        print(f"\n===== 二、组合表现：{label} =====")
        print(pd.DataFrame(tab).to_string(float_format=lambda x: f"{x:,.4f}"))

    imp = pd.concat(imps, axis=1).mean(axis=1)
    imp = (imp / imp.sum()).sort_values(ascending=False)
    print("\n三、特征重要性（各年平均，占比）")
    for k, v in imp.head(15).items():
        print(f"  {k:<14} {v*100:5.1f}%")
    latest = alpha.dropna(how="all").iloc[-1].dropna().sort_values(ascending=False)
    print(f"\n四、最新一期（{alpha.dropna(how='all').index[-1].date()}）ML 分数最高 15 只：" + ", ".join(latest.head(15).index))
    mag7 = ["AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA"]
    pct = latest.rank(pct=True)
    print("  七大科技股的 ML 分数百分位：" + "，".join(f"{t} {pct.get(t, np.nan)*100:.0f}" for t in mag7))
    out = ROOT / "backtests" / "results"
    imp.to_csv(out / "ml_feature_importance.csv", encoding="utf-8-sig")
    ic.to_csv(out / "ml_monthly_ic.csv", encoding="utf-8-sig")
    print("\n说明：每年只用之前的数据重训；验证期（2021 起）的成绩才是真实水平。成分股为当前名单，有幸存者偏差。不构成投资建议。")


if __name__ == "__main__":
    main()
