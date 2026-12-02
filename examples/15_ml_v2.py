"""自己的 ML 模型 v2：只用免费数据，比 v1 多三类信息 + 更长历史。

新增特征
  行业动量      所在行业（等权）近 6 个月（去掉最近 1 个月）涨幅；个股相对行业的强弱
  市场状态      VIX、10 年−2 年利差、高收益债利差、SPY 近 12 个月涨幅、SPY 距一年高点（同一天所有股票相同，
               让树模型学会“什么市况下哪类因子更有效”）
  FINRA 卖空    场外卖空占比 60 日均值（2021 年起才有，之前为空，LightGBM 能处理缺失）
历史：2005 年起下载（多 5 年训练样本）
同一脚本里训练 v1（原特征）和 v2（原特征 + 新特征），用完全相同的前进式规则比较，避免“换了时间段才变好”。
注意：当前成分股名单有幸存者偏差；不构成投资建议。
"""
from __future__ import annotations

import importlib
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "examples"))
from quant_lab import candidate_factors as cf  # noqa: E402
from quant_lab import pro_model as pm  # noqa: E402
from quant_lab.data import load_fred  # noqa: E402

START, SPLIT, FIRST_TEST_YEAR = "2005-01-01", "2021-01-01", 2012
PARAMS = dict(objective="regression", learning_rate=0.03, num_leaves=31, min_data_in_leaf=300,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1)
ROUNDS, SEEDS = 300, (7, 11, 23)  # 3 个随机种子平均，减少偶然性


def tt(s):
    s = s.dropna()
    return s.mean() / s.std(ddof=1) * np.sqrt(len(s))


def build(extra_tickers=(), member_mask=None):
    """下载数据、算特征，返回特征表等（供 v2 和 18_honest_eval 共用）。
    extra_tickers：额外下载的历史成分股（行业记为"未知"）；member_mask(rebal, cols)：当时是否在指数里。"""
    import yfinance as yf

    uni = pm.load_universe()
    sectors = uni.set_index("yf")["sector"]
    extra = [t for t in dict.fromkeys(extra_tickers) if t not in set(uni["yf"])]
    if extra:
        sectors = pd.concat([sectors, pd.Series("未知", index=extra)])
    px = pm.download_prices(uni["yf"].tolist() + extra + ["SPY"], START)
    spy = px["Close"].pop("SPY")
    for k in ("Open", "Volume", "RawClose", "Dividends", "High", "Low"):
        if k in px:
            px[k] = px[k].drop(columns=["SPY"], errors="ignore")
    for k in list(px):  # 下载偶尔重复列，先去重
        px[k] = px[k].loc[:, ~px[k].columns.duplicated()]
    sectors = sectors[~sectors.index.duplicated()]
    cols = list(dict.fromkeys(c for c in px["Close"].columns if c in sectors.index))
    close, open_px, vol = px["Close"][cols], px["Open"][cols], px["Volume"][cols]
    raw_close, high, low = px["RawClose"][cols], px["High"][cols], px["Low"][cols]
    sec = sectors.reindex(cols)

    base = {}
    base.update(pm.price_factors(close, spy, vol, raw_close, px["Dividends"].reindex(columns=cols) if "Dividends" in px else None))
    base.update(pm.money_flow_factors(close, vol, high, low, raw_close))
    base.update(cf.ta_factors(close))
    base.update(cf.ma_factors(close, vol))

    # ---- 新特征 ----
    new = {}
    mom = close.shift(21) / close.shift(126) - 1
    sec_mom = mom.T.groupby(sec).transform("mean").T
    new["行业动量6-1"] = sec_mom
    new["相对行业动量"] = mom - sec_mom
    dp = importlib.import_module("10_darkpool_test")
    fin2yf = {t.replace("-", "."): t for t in cols}
    days = list(pd.bdate_range("2021-01-01", pd.Timestamp.today().normalize()))
    with ThreadPoolExecutor(16) as ex:
        parts = [p for p in ex.map(lambda d: dp.fetch(d, set(fin2yf)), days) if p is not None]
    if parts:
        raw = pd.concat(parts)
        raw["Symbol"] = raw["Symbol"].map(fin2yf)
        sr = (raw.pivot_table(index="Date", columns="Symbol", values="Short", aggfunc="sum")
              / raw.pivot_table(index="Date", columns="Symbol", values="Total", aggfunc="sum").replace(0, np.nan))
        new["场外卖空占比60"] = sr.reindex(index=close.index, columns=cols).rolling(60, min_periods=40).mean()

    macro = pd.DataFrame(index=close.index)
    try:
        vix = yf.download("^VIX", start=START, progress=False, auto_adjust=False)["Close"]
        macro["VIX"] = (vix.iloc[:, 0] if isinstance(vix, pd.DataFrame) else vix).reindex(close.index).ffill()
    except Exception as e:  # noqa: BLE001
        print(f"VIX 下载失败：{e}")
    for sid, name in (("T10Y2Y", "利差10年-2年"), ("BAMLH0A0HYM2", "高收益债利差")):
        try:
            macro[name] = load_fred(sid, START).reindex(close.index).ffill()
        except Exception as e:  # noqa: BLE001
            print(f"{sid} 下载失败：{e}")
    macro["SPY12月"] = spy / spy.shift(252) - 1
    macro["SPY距高点"] = spy / spy.rolling(252).max() - 1

    last_day = close.index.to_series().groupby(close.index.to_period("M")).max()
    rebal = pd.DatetimeIndex(last_day.values)
    rebal = rebal[rebal >= close.index[0] + pd.Timedelta(days=380)]
    elig = pm.eligible_mask(raw_close, vol, rebal, pm.ProConfig())
    if member_mask is not None:
        elig = elig & member_mask(rebal, cols)
    fwd = pm.period_returns(open_px, rebal)

    def zpanel(d):
        return {k: pm.sector_neutral_z(pm.winsorize(v.reindex(rebal).where(elig)), sec) for k, v in d.items()}

    Zb, Zn = zpanel(base), zpanel(new)
    X = pd.concat({k: z.stack(future_stack=True) for k, z in {**Zb, **Zn}.items()}, axis=1)
    M = macro.reindex(rebal)
    for c in M.columns:  # 市场状态：同一天所有股票同值
        X[c] = X.index.get_level_values(0).map(M[c])
    y = fwd.where(elig).rank(axis=1, pct=True).stack(future_stack=True).rename("y")
    X = X[~X.index.duplicated()]
    y = y[~y.index.duplicated()]
    X.index = X.index.set_names(["date", "ticker"])
    y.index = y.index.set_names(["date", "ticker"])
    data = X.copy()
    data["y"] = y.reindex(X.index).to_numpy()
    data = data[data[list(Zb)].notna().sum(axis=1) >= len(Zb) // 2]
    return locals()


def main():
    import lightgbm as lgb

    B = build()
    data, Zb, Zn, M, cols, sec, rebal, fwd, elig = (B[k] for k in ("data", "Zb", "Zn", "M", "cols", "sec", "rebal", "fwd", "elig"))
    base, raw_close, vol, open_px, px, spy, sectors, close = (B[k] for k in ("base", "raw_close", "vol", "open_px", "px", "spy", "sectors", "close"))
    dates = data.index.get_level_values(0)
    feat_sets = {"v1（原特征）": list(Zb), "v2（+行业/市场状态/卖空）": list(Zb) + list(Zn) + list(M.columns)}

    results, imps = {}, {}
    for name, feats in feat_sets.items():
        preds, imp = [], []
        for year in range(FIRST_TEST_YEAR, rebal[-1].year + 1):
            cutoff = pd.Timestamp(f"{year}-01-01") - pd.offsets.MonthEnd(1)
            train = data[(dates < cutoff) & data["y"].notna()]
            test = data[dates.year == year]
            if len(train) < 20000 or test.empty:
                continue
            p = np.zeros(len(test))
            g = pd.Series(0.0, index=feats)
            for s in SEEDS:
                m = lgb.train({**PARAMS, "seed": s}, lgb.Dataset(train[feats], train["y"]), num_boost_round=ROUNDS)
                p += m.predict(test[feats]) / len(SEEDS)
                g += pd.Series(m.feature_importance("gain"), index=feats)
            preds.append(pd.Series(p, index=test.index))
            imp.append(g)
        P = pd.concat(preds).unstack()
        results[name] = pm.sector_neutral_z(P.reindex(columns=cols), sec)
        imps[name] = pd.concat(imp, axis=1).mean(axis=1)
        print(f"  {name} 训练完成", flush=True)

    print(f"\nML v1 vs v2：{len(cols)} 只 S&P 500 成分股，数据 {close.index[0].date()} ~ {close.index[-1].date()}，测试期 {FIRST_TEST_YEAR} 起")
    print("\n一、预测能力（月度 IC）")
    for name, a in results.items():
        ic = pm.monthly_ic(a, fwd)
        for label, s in {"全部": ic, "2021 前": ic[ic.index < SPLIT], "2021 起": ic[ic.index >= SPLIT]}.items():
            print(f"  {name:<22} {label:<8} 月数 {len(s):3d}  IC {s.mean():+.4f}  t = {tt(s):5.2f}  IC>0 {(s > 0).mean()*100:3.0f}%")

    cfg = pm.ProConfig()
    vola = (-base["低波动"]).reindex(rebal)
    costs = pm.cost_bps_table(raw_close, vol, rebal)
    series = {}
    for name, a in results.items():
        series[name] = pm.simulate(open_px, pm.target_weights(a.reindex(rebal), elig, vola, sec, cfg), costs, None)[0]
    old = pm.run(px, spy, sectors, None, cfg)
    bench = pm.equal_weight_benchmark(px["Open"][old.targets.columns], old.eligible)
    series.update({"旧因子模型": old.returns, "等权基准": bench, "SPY": spy.pct_change()})
    start = pd.Timestamp(f"{FIRST_TEST_YEAR}-01-01")
    for label, sl in {f"{FIRST_TEST_YEAR} 起全部": slice(start, None), f"{FIRST_TEST_YEAR}–2020": slice(start, SPLIT), "2021 起（验证期）": slice(SPLIT, None)}.items():
        tab = {k: pm.performance(v.loc[sl].dropna(), bench.loc[sl] if k != "等权基准" else None) for k, v in series.items()}
        print(f"\n===== 二、组合表现：{label} =====")
        print(pd.DataFrame(tab).loc[["年化收益", "超额年化", "信息比率IR", "夏普", "年化波动", "最大回撤", "beta"]].to_string(float_format=lambda x: f"{x:,.4f}"))

    imp = imps[list(imps)[-1]]
    imp = (imp / imp.sum()).sort_values(ascending=False)
    print("\n三、v2 特征重要性前 15")
    for k, v in imp.head(15).items():
        print(f"  {k:<14} {v*100:5.1f}%")
    a = results[list(results)[-1]]
    latest = a.dropna(how="all").iloc[-1].dropna()
    pct = latest.rank(pct=True)
    print(f"\n四、v2 最新一期（{a.dropna(how='all').index[-1].date()}）分数最高 15 只：" + ", ".join(latest.sort_values(ascending=False).head(15).index))
    print("  七大科技股百分位：" + "，".join(f"{t} {pct.get(t, np.nan)*100:.0f}" for t in ["AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA"]))
    a.to_csv(ROOT / "backtests" / "results" / "ml_v2_scores.csv", encoding="utf-8-sig")
    print("\n说明：v1、v2 用同样的前进式规则和时间段；只有 2021 起的验证期才算真实成绩。成分股为当前名单，有幸存者偏差。不构成投资建议。")


if __name__ == "__main__":
    main()
