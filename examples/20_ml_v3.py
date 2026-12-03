"""ML v3（M2）：按专业做法重建训练流程，并用 M1 的严格标准评估。

和 v2 的区别
  目标      残差收益：未来收益扣掉 beta × SPY、行业平均，再对规模（60 日平均成交额的对数）做横截面回归取残差，然后排名
  股票池    历史成分股（去幸存者偏差）
  特征      v2 的个股特征 + 财报因子（SEC 点时，有 SEC_USER_AGENT 时才加）；市场状态变量不再直接当特征（容易拟合历史转折）
  训练      每季度重训；训练集截止在测试季度开始前 3 个月（间隔防泄露）；训练集最后 12 个月做验证集，提前停止
  模型      Ridge、LightGBM 回归、LightGBM 排序（lambdarank）、小型神经网络（MLP），四个按月横截面排名平均
  中性化    行业中性 z 分数后，再对 beta、规模暴露做横截面回归取残差
  过关      验证期（2021 起）IC 的 t ≥ 3；多空组合 IR ≥ 0.5；扣交易成本（每边 10 bp × 换手）后多空仍为正
不构成投资建议。
"""
from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "examples"))
from quant_lab import pro_model as pm  # noqa: E402

v2 = importlib.import_module("15_ml_v2")
he = importlib.import_module("18_honest_eval")
ff = importlib.import_module("19_fundamental_factors")

GAP_MONTHS, VALID_MONTHS, COST_BP = 3, 12, 10
LGB_BASE = dict(learning_rate=0.03, num_leaves=31, min_data_in_leaf=300, feature_fraction=0.8,
                bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, seed=7)


def xs_resid(y: pd.DataFrame, exposures: list[pd.DataFrame]) -> pd.DataFrame:
    """逐月横截面回归 y ~ 1 + exposures，返回残差。"""
    out = pd.DataFrame(np.nan, index=y.index, columns=y.columns)
    for d in y.index:
        cols = [e.loc[d] if d in e.index else pd.Series(np.nan, index=y.columns) for e in exposures]
        X = pd.concat(cols, axis=1)
        v = y.loc[d]
        ok = v.notna() & X.notna().all(axis=1)
        if ok.sum() < 30:
            continue
        A = np.column_stack([np.ones(ok.sum()), X[ok].to_numpy()])
        beta, *_ = np.linalg.lstsq(A, v[ok].to_numpy(), rcond=None)
        out.loc[d, ok[ok].index] = v[ok].to_numpy() - A @ beta
    return out


def stock_beta(B) -> pd.DataFrame:
    close, spy, rebal = B["close"], B["spy"], B["rebal"]
    r = close.pct_change(fill_method=None)
    m = spy.reindex(close.index).pct_change(fill_method=None)
    b = r.rolling(252, min_periods=150).cov(m).div(m.rolling(252, min_periods=150).var(), axis=0)
    return b.reindex(rebal).clip(-1, 3)


def log_size(B) -> pd.DataFrame:
    dv = (B["raw_close"] * B["vol"]).rolling(60, min_periods=40).mean()
    return np.log(dv.where(dv > 0)).reindex(B["rebal"])


def fit_predict(tr, va, te, feats, target):
    import lightgbm as lgb
    from sklearn.linear_model import Ridge
    from sklearn.neural_network import MLPRegressor

    Xtr, Xva, Xte = (x[feats].fillna(0.0).to_numpy() for x in (tr, va, te))
    ytr, yva = tr[target].to_numpy(), va[target].to_numpy()
    preds = {}
    preds["Ridge"] = Ridge(alpha=10.0).fit(Xtr, ytr).predict(Xte)

    dtr = lgb.Dataset(tr[feats], ytr)
    dva = lgb.Dataset(va[feats], yva, reference=dtr)
    m = lgb.train({**LGB_BASE, "objective": "regression", "metric": "l2"}, dtr, 1000, valid_sets=[dva],
                  callbacks=[lgb.early_stopping(50, verbose=False)])
    preds["LGB回归"] = m.predict(te[feats], num_iteration=m.best_iteration)

    def grouped(x):
        x = x.sort_index(level=0)
        lab = x.groupby(level=0)[target].transform(lambda s: pd.qcut(s.rank(method="first"), 5, labels=False)).astype(int)
        return x, lab, x.groupby(level=0).size().to_numpy()
    trs, ltr, gtr = grouped(tr)
    vas, lva, gva = grouped(va)
    rtr = lgb.Dataset(trs[feats], ltr, group=gtr)
    rva = lgb.Dataset(vas[feats], lva, group=gva, reference=rtr)
    mr = lgb.train({**LGB_BASE, "objective": "lambdarank", "metric": "ndcg", "eval_at": [50], "min_data_in_leaf": 100},
                   rtr, 1000, valid_sets=[rva], callbacks=[lgb.early_stopping(50, verbose=False)])
    preds["LGB排序"] = mr.predict(te[feats], num_iteration=mr.best_iteration)

    rng = np.random.default_rng(7)
    idx = rng.choice(len(Xtr), size=min(60000, len(Xtr)), replace=False)
    mlp = MLPRegressor(hidden_layer_sizes=(32, 16), alpha=1e-3, learning_rate_init=1e-3, max_iter=60,
                       early_stopping=True, validation_fraction=0.15, n_iter_no_change=5, random_state=7)
    preds["MLP"] = mlp.fit(Xtr[idx], ytr[idx]).predict(Xte)
    return {k: pd.Series(v, index=te.index) for k, v in preds.items()}


def turnover_cost(score, el, q=0.2):
    """多空组合每月换手 × 每边 COST_BP。"""
    prev_hi = prev_lo = None
    cost = {}
    for d in score.index:
        s = score.loc[d].where(el.loc[d]).dropna()
        if len(s) < 50:
            continue
        hi, lo = set(s.index[s >= s.quantile(1 - q)]), set(s.index[s <= s.quantile(q)])
        if prev_hi is not None:
            t = (1 - len(hi & prev_hi) / max(1, len(hi))) + (1 - len(lo & prev_lo) / max(1, len(lo)))
            cost[d] = t * 2 * COST_BP / 1e4  # 买卖两边
        prev_hi, prev_lo = hi, lo
    return pd.Series(cost)


def main():
    members = he.load_members()
    extra, mask = (), None
    if members is not None:
        since = members[members.index >= v2.START]
        extra = sorted(set().union(*since["set"]))
        mask = he.make_mask(members)
    B = v2.build(extra_tickers=extra, member_mask=mask)
    data, Zb, Zn, rebal, fwd, elig, cols, sec = (B[k] for k in ("data", "Zb", "Zn", "rebal", "fwd", "elig", "cols", "sec"))
    el = elig.reindex(rebal).fillna(False)
    feats = list(Zb) + [k for k in Zn]

    fund_names = []
    if os.getenv("SEC_USER_AGENT"):
        try:
            _, panels = ff.fundamental_panels(B)
            for k, P in panels.items():
                z = pm.sector_neutral_z(pm.winsorize(P.where(el)), sec).stack(future_stack=True)
                z.index = z.index.set_names(["date", "ticker"])
                data["财报·" + k] = z[~z.index.duplicated()].reindex(data.index).to_numpy()
                fund_names.append("财报·" + k)
        except Exception as e:  # noqa: BLE001
            print(f"财报因子失败，跳过：{e}", flush=True)
    feats += fund_names

    news_names = []
    try:  # 新闻情绪（FinBERT 回补到哪一年就用到哪一年，之前为缺失）
        from quant_lab import news_features as nf

        NP = nf.panels(nf.load(), rebal, cols)
        for k, P in NP.items():
            z = pm.sector_neutral_z(pm.winsorize(P.where(el)), sec).stack(future_stack=True)
            z.index = z.index.set_names(["date", "ticker"])
            data["新闻·" + k] = z[~z.index.duplicated()].reindex(data.index).to_numpy()
            news_names.append("新闻·" + k)
        feats += news_names
    except Exception as e:  # noqa: BLE001
        print(f"新闻情绪特征失败，跳过：{e}", flush=True)

    a158 = []
    if os.getenv("ALPHA158", "0") == "1":  # Qlib Alpha158（默认关：加入后验证期变差，见交接日志）：每个特征在调仓日做横截面排名（-0.5~0.5）
        from quant_lab.alpha158 import alpha158

        A = alpha158(B["open_px"], B["high"], B["low"], B["close"], B["vol"], rebal)
        for k, P in A.items():
            r = (P.where(el).rank(axis=1, pct=True) - 0.5).stack(future_stack=True)
            r.index = r.index.set_names(["date", "ticker"])
            data["A158·" + k] = r[~r.index.duplicated()].reindex(data.index).astype("float32").to_numpy()
            a158.append("A158·" + k)
        feats += a158

    res, spy_fwd = he.residual_fwd(B)
    beta, size = stock_beta(B), log_size(B)
    res3 = xs_resid(res, [size.reindex(res.index)])
    y = res3.rank(axis=1, pct=True).stack(future_stack=True)
    y.index = y.index.set_names(["date", "ticker"])
    data["y3"] = y[~y.index.duplicated()].reindex(data.index).to_numpy()
    dates = data.index.get_level_values(0)

    allp: dict[str, list] = {}
    quarters = pd.period_range(f"{v2.FIRST_TEST_YEAR}Q1", rebal[-1].to_period("Q"), freq="Q")
    for qt in quarters:
        start, end = qt.start_time, qt.end_time
        cut = start - pd.DateOffset(months=GAP_MONTHS)
        vcut = cut - pd.DateOffset(months=VALID_MONTHS)
        lab = data["y3"].notna()
        tr = data[(dates < vcut) & lab]
        va = data[(dates >= vcut) & (dates < cut) & lab]
        te = data[(dates >= start) & (dates <= end)]
        if len(tr) < 20000 or len(va) < 2000 or te.empty:
            continue
        for k, p in fit_predict(tr, va, te, feats, "y3").items():
            allp.setdefault(k, []).append(p)
        print(f"  {qt} 训练完成（训练 {len(tr)} 行）", flush=True)

    scores = {}
    for k, ps in allp.items():
        scores[k] = pd.concat(ps).unstack().reindex(columns=cols)
    ens = sum(s.rank(axis=1, pct=True) for s in scores.values()) / len(scores)
    scores["集成"] = ens

    L = ["===== ML v3：残差目标 + 季度重训 + 四模型集成 + 中性化 =====", "",
         f"特征 {len(feats)} 个（其中财报 {len(fund_names)} 个：{'、'.join(fund_names) or '无'}；Qlib Alpha158 {len(a158)} 个；新闻 {len(news_names)} 个）；测试从 {v2.FIRST_TEST_YEAR} 起，每季度重训，间隔 {GAP_MONTHS} 个月", ""]
    verdict = {}
    for name, S in scores.items():
        z = pm.sector_neutral_z(S.where(el.reindex(S.index)), sec)
        z = xs_resid(z, [beta.reindex(z.index), size.reindex(z.index)])  # 去掉 beta、规模暴露
        ic = pm.monthly_ic(z, fwd.where(el.reindex(fwd.index)))
        icr = pm.monthly_ic(z, res)
        ls, hedged, b, lb = he.long_short(z, fwd, el, spy_fwd)
        cost = turnover_cost(z, el).reindex(ls.index).fillna(0)
        lines = []
        he.summarize(name, ls, hedged, ic, icr, b, lb, lines)
        h = ls[ls.index >= v2.SPLIT]
        net = (ls - cost)[ls.index >= v2.SPLIT]
        ir = h.mean() / h.std() * np.sqrt(12) if len(h) > 12 else np.nan
        t_ic = he.tt(ic[ic.index >= v2.SPLIT])
        ok = (t_ic >= 3) and (ir >= 0.5) and (net.mean() > 0)
        verdict[name] = ok
        lines.append(f"    验证期：IC t {t_ic:.2f}；多空 IR {ir:.2f}；扣成本后多空年化 {net.mean()*12:+.1%}（月均换手成本 {cost[cost.index>=v2.SPLIT].mean()*1e4:.0f} bp）"
                     f" → {'✅ 过关' if ok else '✗ 未过关'}")
        L += lines + [""]
        if name == "集成":
            z.to_csv(ROOT / "backtests" / "results" / "ml_v3_scores.csv.gz", compression="gzip")
            latest = z.dropna(how="all").iloc[-1].dropna()
            pct = latest.rank(pct=True)
            L.append(f"  最新一期（{z.dropna(how='all').index[-1].date()}）集成分数前 15：" + ", ".join(latest.sort_values(ascending=False).head(15).index))
            L.append("  七大科技股百分位：" + "，".join(f"{t} {pct.get(t, np.nan)*100:.0f}" for t in ["AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA"]))
    L += ["", f"结论：{'有模型过关：' + '、'.join(k for k, v in verdict.items() if v) if any(verdict.values()) else '没有模型达到全部三条过关标准'}。",
          "对照：v2 去偏差后（18_honest_eval A）验证期多空 t 2.32，对冲后超额 t 0.83；发现期无能力。不构成投资建议。"]
    print("\n".join(L))


if __name__ == "__main__":
    main()
