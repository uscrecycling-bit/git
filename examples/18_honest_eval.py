"""诚实评估（升级到专业做法的第一步）：看清 ML v2 剥掉偏差之后还剩多少真实选股能力。

和 15_ml_v2 用同样的特征和前进式训练（每年重训、3 个种子），只改评估方式：
  1. 去幸存者偏差：用 fja05680/sp500 的历史成分股名单，每个月只用"当时在指数里"的股票；
     已被剔除的老成分股也下载（雅虎还能取到的部分），并报告每月覆盖率。
  2. 残差目标：未来收益先扣掉 beta × SPY，再减行业平均，排名后作为训练目标（模型 B），
     和原始收益目标（模型 A）对比。
  3. 多空组合：每月分数前 20% 等权 − 后 20% 等权（不含交易成本），这是纯选股能力；
     另算做多前 20% 并用 beta 对冲大盘后的超额。
  4. 多重检验：仓库已测过几十个信号，入选门槛提到 |t| ≥ 3。
只有 2021 起的验证期算真实成绩。不构成投资建议。
"""
from __future__ import annotations

import importlib
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "examples"))
from quant_lab import pro_model as pm  # noqa: E402

v2 = importlib.import_module("15_ml_v2")
MEMBERS_URL = "https://raw.githubusercontent.com/chinobing/historical_sp500_constituents/main/sp_500_historical_components.csv"
MEMBERS_RELEASE_URL = "https://github.com/uscrecycling-bit/git/releases/download/data-prices/sp500_members.csv"
T_BAR = 3.0
Q = 0.2


def load_members() -> pd.DataFrame:
    import os

    import requests

    cache = os.getenv("MEMBERS_CACHE")
    if cache and os.path.exists(cache):  # 离线模式（Codex 等）：用预取的历史成分股
        if str(cache).lower().endswith(".csv"):
            from quant_lab.sp500_members import parse_snapshots
            d = parse_snapshots(Path(cache).read_bytes())
            return d[["date", "set"]].set_index("date")
        cached = pd.read_pickle(cache)
        if not isinstance(cached, pd.DataFrame) or cached.empty:
            raise RuntimeError(f"historical S&P membership cache is empty or invalid: {cache}")
        return cached

    try:
        r = requests.get(MEMBERS_RELEASE_URL, timeout=60)
        r.raise_for_status()
        from quant_lab.sp500_members import parse_snapshots
        d = parse_snapshots(r.content)
        return d[["date", "set"]].set_index("date")
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"historical S&P membership unavailable; refusing survivorship-biased fallback: {e}") from e


def make_mask(members: pd.DataFrame):
    def mask(rebal, cols):
        out = pd.DataFrame(False, index=rebal, columns=cols)
        idx = members.index
        for d in rebal:
            i = idx.searchsorted(d, side="right") - 1
            if i >= 0:
                s = members["set"].iloc[i]
                out.loc[d] = [c in s for c in cols]
        return out
    return mask


def tt(s):
    s = pd.Series(s).dropna()
    return s.mean() / s.std(ddof=1) * np.sqrt(len(s)) if len(s) > 2 else np.nan


def residual_fwd(B) -> tuple[pd.DataFrame, pd.Series]:
    close, spy, rebal, fwd, sec, elig = (B[k] for k in ("close", "spy", "rebal", "fwd", "sec", "elig"))
    r = close.pct_change(fill_method=None)
    m = spy.reindex(close.index).pct_change(fill_method=None)
    beta = (r.rolling(252, min_periods=150).cov(m).div(m.rolling(252, min_periods=150).var(), axis=0)).reindex(rebal)
    beta = beta.clip(-1, 3).fillna(1.0)
    idx = close.index
    pos = idx.searchsorted(rebal, side="right")
    sp = spy.reindex(idx).ffill()
    spy_fwd = pd.Series({d: sp.iloc[pos[i + 1]] / sp.iloc[pos[i]] - 1 for i, d in enumerate(rebal[:-1]) if pos[i + 1] < len(idx)})
    f = fwd.where(elig.reindex(fwd.index))
    res = f - beta.reindex(f.index).mul(spy_fwd.reindex(f.index), axis=0)
    res = res - res.T.groupby(sec).transform("mean").T
    return res, spy_fwd


def train(data, feats, target, rebal):
    import lightgbm as lgb

    dates = data.index.get_level_values(0)
    preds = []
    for year in range(v2.FIRST_TEST_YEAR, rebal[-1].year + 1):
        cutoff = pd.Timestamp(f"{year}-01-01") - pd.offsets.MonthEnd(1)
        tr = data[(dates < cutoff) & data[target].notna()]
        te = data[dates.year == year]
        if len(tr) < 20000 or te.empty:
            continue
        p = np.zeros(len(te))
        for s in v2.SEEDS:
            m = lgb.train({**v2.PARAMS, "seed": s}, lgb.Dataset(tr[feats], tr[target]), num_boost_round=v2.ROUNDS)
            p += m.predict(te[feats]) / len(v2.SEEDS)
        preds.append(pd.Series(p, index=te.index))
    return pd.concat(preds).unstack()


def long_short(score, fwd, elig, spy_fwd):
    """信号日先冻结排名（只用当天可得的分数和资格），再看收益；不能先删"未来没有退出价"的股票再排名
    （Codex 审查 P0）。入选但缺退出收益的股票不计入均值，缺失数另行报告，偏差方向见说明。
    对冲 beta 只用此前已到期的月份估计（扩展窗口，滞后 1 期），不用全样本。"""
    ls, top, bot, miss = {}, {}, {}, {}
    for d in score.index.intersection(fwd.index):
        s = score.loc[d].where(elig.loc[d]).dropna()
        if len(s) < 50:
            continue
        hi, lo = s >= s.quantile(1 - Q), s <= s.quantile(Q)
        y = fwd.loc[d].reindex(s.index)
        top[d], bot[d] = y[hi].mean(), y[lo].mean()
        miss[d] = int(y[hi | lo].isna().sum())
        ls[d] = top[d] - bot[d]
    ls, top, bot = pd.Series(ls, dtype=float), pd.Series(top, dtype=float), pd.Series(bot, dtype=float)
    m = spy_fwd.reindex(top.index)

    def past_beta(y):
        b = pd.Series(np.nan, index=y.index)
        for i in range(13, len(y)):
            yy, mm = y.iloc[:i - 1], m.iloc[:i - 1]  # 滞后 1 期：上个月的标签到本月才成熟
            ok = yy.notna() & mm.notna()
            if ok.sum() > 12 and mm[ok].var() > 0:
                b.iloc[i] = np.cov(yy[ok], mm[ok])[0, 1] / mm[ok].var()
        return b

    bt = past_beta(top)
    hedged = top - bt * m
    beta = float(bt.dropna().iloc[-1]) if bt.notna().any() else np.nan
    lb = past_beta(ls)
    ls_beta = float(lb.dropna().iloc[-1]) if lb.notna().any() else np.nan
    long_short.missing = pd.Series(miss, dtype=float)
    return ls, hedged, beta, ls_beta


def summarize(name, ls, hedged, ic_raw, ic_res, beta, ls_beta, lines):
    for label, sl in (("2012–2020（发现期）", slice(None, v2.SPLIT)), ("2021 起（验证期）", slice(v2.SPLIT, None))):
        a, h = ls.loc[sl].dropna(), hedged.loc[sl].dropna()
        ir, rr = ic_raw.loc[sl], ic_res.loc[sl]
        t_ls, t_h = tt(a), tt(h)
        lines.append(f"  {name} | {label}")
        lines.append(f"    IC（原始收益） {ir.mean():+.4f}  t {tt(ir):5.2f}   IC（残差收益） {rr.mean():+.4f}  t {tt(rr):5.2f}")
        lines.append(f"    多空（前20%−后20%）月均 {a.mean():+.2%}  年化 {a.mean()*12:+.1%}  夏普 {a.mean()/a.std()*np.sqrt(12):.2f}  t {t_ls:5.2f}  胜率 {(a>0).mean():.0%}  "
                     f"{'✅ 过 t≥3' if t_ls >= T_BAR else '✗ 未过 t≥3'}")
        lines.append(f"    做多前20% 并对冲 beta 后超额：年化 {h.mean()*12:+.1%}  t {t_h:5.2f}  {'✅' if t_h >= T_BAR else '✗'}")
    lines.append(f"    全期 beta：前 20% 组合 {beta:.2f}；多空组合 {ls_beta:+.2f}（越接近 0 越是纯选股）")


def main():
    members = load_members()
    extra, mask = (), None
    if members is not None:
        since = members[members.index >= v2.START]
        extra = sorted(set().union(*since["set"]))
        mask = make_mask(members)
        print(f"历史成分股名单：{len(since)} 个变动日期，{len(extra)} 个曾经的成分股（2005 起）", flush=True)
    B = v2.build(extra_tickers=extra, member_mask=mask)
    data, Zb, Zn, M, rebal, fwd, elig, cols = (B[k] for k in ("data", "Zb", "Zn", "M", "rebal", "fwd", "elig", "cols"))
    feats = list(Zb) + list(Zn) + list(M.columns)

    lines = ["===== 诚实评估：ML v2 去偏差之后还剩多少？ =====", ""]
    if members is not None:
        cov = []
        for d in rebal:
            i = members.index.searchsorted(d, side="right") - 1
            if i >= 0:
                mem = members["set"].iloc[i]
                cov.append(len(mem & set(elig.columns[elig.loc[d]])) / max(1, len(mem)))
        cov = pd.Series(cov)
        lines += ["一、幸存者偏差处理",
                  f"  每月只用当时的成分股；有价格数据的成分股占比：平均 {cov.mean():.0%}，最低 {cov.min():.0%}，最近 {cov.iloc[-1]:.0%}",
                  "  覆盖不到的多是早年退市/被收购的公司（雅虎没有数据）；覆盖越低，残留偏差越大。", ""]
    else:
        lines += ["一、幸存者偏差处理：名单下载失败，仍用当前成分股（有偏差）", ""]

    res, spy_fwd = residual_fwd(B)
    y_res = res.rank(axis=1, pct=True).stack(future_stack=True)
    y_res.index = y_res.index.set_names(["date", "ticker"])
    y_res = y_res[~y_res.index.duplicated()]
    data["y_res"] = y_res.reindex(data.index).to_numpy()
    sec = B["sec"]

    models = {"A 原始收益目标": "y", "B 残差收益目标": "y_res"}
    lines += ["二、结果（多空和对冲超额不含交易成本；验证期才算数；入选门槛 |t| ≥ 3）"]
    for name, target in models.items():
        P = train(data, feats, target, rebal)
        score = pm.sector_neutral_z(P.reindex(columns=cols), sec)
        ic_raw = pm.monthly_ic(score, fwd.where(elig.reindex(fwd.index)))
        ic_res = pm.monthly_ic(score, res)
        ls, hedged, beta, ls_beta = long_short(score, fwd, elig.reindex(score.index).fillna(False), spy_fwd)
        summarize(name, ls, hedged, ic_raw, ic_res, beta, ls_beta, lines)
        lines.append("")
        print(f"  {name} 完成", flush=True)
        if target == "y_res":
            score.to_csv(ROOT / "backtests" / "results" / "honest_scores.csv", encoding="utf-8-sig")

    lines += ["三、怎么读",
              "  - 多空组合的 t ≥ 3 才算有真正的选股能力；t 在 2–3 之间只能算\"可能有\"，低于 2 就是噪音。",
              "  - 如果 A 的对冲后超额明显小于 v2 报告里的超额，说明 v2 的超额主要来自多承担大盘风险（beta）。",
              "  - 如果 B 的残差 IC 高于 A，说明用残差目标训练确实让模型更专注于选股。",
              "  对照：15_ml_v2（当前名单、原始目标）验证期 IC +0.0207，t 1.52。不构成投资建议。"]
    text = "\n".join(lines)
    print(text)


if __name__ == "__main__":
    main()

