"""学习 W3Data MegaFG 的理念（巴菲特：别人恐惧时贪婪），用我们自己的、公开的算法检验：
"个股极度恐惧 + 便宜（价值）+ 好公司（质量）" 是否在之后 3/6 个月跑赢。

个股恐惧贪婪（0–100，越低越恐惧；每月末只用当时数据）= 下面四项在股票池里分位的平均：
  52 周区间位置（(收盘−52 周低) / (52 周高−52 周低)）、RSI(14)、收盘 / 200 日线、20 日涨幅
规则（每月末，当时的 S&P 500 成分股；次日开盘买，持有 H 个月后次日开盘卖；单边 0.10%）：
  A 只看恐惧：恐惧贪婪最低 20%
  B 恐惧 + 价值：恐惧最低 20% 且 盈利收益率在前 50%
  C 恐惧 + 价值 + 质量（巴菲特式）：再加 毛利/资产 在前 50%
  D 只看价值（对照）：盈利收益率前 20%
主检验：为 C 在同一批次配对价值、质量水平相近且未触发恐惧的标的，比较 3 个月净收益。
6 个月和 A–D 对同池等权为补充。发现期截至 2020 年，验证期 2021 起。
"""
from __future__ import annotations

import importlib.util
import os
import sys
from math import erfc, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quant_lab import alpaca_data, backtest_utils as bu, indicators  # noqa: E402
from quant_lab import pro_model as pm  # noqa: E402

SPLIT = pd.Timestamp("2021-01-01")
COST = 0.001
CALIPER = 0.10
MIN_PAIRS = 5


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "examples" / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def match_controls(fear_score: pd.Series, value: pd.Series, quality: pd.Series, fear: pd.Series) -> list[tuple[str, str]]:
    """收盘时在同一合格池中匹配，每只对照最多用一次，两项分位差均不得超过 10 点。"""
    ranks = pd.DataFrame({"fear_score": fear_score, "value": value, "quality": quality}).dropna().sort_index()
    ranks = ranks[ranks["value"].ge(0.50) & ranks["quality"].ge(0.50)]
    triggered = fear.reindex(ranks.index, fill_value=False)
    treated = ranks[triggered].sort_values("fear_score", kind="stable")
    controls = ranks.loc[~triggered, ["value", "quality"]]
    pairs = []
    for ticker, row in treated.iterrows():
        distance = controls.sub(row[["value", "quality"]]).abs()
        feasible = distance.le(CALIPER).all(axis=1)
        if feasible.any():
            match = distance.loc[feasible].sum(axis=1).idxmin()
            pairs.append((ticker, match))
            controls = controls.drop(index=match)
    return pairs


def net_return(gross: pd.Series) -> pd.Series:
    """买入费从初始资金扣，卖出费按退出市值扣，对策略与基准使用同一公式。"""
    return (1 + gross) * (1 - COST) / (1 + COST) - 1


def paired_returns(pairs: list[tuple[str, str]], returns: pd.Series) -> pd.DataFrame:
    """锁定批次配对；缺少可用成交的一对整体排除，不再用未来数据补配。"""
    return pd.DataFrame([(returns.get(t, np.nan), returns.get(c, np.nan)) for t, c in pairs],
                        columns=["fear", "control"], dtype=float).dropna()


def fundamental_dates(sessions: pd.DatetimeIndex, signals: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """财报只有申报日期，使用信号日前一个交易日的财报与估值快照。"""
    return pd.DatetimeIndex(sessions.to_series().shift(1).reindex(signals))


def main():
    os.environ["PRICE_SOURCE"] = "alpaca"
    cache = os.getenv("PRICE_CACHE")
    if not alpaca_data.has_keys() and not (cache and Path(cache).is_file()):
        raise SystemExit("需要 Alpaca SIP 授权或已验证的单源 PRICE_CACHE。")
    if not os.getenv("SEC_USER_AGENT"):
        raise SystemExit("需要 SEC_USER_AGENT 读取时点财报数据。")
    he = load("he", "18_honest_eval.py")
    members = he.load_members()
    if members is None or members.empty:
        raise SystemExit("需要有日期的历史 S&P 500 成分表。")
    members = members.sort_index()
    start = alpaca_data.ALPACA_START
    first = max(0, members.index.searchsorted(start, side="right") - 1)
    uni = sorted(set().union(*members["set"].iloc[first:]))
    today = pd.Timestamp.now(tz=alpaca_data.NY).date()
    px = pm.download_prices(uni, str(start.date()), end=str(today))
    c = px["Close"].loc[px["Close"].index < pd.Timestamp(today)].sort_index()
    o, raw = px["Open"].reindex_like(c), px["RawClose"].reindex_like(c)
    idx = c.index
    me = pd.DatetimeIndex(pd.Series(idx, index=idx).groupby(idx.to_period("M")).last().values)
    # 有后续月份行情才能确认上月最后一个交易日；名单终点之后停止生成新批次。
    rebal = me[:-1]
    rebal = rebal[(rebal > idx.min()) & (rebal <= members.index.max())]
    if rebal.empty:
        raise SystemExit("可用行情或历史成分不足以形成完整月度信号。")
    hi, lo = c.rolling(252, min_periods=200).max(), c.rolling(252, min_periods=200).min()
    parts = [((c - lo) / (hi - lo).replace(0, np.nan)), c.apply(indicators.rsi),
             c / c.rolling(200, min_periods=150).mean(), c / c.shift(20) - 1]
    f19 = load("f19", "19_fundamental_factors.py")
    available = fundamental_dates(idx, rebal)
    _, panels = f19.fundamental_panels({"rebal": available, "cols": c.columns, "raw_close": raw})
    val, qual = (panels[key].set_axis(rebal) for key in ("盈利收益率", "盈利能力"))
    eligible = he.make_mask(members)(available, list(c.columns)).set_axis(rebal)

    L = ["W3Data MegaFG 启发的恐惧增量检验 | Alpaca SIP + SEC 时点数据",
         f"历史成分截至 {members.index.max():%Y-%m-%d}；主检验 3 个月，6 个月作补充。"]
    res = {k: {3: [], 6: []} for k in ("A 只看恐惧", "B 恐惧+价值", "C 恐惧+价值+质量", "D 只看价值（对照）")}
    matched = {3: [], 6: []}
    last_pick = {}
    for d in rebal:
        a = idx.searchsorted(d, side="right")
        cols = c.columns[eligible.loc[d] & np.isfinite(c.loc[d])]
        if len(cols) < 200:
            continue
        fg = pd.concat([p.loc[d, cols].rank(pct=True) for p in parts], axis=1).mean(axis=1, skipna=False) * 100
        v, q = (row.where(np.isfinite(row)).rank(pct=True) for row in (val.loc[d, cols], qual.loc[d, cols]))
        fear = fg <= fg.quantile(0.2)
        picks = {"A 只看恐惧": fear, "B 恐惧+价值": fear & (v >= 0.5), "C 恐惧+价值+质量": fear & (v >= 0.5) & (q >= 0.5),
                 "D 只看价值（对照）": v >= 0.8}
        pairs = match_controls(fg, v, q, fear)
        last_pick = {k: sorted(fg[m].index)[:15] for k, m in picks.items()}
        for H in (3, 6):
            b = idx.searchsorted(d + pd.DateOffset(months=H), side="right")
            if b >= len(idx) or a >= len(idx):
                continue
            entry = o.iloc[a].reindex(cols)
            ok = entry.index[np.isfinite(entry) & entry.gt(0)]
            gross = bu.exit_prices(o, c, a, b, ok) / entry.loc[ok] - 1
            r = net_return(gross.where(np.isfinite(gross))).dropna()
            paired = paired_returns(pairs, r)
            delta = (paired["fear"] - paired["control"]).mean() if len(paired) >= MIN_PAIRS else np.nan
            matched[H].append((d, delta, int(picks["C 恐惧+价值+质量"].sum()), len(pairs), len(paired)))
            for k, m in picks.items():
                sel = [t for t in m[m].index if t in r.index]
                if len(sel) >= 5:
                    res[k][H].append((d, r[sel].mean() - r.mean(), len(sel)))
    for H in (3, 6):
        L.append(f"━━ 持有 {H} 个月（每月一批，重叠批次用 Newey–West 调整）━━")
        batch = pd.DataFrame(matched[H], columns=["date", "delta", "candidate", "planned", "filled"]).set_index("date")
        disc, holdout = bu.split_cohorts(batch.index, H, SPLIT, sessions=idx)
        for label, sample in (("发现期", batch[disc]), ("验证期", batch[holdout])):
            advantage = sample["delta"].dropna()
            t = bu.newey_west_t(advantage, H - 1)
            p = erfc(abs(t) / sqrt(2))
            L.append(f"  主对照（{label}，{len(advantage)} 批） 候选 {sample['candidate'].sum()}，配对 {sample['planned'].sum()}，"
                     f"完整成交 {sample['filled'].sum()}；平均净增量 {advantage.mean():+.2%}/批，近似双侧 p={p:.4f}")
        for k, rows in res.items():
            if not rows[H]:
                continue
            df = pd.DataFrame(rows[H], columns=["d", "ex", "n"]).set_index("d")
            out = []
            disc, val = bu.split_cohorts(df.index, H, SPLIT, sessions=o.index)
            for lab, part in (("发现期", df[disc]), ("验证期", df[val])):
                t = bu.newey_west_t(part["ex"], H - 1)
                out.append(f"{lab} 超额 {part['ex'].mean():+.2%}/批（t {t:+.1f}，"
                           f"跑赢 {(part['ex'] > 0).mean():.0%}，平均 {part['n'].mean():.0f} 只）")
            L.append(f"  {k:<16} " + "；".join(out))
        L.append("")
    L.append("本月入选（巴菲特式 C，最多 15 只）：" + "、".join(last_pick.get("C 恐惧+价值+质量", [])))
    L += ["", "状态：观察。主验收为 3 个月配对后的净增量两段均为正，验证期 p<0.01，并经独立复核。"]
    print("\n".join(L))


if __name__ == "__main__":
    main()
