"""Compare archived model outputs and causally replay their price-observable parts."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from itertools import combinations
from math import erfc, sqrt
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import resonance_board as board
from quant_lab.backtest_utils import newey_west_t

COST = .001
BOUNDARY = pd.Timestamp("2021-01-01")
HORIZONS = (5, 20)
MATRIX = "data/signal_matrix"
FILES = {"6A 价值": "价值因子", "大道至简": "整合模型", "西蒙斯": "西蒙斯多信号", "最终结论": "三合一"}
ETF = {"SPY", "QQQ", "DIA", "IWM", "TLT", "GLD", "SLV", "SMH", "HYG", "XBI", "IBIT"}


def read_bars(path):
    return pd.read_csv(path, index_col=0, parse_dates=True).sort_index()


def paired_overlap(a, b):
    a, b = a.align(b, join="inner")
    good = a.notna() & b.notna()
    a, b = a[good].astype(bool), b[good].astype(bool)
    n = len(a)
    both, union = int((a & b).sum()), int((a | b).sum())
    phi = a.astype(float).corr(b.astype(float)) if a.nunique() > 1 and b.nunique() > 1 else np.nan
    return n, int(a.sum()), int(b.sum()), both, n - int(a.eq(b).sum()), phi, both / union if union else np.nan


def fmt(value, style=".2f"):
    return format(value, style) if np.isfinite(value) else "—"


def sessions_held(index, day, horizon):
    pos = index.searchsorted(day)
    if pos >= len(index) or index[pos] != day or pos + horizon >= len(index):
        return None
    return pos + 1, pos + horizon


def archive_report(root, spy):
    paths = sorted((root / MATRIX).glob("*.csv"))
    items = {}
    lines = ["## 真实归档", ""]
    for label, name in {**FILES, "6A 大盘预测": "大盘预测", "大盘仓位": "总仓位"}.items():
        p = root / "data" / "signals" / (name + ".csv")
        if p.is_file():
            items[label] = pd.read_csv(p, dtype={"日期": str})
    snapshot = json.loads((root / "docs" / "sixa.json").read_text(encoding="utf-8"))
    formal = sum(x.get("formal_score") is not None for x in snapshot["instruments"].values())
    lines += [
        f"- 6A V2 快照 {snapshot['last_allowed_close']} 的 {len(snapshot['instruments'])} 个标的中，"
        f"{formal} 个带正式方向；广度和已验证的价值因子分别承担市场与个股任务。",
        f"- 信号矩阵交易日 {len(paths)} 个，SPY 最后完成日 {spy.index[-1].date()}。",
        "- 个股 6A 使用价值因子信号作可比入口。大盘预测、总仓位与个股选股分列。"
        "空表示减仓／退出或方向信号，指标成熟后也不视作裸卖空。",
        "",
        "| 信号档案 | 首末日 | 交易日 | 多／空／其他 | 5 日成熟信号 | 20 日成熟信号 | 5／20 日收益与回撤 |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for label, f in items.items():
        n = f["方向"].value_counts()
        mature = [sum(sessions_held(spy.index, pd.Timestamp(d), h) is not None for d in f["日期"])
                  for h in HORIZONS]
        lines.append(f"| {label} | {f['日期'].min()} 至 {f['日期'].max()} | {f['日期'].nunique()} | "
                     f"{n.get('多', 0)}/{n.get('空', 0)}/{len(f)-n.get('多',0)-n.get('空',0)} | "
                     f"{mature[0]} | {mature[1]} | 待成熟 |")
    if len(paths) != 1:
        raise ValueError("This frozen report expects one archived cross-section")
    day = paths[0].stem
    matrix = pd.read_csv(paths[0], index_col="代码")
    published = pd.read_csv(root / "data" / "resonance_board.csv", index_col="代码")
    panel = matrix.join(published[["最终结论", "结论", "财报"]], how="inner")
    scores = pd.DataFrame({
        "6A 价值": panel["6A价值因子"],
        "大道至简": panel["大道至简结论"],
        "西蒙斯": panel["多信号分"],
        "最终结论": panel["最终结论"].str[0].map({"✅": 1, "🟡": .5, "⏳": 0, "🟠": -.5, "🔴": -1}),
    })
    actions = scores.ge(pd.Series({"6A 价值": 1, "大道至简": .5, "西蒙斯": 65, "最终结论": .5})).where(scores.notna())
    agreement_gate = scores["大道至简"].ge(1) & scores["西蒙斯"].ge(60)
    archive_check = []
    for name in FILES:
        if name not in items:
            continue
        issue = items[name]
        recorded = set(issue.loc[issue["日期"].eq(day) & issue["方向"].eq("多"), "代码"])
        model = set(actions.index[actions[name].eq(True)])
        # Production only puts candidates without a near-term earnings flag into the scorecard.
        if name != "6A 价值":
            model.difference_update(panel.index[panel["财报"].notna()])
        archive_check.append(f"{name} {len(recorded)}／{len(model)}（差异 {len(recorded ^ model)}）")
    focus = [c for c in matrix if c not in {"大道至简结论", "6A价值因子", "底部判断", "顶部判断"}]
    reduced = board.multi_signal_score(matrix[focus])
    rank_similarity = reduced.corr(matrix["多信号分"], method="spearman")
    ruler = set(scores.index[scores["大道至简"].ge(1)])
    dual = set(scores.index[scores["最终结论"].ge(1)])
    simon_top = set(scores["西蒙斯"].sort_index().nlargest(10).index)
    lines += ["", f"### {day} 的共同截面", "",
              f"- 信号矩阵 {len(matrix)} 只，匹配共振榜 {len(panel)} 只。成绩单与矩阵核对（归档多／重算多）"
              f"为 {'、'.join(archive_check)}。相关性使用完整截面，财报排除仅用于与成绩单核对。",
              f"- 严格买入与试探分开。大道至简严格买 {len(ruler)} 只，最终严格买 {len(dual)} 只，"
              f"西蒙斯排序前十与两组各交集 {len(ruler & simon_top)}／{len(dual & simon_top)}。"
              f"两者同意的门槛推算 {int(agreement_gate.sum())} 只。",
              f"- 删除西蒙斯输入中的 6A 价值、大道至简结论、底部与顶部四列后，"
              f"重算排序与已归档西蒙斯分数的 Spearman ρ 为 {fmt(rank_similarity, '.3f')}。"
              "这是单日结构消融，使用舍入后的原始矩阵，反映直接复用的影响。",
              "", "| 比较 | 同时可观测 | 各自入选 | 交集 | 分歧 | Spearman ρ | 买入 φ | Jaccard |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for x, y in combinations(FILES, 2):
        n, a, b, both, disagree, phi, jac = paired_overlap(actions[x], actions[y])
        rho = scores[x].corr(scores[y], method="spearman")
        lines.append(f"| {x} × {y} | {n} | {a}/{b} | {both} | {disagree} | {fmt(rho)} | {fmt(phi)} | {fmt(jac)} |")
    return lines


def point_in_time(path, index):
    roster = pd.read_csv(path, parse_dates=["date"]).sort_values("date")
    groups = [frozenset(s.replace(".", "-").split(",")) for s in roster["tickers"]]
    timeline = roster["date"] + pd.Timedelta(days=1)
    positions = timeline.searchsorted(index, side="right") - 1
    keep = []
    for pos, date in zip(positions, index):
        keep.append(groups[pos] - ETF if pos >= 0 and date <= roster["date"].iloc[-1] else frozenset())
    columns = sorted(set().union(*keep))
    return pd.DataFrame([{s: True for s in day} for day in keep], index=index, columns=columns).eq(True)


def prices(directory, index, ordered):
    raw = {t: read_bars(directory / (t + ".csv")) for t in ordered if (directory / (t + ".csv")).is_file()}
    return {k: pd.DataFrame({t: d[k] for t, d in raw.items()}, index=index)
            for k in ("Open", "Close", "High", "Low", "Volume")}


def rank_on(s, eligible, direction=1):
    return (s.where(eligible).rank(axis=1, pct=True) * 2 - 1) * direction


def features(p, spy, eligible):
    c, h, lo, v = (p[k] for k in ("Close", "High", "Low", "Volume"))
    ma50, ma150, ma200 = (c.rolling(n).mean() for n in (50, 150, 200))
    high, low = h.rolling(252).max(), lo.rolling(252).min()
    change = c.pct_change(fill_method=None)
    returns = lambda n: c.pct_change(n, fill_method=None)
    rs = sum(weight * returns(n) for n, weight in [(63, .4), (126, .2), (189, .2), (252, .2)])
    rel20 = returns(20).sub(spy.Close.pct_change(20), axis=0)
    rel60 = returns(60).sub(spy.Close.pct_change(60), axis=0)
    template = (c.gt(ma50) & ma50.gt(ma150) & ma150.gt(ma200)
                & ma200.gt(ma200.shift(21)) & c.ge(1.3 * low) & c.ge(.75 * high))
    period = c.index.to_period("W-FRI")
    weekly = c.groupby(period).last()
    last29 = weekly.rolling(29).sum().shift().reindex(period).set_axis(c.index)
    last_ma = weekly.rolling(30).mean().shift(5).reindex(period).set_axis(c.index)
    weekly_ma = (last29 + c) / 30
    slope = weekly_ma / last_ma - 1
    rising = c.gt(weekly_ma) & slope.ge(.015)
    falling = c.le(weekly_ma) & slope.le(-.015)
    stage = rising.astype(float) - falling.astype(float)
    positive = v.where(change.gt(0), 0).rolling(20).sum()
    negative = v.where(change.lt(0), 0).rolling(20).sum()
    ratio = positive / negative.replace(0, np.nan)
    dist = (change.le(-.002) & v.gt(v.shift())).rolling(25).sum()
    benchmark = spy.Close.pct_change(fill_method=None)
    centered = change.rolling(252, min_periods=121).cov(benchmark)
    beta = centered.div(benchmark.rolling(252, min_periods=121).var(), axis=0)
    # Board ADX is unchanged. Compute it per ticker so trading gaps remain on each ticker's clock.
    adx = {}
    for t in c.columns:
        d = pd.DataFrame({"Close": c[t], "High": h[t], "Low": lo[t]}).dropna()
        adx[t] = board.adx(d)[0].reindex(c.index)
    signed_adx = pd.DataFrame(adx, index=c.index) * np.sign(rel20)
    subsets = {
        "技术": [(stage, 1), (template, 1), (rs, 1), (rel20, 1), (rel60, 1), (c / high - 1, 1), (signed_adx, 1)],
        "资金": [(np.log2(ratio.clip(lower=.1)), 1), (dist, -1)],
        "基本面": [(beta, -1), (-change.rolling(60).std(), 1)],
    }
    weights = sum(board.CAT_W[category] for category in subsets)
    composite = sum(board.CAT_W[k] * sum(rank_on(f, eligible, direction).fillna(0) for f, direction in vals)
                    / len(vals) for k, vals in subsets.items()) / weights
    rule = rising & template & ratio.ge(1.2) & eligible
    return composite.where(eligible), rule, rs


def market_gate(spy):
    state = pd.Series([board.market_status(spy.iloc[:i + 1])["状态"] if i >= 59 else None
                       for i in range(len(spy))], index=spy.index)
    cap = state.map({"调整中": 0., "上升承压": .5, "确认上升": 1.})
    return cap.where(spy.Close.gt(spy.Close.rolling(200).mean()), cap.clip(upper=.5))


def stock_selections(score, rule, rs):
    top = score.rank(axis=1, ascending=False, method="first").le(10)
    dual = top & rule
    same_count = rs.where(rule).rank(axis=1, ascending=False, method="first").le(dual.sum(axis=1), axis=0)
    return top, dual, same_count


def return_panel(p, h):
    entry = p["Open"].shift(-1)
    close = p["Close"]
    end = close.ffill(limit=h-1).shift(-h)
    gross = end.div(entry.where(entry.gt(0)))
    net = gross * (1-COST) / (1+COST) - 1
    return net, close.shift(-h).isna() & net.notna()


def phase(index, h):
    t = pd.Series(index, index=index)
    return {"发现": t.shift(-h).lt(BOUNDARY), "验证": t.shift(-1).ge(BOUNDARY) & t.shift(-h).notna()}


def portfolio(p, selected, allocation, allowed, horizon):
    """Trade disjoint dates in each of h equal starting-capital sleeves and mark daily."""
    index = p["Open"].index
    c, o = p["Close"].to_numpy(), p["Open"].to_numpy()
    known = np.flatnonzero(allowed.to_numpy())
    if not len(known):
        return np.nan, np.nan, np.nan
    start, stop = int(known[0]), int(known[-1]) + horizon
    sleeves = np.ones((horizon, stop - start + 1))
    exposures = np.zeros_like(sleeves)
    choices = selected.to_numpy(bool)
    space = allocation.to_numpy(float)
    for off in range(horizon):
        nav = 1.
        for sig in range(start + off, stop + 1, horizon):
            if not allowed.iloc[sig] or not space[sig] > 0:
                sleeves[off, sig + 1 - start:sig + 1 + horizon - start] = nav
                continue
            held = choices[sig] & np.isfinite(o[sig+1]) & (o[sig+1] > 0)
            if not held.any():
                sleeves[off, sig + 1 - start:sig + 1 + horizon - start] = nav
                continue
            entry = o[sig+1, held]
            path = np.concatenate([entry[None, :], c[sig+1:sig+horizon+1, held]], axis=0)
            for k in range(1, len(path)):
                path[k] = np.where(np.isfinite(path[k]), path[k], path[k-1])
            value = path[1:] / (entry * (1+COST))
            value[-1] *= (1-COST)
            curve = nav * (1-space[sig] + space[sig]*value.mean(axis=1))
            sleeves[off, sig+1-start:sig+1+horizon-start] = curve
            exposures[off, sig+1-start:sig+1+horizon-start] = space[sig]
            nav = curve[-1]
        sleeves[off, min(stop - start + 1, sig + 1 - start):] = nav
    nav = sleeves.mean(axis=0)
    return nav[-1] - 1, float(np.min(nav / np.maximum.accumulate(nav) - 1)), exposures.mean()


def paired_increment(a, b, h):
    a, b = a.align(b)
    x = a - b
    if not x.notna().any():
        return 0, np.nan, np.nan, np.nan
    mean = x.mean()
    n = int(x.count())
    impact = (x - mean).fillna(0) * len(x) / n + mean
    t = newey_west_t(impact, h - 1)
    return n, mean, t, min(1., 6 * erfc(abs(t) / sqrt(2))) if np.isfinite(t) else np.nan


def historical(root, spy, members_path):
    index = spy.index
    pit = point_in_time(members_path, index)
    p = prices(root / "data" / "kline", index, pit.columns)
    m = pit.reindex(columns=p["Close"].columns)
    n = pit.sum(axis=1)
    coverage = (m & p["Close"].notna()).sum(axis=1) / n.replace(0, np.nan)
    liquid = p["Close"].rolling(252).count().eq(252) & p["Volume"].rolling(20).mean().gt(0)
    valid = coverage.ge(.70) & (m & p["Close"].notna()).sum(axis=1).ge(300)
    eligible = m & liquid
    valid &= eligible.sum(axis=1).ge(300)
    cap = market_gate(spy)
    rank, rule, rs = features(p, spy, eligible)
    top, dual, equal = stock_selections(rank, rule, rs)
    always = pd.Series(1., index=index)
    gate = cap.gt(0)
    benchmark = {k: spy[[k]].rename(columns={k: "SPY"}) for k in ("Open", "Close")}
    full_spy = pd.DataFrame(True, index=index, columns=["SPY"])
    models = {
        "SPY 满仓基准": (benchmark, full_spy, always),
        "6A 闸门代理（SPY）": (benchmark, full_spy, cap),
        "大道至简规则代理": (p, rule, cap),
        "西蒙斯价格排序代理": (p, top, always),
        "西蒙斯排序 + 6A 闸门": (p, top, cap),
        "双确认代理": (p, dual, cap),
        "规则池同数量 RS 对照": (p, equal, cap),
    }
    good = index[valid]
    dates = f"{good[0].date()} 至 {good[-1].date()}" if len(good) else "无"
    lines = ["", "## 长日线回放（模块代理）", "",
             f"- SPY 日线 {index[0].date()} 至 {index[-1].date()}，共 {len(index):,} 会话。"
             f"仓库价格匹配 {p['Close'].shape[1]} 只历史成分；时点名单最后 {index[n.gt(0)][-1].date()}，"
             f"样本资格满足 {int(valid.sum()):,} 日（{dates}），成分价覆盖中位数 {fmt(coverage[valid].median(), '.1%')}。",
             "- 个股组合收益为当日信号等权净收益。回撤是逐日盯市的组合最大回撤；"
             "卖出／试探规则缺长档，下面的横向比较只评估开仓。投入按该期袖套资金占比平均。",
             "", "| 周期 | 阶段 | 规则 | 批次／标的事件 | 净收益 | SPY 超额 | PIT 超额 | 上涨胜率 | 跑赢 SPY | 最大回撤 | 投入 | 退出代理数 |",
             "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    pairs, risk_checks = [], []
    fixed = pd.Series(.60, index=index)
    for h in HORIZONS:
        stocks, stale = return_panel(p, h)
        spy_ret, spy_stale = return_panel(benchmark, h)
        sp = spy_ret.SPY
        broad = stocks.where(eligible).mean(axis=1)
        for label, fold in phase(index, h).items():
            use = valid & fold
            results = {}
            for name, (bars, selected, cap_) in models.items():
                is_spy = bars is benchmark
                returns = spy_ret if is_spy else stocks
                missing = spy_stale if is_spy else stale
                trade = selected.mul(cap_.gt(0), axis=0)
                truth = returns.where(trade).loc[use]
                daily = truth.mean(axis=1)
                results[name] = daily
                _, draw, exposure = portfolio(bars, selected, cap_, use, h)
                values = [daily.mean(), daily.sub(sp).mean(), np.nan if is_spy else daily.sub(broad).mean(),
                          daily.dropna().gt(0).mean(), daily.sub(sp).dropna().gt(0).mean(), draw, exposure]
                lines.append(f"| {h} | {label} | {name} | {daily.count():,}／{int(truth.count().sum()):,} | "
                             + " | ".join(fmt(v, "+.2%" if i < 3 else ".2%") for i, v in enumerate(values))
                             + f" | {int((trade & missing).loc[use].sum().sum()):,} |")
            if label == "验证":
                for name, bars, selection in (("SPY", benchmark, full_spy), ("西蒙斯价格排序", p, top)):
                    for exposure_name, fraction in (("固定 60%", fixed), ("跟随闸门", cap)):
                        growth, draw, invested = portfolio(bars, selection, fraction, use, h)
                        risk_checks.append(f"| {h} | {name} | {exposure_name} | {growth:+.2%} | {draw:.2%} | {invested:.2%} |")
            base = results["西蒙斯价格排序代理"].sub(sp)
            duo = results["双确认代理"].sub(sp)
            control = results["规则池同数量 RS 对照"].sub(sp)
            comparisons = {
                "双确认 − 西蒙斯排序（同日）": paired_increment(duo, base, h),
                "双确认 − 规则池同数量 RS（同日）": paired_increment(duo, control, h),
                "有闸门 − 无闸门（同标的候选、空仓计 0）": paired_increment(
                    results["西蒙斯排序 + 6A 闸门"].fillna(0) * cap.reindex(base.index),
                    results["西蒙斯价格排序代理"].fillna(0), h),
            }
            for name, (n_pair, delta, t, p_adj) in comparisons.items():
                pairs.append(f"| {h} | {label} | {name} | {n_pair} | {fmt(delta, '+.2%')} | {fmt(t)} | {fmt(p_adj, '.4f')} |")
    lines += ["", "### 增量检验", "",
              "| 周期 | 阶段 | 配对 | 日期 | 差值 | NW t | 六重校正 p |",
              "|---:|---|---|---:|---:|---:|---:|", *pairs, "", "### 选择重叠与分工", ""]
    comparison_mask = valid & (index >= BOUNDARY)
    each = []
    for day in index[comparison_mask & gate]:
        r = rule.loc[day].where(eligible.loc[day])
        s = top.loc[day].where(eligible.loc[day])
        each.append(paired_overlap(r, s))
    stats = pd.DataFrame(each, columns=["n", "r", "s", "both", "disagree", "phi", "jac"])
    rho = cap[comparison_mask].corr(rule.sum(axis=1)[comparison_mask], method="spearman")
    lines += [f"- 验证期闸门开放 {len(stats):,} 日，规则候选中位 {fmt(stats.r.median(), '.0f')} 只，"
              f"排序候选 {fmt(stats.s.median(), '.0f')} 只，交集 {fmt(stats.both.median(), '.0f')} 只。"
              f"逐日 φ 中位 {fmt(stats.phi.median(), '.3f')}，Jaccard 中位 {fmt(stats.jac.median(), '.3f')}。",
              f"- 验证期闸门仓位档与闸门前规则候选数的日期层 Spearman ρ 为 {fmt(rho, '.3f')}。"
              f"满仓／半仓／不开放分别占 {fmt(cap[comparison_mask].eq(1).mean(), '.1%')}／"
              f"{fmt(cap[comparison_mask].eq(.5).mean(), '.1%')}／{fmt(cap[comparison_mask].eq(0).mean(), '.1%')}。"]
    lines += ["", "### 固定仓位诊断（探索性）", "",
              "观察回放平均投入约 59% 后，附做固定 60% 对照。它只用于解释回撤来源，未用于选择门槛。",
              "", "| 周期 | 候选 | 仓位方法 | 验证期累计净收益 | 最大回撤 | 平均投入 |",
              "|---:|---|---|---:|---:|---:|", *risk_checks]
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--members", required=True, type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spy = read_bars(ROOT / "data" / "kline" / "SPY.csv")
    inputs = ["data/kline", "data/signal_matrix", "data/signals", "data/resonance_board.csv", "docs/sixa.json"]
    source = subprocess.check_output(["git", "log", "-1", "--format=%H", "--", *inputs], cwd=ROOT, text=True).strip()
    digest = sha256(args.members.read_bytes()).hexdigest()
    lines = [f"- 归档数据最后提交 `{source}`，时点成分输入 SHA-256 `{digest}`。", "", *archive_report(ROOT, spy),
             *historical(ROOT, spy, args.members)]
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
