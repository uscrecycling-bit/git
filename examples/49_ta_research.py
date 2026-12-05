"""Alpaca technical study T5–T10 and confirmation E1/E2/E5/E7."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import importlib
from math import erfc, sqrt
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "examples")]

from full_report import patterns
from quant_lab import alpaca_data, pro_model, ta_research as ta
from quant_lab.backtest_utils import newey_west_t
from scripts.flow_backfill import default_tickers

FIELDS = ("Open", "High", "Low", "Close", "Volume")
ETFS = "SPY QQQ XLC XLY XLP XLE XLF XLV XLI XLB XLRE XLK XLU".split()
SMOKE = "SPY QQQ NVDA TSLA GOOGL VST AAPL AMZN MSFT META AMD XLF XLK".split()


def histories(folder, symbol):
    path = ROOT / "data" / folder / f"{symbol}.csv"
    if not path.is_file():
        path = path.with_name(f"{symbol.replace('-', '.')}.csv")
    if not path.is_file():
        return pd.DataFrame()
    return pd.read_csv(path, index_col=0, parse_dates=True).sort_index()


def export_etfs(end):
    # Alpaca SIP has a documented 2016 start; the request retains the research plan's lower bound.
    panel = pro_model.download_prices(ETFS, "2005-01-01", end=str(end))
    out = ROOT / "data/kline_long"
    out.mkdir(parents=True, exist_ok=True)
    lines = ["# Alpaca 长期日线覆盖", "", "请求起日 2005-01-01。Alpaca SIP 最早自 2016 年提供，较晚成立的 ETF 按实际日期。",
             "", "| 标的 | 首日 | 末日 | 交易日 |", "|---|---|---|---:|"]
    for t in ETFS:
        d = pd.concat({k: panel[k][t] for k in FIELDS if t in panel[k]}, axis=1).dropna()
        d = d.loc[d.index < pd.Timestamp(end)]
        if d.empty:
            lines.append(f"| {t} | — | — | 0 |")
            continue
        d.to_csv(out / f"{t}.csv", index_label="日期")
        lines.append(f"| {t} | {d.index[0].date()} | {d.index[-1].date()} | {len(d)} |")
    (out / "覆盖.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("ETF EXPORT", sum(1 for t in ETFS if (out / f"{t}.csv").is_file()), flush=True)


def load_prices(tickers, start, end):
    date = str(end)
    frames = {k: [] for k in FIELDS}
    for n in range(0, len(tickers), 150):
        block = pro_model.download_prices(tickers[n:n+150], start, end=date)
        for k in FIELDS:
            frames[k].append(block[k].astype("float32"))
    prices = {k: pd.concat(v, axis=1).sort_index() for k, v in frames.items()}
    sessions = prices["Close"]["SPY"].dropna().index
    sessions = sessions[sessions < end]
    return {k: f.reindex(sessions) for k, f in prices.items()}


def evaluate_symbol(symbol, d, spy, is_pit, is_watched, t7_only=False):
    scope = is_pit.astype(int) + (~is_pit).astype(int) * (2 if is_watched else 0)
    observations = (ta.support_events(d, scope) if t7_only else
                    ta.generate(d, spy, histories("flow", symbol), histories("options_hist", symbol), patterns, scope))
    dates, rows, counts = d.index, [], {}
    labels = {(h, side): ta.forward(d, h, side) for h in ta.HORIZONS for side in (-1, 1)}
    for event in observations:
        if isinstance(event, dict):
            counts.update(event)
            continue
        i = event.signal
        if not (is_watched or bool(is_pit.iloc[i])):
            continue
        sample = "PIT" if is_pit.iloc[i] else "fixed_watch"
        if i + 1 >= len(dates):
            continue
        for h in ta.windows(event.test):
            exit_ = i + h
            if exit_ >= len(dates):
                counts["未成熟"] = counts.get("未成熟", 0) + 1
                continue
            phase = "发现" if dates[exit_] < ta.SPLIT else "验证" if dates[i+1] >= ta.SPLIT else None
            if phase is None:
                continue
            pnl, proxy = labels[h, event.side]
            value = pnl.iloc[i]
            if pd.isna(value):
                counts["无开盘成交"] = counts.get("无开盘成交", 0) + 1
                continue
            path = d.iloc[i+1:exit_+1]
            outcome = ta.evaluate_path(event, path)
            rows.append((event.test, event.group, phase, sample, dates[i], symbol, h, event.side, value,
                         bool(proxy.iloc[i]), outcome, event.match))
    return rows, counts


def breadth_coverage(by_ticker, sessions):
    # Compare all 158 requested names over each name's declared target window, not just available files.
    from scripts.flow_backfill import POWER, QUANTUM, TIER2, TIER2_ETF

    short = (set(TIER2) | set(TIER2_ETF)) - (set(POWER) | set(QUANTUM))
    anchor = min(pd.Timestamp("2026-12-04"), sessions[-1])
    n = total = 0
    for t in by_ticker:
        weeks = 120 if t in short else 365
        wanted = sessions[(sessions > anchor - pd.Timedelta(days=weeks)) & (sessions <= anchor)]
        f = histories("flow", t)
        filled = (ta.frame_on_calendar(f, wanted)["成交额"].gt(0).sum()
                  if not f.empty and "成交额" in f else 0)
        n += filled
        total += len(wanted)
    return n, total


def matched_comparisons(sample, key):
    if key.startswith("T7/"):
        paired = sample[sample.group.eq("触碰")].merge(sample[sample.group.eq("后续对照")],
                 on=["symbol", "match"], suffixes=("_hit", "_control"), validate="one_to_one")
        if not paired.empty:
            if not paired.date_control.gt(paired.date_hit).all():
                raise ValueError("T7 control must follow the touch")
            difference = paired.excess_hit - paired.excess_control
            yield "触碰−同股同月后续对照超额", difference.groupby(paired.date_hit).mean().dropna()
            known = paired.outcome_hit.isin(["守住", "跌破"]) & paired.outcome_control.isin(["守住", "跌破"])
            hold = paired.outcome_hit.eq("守住").astype(float) - paired.outcome_control.eq("守住").astype(float)
            yield "触碰−同股同月后续对照守住率", hold.where(known).groupby(paired.date_hit).mean().dropna()
        return
    per_day = sample.groupby(["date", "group"])["excess"].mean().unstack()
    if key == "T5":
        comparisons = [("高位−低位", ["高位"], ["低位"])]
    elif key.startswith("T6/"):
        comparisons = [("放量−不放量", ["放量"], ["不放量"])]
    elif key.startswith("E1/"):
        comparisons = [("确认−对照", ["确认"], ["对照"])]
    elif key.startswith(("E2/", "E5/")):
        comparisons = [("双确认−无", ["11"], ["00"]),
                       ("仅第一项−无", ["10"], ["00"]), ("仅第二项−无", ["01"], ["00"]),
                       ("双确认−仅第一项", ["11"], ["10"]), ("双确认−仅第二项", ["11"], ["01"])]
    elif key == "E7":
        groups = list(per_day.columns)
        positives = [g for g in groups if g != "1111"]
        comparisons = [("四项全中−其余", ["1111"], positives)]
        comparisons += [(f"剔除第 {i+1} 项", ["1111"], ["1111"[:i] + "0" + "1111"[i+1:]]) for i in range(4)]
    else:
        return
    if key.startswith("E1/"):
        flags = sample.loc[sample.outcome.isin(["失败", "守住"])].copy()
        flags["held"] = flags.outcome.eq("守住").astype(float)
        held = flags.groupby(["date", "group"])["held"].mean().unstack().reindex(columns=["确认", "对照"])
        yield "确认−对照守住率", (held["确认"] - held["对照"]).dropna()
    for name, yes, no in comparisons:
        left = per_day.reindex(columns=yes).mean(axis=1)
        right = per_day.reindex(columns=no).mean(axis=1)
        yield name, (left - right).dropna()


def pct(v):
    return f"{v:+.2%}" if np.isfinite(v) else "—"


def num(v):
    return f"{v:.2f}" if np.isfinite(v) else "—"


def render_report(frame, counts, metadata, group):
    filters = {"B": ("T5", "T6", "T7", "T8"), "C": ("T9", "T10"), "E": ("E1", "E2", "E5", "E7")}[group]
    subset = frame.loc[frame.test.str.split("/").str[0].isin(filters)]
    lines = [f"# 技术研究 {group} 组 · 2026-12-05", "", metadata["headline"],
             f"- Alpaca 价格会话 {metadata['first']} 至 {metadata['last']}，价格可用标的 {metadata['symbols']}。",
             f"- PIT 名单截至 {metadata['pit']}，扩展名单只作描述。代理退出数 {int(subset.proxy.sum())}。",
             ""]
    if not metadata.get("t7_only"):
        lines.append(f"- 逐笔文件覆盖 {metadata['coverage'][0]}/{metadata['coverage'][1]} 个期望标的交易日。覆盖不足时逐笔结果作观察。")
    if metadata.get("t7_only"):
        lines += ["- 对照在触碰后至少 10 个交易日，同股同月按当日首次符合要求的非触碰日配对。",
                  "- 原始触碰和配对数包含未成熟结果。",
                  *[f"- {k} {v}" for k, v in sorted(counts.items()) if k.startswith("T7/")]]
    if group == "E":
        lines += [f"- {k} {v}" for k, v in sorted(counts.items()) if k.startswith("E")]
    lines += ["", "| 检验 | 组 | 阶段 | 股票池 | 周期 | 样本 / 日期 | 胜率 | 平均超额 | 日期 NW t | 路径结果 |",
              "|---|---|---|---|---:|---:|---:|---:|---:|---|"]
    for (test, bucket, phase, pool, h), rows in subset.groupby(["test", "group", "phase", "sample", "h"]):
        daily = rows.groupby("date")["excess"].mean().dropna()
        t = newey_west_t(daily, h-1) if len(daily) >= max(60, h) else np.nan
        path = "、".join(f"{k} {v}（{v/len(rows):.0%}）" for k,v in rows.outcome.value_counts().items() if k)
        lines.append(f"| {test} | {bucket} | {phase} | {pool} | {h} | {len(rows)} / {len(daily)} | "
                     f"{rows.value.gt(0).mean():.1%} | {pct(daily.mean())} | {num(t)} | {path or '—'} |")

    lines += ["", "## 配对及同日比较", "",
              "| 检验 | 周期 | 比较 | 发现日期 / 超额 | 验证日期 / 超额 | 验证 t | 校正 p | 结论 |",
              "|---|---:|---|---:|---:|---:|---:|---|"]
    for (test, h), rows in subset.loc[subset["sample"].eq("PIT")].groupby(["test", "h"]):
        phases = {ph: dict(matched_comparisons(rows.loc[rows.phase.eq(ph)], test)) for ph in ("发现", "验证")}
        for name in sorted(phases["发现"].keys() | phases["验证"].keys()):
            early, late = (phases[ph].get(name, pd.Series(dtype=float)) for ph in ("发现", "验证"))
            t = newey_west_t(late, h-1) if len(late) >= 60 else np.nan
            p = min(1., 100 * erfc(abs(t) / sqrt(2))) if np.isfinite(t) else np.nan
            good = (not metadata["smoke"] and len(early) >= 60 and p < .01 and early.mean() * late.mean() > 0
                    and late.mean() > 0 and (not test.startswith(("E1", "E5", "E7")) or metadata["ratio"] >= .9))
            p_text = f"{p:.4g}" if np.isfinite(p) else "—"
            lines.append(f"| {test} | {h} | {name} | {len(early)} / {pct(early.mean())} | "
                         f"{len(late)} / {pct(late.mean())} | {num(t)} | {p_text} | {'待复核' if good else '观察'} |")
    if group == "E":
        lines += ["", "## E7 确认数量", ""]
        e7 = subset.loc[subset.test.eq("E7")].copy()
        if len(e7):
            e7["确认数"] = e7.group.str.count("1")
            for (phase, pool, h), rows in e7.groupby(["phase", "sample", "h"]):
                stats = rows.groupby("确认数").agg(n=("value", "size"), win=("value", lambda s: s.gt(0).mean()),
                                                   excess=("excess", "mean")).reindex(range(5))
                win, excess = stats.win, stats.excess
                monotonic = stats.notna().all().all() and win.is_monotonic_increasing and excess.is_monotonic_increasing
                encoded = "、".join(f"{i} 项 n={int(r.n)} 胜率 {r.win:.1%} 超额 {pct(r.excess)}"
                                  for i,r in stats.dropna().iterrows())
                lines.append(f"- {phase} / {pool} / {h} 日：{encoded}。两项指标均单调：{'是' if monotonic else '未显示'}。")
        else:
            lines.append("- 没有四项确认同时可观察并已成熟的记录。")
    return "\n".join(lines) + "\n"


def main(args):
    os.environ["PRICE_SOURCE"] = "alpaca"
    end = pd.Timestamp.now(tz=alpaca_data.NY).normalize().tz_localize(None)
    if args.export_etfs:
        export_etfs(end)
    if args.export_only:
        return
    legacy = importlib.import_module("18_honest_eval")
    history = legacy.load_members()
    if history is None or history.empty:
        raise SystemExit("必须有日期明确的标普 PIT 成分。")
    history = history.sort_index()
    fixed = {p.stem for p in (ROOT / "data/kline").glob("*.csv")}
    ever = set().union(*history.loc[history.index >= pd.Timestamp("2015-01-01"), "set"])
    # Include SPY independently as the common calendar.
    names = set(SMOKE) if args.smoke else ever | fixed | {"SPY"}
    listed = ["SPY", *sorted(names - {"SPY"})]
    prices = load_prices(listed, "2024-01-01" if args.smoke else "2005-01-01", end)
    sessions = prices["Close"].index
    columns = prices["Close"].columns
    members = legacy.make_mask(history)(sessions, columns).shift(1, fill_value=False)
    members.loc[members.index > history.index.max()] = False
    # Use the PIT cross-section for the full benchmark, SPY only in the smoke test.
    benchmark = {}
    for h in ((5, 10) if args.t7_only else ta.HORIZONS):
        for side in ((1,) if args.t7_only else (-1, 1)):
            rets, _ = ta.forward(prices, h, side)
            pool = rets.where(members)
            benchmark[h, side] = rets["SPY"] if args.smoke else pool.mean(axis=1).where(pool.count(axis=1).ge(30))
    tasks = []
    for name in columns:
        if not members[name].any() and name not in fixed:
            continue
        d = pd.DataFrame({k: prices[k][name] for k in FIELDS})
        if d["Close"].count() >= 89:
            tasks.append((name, d, prices["Close"]["SPY"], members[name], name in fixed, args.t7_only))
    merged, counters = [], {}
    with ProcessPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as executor:
        futures = [executor.submit(evaluate_symbol, *task) for task in tasks]
        for i, future in enumerate(futures, 1):
            rows, counts = future.result()
            merged.extend(rows)
            for key,num in counts.items():
                counters[key] = counters.get(key, 0) + num
            if i % 50 == 0:
                print(f"SCORED {i}/{len(tasks)}", flush=True)
    events = pd.DataFrame(merged, columns=["test", "group", "phase", "sample", "date", "symbol", "h", "side", "value", "proxy", "outcome", "match"])
    events["excess"] = np.nan
    for (h, side), rows in events.groupby(["h", "side"]):
        events.loc[rows.index, "excess"] = rows.value.to_numpy() - benchmark[h, side].reindex(rows.date).to_numpy()
    expected = default_tickers()
    coverage = (0, 0) if args.t7_only else breadth_coverage(expected, sessions)
    samples = len(events)
    meta = {"smoke": args.smoke, "t7_only": args.t7_only, "headline": "真实链路验收，样本有限，SPY 仅作验收基准，结果只描述。"
            if args.smoke else "全量研究。发现和验证分段结果列示，扩展池仅供描述。",
            "first": str(sessions[0].date()), "last": str(sessions[-1].date()), "symbols": len(tasks),
            "coverage": coverage, "ratio": coverage[0] / coverage[1] if coverage[1] else 0,
            "pit": str(history.index.max().date())}
    for group in ("B" if args.t7_only else "BCE"):
        path = ROOT / ("shared/研究/技术研究-T7修正-2026-12-05.md" if args.t7_only
                       else f"shared/研究/技术研究-{group}-2026-12-05.md")
        path.write_text(render_report(events, counters, meta, group), encoding="utf-8")
    print("TA RESEARCH", "smoke" if args.smoke else "full", "symbols", len(tasks), "events", samples,
          "counts", events.groupby(events.test.str.split("/").str[0]).size().to_dict(),
          "flow-covered", coverage, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--t7-only", action="store_true")
    parser.add_argument("--export-etfs", action="store_true")
    parser.add_argument("--export-only", action="store_true")
    main(parser.parse_args())
