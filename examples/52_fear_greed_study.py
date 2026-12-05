"""F0 daily v3 history, F4 stock distress and F5 market confirmations."""
import argparse
import importlib
import json
import os
from pathlib import Path
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "examples")]
from quant_lab import alpaca_data as ad, fear_greed as fg, fear_greed_study as study
from quant_lab import fundamentals_pit as fp, pro_model as pm, sec_edgar as sec
from quant_lab.data import load_fred

breadth = importlib.import_module("43_breadth_market")
ROSTER = importlib.import_module("18_honest_eval")
DATA = ROOT / "data"
START = "2016-01-01"
MARKET = {"SPY", "IEF", "HYG", "LQD"}
MAG7 = {"AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA"}
MARKET_CORE = ["市场动量", "新高新低", "上涨/下跌成交量广度", "市场波动", "避险需求", "高收益债需求"]


def archive(path, field, index):
    if not path.is_file():
        return pd.Series(np.nan, index=index)
    frame = pd.read_csv(path, index_col=0, parse_dates=True)
    return pd.to_numeric(frame[field], errors="coerce") if field in frame else pd.Series(np.nan, index=index)


def group_flow(index, names):
    inputs = {t: archive(DATA / "flow" / f"{t}.csv", "大单净买", index) for t in sorted(names)}
    panel = pd.DataFrame(inputs, index=index)
    net = panel.sum(axis=1, min_count=int(np.ceil(.9 * len(names)))) if names else pd.Series(np.nan, index=index)
    return (net.gt(0) & net.shift().le(0)).where(net.notna() & net.shift().notna())


def market_history(px, members):
    close = px["Close"]
    index = close.index
    vix = archive(DATA / "macro" / "vol_family.csv", "VIX", index)
    try:
        vix = load_fred("VIXCLS", START).combine_first(vix)
        print("VIX FRED", vix.count(), flush=True)
    except Exception as exc:
        print(f"FRED VIX unavailable, using archived VIX: {type(exc).__name__}", flush=True)
    pc = archive(DATA / "options_feat" / "SPY.csv", "PC_量", index)
    raws = fg.raw_market_components(close, px["Volume"], members, study.option_asof(vix, index),
                                    study.option_asof(pc, index, carry=7))
    market = study.historical_scores(raws, fg.market_score, MARKET_CORE)
    market["valid_pit"] = members.any(axis=1)
    return market


def stock_history(px, members, watch):
    c, v = px["Close"], px["Volume"]
    rows, scores, stages = [], {}, {}
    for symbol in members.columns.union(pd.Index(sorted(watch))).intersection(c.columns):
        in_pit = members.get(symbol, pd.Series(False, index=c.index))
        if not in_pit.any() and symbol not in watch:
            continue
        # Keep a consistent market-session clock even when a symbol has missing bars.
        stock = pd.DataFrame({"Close": c[symbol], "Volume": v[symbol]})
        stock.loc[stock.Close.isna()] = np.nan
        opt = pd.read_csv(DATA / "options_hist" / f"{symbol}.csv", index_col=0, parse_dates=True) if (
            DATA / "options_hist" / f"{symbol}.csv").is_file() else None
        if opt is not None:
            opt = opt.reindex(stock.index).shift()
        raw = fg.raw_stock_components(stock, opt)
        raw["20日风险偏好"] = stock.Close.pct_change(20, fill_method=None) - c.SPY.pct_change(20, fill_method=None)
        core = [k for k in raw if k not in {"PutCall(反向)", "下跌保险(反向)"}]
        history = study.historical_scores(raw, fg.score, core)
        history.loc[stock.Close.isna(), ["score", "research_score"]] = np.nan
        scores[symbol] = history.research_score
        stages[symbol] = study.stage(stock.Close.dropna()).reindex(c.index)
        history["stage"] = stages[symbol]
        history["in_pit"] = in_pit
        history["watchlist"] = symbol in watch
        history["ticker"] = symbol
        rows.append(history.loc[stock.Close.notna() & (in_pit | (symbol in watch))])
    if not rows:
        raise ValueError("No point-in-time constituent or watch-list histories")
    output = pd.concat(rows).rename_axis("date").reset_index()
    return output, pd.DataFrame(scores, index=c.index), pd.DataFrame(stages, index=c.index)


def sec_inputs(symbols, dates, sectors):
    ann, distress, shares = {}, {}, {}
    table = json.loads(sec._get("https://www.sec.gov/files/company_tickers.json"))
    cik = {x["ticker"].upper().replace(".", "-"): int(x["cik_str"]) for x in table.values()}
    print("SEC mapped", len(set(symbols) & set(cik)), "/", len(symbols), flush=True)
    for i, ticker in enumerate(symbols, start=1):
        if ticker not in cik:
            continue
        try:
            facts = sec.fetch_company_facts_by_cik(cik[ticker])
            ann[ticker] = fp.annual_events(facts)
            if sectors.get(ticker) in {"XLI", "XLB", "XLK", "XLY", "XLP", "XLE", "XLV", "XLC", "XLU"}:
                distress[ticker] = study.distress_events(facts)
                shares[ticker] = fp.shares_events(facts)
        except Exception as exc:
            print(f"SEC {ticker}: {type(exc).__name__}", flush=True)
        if i % 100 == 0:
            print("SEC processed", i, flush=True)
    quality = study.next_session_inputs(ann, "盈利能力", dates).reindex(columns=symbols)
    base = study.next_session_inputs(distress, "base", dates).reindex_like(quality)
    debt = study.next_session_inputs(distress, "liabilities", dates).reindex_like(quality)
    stock_shares = study.next_session_inputs(shares, "shares", dates).reindex_like(quality)
    return quality, {"base": base, "liabilities": debt}, stock_shares


def format_test(horizon, discovered, validated):
    a, b, delta, t = validated
    d1, d2, d, _ = discovered
    return (f"| {horizon} | {d1}/{d2} | {d:+.2%} | {a}/{b} | {delta:+.2%} | {t:.2f} | "
            + ("待复核 |" if study.passes(discovered, validated) else "观察 |"))


def stock_research(px, members, scores, stage, quality, z, sectors):
    index = scores.index
    eligible = members.reindex_like(scores).fillna(False).astype(bool)
    q_pct = quality.where(eligible).rank(axis=1, pct=True)
    q_pct = q_pct.where(quality.where(eligible).count(axis=1).ge(100), axis=0)
    distress = q_pct.le(.2) | z.lt(1.8)
    clean = q_pct.gt(.2) & z.ge(1.8)
    signal = scores.apply(lambda s: study.spaced(study.turn(s) & eligible[s.name])) & eligible
    groups = {"筛除困境后": signal & clean, "确认困境": signal & distress,
              "困境资料不足": signal & ~(clean | distress), "全部消退": signal}
    groups.update({f"行业 {sector}": signal & clean & pd.Series(sectors).reindex(scores.columns).eq(sector)
                   for sector in sorted(set(sectors.values()))})
    groups.update({f"阶段 {n}": signal & clean & stage.eq(n) for n in (1, 2, 3, 4)})
    lines = ["# F4 个股恐慌消退与困境过滤", "",
             f"- PIT 恐慌消退事件（含未成熟）：{int(signal.sum().sum())}，"
             f"非困境 {int(groups['筛除困境后'].sum().sum())}，困境 {int(groups['确认困境'].sum().sum())}，"
             f"资料不足 {int(groups['困境资料不足'].sum().sum())}。",
             f"- 可观察的 PIT 盈利能力标的日 {int((quality.notna() & eligible).sum().sum()):,}；"
             f"Altman Z 标的日 {int((z.notna() & eligible).sum().sum()):,}。", "",
             "| 周期 | 阶段 | 分组 | 事件 | 日期 | 对 PIT 超额 | NW t |",
             "|---:|---|---|---:|---:|---:|---:|"]
    decisions = []
    for horizon in study.HORIZONS:
        net = study.net_returns(px["Open"], px["Close"], horizon).reindex_like(scores)
        base = net.where(eligible).mean(axis=1)
        excess = net.sub(base, axis=0)
        tests = {}
        for phase, mask in study.phase_dates(index, horizon).items():
            group_returns = {}
            for label, group in groups.items():
                values = excess.where(group).loc[mask]
                n, days, mean, t = study.daily_stats(values, horizon)
                group_returns[label] = values.mean(axis=1)
                lines.append(f"| {horizon} | {phase} | {label} | {n} | {days} | {mean:+.2%} | {t:.2f} |")
            clean_day = group_returns["筛除困境后"]
            distressed_day = group_returns["确认困境"]
            both = clean_day.notna() & distressed_day.notna()
            tests[phase] = study.difference(clean_day.where(both), distressed_day.where(both), horizon)
        decisions.append(format_test(horizon, tests["发现"], tests["验证"]))
    return lines + ["", "## 困境筛选增量（筛选后减确认困境）", "",
                    "| 周期 | 发现日期 双组 | 发现差 | 验证日期 双组 | 验证差 | NW t | 状态 |",
                    "|---:|---:|---:|---:|---:|---:|---|", *decisions]


def market_research(px, members, market, watch):
    close = px["Close"]
    index = close.index
    signals = study.technical_confirmations(pd.DataFrame({k: px[k].SPY for k in ("Close", "Low", "Volume")}))
    breadth_data = breadth.breadth_series(close.reindex(columns=members.columns), members)
    ready = close.reindex(columns=members.columns).rolling(200, min_periods=150).mean().notna()
    cover = (ready & close.reindex(columns=members.columns).notna() & members).sum(axis=1) / members.sum(axis=1).replace(0, np.nan)
    above = breadth_data["站上200日占比"]
    signals["F5a-广度"] = above.le(.20).where(above.notna() & cover.ge(.8))
    signals["F5b-任一"] = signals["F5b-5日线"] | signals["F5b-底背离"] | signals["F5b-弹簧"]
    signals["F5c-七巨头"] = group_flow(index, MAG7)
    signals["F5c-关注名单"] = group_flow(index, watch)
    pc = archive(DATA / "macro" / "cboe_pc.csv", "总P/C", index)
    signals["F5d-Cboe"] = cboe_confirm(pc, index)
    panic = study.spaced(study.turn(market.research_score))
    greed = study.spaced(study.turn(market.research_score, upwards=False))
    lines = ["# F5 大盘恐惧贪婪与确认信号", "",
             f"- 严格预热后恐慌消退 {int(panic.sum())} 次、贪婪回落 {int(greed.sum())} 次（包括未成熟）。",
             "- 比较以相同可观察样本内有无确认分组；贪婪端收益方向取反，以少持有评估。",
             "- 表中无样本或统计不可估时显示 nan。", ""]
    for name, confirm in sorted(signals.items()):
        base = greed if name.startswith("F5e") else panic
        lines += confirmation_lines(name, confirm, base, px["Open"].SPY, close.SPY)
    return lines


def cboe_confirm(observed, index):
    pc = study.option_asof(observed, index)
    threshold = pc.shift(2).rolling(252, min_periods=126).quantile(.90)
    return (pc.shift().ge(threshold) & pc.lt(pc.shift())).where(
        pc.notna() & pc.shift().notna() & threshold.notna())


def confirmation_lines(name, confirm, base, opens, close):
    yes, no = base & confirm.eq(True), base & confirm.eq(False)
    lines = [f"## {name}", "",
              f"- 可观察 {int((base & confirm.notna()).sum())}/{int(base.sum())} 次，确认 {int(yes.sum())} 次。", "",
              "| 周期 | 发现日期 双组 | 发现差 | 验证日期 双组 | 验证差 | NW t | 状态 |",
              "|---:|---:|---:|---:|---:|---:|---|"]
    for horizon in study.HORIZONS:
        ret = study.net_returns(opens, close, horizon)
        if name.startswith("F5e"):
            ret = -ret
        result = {phase: study.difference(ret.where(yes).loc[mask], ret.where(no).loc[mask], horizon)
                  for phase, mask in study.phase_dates(close.index, horizon).items()}
        lines.append(format_test(horizon, result["发现"], result["验证"]))
    lines += ["", "| 周期 | 阶段 | 确认净回报 | 未确认净回报 |", "|---:|---|---:|---:|"]
    for horizon in study.HORIZONS:
        ret = study.net_returns(opens, close, horizon)
        for phase, mask in study.phase_dates(close.index, horizon).items():
            lines.append(f"| {horizon} | {phase} | {ret.loc[yes & mask].mean():+.2%} | "
                         f"{ret.loc[no & mask].mean():+.2%} |")
    lines.append("")
    return lines


def write_lines(path, lines):
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", default="2026-12-04")
    parser.add_argument("--sample", nargs="+")
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--history-only", action="store_true")
    parser.add_argument("--price-checkpoint", type=Path)
    args = parser.parse_args()
    os.environ["PRICE_SOURCE"] = "alpaca"
    watch = {ln.split("#")[0].strip().upper() for ln in (ROOT / "watchlist.txt").read_text(encoding="utf-8").splitlines()}
    watch = {t for t in watch if t.replace("-", "").replace(".", "").isalnum()}
    roster = ROSTER.load_members()
    if roster is None or roster.empty:
        raise SystemExit("PIT constituent archive is required")
    roster = roster.sort_index()
    first = max(0, roster.index.searchsorted(pd.Timestamp(START), side="right") - 1)
    roster = roster.iloc[first:].copy()
    names = set().union(*roster["set"])
    if args.sample:
        names.intersection_update(args.sample)
        watch.intersection_update(args.sample)
    end = (pd.Timestamp(args.session) + pd.Timedelta(days=1)).date().isoformat()
    symbols = sorted(names | watch)
    if args.price_checkpoint and args.price_checkpoint.is_file():
        os.environ["PRICE_CACHE"] = str(args.price_checkpoint)
    px = pm.download_prices(sorted(set(symbols) | MARKET), START, end=end)
    if args.price_checkpoint and not args.price_checkpoint.is_file():
        pd.to_pickle({"metadata": {"version": 1, "source": "alpaca", "feed": "SIP",
                                  "adjustment": "splits_and_dividends"}, "prices": px}, args.price_checkpoint)
    if not MARKET.issubset(px["Close"].columns):
        raise SystemExit("Missing required Alpaca market proxies")
    index = px["Close"].SPY.dropna().loc[:args.session].index
    px = {k: v.reindex(index) for k, v in px.items()}
    last_roster = roster.index.max()
    roster.index += pd.Timedelta(days=1)
    members = breadth.member_mask(roster, index, sorted(names - MARKET))
    members.loc[index > last_roster] = False
    market = market_history(px, members)
    history, scores, stage = stock_history(px, members, watch)
    target = args.output / "data" / "fear_greed"
    notes = args.output / "shared" / "研究"
    target.mkdir(parents=True, exist_ok=True)
    notes.mkdir(parents=True, exist_ok=True)
    market.rename_axis("date").round(5).to_csv(target / "history_market.csv")
    continuous = history.select_dtypes(include="floating").columns.difference(["stage"])
    history[continuous] = history[continuous].round(4).astype("float32")
    history.to_parquet(target / "history_stocks.parquet", compression="zstd", index=False)
    write_lines(notes / "恐惧贪婪研究-F0-2026-12-05.md", [
        "# F0 历史恐惧贪婪档案", "",
        f"- Alpaca SIP：{index[0].date()} 至 {index[-1].date()}，大盘 {len(index):,} 个交易日，"
        f"个股 {len(history):,} 条派生记录、{history.ticker.nunique()} 只。",
        f"- PIT 名单最后日期 {last_roster.date()}。市场完整六核心分 {int(market.research_score.count()):,} 日，"
        f"SPY Put/Call 分项 {int(market[study.MARKET_OPTION].count()):,} 日，"
        f"个股固定核心分 {int(history.research_score.count()):,} 条。",
        "- score 为当日可用分项的现行 v3；research_score 为完整 756 日预热后的固定核心分。"
        "七项单列，后缀 _warmed 表示该分项已满足完整预热。缺失保留为空。",
        "- 市场价格和个股均用 Alpaca SIP。波动使用滞后一日 VIX；大盘期权项沿用 SPY 数据。"
        "名单到期后停止发布 PIT 广度，不外推。Cboe 总 Put/Call 仅用于 F5d。",
        "- history_stocks.parquet 按 date、ticker 组织，含 in_pit、watchlist、stage、分数和分项。"])
    print("F0 HISTORY", len(index), len(history), history.ticker.nunique(), flush=True)
    if args.history_only:
        return
    sectors_path = DATA / "sector_map.csv"
    sectors = pd.read_csv(sectors_path, index_col=0).iloc[:, 0].dropna().to_dict()
    if not os.getenv("SEC_USER_AGENT"):
        raise SystemExit("F4 requires SEC_USER_AGENT")
    stocks = scores.columns.intersection(members.columns)
    # Altman market capitalization requires original unadjusted prices and contemporaneous shares.
    def price_inputs():
        bars = ad.bars([t.replace("-", ".") for t in stocks], START, end, adjustment="raw")
        close = pd.DataFrame({t.replace(".", "-"): d.Close for t, d in bars.items()})
        close.index = pd.DatetimeIndex(close.index).tz_localize(None).normalize()
        return close

    with ThreadPoolExecutor(max_workers=1) as pool:
        quote_job = pool.submit(price_inputs)
        quality, balance, shares = sec_inputs(list(stocks), index, sectors)
        unadjusted = quote_job.result().reindex_like(quality)
    z = balance["base"] + .6 * unadjusted * shares.where(shares.gt(0)) / balance["liabilities"]
    if not args.sample and not quality.notna().any().any():
        raise SystemExit("SEC returned no PIT profitability observations")
    output4 = stock_research(px, members, scores, stage, quality.reindex_like(scores), z.reindex_like(scores), sectors)
    output5 = market_research(px, members, market, watch)
    write_lines(notes / "恐惧贪婪研究-F4-2026-12-05.md", output4)
    write_lines(notes / "恐惧贪婪研究-F5-2026-12-05.md", output5)
    print("F4/F5 STUDY", output4[2], output5[2], flush=True)


if __name__ == "__main__":
    main()
