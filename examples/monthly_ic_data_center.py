"""Monthly walk-forward IC weights using the versioned data-center panel."""
from argparse import ArgumentParser
from hashlib import file_digest
from importlib import import_module
import json
from math import erfc, sqrt
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "examples")]
from quant_lab.backtest_utils import exit_prices, newey_west_t

legacy = import_module("51_simons_ic_monthly")
SPLIT = pd.Timestamp("2021-01-01")
FIRST = pd.Timestamp("2005-02-01")
FIELDS = ("Open", "High", "Low", "Close", "Volume", "RawClose")
MIN_NAMES = 2500
MIN_IC = 36
LOOKBACK = 60


def load_data(cache, manifest):
    info = json.loads(manifest.read_text(encoding="utf-8"))["files"]["spliced"]
    with cache.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != info["sha256_unzipped"]:
            raise ValueError("Spliced cache checksum differs from the data-center manifest")
    raw = pd.read_pickle(cache)
    meta, data = raw["metadata"], raw["prices"]
    if (meta.get("version") != 1 or meta.get("source") != "alpaca_spliced" or meta.get("feed") != "SIP"
            or meta.get("adjustment") != "splits_and_dividends"):
        raise ValueError("Expected the 2005 spliced data-center cache")
    spy = data["Close"]["SPY"].dropna().sort_index()
    valid_names = data["Close"].loc[spy.index].count().ge(20)
    eligible = valid_names[valid_names].index.difference(legacy.ETF)
    eligible = eligible[~eligible.str.startswith("XL")]
    if spy.index.min() > FIRST or len(eligible) < MIN_NAMES:
        raise ValueError(f"Incomplete data-center cache. SPY starts {spy.index.min():%Y-%m-%d}, usable stocks {len(eligible)}")
    p = {k: data[k].reindex(index=spy.index, columns=eligible).astype("float32") for k in FIELDS}
    return p, spy, info


def month_schedule(index):
    last = pd.Series(np.arange(len(index)), index=index).groupby(index.to_period("M")).last().to_numpy()
    # The final month needs an observed session in a later month to prove its last trading day.
    last = last[(last >= 252) & (last + 1 < len(index))]
    return [(index[i], i + 1, last[k+1] + 1 if k+1 < len(last) else None) for k, i in enumerate(last)]


def factor_snapshots(data, spy, dates):
    blocks = {}
    c = data["Close"]
    for start in range(0, len(c.columns), 128):
        names = c.columns[start:start+128]
        factors = legacy.signals(*(data[k][names] for k in FIELDS[:5]), spy)
        for key, values in factors.items():
            blocks.setdefault(key, []).append(values.reindex(dates).astype("float32"))
    return {key: pd.concat(pieces, axis=1) for key, pieces in blocks.items()}


def monthly_weights(history, exit_days, now):
    known = history.loc[exit_days.reindex(history.index).lt(now)].tail(LOOKBACK)
    strength = {}
    split = len(known) // 2
    for name, points in known.items():
        x = points.dropna()
        if (len(x) < MIN_IC or points.iloc[:split].mean() <= 0 or points.iloc[split:].mean() <= 0):
            continue
        t = newey_west_t(x, 3)
        if np.isfinite(t) and t > 0 and len(history.columns) * erfc(t / sqrt(2)) < .01:
            strength[name] = float(x.mean())
    total = sum(strength.values())
    return {name: value / total for name, value in strength.items()}


def floor_months(members, date):
    pos = members.index.searchsorted(date, side="left") - 1
    if pos < 0 or date > members.index[-1]:
        return frozenset()
    return members.iloc[pos]


def month_book(data, schedule, members):
    close, opens = data["Close"], data["Open"]
    dollar = (data["RawClose"] * data["Volume"]).rolling(20).median()
    pools = {"PIT 标普 500": {}, "约 3000 扩展池（描述）": {}}
    cover = []
    for date, entry, exit_ in schedule:
        has_price = data["RawClose"].loc[date].ge(5) & dollar.loc[date].gt(0)
        member_set = floor_months(members, date)
        mask = pd.Series(close.columns.isin(member_set), index=close.columns)
        actual = float(close.loc[date].notna()[mask].sum()) / len(member_set) if member_set else None
        cover.append({"date": str(date.date()), "pit_price_coverage": actual,
                      "pit_roster_size": len(member_set)})
        for name, eligibility in ((next(iter(pools)), has_price & mask if actual is not None and actual >= .60 else mask & False),
                                  (next(reversed(pools)), has_price)):
            eligible = eligibility & dollar.loc[date].ge(dollar.loc[date][eligibility].quantile(.20))
            chosen = eligible[eligible].index
            gross = pd.Series(dtype=float)
            proxy = 0
            if exit_ is not None and len(chosen):
                execute = opens.iloc[entry][chosen].dropna()
                execute = execute[execute.gt(0)]
                if len(execute):
                    ending = exit_prices(opens, close, entry, exit_, execute.index)
                    gross = (ending / execute - 1).replace([np.inf, -np.inf], np.nan).dropna()
                    proxy = int(opens.iloc[exit_][gross.index].isna().sum())
            pools[name][date] = (chosen, gross, proxy)
    return pools, cover


def date_ic(score, returns):
    both = pd.concat([score, returns], axis=1, join="inner").dropna()
    if len(both) < 40 or both.iloc[:, 0].nunique() < 2 or both.iloc[:, 1].nunique() < 2:
        return np.nan
    return float(both.iloc[:, 0].rank().corr(both.iloc[:, 1].rank()))


def spread(score, returns):
    ranked = score.loc[score.index.intersection(returns.index)].dropna()
    if len(ranked) < 40 or ranked.nunique() < 2:
        return np.nan
    q = ranked.rank(pct=True, method="first")
    return float(returns.loc[q[q > .8].index].mean() - returns.loc[q[q <= .2].index].mean() - .004)


def aggregate(ranks, weights):
    components = ranks.loc[:, list(weights)]
    w = pd.Series(weights)
    return components.mul(w, axis=1).sum(axis=1).div(components.notna().mul(w, axis=1).sum(axis=1).replace(0, np.nan))


def clean_value(x):
    return float(x) if np.isfinite(x) else None


def summary(items):
    data = pd.Series(items, dtype=float).dropna()
    return {"months": len(data), "mean": clean_value(data.mean()), "nw_t": clean_value(newey_west_t(data, 3))}


def evaluate_pool(book, features, exits, entries):
    dates = pd.DatetimeIndex(book)
    hist_ic = pd.DataFrame(np.nan, index=dates, columns=list(features))
    metrics, history = [], []
    for date, (universe, returns, proxies) in book.items():
        # Universe and rank inputs are selected without checking next-session fills.
        ranks = pd.DataFrame({name: f.loc[date, universe].rank(pct=True) for name, f in features.items()})
        ranks = ranks.loc[:, ranks.notna().sum().ge(40) & ranks.nunique().ge(2)]
        weights = monthly_weights(hist_ic, exits, date)
        current = {k: v for k, v in weights.items() if k in ranks}
        history.append({"date": str(date.date()), "weights": weights, "scored_weights": current,
                        "labels": len(returns), "universe": len(universe), "exit_proxies": proxies})
        excess = returns - returns.mean()
        for name in ranks:
            hist_ic.loc[date, name] = date_ic(ranks[name], excess)
        if current and not returns.empty:
            fit = aggregate(ranks, current)
            equal = aggregate(ranks, dict.fromkeys(current, 1.))
            common = fit.dropna().index.intersection(equal.dropna().index)
            fit, equal = fit.loc[common], equal.loc[common]
            phase = "发现" if exits.loc[date] < SPLIT else "验证" if entries.loc[date] >= SPLIT else "跨界"
            metrics.append((phase, date_ic(fit, excess), date_ic(equal, excess), spread(fit, returns), spread(equal, returns)))
    final = {}
    for phase, mask in (("发现", exits.lt(SPLIT)), ("验证", entries.ge(SPLIT) & exits.notna())):
        details = [r[1:] for r in metrics if r[0] == phase]
        labels = ("加权 IC", "等权 IC", "加权净多空", "等权净多空")
        final[phase] = {"单项": {f: summary(hist_ic.loc[mask, f]) for f in hist_ic},
                        "合成": {name: summary([row[i] for row in details]) for i, name in enumerate(labels)}}
    return {"结果": final, "每月": history, "最新": history[-1], "_ic": hist_ic}


def seal_review(result, entries, exits):
    """封存段复核（V2.0 任务 41 第 4 条）：每个待复核因子只算一次、登记一次。"""
    from quant_lab import research_protocol as rp
    pending = rp.pending_seal_reviews()
    pending = pending[pending["研究"] == "monthly_ic_data_center"] if not pending.empty else pending
    sealed = entries.ge(rp.SEAL_START) & exits.notna()
    done = []
    for _, row in pending.iterrows():
        label = str(row["研究族"]).split("·", 1)[-1]
        model = result["股票池"].get(label)
        if model is None or row["因子"] not in model["_ic"]:
            continue
        x = model["_ic"].loc[sealed.reindex(model["_ic"].index, fill_value=False), row["因子"]].dropna()
        if len(x) < 3:
            continue
        rp.check_window(exits[sealed].max(), final_review=True)
        s = summary(x)
        rp.register(family=row["研究族"], study=row["研究"], factor=row["因子"], phase="封存段",
                    start=rp.SEAL_START, end=exits[sealed].max(), n=s["months"], mean=s["mean"],
                    nw_t=s["nw_t"] if s["nw_t"] is not None else float("nan"), universe=label,
                    horizon=row["持有期"], note="晋级评审（每月自动，只复核一次）")
        done.append(row["因子"])
    out = ROOT / "shared" / "研究" / "封存段复核.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(rp.seal_report(), encoding="utf-8")
    print("封存段复核：本次", done or "无", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--finra", type=Path, help="finra_short.parquet：加暗池候选因子（2010 起）")
    parser.add_argument("--fundamentals", type=Path, help="fundamentals_pit.parquet：加 SEC 基本面候选因子（按申报日）")
    parser.add_argument("--research", action="store_true",
                        help="研究模式（V2.0 任务 41）：价格截到封存段之前，每个因子结果写入测试登记表；默认生产模式不变")
    parser.add_argument("--seal-review", action="store_true",
                        help="封存段复核：对登记表里取得晋级资格、还没复核过的单项因子，在封存段上算一次并登记（只能和生产模式一起用）")
    cfg = parser.parse_args()
    if cfg.research and cfg.seal_review:
        raise SystemExit("--research 和 --seal-review 不能同时用：研究模式看不到封存段")
    p, spy, provenance = load_data(cfg.cache, cfg.manifest)
    if cfg.research:
        from quant_lab import research_protocol as rp
        keep = spy.index < rp.SEAL_START
        spy = spy[keep]
        p = {k: v.loc[spy.index] for k, v in p.items()}
        print(f"研究模式：价格截到 {spy.index[-1].date()}（封存段 {rp.SEAL_START.date()} 起不用）", flush=True)
    members = legacy.load_members()
    if members is None or members.empty:
        raise SystemExit("PIT constituent history is required")
    schedule = month_schedule(spy.index)
    if len(schedule) < 36:
        raise SystemExit("Not enough completed calendar months")
    dates = pd.DatetimeIndex([row[0] for row in schedule])
    exits = pd.Series([spy.index[b] if b is not None else pd.NaT for _, _, b in schedule], index=dates)
    entries = pd.Series([spy.index[a] for _, a, _ in schedule], index=dates)
    features = factor_snapshots(p, spy, dates)
    from quant_lab import extra_factors as xf
    if cfg.finra and cfg.finra.exists():
        for k, v in xf.darkpool_factors(pd.read_parquet(cfg.finra), p["Close"], p["Volume"]).items():
            features[k] = v.reindex(dates)
        print("加入暗池候选因子", xf.DP_NAMES, flush=True)
    if cfg.fundamentals and cfg.fundamentals.exists():
        for k, v in xf.fundamental_factors(pd.read_parquet(cfg.fundamentals), dates, p["Close"].columns).items():
            features[k] = v
        print("加入基本面候选因子", xf.FA_NAMES, flush=True)
    cohorts, cover = month_book(p, schedule, members)
    result = {"状态": "观察", "价格清单": provenance, "价格起日": str(spy.index[0].date()),
              "价格末日": str(spy.index[-1].date()), "股票数": int(p["Close"].shape[1]),
              "PIT名单最后日期": str(members.index[-1].date()), "覆盖": cover,
              "股票池": {label: evaluate_pool(book, features, exits, entries) for label, book in cohorts.items()}}
    if cfg.research:
        rp.check_window(spy.index[-1])
        for label, model in result["股票池"].items():
            for phase, name in (("发现", "发现期"), ("验证", "验证期")):
                for fac, s in model["结果"][phase]["单项"].items():
                    if s["months"] and s["nw_t"] is not None:
                        rp.register(skip_duplicate=True, family=f"每月IC单项·{label}", study="monthly_ic_data_center", factor=fac,
                                    phase=name, start=spy.index[0] if name == "发现期" else SPLIT,
                                    end=SPLIT if name == "发现期" else spy.index[-1], n=s["months"],
                                    mean=s["mean"], nw_t=s["nw_t"], universe=label, horizon="1个月")
        ok = rp.promotable()
        print("进入晋级评审资格：", [] if ok.empty else ok[["研究族", "因子"]].values.tolist(), flush=True)
    if cfg.seal_review:
        seal_review(result, entries, exits)
    for model in result["股票池"].values():
        ic = model.pop("_ic", None)
        if ic is not None:   # 每个因子的逐月 IC（只含已成熟月份），给 AQMRE 衰减监测用
            model["每月IC"] = {f: {str(d.date()): float(v) for d, v in ic[f].dropna().items()} for f in ic}
    cfg.output.parent.mkdir(parents=True, exist_ok=True)
    temp = cfg.output.with_suffix(".tmp")
    temp.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)+"\n", encoding="utf-8")
    temp.replace(cfg.output)
    print("MONTHLY IC", result["股票数"], result["价格起日"], result["价格末日"],
          [(label, model["最新"]) for label, model in result["股票池"].items()], flush=True)


if __name__ == "__main__":
    main()
