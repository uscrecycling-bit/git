"""Point-in-time Luk/VCP event study with native risk exits and matched random entries."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import math
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "examples")]
from quant_lab import alpaca_data, pro_model, scanners
from quant_lab.backtest_utils import newey_west_t

FIELDS = ("Open", "High", "Low", "Close", "Volume")
SPLIT = pd.Timestamp("2023-01-03")
COST = .001
CAP = 120
KINDS = ("突破", "EP跳空", "回踩收回", "VCP突破")


def eligible_pool(prices):
    close = prices["Close"]
    vol = (close * prices["Volume"]).rolling(20).mean()
    adr = (prices["High"] / prices["Low"] - 1).rolling(20).mean()
    rank = (close / close.shift(63) - 1).rank(axis=1, pct=True)
    return close.ge(10) & vol.ge(20_000_000) & adr.ge(.05) & rank.ge(.90)


def environments(spy, breadth, ratio):
    below = breadth.le(.40)
    reset = pd.Series(False, index=breadth.index)
    armed = False
    for day, level in breadth.dropna().items():
        if below.loc[day]:
            armed = True
        if level >= .50 and armed:
            reset.loc[day], armed = True, False
    recovered = ratio.le(1) & ratio.shift().gt(1)
    return {"A_all": pd.Series(True, index=spy.index),
            "B_trend": spy.gt(spy.rolling(200).mean()),
            "C_panic_recovery": recovered.rolling(60, min_periods=1).max().gt(0) & ratio.notna(),
            "D_breadth_recovery": reset.rolling(40, min_periods=1).max().gt(0) & breadth.notna()}


def atr(prices):
    previous = prices["Close"].shift()
    high, low = prices["High"], prices["Low"]
    ranges = np.maximum(high - low, np.maximum((high - previous).abs(), (low - previous).abs()))
    return ranges.ewm(alpha=1/14, adjust=False, min_periods=14).mean()


def simulate(opens, lows, closes, trail, i, known_atr, fixed=False):
    start = i + 1
    n = len(opens)
    if start >= n or not np.isfinite(known_atr) or known_atr <= 0:
        return None
    entry = opens[start]
    if not np.isfinite(entry) or entry <= 0:
        return None
    risk = min(known_atr, entry * .08)
    stop = entry - risk
    # Exit at the open after exactly H open-to-open holding sessions.
    end = start + (20 if fixed else CAP)
    last = entry
    exit_due = False
    for j in range(start, min(end + 1, n)):
        open_ = opens[j]
        if not np.isfinite(open_):
            # A temporary missing session does not prove a delisting.
            if j == end:
                return j, (last * (1 - COST) - entry * (1 + COST)) / risk
            continue
        if exit_due or open_ <= stop or j == end:
            return j, (open_ * (1 - COST) - entry * (1 + COST)) / risk
        if lows[j] <= stop:
            return j, (stop * (1 - COST) - entry * (1 + COST)) / risk
        if np.isfinite(closes[j]):
            last = closes[j]
        if j == start and np.isfinite(lows[j]):
            stop = max(stop, lows[j])
        exit_due = not fixed and np.isfinite(trail[j]) and last < trail[j]
    return None


def compare(prices, pool, modes):
    close = prices["Close"]
    idx = close.index
    signals = {**scanners.luk_signals(prices), **scanners.vcp_signals(prices)}
    ema = {n: scanners.ema(close, n).to_numpy() for n in (9, 21)}
    rang = atr(prices).to_numpy()
    o, l, c = (prices[k].to_numpy() for k in ("Open", "Low", "Close"))
    pools = pool.to_numpy()
    rng = np.random.default_rng(20261205)
    rows = []
    for kind in KINDS:
        hits = (signals[kind] & pool).to_numpy()
        pairs = []
        for i in np.flatnonzero(hits.any(axis=1)):
            observed = np.flatnonzero(hits[i])
            # Never let an event ticker leak into the same-day random control set.
            eligible_controls = np.flatnonzero(pools[i] & ~hits[i])
            if len(eligible_controls) < len(observed):
                continue
            controls = rng.choice(eligible_controls, size=len(observed), replace=False)
            for obs, control in zip(observed, controls):
                pairs.append((i, obs, control))
        for i, obs, control in pairs:
            trail = ema[21 if kind == "VCP突破" else 9]
            for fixed in (False, True):
                real = simulate(o[:, obs], l[:, obs], c[:, obs], trail[:, obs], i, rang[i, obs], fixed)
                rand = simulate(o[:, control], l[:, control], c[:, control], trail[:, control], i, rang[i, control], fixed)
                if real is None or rand is None:
                    continue
                phase = "discovery" if max(idx[real[0]], idx[rand[0]]) < SPLIT else "validation" if idx[i+1] >= SPLIT else None
                if phase is None:
                    continue
                for name, enabled in modes.items():
                    if enabled.iloc[i]:
                        rows.append((phase, kind, name, fixed, idx[i], close.columns[obs],
                                     close.columns[control], real[1], rand[1]))
    return pd.DataFrame(rows, columns=["phase", "pattern", "mode", "fixed", "date", "ticker", "control",
                                       "native", "random"])


def source(tickers, start):
    prices = {k: [] for k in FIELDS}
    for i in range(0, len(tickers), 180):
        p = pro_model.download_prices(tickers[i:i+180], start)
        for k in FIELDS:
            prices[k].append(p[k].astype("float32"))
    combined = {k: pd.concat(v, axis=1).sort_index() for k, v in prices.items()}
    dates = combined["Close"]["SPY"].dropna().index
    today = pd.Timestamp.now(tz=alpaca_data.NY).normalize().tz_localize(None)
    return {k: v.reindex(dates[dates < today]) for k, v in combined.items()}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_members(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path, parse_dates=["date"])
    if not {"date", "tickers"}.issubset(raw.columns):
        raise ValueError("PIT membership file needs date,tickers")
    raw["set"] = raw.tickers.astype(str).str.replace(".", "-", regex=False).str.split(",").apply(frozenset)
    return raw[["date", "set"]].drop_duplicates("date", keep="last").set_index("date")


def summaries(result: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if result.empty:
        return pd.DataFrame(columns=["phase", "pattern", "mode", "fixed", "pairs", "dates", "mean_r", "win_rate", "payoff", "random_r", "edge", "nw_t", "p"])
    for key, group in result.groupby(["phase", "pattern", "mode", "fixed"], sort=True):
        edge = (group.native - group.random).groupby(group.date).mean().sort_index()
        horizon = 20 if key[-1] else CAP
        t_stat = newey_west_t(edge, horizon - 1) if len(edge) >= 2 * horizon else np.nan
        winners = group.native.gt(0)
        avg_loss = -group.loc[~winners, "native"].mean()
        rows.append({"phase": key[0], "pattern": key[1], "mode": key[2], "fixed": bool(key[3]),
                     "pairs": len(group), "dates": len(edge), "mean_r": float(group.native.mean()),
                     "win_rate": float(winners.mean()),
                     "payoff": float(group.loc[winners, "native"].mean() / avg_loss) if avg_loss > 0 else np.nan,
                     "random_r": float(group.random.mean()), "edge": float(edge.mean()),
                     "nw_t": float(t_stat), "p": math.erfc(abs(t_stat) / math.sqrt(2)) if np.isfinite(t_stat) else np.nan})
    return pd.DataFrame(rows)


def render_report(stats: pd.DataFrame, result: pd.DataFrame, audit: dict) -> str:
    lines = ["# Martin Luk / VCP 原法重测（任务 13）", "",
             "**结论：现阶段不足以晋级，全部保持观察、0 票。** 分析只复测原用法，不修改 Scanner 规则或正式权重。", "",
             "## 冻结规则与数据", "",
             "- 领涨股池：ADR20≥5%、63 日相对强度每日横截面前 10%、20 日平均美元成交额≥$20M、价格≥$10。现存证券取 Alpaca assets；无授权接口时以本地 Alpaca SIP 面板最近 20 个交易日有价列代理，并在此说明。合并可得 2016 年后 PIT 标普历史成分，非标普退市股历史覆盖不完整，仍有幸存者偏差。",
             "- 复用 `quant_lab.scanners.luk_signals` 的突破、EP 跳空、回踩收回和 `vcp_signals`。环境固定：A 全时段；B SPY>200 日线；C VIX/VIX3M 从倒挂转为<1 后 60 日；D PIT 标普广度从≤40%回升至≥50%后 40 日。",
             "- 信号日收盘后产生，次日开盘成交。初始止损为信号日 ATR14（以开盘价计，最多 8%）；入场日低点只在当日收盘后收紧次日起止损。开盘跳过止损按开盘成交，盘中触及按止损价。Luk 收盘跌破 EMA9、VCP 跌破 EMA21 后次日开盘出场，最多 120 日；固定 20 日为同风险对照。两边各扣 0.10%。",
             "- 每个信号同日、同一合格股票池等量抽随机对照；排除同日所有该形态信号股票，种子 20261205。R=净盈亏/初始风险。发现期按实际退出日<2023-01-03，验证期按入场日≥2023-01-03；跨界匹配对剔除。Newey–West t 对每日配对 R 差，持有窗滞后；至少 40/240 个不同事件日才计算 20/120 日 t，显著阈值 p<0.01。", "",
             f"- Alpaca SIP 数据截至 {audit['price_last']}，价格面板 SHA-256 `{audit['price_sha']}`；PIT 标普截至 {audit['pit_last']}，成分文件 SHA-256 `{audit['members_sha']}`；{audit['symbols']:,} 只候选证券、{audit['sessions']:,} 个交易日。后续期 D 广度环境在 PIT 成分快照日期后不生成。", "",
             "## 配对结果", "",
             "`移动止损` 表为原法；`固定20` 为同初始风险固定 20 日对照。R 为策略交易平均值，edge 为同日真实信号减随机对照。子组 p 未作多重检验修正，结果仍观察。", "",
             "| 阶段 | 形态 | 环境 | 出场 | 配对数 | 事件日 | 实际均值R | 胜率 | 盈亏比 | 随机均值R | 增量R | NW-t | p | 判定 |",
             "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for r in stats.itertuples(index=False):
        horizon = "固定20" if r.fixed else "EMA移动/最多120"
        enough = r.dates >= (40 if r.fixed else 240) and r.pairs >= 30
        verdict = "p<0.01" if enough and r.p < .01 else "不显著" if enough else "不足以判断"
        lines.append(f"| {r.phase} | {r.pattern} | {r.mode} | {horizon} | {r.pairs} | {r.dates} | {r.mean_r:+.3f}R | {r.win_rate:.1%} | {r.payoff:.2f} | {r.random_r:+.3f}R | {r.edge:+.3f}R | {r.nw_t:.2f} | {r.p:.4g} | {verdict} |" if r.pairs else f"| {r.phase} | {r.pattern} | {r.mode} | {horizon} | 0 | 0 | 不足以判断 | 不足以判断 | 不足以判断 | 不足以判断 | 不足以判断 | 不足以判断 | 不足以判断 | 不足以判断 |")
    lines += ["", "## 结论与限制", "",
              f"- 实际信号与匹配对照共 {len(result):,} 组。满足相应最少事件日、验证期且 p<0.01 的交易规则才可考虑有证据；其余均不足以晋级。单次显著不改变观察、0票。",
              "- 领涨股池使用当前资产清单/价格面板与 PIT S&P 历史合并；退市非标普证券不完整。真实市值、幸存股覆盖与资产名录不可用状态已披露，不把结果外推至完整美国证券历史。",
              "- VIX/VIX3M、广度、成交量或原 scanner 数据不完整的环境条件记 NA，不以当前状态补历史。策略结果不是投资建议。", "",
              "以上为历史研究，不构成投资建议。"]
    return "\n".join(lines) + "\n"


def report(result):
    for key, group in result.groupby(["phase", "pattern", "mode", "fixed"]):
        edge = (group.native - group.random).groupby(group.date).mean()
        wins = group.native.gt(0)
        loss = -group.native.loc[group.native.lt(0)].mean()
        payoff = group.native[wins].mean() / loss if loss > 0 else np.nan
        horizon = 20 if key[-1] else CAP
        t_stat = newey_west_t(edge, horizon - 1) if len(edge) >= 2 * horizon else np.nan
        print(*key, "n/dates/meanR/win/payoff/randomR/difference/t",
              len(group), len(edge), group.native.mean(), wins.mean(), payoff, group.random.mean(),
              edge.mean(), t_stat)


def main(smoke, prices_path: Path, members_path: Path, output_path: Path):
    os.environ["PRICE_SOURCE"] = "alpaca"
    membership = importlib.import_module("18_honest_eval")
    history = read_members(members_path)
    if history.empty:
        raise SystemExit("PIT membership required for the breadth gate.")
    price_obj = pd.read_pickle(prices_path)
    meta = price_obj.get("metadata", {})
    if meta.get("source") != "alpaca" or meta.get("feed") != "SIP":
        raise ValueError("Prices must be a verified Alpaca SIP panel")
    all_prices = price_obj["prices"]
    today = pd.Timestamp.now(tz=alpaca_data.NY).normalize().tz_localize(None)
    dates = all_prices["Close"].index[all_prices["Close"].index < today]
    prices = {k: v.reindex(dates) for k, v in all_prices.items() if k in FIELDS}
    if not dates.size or "SPY" not in prices["Close"]:
        raise ValueError("Alpaca price cache lacks SPY history")
    if smoke:
        current = {"AAPL", "AMZN", "NVDA", "TSLA", "AMD", "MSTR", "COIN", "PLTR", "SMCI", "META"}
        assets_source = "10 只本地 smoke 样本"
    elif alpaca_data.has_keys():
        current = set(alpaca_data.assets().symbol.str.replace(".", "-", regex=False))
        assets_source = "Alpaca assets active"
    else:
        current = set(prices["Close"].columns[prices["Close"].notna().tail(20).any(axis=0)])
        assets_source = "Alpaca SIP 缓存近 20 个交易日有价列（当前资产状态代理）"
    historic = set().union(*history.loc[history.index >= "2016-01-01", "set"])
    available = set(prices["Close"].columns)
    symbols = sorted(((current | historic) & available) - {"SPY"})
    missing_price_symbols = len((current | historic) - available - {"SPY"})
    close = prices["Close"].reindex(columns=["SPY", *symbols])
    spy = close["SPY"]
    stock_frames = {k: prices[k].reindex(columns=symbols) for k in FIELDS if k in prices}
    members = membership.make_mask(history)(spy.index, close.columns).shift(1, fill_value=False)
    members.loc[members.index > history.index.max()] = False
    average = close.rolling(200).mean()
    present = members & average.notna() & close.notna()
    breadth = (close.gt(average) & present).sum(axis=1) / present.sum(axis=1).where(
        present.sum(axis=1) >= .9 * members.sum(axis=1))
    vol = pd.read_csv(ROOT / "data/macro/vol_family.csv", index_col=0, parse_dates=True)
    ratio = (vol["VIX"] / vol["VIX3M"]).reindex(spy.index)
    gates = environments(spy, breadth, ratio)
    if smoke:
        stock_frames = {k: v.loc[:, v.columns.intersection(current)] for k, v in stock_frames.items()}
    result = compare(stock_frames, eligible_pool(stock_frames), gates)
    stats = summaries(result)
    digest = sha256(prices_path)
    audit = {"price_last": dates.max().date(), "pit_last": history.index.max().date(),
             "price_sha": digest, "members_sha": sha256(members_path),
             "symbols": len(close.columns), "sessions": len(dates),
             "assets_source": assets_source, "missing_price_symbols": missing_price_symbols}
    report_text = render_report(stats, result, audit)
    report_text = report_text.replace("现存证券取 Alpaca assets；无授权接口时以本地 Alpaca SIP 面板最近 20 个交易日有价列代理，并在此说明。",
                                     f"本次候选证券来源：{assets_source}；价格面板中缺 {missing_price_symbols} 个符号，报告保留此覆盖限制。")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report_text, encoding="utf-8")
    print(f"LUK VCP NATIVE {'smoke' if smoke else 'full'}; pairs={len(result):,}; symbols={audit['symbols']:,}; PIT through={audit['pit_last']}; report={output_path}")
    print(report_text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--prices", type=Path, default=Path(os.getenv("PRICE_CACHE", ROOT / "data_cache/prices_alpaca.pkl")))
    parser.add_argument("--members", type=Path, default=ROOT / "data_cache/sp500_members.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "backtests/任务13-Luk-VCP原法重测.md")
    args = parser.parse_args()
    main(args.smoke, args.prices, args.members, args.output)
