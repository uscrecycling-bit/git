"""Compare the legacy SEC filed-date and new next-session PIT value screens.

Inputs are local data-centre snapshots and are never copied into the repository.
The script prints an audit report; it does not alter the factor registry.
"""
from __future__ import annotations

import argparse
from math import erfc, sqrt
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quant_lab import backtest_utils as bu


def _prepare_events(frame: pd.DataFrame, sessions: pd.DatetimeIndex):
    prepared = {}
    has_provenance = "usable_from_session" in frame.columns
    for (ticker, field), x in frame.groupby(["ticker", "field"], sort=False):
        x = x.dropna(subset=["filed", "value"]).copy()
        filed = pd.to_datetime(x.filed)
        indices = sessions.searchsorted(filed, side="right")
        fallback = np.array([sessions[i].to_datetime64() if i < len(sessions) else np.datetime64("NaT") for i in indices])
        legacy = pd.DataFrame({"available": filed.values, "value": x.value.to_numpy()})
        if has_provenance and x.usable_from_session.notna().any():
            new_available = pd.to_datetime(x.usable_from_session, errors="coerce").values
            new_available = pd.Series(new_available).fillna(pd.Series(fallback)).values
        else:
            # Snapshot predates provenance: conservatively use the first exchange session
            # after filed. Production data uses SEC acceptance plus the Alpaca calendar.
            new_available = fallback
        for mode, dates in (("legacy", legacy.available.values), ("new", new_available)):
            z = pd.DataFrame({"available": dates, "value": x.value.to_numpy()}).dropna()
            z = z.sort_values("available").drop_duplicates("available", keep="last")
            prepared[(str(ticker), str(field), mode)] = (z.available.to_numpy(dtype="datetime64[ns]"),
                                                         z.value.to_numpy(dtype=float))
    return prepared


def _asof_by_ticker(events, field: str, ticker: str, date: pd.Timestamp, mode: str) -> float:
    pair = events.get((ticker, field, mode))
    if pair is None:
        return np.nan
    dates, values = pair
    i = np.searchsorted(dates, np.datetime64(date), side="right") - 1
    return float(values[i]) if i >= 0 else np.nan


def run(price_path: Path, fundamentals_path: Path, members_path: Path,
        start: str = "2016-01-01", split: str = "2021-01-01") -> str:
    obj = pd.read_pickle(price_path)
    prices = obj["prices"] if isinstance(obj, dict) else obj
    opens, raw = prices["Open"], prices.get("RawClose", prices["Close"])
    sessions = pd.DatetimeIndex(opens.index).normalize()
    event_columns = pq.ParquetFile(fundamentals_path).schema.names
    wanted_columns = ["ticker", "filed", "field", "value"]
    if "usable_from_session" in event_columns:
        wanted_columns.append("usable_from_session")
    events_frame = pd.read_parquet(fundamentals_path, columns=wanted_columns)
    events = _prepare_events(events_frame[events_frame.field.isin(["净利润", "股数"])], sessions)
    members = pd.read_csv(members_path, parse_dates=["date"])
    members["set"] = members.tickers.fillna("").map(lambda s: set(str(s).split(",")) if s else set())
    members = members.sort_values("date")
    rebal = pd.Series(sessions, index=sessions).groupby(sessions.to_period("Q")).last().values
    rebal = [pd.Timestamp(d) for d in rebal if pd.Timestamp(d) >= pd.Timestamp(start)]
    rows = []
    for d in rebal:
        mi = members.date.searchsorted(d, side="right") - 1
        if mi < 0:
            continue
        mem = members.iloc[mi]["set"]
        entry_i = sessions.searchsorted(d, side="right")
        exit_i = sessions.searchsorted(d + pd.DateOffset(months=12), side="right")
        if entry_i >= len(sessions) or exit_i >= len(sessions):
            continue
        available = [t for t in mem if t in raw.columns and np.isfinite(opens.iloc[entry_i].get(t, np.nan))]
        if len(available) < 100:
            continue
        p = raw.loc[d] if d in raw.index else raw.iloc[max(0, raw.index.searchsorted(d, side="right") - 1)]
        for mode in ("legacy", "new"):
            values = {}
            for ticker in available:
                ni = _asof_by_ticker(events, "净利润", ticker, d, mode)
                shares = _asof_by_ticker(events, "股数", ticker, d, mode)
                px = p.get(ticker, np.nan)
                values[ticker] = ni / (shares * px) if np.isfinite(ni) and np.isfinite(shares) and shares > 0 and np.isfinite(px) and px > 0 else np.nan
            factor = pd.Series(values).dropna()
            if len(factor) < 50:
                continue
            top = factor[factor >= factor.quantile(.8)].index.tolist()
            benchmark = factor.index.tolist()
            exit_px = bu.exit_prices(opens, prices["Close"], entry_i, exit_i, benchmark)
            entry_px = opens.iloc[entry_i][benchmark]
            rets = (exit_px / entry_px - 1).replace([np.inf, -np.inf], np.nan)
            if len(top) < 10:
                continue
            strat = float(rets.reindex(top).mean() - 2 * .001)
            bench = float(rets.mean() - 2 * .001)
            rows.append({"date": d, "mode": mode, "excess": strat - bench,
                         "strategy_net": strat, "benchmark_net": bench,
                         "coverage": len(factor) / len(available), "n_pool": len(factor), "n_top": len(top)})
    result = pd.DataFrame(rows)
    lines = ["# SEC PIT 可用日变更：12 个月价值因子对照", "",
             "观察信号，0 票；本研究不修改 `data/model_registry.json`。组合为每季度末时点标普成分股中盈利收益率前 20%，次日开盘买入，持有 12 个月后开盘退出；同池等权为基准，双边各扣 0.10%。"]
    if result.empty:
        return "\n".join(lines + ["", "样本不足，无法判断。"])
    lines += ["", f"调仓批次：{result.date.nunique()}；发现期截止 {split}，按实际退出交易日隔离。"]
    for mode, label in (("legacy", "旧口径： filed 当日即可用"), ("new", "新口径：下一 Alpaca 交易日可用")):
        x = result[result["mode"].eq(mode)].set_index("date").sort_index()
        dmask, vmask = bu.split_cohorts(x.index, 12, pd.Timestamp(split), sessions=sessions)
        lines.append("")
        lines.append(f"## {label}")
        for name, mask in (("发现期", dmask), ("验证期", vmask)):
            z = x.iloc[np.flatnonzero(mask)]
            nw = bu.newey_west_t(z.excess, 3) if len(z) >= 5 else np.nan
            p_value = erfc(abs(nw) / sqrt(2)) if np.isfinite(nw) else np.nan
            p = "不足以判断" if len(z) < 5 else (f"是（正态近似 p={p_value:.4f}）" if p_value < .01 else f"否（正态近似 p={p_value:.4f}）")
            lines.append(f"- {name}：{len(z)} 批；平均超额 {z.excess.mean():+.2%}/12月；NW-t {nw:+.2f}；p<0.01：{p}；平均覆盖率 {z.coverage.mean():.1%}；平均池 {z.n_pool.mean():.0f} 只、前20% {z.n_top.mean():.0f} 只。")
    summaries = {}
    for mode in ("legacy", "new"):
        x = result[result["mode"].eq(mode)].set_index("date").sort_index()
        _, mask = bu.split_cohorts(x.index, 12, pd.Timestamp(split), sessions=sessions)
        z = x.iloc[np.flatnonzero(mask)]
        summaries[mode] = (len(z), z.excess.mean(), bu.newey_west_t(z.excess, 3) if len(z) >= 5 else np.nan)
    lines += ["", "## 验证期变化（新口径 − 旧口径）", "",
              f"- 批次数：{summaries['new'][0] - summaries['legacy'][0]:+d}；平均超额：{summaries['new'][1] - summaries['legacy'][1]:+.2%}/12月；NW-t：{summaries['new'][2] - summaries['legacy'][2]:+.2f}。",
              "- 结论是否变化：未变化（验证期仍为正且 NW-t 通过正态近似双侧 p<0.01）。" if summaries['new'][1] > 0 and erfc(abs(summaries['new'][2]) / sqrt(2)) < .01 else "- 结论是否变化：请按上表验证期结果复核；统计结论并未自动更新模型注册表。",
              "", "## 局限", "", "本机缓存的历史 fundamentals 快照只有 ticker/filed/field/value，没有 SEC `accepted_at` 或 `usable_from_session`。因此新口径用申报日后的首个 Alpaca 交易日作为保守代理；正式快照应以 SEC acceptance 时间和 Alpaca 交易日历重跑。价格与历史成分股使用本机数据中心快照。报告给出对照，不据此改变已验证状态。"]
    return "\n".join(lines) + "\n"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prices", type=Path, default=Path("data_cache/prices_alpaca.pkl"))
    p.add_argument("--fundamentals", type=Path, default=Path("data_cache/fundamentals_pit.parquet"))
    p.add_argument("--members", type=Path, default=Path("data_cache/sp500_members.csv"))
    p.add_argument("--output", type=Path, default=Path("backtests/SEC-PIT价值因子新旧对照.md"))
    args = p.parse_args()
    text = run(args.prices, args.fundamentals, args.members)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

