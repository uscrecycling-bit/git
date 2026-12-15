"""PR-B dark-pool proxy event study.

Inputs: FINRA off-exchange short-volume Release, Alpaca SIP prices, PIT S&P
membership, and the existing split-flow daily summaries. This script does not
equate short volume with ATS prints, short interest, or institutional holdings.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "examples"))
from quant_lab import darkpool_signals as study  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_members(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError("需要历史时点标普成分缓存 data_cache/sp500_members.csv")
    raw = pd.read_csv(path, parse_dates=["date"])
    if not {"date", "tickers"}.issubset(raw):
        raise ValueError("PIT membership input must contain date,tickers")
    raw = raw.dropna(subset=["date", "tickers"]).sort_values("date")
    raw["members"] = raw["tickers"].astype(str).str.replace(".", "-", regex=False).str.split(",").apply(frozenset)
    return raw[["date", "members"]].drop_duplicates("date", keep="last").set_index("date")


def load_alpaca(path: Path) -> tuple[pd.DataFrame, dict]:
    obj = pd.read_pickle(path)
    metadata = obj.get("metadata", {})
    if metadata.get("source") != "alpaca" or metadata.get("feed") != "SIP":
        raise ValueError("价格输入必须是 Alpaca SIP 单源缓存")
    panel = obj["prices"]
    opens = panel["Open"].sort_index()
    closes = panel["Close"].sort_index()
    today = pd.Timestamp.now(tz="America/New_York").normalize().tz_localize(None)
    sessions = opens.index[opens.index < today]
    return opens.reindex(sessions), {**metadata, "close_sessions": len(sessions), "first": str(sessions.min().date()),
                                     "last": str(sessions.max().date()), "close_panel": closes}


def load_flow(paths: list[Path], parquet: Path | None) -> pd.DataFrame:
    if parquet is not None and parquet.is_file():
        d = pd.read_parquet(parquet)
        return d
    rows = []
    for path in paths:
        try:
            x = pd.read_csv(path, index_col=0, parse_dates=True)
        except (OSError, ValueError, pd.errors.ParserError):
            continue
        if not {"主动净流入", "大单净买", "成交额", "收盘"}.issubset(x.columns):
            continue
        x = x.reset_index(names="date")
        x["ticker"] = path.stem.upper()
        rows.append(x)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def _eligible_events(events: pd.DataFrame, opens: pd.DataFrame, members: pd.DataFrame, horizon: int) -> int:
    if events.empty:
        return 0
    sessions, tickers = pd.DatetimeIndex(opens.index), set(opens.columns)
    dates = pd.to_datetime(events["date"])
    active = study.pit_member_mask(events, members)
    idx = sessions.get_indexer(dates)
    symbols = events["ticker"].astype(str).isin(tickers).to_numpy()
    return int((active & symbols & (idx >= 0) & (idx + horizon + 1 < len(sessions))).sum())


def eligibility_by_phase(events: pd.DataFrame, opens: pd.DataFrame, members: pd.DataFrame,
                         horizons: tuple[int, ...] = (5, 20, 60)) -> dict[tuple[str, int, str], int]:
    """Count PIT-eligible events once, before price and benchmark coverage filtering."""
    sessions, columns = pd.DatetimeIndex(opens.index), pd.Index(opens.columns)
    x = events.copy().reset_index(drop=True)
    x["date"] = pd.to_datetime(x["date"]).dt.normalize()
    x = x.loc[x["date"].isin(sessions)]
    if x.empty:
        return {}
    x = x.loc[study.pit_member_mask(x, members)].copy()
    x["si"] = sessions.get_indexer(x["date"])
    x["ti"] = columns.get_indexer(x["ticker"].astype(str))
    x = x.loc[x["ti"].ge(0)]
    counts = {}
    for horizon in horizons:
        possible = x.loc[x["si"].add(horizon + 1).lt(len(sessions))].copy()
        if possible.empty:
            continue
        d, h = study.split_cohorts(pd.DatetimeIndex(possible["date"]), None, study.SPLIT,
                                   sessions=sessions, holding_sessions=horizon)
        phase = np.select([d, h], ["发现期", "验证期"], default="跨界/不可用")
        possible["phase"] = phase
        possible = possible.loc[possible.phase.ne("跨界/不可用")]
        for (signal, period), group in possible.groupby(["signal", "phase"], sort=False):
            counts[(str(signal), horizon, str(period))] = len(group)
    return counts


def render(finra_events: pd.DataFrame, flow_events: pd.DataFrame, evaluated: pd.DataFrame,
           opens: pd.DataFrame, members: pd.DataFrame, metadata: dict, files: dict[str, Path],
           flow_source: str, flow_start: str, ats_path: Path | None,
           eligible_counts: dict[tuple[str, int, str], int]) -> str:
    lines = ["# 暗池信号回测（任务 34 PR-B）", "",
             "**结论：所有规则观察、正式 0 票。** FINRA 场外卖空成交量、ATS 成交、卖空持仓和机构 13F 持仓是不同数据；FINRA 的净卖空仅为代理指标。", "",
             "## 预注册口径", "",
             "- 信号于可用收盘后形成，次交易日开盘入场；5/20/60 个交易日后开盘退出；买卖两边各扣 0.10%。收益胜率按信号方向计。",
             "- 选股范围为信号日历史标普成分；基准为同日同一历史成分池等权开盘到开盘收益。发现/验证按真实计划退出交易日调用 `split_cohorts`，跨界样本剔除。",
             "- 按信号日先合并横截面，再以交易日序列计算 Newey–West t（滞后=持有期）；报告近似双侧 p，预注册显著性门槛 p<0.01。", "",
             "## 数据与可用性", "",
             f"- Alpaca SIP：{metadata['first']} 至 {metadata['last']}，{opens.shape[1]:,} 个证券列、{metadata['close_sessions']:,} 个交易日；价格缓存来源 `{metadata.get('source')}/{metadata.get('feed')}`。",
             f"- 历史标普成分快照截至 {metadata['members_last']}；不将最后名单外推到此日期之后。",
             f"- FINRA：{files['finra'].stat().st_size:,} 字节，SHA-256 `{sha256(files['finra'])}`；{len(finra_events):,} 条去重后的信号事件。",
             f"- Flow：{flow_source}，起始覆盖 {flow_start}；拆单信号事件 {len(flow_events):,} 条。",]
    if ats_path and ats_path.is_file():
        ats = pd.read_parquet(ats_path, columns=["week", "ticker", "kind", "available"])
        lines.append(f"- ATS Release：SHA-256 `{sha256(ats_path)}`；{len(ats):,} 行，`available` 覆盖 {pd.to_datetime(ats['available']).min():%Y-%m-%d} 至 {pd.to_datetime(ats['available']).max():%Y-%m-%d}。仅用于可用性说明，本研究未将 ATS 无预注册定义的因子加入评分。")
    lines.extend(["", "## 结果", "", "收益=信号方向调整后的标的收益；超额=该收益减同一 PIT 池等权、同方向收益。样本覆盖率分母为有 PIT 成分和 Alpaca 价格、且前瞻出场日存在的信号。", "",
                  "| 信号 | 期限 | 阶段 | 事件 n | 信号日 | 覆盖率 | 方向收益均值 | 方向胜率 | 超额均值 | 超额胜率 | NW-t | 双侧 p |",
                  "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    all_events = pd.concat([finra_events.assign(source="finra"), flow_events.assign(source="flow")], ignore_index=True)
    validation_tests = []
    for signal in sorted(all_events["signal"].dropna().unique()):
        for horizon in (5, 20, 60):
            for phase in ("发现期", "验证期"):
                part = evaluated.loc[evaluated.signal.eq(signal) & evaluated.horizon.eq(horizon) & evaluated.phase.eq(phase)]
                s = study.summarize(part, sessions=opens.index)
                base_n = eligible_counts.get((str(signal), horizon, phase), 0)
                cov = s["n"] / base_n if base_n else np.nan
                vals = [f"{s['asset_mean']:+.2%}", f"{s['win_rate']:.1%}", f"{s['excess_mean']:+.2%}",
                        f"{s['excess_win_rate']:.1%}", f"{s['nw_t']:.2f}", f"{s['p']:.4g}"]
                if phase == "验证期" and np.isfinite(s["p"]):
                    validation_tests.append((str(signal), horizon, s["n"], s["excess_mean"], s["p"]))
                if s["n"] < 30 or not np.isfinite(s["p"]):
                    vals = ["不足以判断", "不足以判断", "不足以判断", "不足以判断", "不足以判断", "不足以判断"]
                lines.append(f"| {signal} | {horizon} | {phase} | {s['n']} / {base_n} | {s['signal_days']} | {cov:.1%}" if base_n else
                             f"| {signal} | {horizon} | {phase} | {s['n']} / 0 | {s['signal_days']} | 不适用")
                lines[-1] += " | " + " | ".join(vals) + " |"
    if validation_tests:
        ordered = sorted(enumerate(validation_tests), key=lambda item: item[1][4])
        m = len(ordered)
        adjusted = {}
        running = 1.0
        for rank in range(m, 0, -1):
            original_index, row = ordered[rank - 1]
            running = min(running, row[4] * m / rank)
            adjusted[original_index] = min(1.0, running)
        lines += ["", f"验证期 p 值多重检验复核：{m} 个可计算的信号×期限结果；下表为未校正 p 与 Benjamini–Hochberg q。q<0.01 才能通过该探索性筛查。", "",
                  "| 信号 | 期限 | 验证事件 n | 验证超额 | 未校正 p | BH q |", "|---|---:|---:|---:|---:|---:|"]
        for i, (signal, horizon, n, excess, p) in enumerate(validation_tests):
            if p < .01 or adjusted[i] < .01:
                lines.append(f"| {signal} | {horizon} | {n} | {excess:+.2%} | {p:.4g} | {adjusted[i]:.4g} |")
        if not any(row[4] < .01 or adjusted[i] < .01 for i, row in enumerate(validation_tests)):
            lines.append("| 没有 | — | — | — | — | — |")
    lines += ["", "## 数据限制与判读", "",
              "- `darkpool_position.parquet` 未出现在本次 Release manifest；位置代理按仓库 `quant_lab/dp_position.py` 公式由 FINRA short/total 重算，20 日累计 `2×short−total`，252 日滚动百分位使用含当日的最多 252 个历史观察。",
              "- W3 方向按既有规则 `short ≥ rolling 250 日均值`；净卖空方向按 `2×short−total` 正负；连续同向区间只保留首次触发。",
              "- 拆单吸筹/派发沿用 `scripts/split_flow_signals.py` 原规则，同一连续触发段只取首日。flow 数据从 2025 年末起，发现期无覆盖，因此不能据验证段单独晋级。",
              "- FINRA/position 信号的发现期和验证期均须达到预注册样本数、两期方向一致且验证期 p<0.01 才能考虑晋级。任何显著结果仍须独立复核并进行多重检验审查。",
              "- 逐信号 p 值属于探索性比较；BH q 表为验证期 24 个候选（若数据不足则更少）做的筛查。即使 q 达标，也不改变观察状态或正式 0 票。",
              "- ATS 周频数据按 `available` 字段识别可得日期；由于当前任务未预注册 ATS 的具体信号和交易方向，未纳入收益检验。", "",
              "以上是历史统计研究，不构成投资建议。"]
    return "\n".join(lines) + "\n"


def run(finra_path: Path, flow_path: Path | None, prices_path: Path, members_path: Path,
        ats_path: Path | None, output: Path) -> str:
    members = load_members(members_path)
    roster_union = set().union(*members["members"].tolist())
    finra = pd.read_parquet(finra_path)
    finra = finra.loc[finra["ticker"].astype(str).isin(roster_union)]
    print(f"[1/4] FINRA PIT-universe warmup: {len(finra):,} rows", flush=True)
    all_signals = study.finra_signals(finra, tickers=roster_union)
    finra_events = all_signals
    flow = (pd.read_parquet(flow_path) if flow_path is not None and flow_path.is_file()
            else load_flow(list((ROOT / "data/flow").glob("*.csv")), None))
    flow_events = study.split_flow_events(flow) if not flow.empty else pd.DataFrame(columns=finra_events.columns)
    events = pd.concat([finra_events.assign(source="FINRA"), flow_events.assign(source="拆单")], ignore_index=True)
    obj = pd.read_pickle(prices_path)
    meta = obj.get("metadata", {})
    if meta.get("source") != "alpaca" or meta.get("feed") != "SIP":
        raise ValueError("Alpaca SIP price cache required")
    opens = obj["prices"]["Open"].sort_index()
    today = pd.Timestamp.now(tz="America/New_York").normalize().tz_localize(None)
    opens = opens.loc[opens.index < today]
    finra_events = finra_events.loc[finra_events.date.ge(opens.index.min())].copy()
    flow_events = flow_events.loc[flow_events.date.ge(opens.index.min())].copy()
    print(f"[2/4] Events FINRA={len(finra_events):,}; split-flow={len(flow_events):,}", flush=True)
    all_events = pd.concat([finra_events, flow_events], ignore_index=True)
    eligible = eligibility_by_phase(all_events, opens, members)
    print("[3/4] PIT event eligibility counted", flush=True)
    evaluated = study.evaluate_events(events, opens, members)
    print(f"[4/4] Evaluated {len(evaluated):,} event-horizon rows", flush=True)
    flow_first = pd.to_datetime(flow["date"]).min().strftime("%Y-%m-%d") if not flow.empty else "无数据"
    report = render(finra_events, flow_events, evaluated, opens, members,
                    {**meta, "close_sessions": len(opens), "first": str(opens.index.min().date()),
                     "last": str(opens.index.max().date()), "members_last": str(members.index.max().date())},
                    {"finra": finra_path}, "Release flow_daily.parquet" if flow_path is not None and flow_path.is_file() else "data/flow CSV", flow_first, ats_path, eligible)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report, encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--finra", type=Path, default=ROOT / "data_cache/finra_short.parquet")
    parser.add_argument("--flow", type=Path, default=None,
                        help="optional flow_daily.parquet; by default reads existing data/flow/*.csv")
    parser.add_argument("--prices", type=Path, default=Path(os.getenv("PRICE_CACHE", ROOT / "data_cache/prices_alpaca.pkl")))
    parser.add_argument("--members", type=Path, default=ROOT / "data_cache/sp500_members.csv")
    parser.add_argument("--ats", type=Path, default=ROOT / "data_cache/darkpool_ats.parquet")
    parser.add_argument("--output", type=Path, default=ROOT / "backtests/暗池信号.md")
    args = parser.parse_args()
    if not args.prices.is_file():
        raise SystemExit("Alpaca cache not found; run scripts/fetch_price_cache.py alpaca")
    text = run(args.finra, args.flow, args.prices, args.members,
               args.ats if args.ats.is_file() else None, args.output)
    print(text)


if __name__ == "__main__":
    main()

