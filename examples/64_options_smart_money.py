"""Audit the option smart-money hypotheses using only repository-derived summaries.

The existing sources do not expose a full long-dated contract-volume panel and
the OI history is still short.  The runner records exact coverage and refuses
to substitute total option volume for 180+ DTE call volume.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quant_lab import options_smart_money as osm  # noqa: E402


def sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    digest = hashlib.sha256()
    paths = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file())
    for item in paths:
        if path.is_dir():
            digest.update(item.relative_to(path).as_posix().encode("utf-8"))
        with item.open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                digest.update(block)
    return digest.hexdigest()


def read_csv_folder(folder: Path, *, date_col: str, ticker_col: str | None = None) -> pd.DataFrame:
    rows = []
    for path in sorted(folder.glob("*.csv")) if folder.exists() else []:
        if "核对" in path.stem:
            continue
        try:
            frame = pd.read_csv(path)
        except (OSError, pd.errors.ParserError, UnicodeDecodeError):
            continue
        if date_col not in frame:
            continue
        if ticker_col:
            if ticker_col not in frame:
                frame[ticker_col] = path.stem
        else:
            found = next((name for name in ("ticker", "代码", "symbol") if name in frame), None)
            if found is None:
                frame["ticker"] = path.stem
        rows.append(frame)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def _date_stats(frame: pd.DataFrame, date_col: str, ticker_col: str,
                required: tuple[str, ...] = ()) -> dict:
    return osm.source_coverage(frame, date_col=date_col, ticker_col=ticker_col,
                               required_value_cols=required)


def audit_sources(*, alpaca: pd.DataFrame, theta: pd.DataFrame, occ: pd.DataFrame,
                  cboe: pd.DataFrame, alpaca_oi: pd.DataFrame, unusual: pd.DataFrame,
                  flow: pd.DataFrame, contracts: pd.DataFrame) -> dict:
    sources = {
        "Alpaca 日期权摘要（历史）": _date_stats(alpaca, "date", "ticker"),
        "ThetaData 周摘要": _date_stats(theta, "date", "ticker"),
        "OCC OI": _date_stats(occ, "date", "ticker", ("put_oi",)),
        "Cboe 汇总链": _date_stats(cboe, "日期", "ticker", ("看跌未平仓",)),
        "Alpaca 日 OI 积累": _date_stats(alpaca_oi, "日期", "代码", ("看跌未平仓",)),
        "Alpaca 异常合约（仅筛选项）": _date_stats(unusual, "date", "ticker"),
        "完整逐合约 DTE 成交面板": _date_stats(contracts, "date", "ticker", ("dte", "call_volume")),
        "股票大单资金": _date_stats(flow, "date", "ticker", ("大单净买",)),
    }
    sources["Alpaca 日期权摘要（历史）"]["has_put_oi"] = "put_oi" in alpaca.columns
    sources["Alpaca 日期权摘要（历史）"]["has_contract_maturity"] = {"dte", "call_volume"}.issubset(alpaca.columns)
    sources["ThetaData 周摘要"]["has_put_oi"] = "put_oi" in theta.columns
    sources["ThetaData 周摘要"]["has_contract_maturity"] = {"dte", "call_volume"}.issubset(theta.columns)
    sources["OCC OI"]["has_contract_maturity"] = {"dte", "call_volume"}.issubset(occ.columns)
    sources["Cboe 汇总链"]["has_contract_maturity"] = {"到期天数", "看涨成交"}.issubset(cboe.columns)
    sources["Alpaca 日 OI 积累"]["has_contract_maturity"] = {"到期天数", "看涨成交"}.issubset(alpaca_oi.columns)
    sources["Alpaca 异常合约（仅筛选项）"]["is_full_contract_panel"] = False
    sources["完整逐合约 DTE 成交面板"]["has_contract_maturity"] = {"date", "ticker", "dte", "call_volume"}.issubset(contracts.columns)
    return sources


def build_report(audit: dict, snapshots: dict, *, latest_price_date: str | None,
                 event_counts: dict | None = None) -> str:
    event_counts = event_counts or {"A": 0, "B": 0, "A+flow": 0, "B+flow": 0}
    lines = [
        "# 期权版主力信号（任务 40）",
        "",
        "状态：**数据不足以检验，所有候选观察、正式 0 票**。零事件不是零收益，也不是策略无效。",
        "",
        "## 预注册规则与执行口径",
        "",
        "- A 平对冲：看跌 OI 五日降幅达到过去 252 个有效交易日降幅的第 80 百分位，且信号日收盘处于过去 60 日低点的 10% 范围内。OI 只在报告日后的下一交易日收盘可用；不足 258 个有效日不生成信号。",
        "- B 远期看涨建仓：只接受逐合约的 DTE 与看涨成交量；DTE ≥180 天的合约日成交量 ≥此前 20 日均值 3 倍。总成交量、P/C 或 IV 摘要不能代替到期分桶。",
        "- 收盘 t 生成信号，t+1 开盘入场，第 5/20/60 个交易日开盘退出；买入和卖出单边成本各 0.10%。发现/验证按实际入场、退出日用 split_cohorts 隔离；跨界样本丢弃。超过 30 个样本才报告 Newey–West 推断，验证 p<0.01 且两段同向才可考虑后续审核。",
        "- 同向资金确认 = 信号日及之前 5 个交易日的大单净买额合计 >0；期权候选和候选+资金确认单独比较。",
        "",
        "## 数据覆盖",
        "",
        f"Alpaca SIP 价格面板最新日期：{latest_price_date or '未知'}。以下为实际可读源的覆盖；缺列按缺数据处理，不跨源填补。",
        "",
        "| 来源 | 行数 | 标的 | 日期范围 | 日期数 | 每标的最大日期数 | 研究所需字段情况 |",
        "|---|---:|---:|---|---:|---:|---|",
    ]
    for name, s in audit.items():
        dr = f"{s['first']}–{s['last']}" if s.get("first") else "—"
        details = []
        if name in {"Alpaca 日期权摘要（历史）", "ThetaData 周摘要"}:
            details.append("有合约到期/看涨成交" if s.get("has_contract_maturity") else "无逐合约 DTE / call volume")
            if name.startswith("Alpaca"):
                details.append("有 OI" if s.get("has_put_oi") else "无 OI")
        elif name == "OCC OI":
            details.append("put OI；无逐合约到期成交")
        elif name == "Cboe 汇总链":
            details.append("聚合 OI；无 DTE 分桶")
        elif name == "Alpaca 日 OI 积累":
            details.append("put OI；当前仅短历史")
        elif name.startswith("Alpaca 异常合约"):
            details.append("仅预筛异常，不是全合约量")
        elif name == "完整逐合约 DTE 成交面板":
            details.append("具备 date/ticker/dte/call_volume" if s.get("has_contract_maturity") else "缺完整逐合约 DTE / call volume")
        else:
            details.append("有大单净买")
        lines.append(f"| {name} | {s['rows']:,} | {s['tickers']:,} | {dr} | {s['sessions']:,} | {s['max_rows_per_ticker']:,} | {'；'.join(details)} |")

    lines += [
        "",
        "### 样本资格与结果",
        "",
        f"- A 至少需要 {osm.OI_LOOKBACK + osm.OI_DROP_SESSIONS + 1} 个逐日 OI 观察（含五日变化和仅用过去一年阈值）；现有 OCC、逐股 Alpaca OI 与 Cboe 聚合 OI 均远低于该门槛，因此 A 的合格信号数为 **{event_counts['A']}**。",
        f"- B 的现有历史 Alpaca / ThetaData / OCC / Cboe 文件均没有完整的“日期 × 标的 × 到期日 × 看涨成交量”面板。Alpaca 异常合约文件只是筛选后的异常项，不能据其缺席推断该合约没有交易；B 的合格信号数为 **{event_counts['B']}**，不计算收益或显著性。",
        f"- A/B 与股票大单净买同向的合格事件分别为 **{event_counts['A+flow']} / {event_counts['B+flow']}**。股票资金历史已有覆盖，但没有可用期权事件供同向比较。",
        "",
        "| 规则 | 期权事件 | 同向大单事件 | 5/20/60 日收益、超额、胜率、NW-t、p | 判断 |",
        "|---|---:|---:|---|---|",
        f"| A 平对冲 | {event_counts['A']} | {event_counts['A+flow']} | 不计算（数据不足） | 不足以判断 |",
        f"| B 180+ DTE 看涨 | {event_counts['B']} | {event_counts['B+flow']} | 不计算（无逐合约历史） | 不足以判断 |",
        f"| A/B + 5 日大单净买>0 | {event_counts['A+flow'] + event_counts['B+flow']} | — | 不计算（数据不足） | 不足以判断 |",
        "",
        "## 数据快照",
        "",
        "| 输入 | SHA-256 |",
        "|---|---|",
    ]
    for name, digest in snapshots.items():
        lines.append(f"| {name} | {digest or '缺失'} |")
    lines += [
        "",
        "## 结论与所需数据",
        "",
        "当前数据不支持判断“平对冲”或“远期看涨建仓”的预测能力。任务不把总期权成交量改名为远期成交，也不把缺样本写成无效结果。继续积累每日、来源分开的 OI 时点序列至少 258 个交易日；另需授权的逐合约历史成交面板（含 DTE）至少 20 个交易日，再按相同规则滚动检验。", 
        "",
        "新候选信号保持观察、正式 0 票；没有修改模型权重或交易逻辑。不构成投资建议。",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prices", type=Path, default=ROOT / "data_cache/prices_alpaca.pkl")
    parser.add_argument("--alpaca", type=Path, default=ROOT / "data_cache/options_daily.parquet")
    parser.add_argument("--theta", type=Path, default=ROOT / "data_cache/options_feat.parquet")
    parser.add_argument("--occ", type=Path, default=ROOT / "data_cache/occ_oi.parquet")
    parser.add_argument("--flow", type=Path, default=ROOT / "data_cache/flow_daily.parquet")
    parser.add_argument("--contracts", type=Path, default=ROOT / "data_cache/options_contracts.parquet")
    parser.add_argument("--cboe-dir", type=Path, default=ROOT / "data/options_chain")
    parser.add_argument("--alpaca-oi-dir", type=Path, default=ROOT / "data/options_oi")
    parser.add_argument("--unusual-dir", type=Path, default=ROOT / "data/options_unusual")
    parser.add_argument("--output", type=Path, default=ROOT / "backtests/期权主力.md")
    args = parser.parse_args(argv)

    for p in (args.prices, args.alpaca, args.theta, args.occ, args.flow):
        if not p.is_file():
            raise SystemExit(f"缺数据 {p}；先运行 scripts/fetch_price_cache.py alpaca options options_feat occ flow")
    obj = pd.read_pickle(args.prices)
    meta, panel = obj.get("metadata", {}), obj["prices"]
    if meta.get("source") != "alpaca" or meta.get("feed") != "SIP":
        raise ValueError("研究价格面板必须标记 source=alpaca、feed=SIP")
    sessions = pd.DatetimeIndex(panel["Open"].index).normalize().unique().sort_values()
    alpaca, theta, occ, flow = (pd.read_parquet(p) for p in (args.alpaca, args.theta, args.occ, args.flow))
    contracts = pd.read_parquet(args.contracts) if args.contracts.is_file() else pd.DataFrame()
    cboe = read_csv_folder(args.cboe_dir, date_col="日期", ticker_col="ticker")
    alpaca_oi = read_csv_folder(args.alpaca_oi_dir, date_col="日期", ticker_col="代码")
    unusual = read_csv_folder(args.unusual_dir, date_col="日期", ticker_col="代码")
    if not unusual.empty:
        unusual = unusual.rename(columns={"日期": "date", "代码": "ticker"})
    audit = audit_sources(alpaca=alpaca, theta=theta, occ=occ, cboe=cboe,
                          alpaca_oi=alpaca_oi, unusual=unusual, flow=flow, contracts=contracts)
    # Primary OI signal uses only the accumulated Alpaca OI table. OCC/Cboe stay
    # separate audit sources; no cross-source splicing is allowed.
    oi_primary = alpaca_oi.rename(columns={"日期": "date", "代码": "ticker", "看跌未平仓": "put_oi"})
    price_close = panel.get("RawClose", panel["Close"])
    oi_tickers = sorted(set(oi_primary.get("ticker", pd.Series(dtype=str)).astype(str).str.upper()) &
                        set(map(str, price_close.columns)))
    oi_signals = osm.put_hedge_unwind_signal(oi_primary, price_close[oi_tickers], sessions) if oi_tickers else pd.DataFrame()
    a_events = oi_signals.loc[oi_signals.signal, ["date", "ticker"]].drop_duplicates() if len(oi_signals) else pd.DataFrame(columns=["date", "ticker"])
    a_flow = osm.same_direction_flow(flow, a_events)
    a_flow_count = int(a_flow.flow_same_direction.fillna(False).sum()) if len(a_flow) else 0
    b_signals = osm.long_dated_call_signal(contracts, sessions)
    b_events = b_signals.loc[b_signals.signal, ["date", "ticker"]] if len(b_signals) else pd.DataFrame(columns=["date", "ticker"])
    b_flow = osm.same_direction_flow(flow, b_events)
    b_flow_count = int(b_flow.flow_same_direction.fillna(False).sum()) if len(b_flow) else 0
    counts = {"A": int(len(a_events)), "B": int(len(b_events)),
              "A+flow": a_flow_count, "B+flow": b_flow_count}
    snapshots = {p.name if p.is_file() else str(p.relative_to(ROOT)): sha256(p)
                 for p in (args.prices, args.alpaca, args.theta, args.occ, args.flow,
                           args.cboe_dir, args.alpaca_oi_dir, args.unusual_dir, args.contracts,
                           ROOT / "data/prices_manifest.json")}
    output = build_report(audit, snapshots,
                          latest_price_date=str(pd.Timestamp(sessions[-1]).date()), event_counts=counts)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(output, encoding="utf-8")
    print(f"报告：{args.output}；A={counts['A']}、B={counts['B']}、同向资金={counts['A+flow'] + counts['B+flow']}；因数据条件不足，不计算回测显著性。")


if __name__ == "__main__":
    main()

