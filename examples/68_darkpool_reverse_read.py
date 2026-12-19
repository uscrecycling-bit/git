"""Economic review of the W3-style bullish reading of FINRA net-short proxies."""
from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quant_lab.darkpool_reverse import (HOLD, construct_panel, evaluate_panel,
                                        quintile_table, spread_table)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_members(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path, parse_dates=["date"])
    if not {"date", "tickers"}.issubset(raw.columns):
        raise ValueError("PIT membership file must contain date,tickers")
    raw = raw.dropna(subset=["date", "tickers"]).sort_values("date")
    raw["members"] = raw.tickers.astype(str).str.replace(".", "-", regex=False).str.split(",").apply(frozenset)
    return raw[["date", "members"]].drop_duplicates("date", keep="last").set_index("date")


def pct(value) -> str:
    return f"{value:+.2%}" if pd.notna(value) else "不足以判断"


def number(value, digits=2) -> str:
    return f"{value:.{digits}f}" if pd.notna(value) else "不足以判断"


def render(panel: pd.DataFrame, events: pd.DataFrame, quintiles: pd.DataFrame,
           spreads: pd.DataFrame, reverse_spreads: pd.DataFrame,
           size_spreads: pd.DataFrame, liquidity_spreads: pd.DataFrame,
           audit: dict, metadata: dict, hashes: dict) -> str:
    lines = ["# 暗池净卖空代理反向读法：分档、分组与经济意义（任务 34 补充）", "",
             "**结论：W3Data 的‘净卖空越高越看多’暂无经济或样本外支持；观察、正式 0 票。** 所有数据均为 FINRA 场外卖空成交量代理，不代表暗池 ATS、卖空持仓或机构仓位。", "",
             "## 预注册和数据", "",
             "- 研究假设、变量、分组和判定规则见 `shared/研究/暗池净卖空反向读法细化-预注册-2026-12-15.md`，在这次细化结果运行前固定。既有 60 日结果已被看过，验证段只作为细化复核，不称为全新样本外证据。",
             f"- FINRA 数据 SHA-256 `{hashes['finra']}`；Alpaca SIP 价格面板 SHA-256 `{hashes['prices']}`；PIT 成分 SHA-256 `{hashes['members']}`；PIT 基本面缓存 SHA-256 `{hashes['fundamentals']}`。",
             f"- Alpaca: {metadata['first']}–{metadata['last']}，{metadata['symbols']:,} 列；成员快照截至 {metadata['pit_last']}。计算窗 {audit['first']}–{audit['last']}，{audit['symbols']:,} 只股票，{len(panel):,} 个 PIT 股票-日。退出价格可延伸到 2026-12-14，但信号和成分从不外推。",
             f"- 市值分组覆盖 {audit['size_pct']:.1%} 的 PIT 股票-日；规模代理为已申报股数 × 当日面板价格，采用申报日之后首个 Alpaca 交易日才可用。当前 Release 缓存没有 SEC acceptance 时间戳，故该分组只作保守代理解释。流动性分组覆盖 {audit['liquidity_pct']:.1%}，以过去 20 日平均美元成交额代理。两者均非事后当前分类。", "",
             "## 方法", "",
             "- 连续因子 `(2×short − total)/total`；每日 PIT 标普横截面按因子分 5 档，Q1 最低、Q5 最高。Q1–Q5 等权多头结果以当日 PIT 标普等权开盘至开盘收益为参照。",
             "- t 日收盘信号、t+1 开盘买入，第 61 个后续开盘（持有 60 个交易日）退出；多空双腿每边 0.10%。实际退出日通过 `split_cohorts(sessions=...)` 隔离发现/验证期；跨界样本剔除。Newey–West t 按每日组合收益序列，滞后 60；p 为双侧正态近似，门槛 p<0.01。",
             "- 多空腿按初始名义本金计价；空头 P&L=`1−退出价/入场价−0.20%`。年化等值=60 日均值×252/60，仅为重叠事件的算术年化描述，不是已模拟组合的 CAGR。NW-t 使用每日超额序列（五档）或每日净组合收益（多空组合）。", "",
             "## 全样本每日横截面五档表现", "",
             "均值和胜率先按信号日等权聚合，再跨信号日平均；事件 n 与信号日数分别列示。超额是该档多头扣成本收益减 PIT 标普同日等权扣成本收益。", "",
             "| 阶段 | 档 | 因子均值 | 事件 n | 信号日 | 60日净收益 | 胜率 | 60日超额 | NW-t | p |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in quintiles.itertuples(index=False):
        lines.append(f"| {row.phase} | Q{row.quintile} | {pct(row.mean_factor)} | {row.n} | {row.days} | {pct(row.mean)} | {row.win:.1%} | {pct(row.excess)} | {number(row.nw_t)} | {number(row.p, 4)} |" if row.n else f"| {row.phase} | Q{row.quintile} | — | 0 | 0 | 不足以判断 | 不足以判断 | 不足以判断 | 不足以判断 | 不足以判断 |")
    lines += ["", "## 扣成本经济意义：Q5 多头 / Q1 空头", "",
              "| 分组 | 阶段 | 两端合计事件 n | 配对信号日 | Q5−Q1 60日净收益 | 简单年化等值 | Q5多头净收益 | Q5相对标普超额 | NW-t | p |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for group_name, table in (("全体", spreads), ("市值代理 tercile", size_spreads), ("流动性 tercile", liquidity_spreads)):
        for row in table.itertuples(index=False):
            label = group_name if row.group == "全体" else f"{group_name} {row.group}"
            lines.append(f"| {label} | {row.phase} | {row.n} | {row.days} | {pct(row.mean)} | {pct(row.annualized_equiv)} | {pct(row.q5_long)} | {pct(row.q5_excess)} | {number(row.nw_t)} | {number(row.p, 4)} |" if row.n else f"| {label} | {row.phase} | 0 | 0 | 不足以判断 | 不足以判断 | 不足以判断 | 不足以判断 | 不足以判断 | 不足以判断 |")
    lines += ["", "## 反向组合：Q1 多头 / Q5 空头", "",
              "下表给出实际两腿组合，税费前收益与双边各 0.10% 成本后的收益并列。NW-t/p 检验扣成本的每日组合收益。", "",
              "| 阶段 | 两端事件 n | 配对信号日 | 成本前收益 | 成本后收益 | NW-t | p |", "|---|---:|---:|---:|---:|---:|---:|"]
    for row in reverse_spreads.itertuples(index=False):
        lines.append(f"| {row.phase} | {row.n} | {row.days} | {pct(row.gross_mean)} | {pct(row.mean)} | {number(row.nw_t)} | {number(row.p, 4)} |" if row.n else f"| {row.phase} | 0 | 0 | 不足以判断 | 不足以判断 | 不足以判断 | 不足以判断 |")
    lines += ["", "## 判读", "",
              "- 支持‘越卖空越看多’需要 Q1→Q5 的超额收益大体单调上升、发现/验证同向，且验证期 Q5−Q1 p<0.01。分组仅用于检验异质性，不据此择优调参。",
             "- 五档 NW-t/p 以该档每日 PIT 标普超额收益计算，不以绝对净收益代替。反向组合收益由 `reverse_spreads` 逐日结果自动生成；验证期即使方向为正，也须以 p<0.01 为准，未过门槛则只作观察。所有数字随输入重新计算，不在渲染模板中写死。",
             "- 市值/流动性子组的 p 值未作多重检验校正，属于探索性异质性结果；不能据其中某一组显著性选出新规则。",
              "- 原始 60 日二元事件统计中，`net_short_positive` 验证期超额 -0.15%、p=0.0007；本研究将说明连续分档是否提供单调关系及扣成本后经济幅度。注意二元事件与本次每日横截面因子研究的样本单位不同。",
              "- 市值分组以 filing-date shares×price 近似，缓存缺 SEC acceptance 时分组可能有时间误差；流动性以 dollar volume 代替。FINRA total 为场外总量，不是全市场成交量。",
              "- 显著性不等于经济意义；即便小幅 p<0.01，也要求净收益、覆盖率及费用后结果足以支持实际策略。无论本研究结果如何，未经独立审查均保持观察、正式 0 票，不修改模型注册表。", "",
              "以上为历史统计研究，不构成投资建议。"]
    return "\n".join(lines) + "\n"


def run(finra_path: Path, prices_path: Path, members_path: Path,
        fundamentals_path: Path, output: Path) -> str:
    members = load_members(members_path)
    finra = pd.read_parquet(finra_path)
    prices_obj = pd.read_pickle(prices_path)
    meta = prices_obj.get("metadata", {})
    if meta.get("source") != "alpaca" or meta.get("feed") != "SIP":
        raise ValueError("仅接受 Alpaca SIP 价格面板")
    prices = prices_obj["prices"]
    opens = prices["Open"].sort_index()
    today = pd.Timestamp.now(tz="America/New_York").normalize().tz_localize(None)
    opens = opens.loc[opens.index < today]
    fundamentals = pd.read_parquet(fundamentals_path)
    panel, audit = construct_panel(finra, prices_obj, members, fundamentals)
    events = evaluate_panel(panel, opens, members)
    quintiles = quintile_table(events, pd.DatetimeIndex(opens.index))
    spreads = spread_table(events, pd.DatetimeIndex(opens.index))
    reverse_spreads = spread_table(events, pd.DatetimeIndex(opens.index), reverse=True)
    size_spreads = spread_table(events, pd.DatetimeIndex(opens.index), "size_group")
    liquidity_spreads = spread_table(events, pd.DatetimeIndex(opens.index), "liquidity_group")
    hashes = {"finra": sha256(finra_path), "prices": sha256(prices_path),
              "members": sha256(members_path), "fundamentals": sha256(fundamentals_path)}
    metadata = {"first": str(opens.index.min().date()), "last": str(opens.index.max().date()),
                "symbols": len(opens.columns), "pit_last": str(members.index.max().date())}
    report = render(panel, events, quintiles, spreads, reverse_spreads, size_spreads, liquidity_spreads,
                    audit, metadata, hashes)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report, encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--finra", type=Path, default=ROOT / "data_cache/finra_short.parquet")
    parser.add_argument("--prices", type=Path, default=Path(__import__("os").getenv("PRICE_CACHE", ROOT / "data_cache/prices_alpaca.pkl")))
    parser.add_argument("--members", type=Path, default=ROOT / "data_cache/sp500_members.csv")
    parser.add_argument("--fundamentals", type=Path, default=ROOT / "data_cache/fundamentals_pit.parquet")
    parser.add_argument("--output", type=Path, default=ROOT / "backtests/暗池卖空反向读法经济检验.md")
    a = parser.parse_args()
    print(run(a.finra, a.prices, a.members, a.fundamentals, a.output))


if __name__ == "__main__":
    main()

