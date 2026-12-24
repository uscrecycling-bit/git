"""DP1：场外大单净买占比的五分位检验。观察，0 票。

方向沿用暗池试点：成交前 NBBO，成交价到卖一算买、到买一算卖，中间和未知不硬分。
OF1 没有证明报价法比涨跌法更准，也没有改正式分类，所以这里不改成涨跌规则。
场外大单净买 = 主动买大单金额 − 主动卖大单金额，再除以当天总成交额。
期权到期日（每月第三个周五）不进五分位。不足 5 只股票的日期不分档。
收盘信号，次日开盘买入，单边 0.10%。检验的是最高档减去当天同池等权。
发现期和验证期按真实退出日切开。验证期 p<0.01 且两段同向才算有效，否则无效。
"""
from __future__ import annotations

import math
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from quant_lab.backtest_utils import newey_west_t, split_cohorts
from quant_lab.darkpool_direction import BLOCK_DOLLARS

COST = 0.001
MIN_NAMES = 5
MIN_DAYS = 30


def is_third_friday(day: date) -> bool:
    return day.weekday() == 4 and 15 <= day.day <= 21


def resonance_universe(root: Path) -> list[str]:
    """最新一张共振榜里，标成共振多或共振空的股票。不是整张 3000 只扫描名单。"""
    path = root / "data" / "resonance_board.csv"
    if not path.is_file():
        return []
    board = pd.read_csv(path, usecols=["代码", "price_as_of", "共振"])
    if board.empty:
        return []
    latest = board.loc[board["price_as_of"].eq(board["price_as_of"].max())]
    names = latest.loc[latest["共振"].astype(str).str.contains("共振"), "代码"]
    return sorted(dict.fromkeys(names.astype(str)))


def block_ratio(direction: pd.DataFrame, turnover: pd.DataFrame) -> pd.DataFrame:
    """Daily off-exchange block net buy divided by total turnover. Missing stays missing."""
    empty = pd.DataFrame(columns=["日期", "代码", "净买占比", "可分类占比"])
    if direction is None or direction.empty:
        return empty
    work = direction.rename(columns={"session_date": "日期", "ticker": "代码"}).copy()
    work["日期"] = pd.to_datetime(work["日期"], errors="coerce").dt.date
    buy = pd.to_numeric(work["block_buy_notional"], errors="coerce") if "block_buy_notional" in work else np.nan
    sell = pd.to_numeric(work["block_sell_notional"], errors="coerce") if "block_sell_notional" in work else np.nan
    work["净买"] = buy - sell
    work["可分类占比"] = pd.to_numeric(work.get("classified_notional_fraction"), errors="coerce")
    if turnover is None or turnover.empty:
        work["成交额"] = np.nan
    else:
        book = turnover.copy()
        book["日期"] = pd.to_datetime(book["日期"], errors="coerce").dt.date
        book["成交额"] = pd.to_numeric(book["成交额"], errors="coerce")
        work = work.merge(book[["日期", "代码", "成交额"]], on=["日期", "代码"], how="left")
    usable = work["成交额"].gt(0) & work["净买"].notna()
    work["净买占比"] = np.where(usable, work["净买"] / work["成交额"], np.nan)
    work["到期日"] = work["日期"].map(lambda day: bool(day) and is_third_friday(day))
    return work.loc[:, ["日期", "代码", "净买占比", "可分类占比", "到期日"]]


def assign_quintiles(ratios: pd.DataFrame) -> pd.DataFrame:
    """Quintile 5 is the highest block-net-buy share. A day with fewer than 5 names gets no bucket."""
    out = ratios.copy()
    out["分档"] = pd.NA
    if out.empty:
        return out
    for day, group in out.groupby("日期", sort=False):
        chosen = group.loc[~group["到期日"].fillna(False) & group["净买占比"].notna()]
        if len(chosen) < MIN_NAMES:
            continue
        order = chosen.sort_values(["净买占比", "代码"], kind="mergesort")
        buckets = pd.qcut(np.arange(len(order)), MIN_NAMES, labels=[1, 2, 3, 4, 5])
        out.loc[order.index, "分档"] = [int(bucket) for bucket in buckets]
        del day
    return out


def open_return(opens: pd.DataFrame, sessions: pd.DatetimeIndex, day: date, ticker: str, horizon: int) -> float | None:
    """Next-open entry, exit `horizon` sessions later, one-way cost on both trades."""
    if ticker not in opens.columns or horizon < 1:
        return None
    stamp = pd.Timestamp(day)
    entry_at = int(sessions.searchsorted(stamp, side="right"))
    exit_at = entry_at + horizon
    if exit_at >= len(sessions):
        return None
    entry = opens.at[sessions[entry_at], ticker] if sessions[entry_at] in opens.index else np.nan
    exit_ = opens.at[sessions[exit_at], ticker] if sessions[exit_at] in opens.index else np.nan
    if not (np.isfinite(entry) and np.isfinite(exit_) and entry > 0 and exit_ > 0):
        return None
    return float(exit_ / entry * (1 - COST) ** 2 - 1)


def evaluate(assigned: pd.DataFrame, opens: pd.DataFrame, horizon: int, split: pd.Timestamp) -> dict:
    sessions = pd.DatetimeIndex(opens.index).sort_values()
    rows = []
    for record in assigned.itertuples(index=False):
        if pd.isna(record.分档):
            continue
        ret = open_return(opens, sessions, record.日期, record.代码, horizon)
        if ret is None:
            continue
        rows.append({"日期": pd.Timestamp(record.日期), "代码": record.代码, "分档": int(record.分档), "收益": ret})
    trades = pd.DataFrame(rows)
    blank = {"持有": horizon, "样本笔数": 0, "天数": 0, "结论": "无效", "发现期": None, "验证期": None, "各档": {}}
    if trades.empty:
        return blank
    daily = []
    for day, group in trades.groupby("日期", sort=True):
        pool = float(group["收益"].mean())
        top = group.loc[group["分档"].eq(5), "收益"]
        if top.empty:
            continue
        daily.append({"日期": day, "超额": float(top.mean() - pool), "最高档": float(top.mean())})
    spread = pd.DataFrame(daily).set_index("日期")
    if spread.empty:
        return blank
    discovery, validation = split_cohorts(
        spread.index, None, pd.Timestamp(split), sessions=sessions, holding_sessions=horizon)
    phases = {}
    for name, mask in (("发现期", discovery), ("验证期", validation)):
        series = spread.loc[mask, "超额"] if mask.any() else pd.Series(dtype=float)
        phases[name] = _phase(series, horizon)
    same = (phases["发现期"]["均值"] is not None and phases["验证期"]["均值"] is not None
            and phases["发现期"]["均值"] * phases["验证期"]["均值"] > 0)
    passed = same and phases["验证期"]["p"] is not None and phases["验证期"]["p"] < 0.01
    buckets = {bucket: float(trades.loc[trades["分档"].eq(bucket), "收益"].mean()) for bucket in range(1, 6)
               if trades["分档"].eq(bucket).any()}
    return {
        "持有": horizon, "样本笔数": int(len(trades)), "天数": int(len(spread)),
        "结论": "有效" if passed else "无效", "发现期": phases["发现期"], "验证期": phases["验证期"], "各档": buckets,
    }


def _phase(series: pd.Series, horizon: int) -> dict:
    clean = series.dropna()
    if len(clean) < MIN_DAYS or float(clean.std(ddof=1) or 0) == 0:
        return {"天数": int(len(clean)), "均值": float(clean.mean()) if len(clean) else None, "t": None, "p": None}
    t = float(newey_west_t(clean, lags=max(0, horizon - 1)))
    p = float(math.erfc(abs(t) / math.sqrt(2))) if math.isfinite(t) else None
    return {"天数": int(len(clean)), "均值": float(clean.mean()), "t": t if math.isfinite(t) else None, "p": p}


def render(report: dict) -> str:
    lines = [
        "# 暗池方向回测（2026-12）",
        "",
        report["说明"],
        "",
        f"目标股票池是 {report['池日期'] or '—'} 共振榜里的共振多和共振空，共 {report['池股票']} 只。任务里写的约 150 只，实际以这一天的榜为准。",
        f"方向日度汇总 {report['方向股票']} 只、{report['方向日期']} 天（{report['方向起'] or '—'} 至 {report['方向止'] or '—'}）。",
        f"其中能算净买占比的 {report['有占比']} 行，第三个周五剔除 {report['剔除到期']} 行，可分档 {report['可分档']} 行。",
        f"场外成交里分得出方向的金额，中位数占 { _pct(report['可分类中位']) }。未知方向没有算进净买，也没有当成 0。",
        f"大单门槛是单笔 {BLOCK_DOLLARS / 1e4:.0f} 万美元，沿用试点，没有重调。价格用 Alpaca 复权日 K 的开盘价。单边成本 0.10%。",
        "事先定的检验：最高档的净收益，减去同一天可分档股票的等权净收益。两段同向，并且验证期 p<0.01，才算有效。",
        "",
        f"结论：**{report['总结']}**。不改评分，信号维持观察，0 票。",
        "",
    ]
    for item in report["结果"]:
        lines += [f"## {item['持有']} 日", "",
                  f"样本 {item['样本笔数']} 笔，{item['天数']} 个有最高档的交易日。结论：{item['结论']}。", ""]
        lines += ["| 段 | 天数 | 日均超额 | t | p |", "|---|---:|---:|---:|---:|"]
        for name in ("发现期", "验证期"):
            phase = item[name] or {}
            lines.append(f"| {name} | {phase.get('天数') or 0} | {_num(phase.get('均值'))} | {_num(phase.get('t'))} | {_p(phase.get('p'))} |")
        if item["各档"]:
            lines += ["", "各档平均净收益：" + "，".join(f"Q{bucket} {_num(value)}" for bucket, value in item["各档"].items())]
        lines.append("")
    lines += [
        "局限：这次没有 Alpaca 钥匙，没有把样本扩到 6 个月。试点里一只股票一天大约要一分多钟，150 只乘 6 个月也放不进现有 150 分钟的工作流。",
        "休市把到期日提前到周四时，周四仍会进入计算。",
        "共振榜在 2025-10-30 和 2026-12-01 之间没有快照，所以没有用今天的名单倒推 11 月的股票池。",
        "",
    ]
    return "\n".join(lines)


def _pct(value) -> str:
    return "—" if value is None or not np.isfinite(value) else f"{value:.1%}"


def _num(value) -> str:
    return "—" if value is None or not np.isfinite(value) else f"{value:+.4f}"


def _p(value) -> str:
    return "—" if value is None or not np.isfinite(value) else f"{value:.4f}"
