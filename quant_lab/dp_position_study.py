"""暗池仓位统一回测。观察，正式权重 0。

信号用 t 日收盘的暗池仓位（净卖空的 20 日累计）。仓位为正按既有注释视为背后买盘，次日开盘做多。
卖空股数 / 总股数只叫 FINRA 卖空成交占比，不叫暗池卖空，也不当空头持仓。
缺文件留空。不联网，不改权重。
"""
from __future__ import annotations

import math
from datetime import date
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pandas as pd

from apps.sqrc_data_mcp.schemas import nyse_session_bounds
from quant_lab import dp_position
from quant_lab.backtest_utils import split_cohorts

UNIVERSE = ("AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA", "SPY", "QQQ")
HORIZONS = (5, 20)
COST = 0.001  # 单边。来回扣两次。
ROUND_TRIP = COST * 2


def _next_session(day: date) -> date | None:
    cursor = day
    for _ in range(14):
        cursor = date.fromordinal(cursor.toordinal() + 1)
        opened, _closed, _half, source = nyse_session_bounds(cursor)
        if source == "calendar_range_unknown":
            return None
        if opened is not None:
            return cursor
    return None


def load_finra(folder: Path, names: tuple[str, ...] = UNIVERSE) -> tuple[pd.DataFrame, list[str]]:
    frames, missing = [], []
    for name in names:
        path = folder / f"{name}.csv"
        if not path.exists():
            missing.append(name)
            continue
        frame = pd.read_csv(path)
        if not {"date", "short", "total"}.issubset(frame.columns):
            missing.append(name)
            continue
        frame = frame[["date", "short", "total"]].copy()
        frame["ticker"] = name
        frames.append(frame)
    if not frames:
        return pd.DataFrame(columns=["date", "ticker", "short", "total"]), missing
    return pd.concat(frames, ignore_index=True), missing


def load_opens(folder: Path, names: tuple[str, ...]) -> pd.DataFrame:
    frames = []
    for name in names:
        path = folder / f"{name}.csv"
        if not path.exists():
            continue
        frame = pd.read_csv(path, usecols=["日期", "Open", "Close"])
        frame["date"] = pd.to_datetime(frame["日期"], errors="coerce")
        frame["open"] = pd.to_numeric(frame["Open"], errors="coerce")
        frame["收盘"] = pd.to_numeric(frame["Close"], errors="coerce")
        frame["ticker"] = name
        frames.append(frame.dropna(subset=["date", "open"])[["date", "ticker", "open", "收盘"]])
    if not frames:
        return pd.DataFrame(columns=["date", "ticker", "open", "收盘"])
    return pd.concat(frames, ignore_index=True)


def forward_return(panel: pd.DataFrame, opens: pd.DataFrame, horizon: int) -> pd.Series:
    """Next-session open to the open `horizon` sessions later. A missing session is not filled."""
    lookup = {(row.ticker, pd.Timestamp(row.date).date()): float(row.open)
              for row in opens.itertuples(index=False)}
    values = []
    for row in panel.itertuples(index=False):
        entry = _next_session(pd.Timestamp(row.date).date())
        exit_day = entry
        for _step in range(horizon):
            exit_day = _next_session(exit_day) if exit_day is not None else None
        if entry is None or exit_day is None:
            values.append(np.nan)
            continue
        cursor = entry
        missing = False
        while cursor != exit_day:
            if (row.ticker, cursor) not in lookup:
                missing = True
                break
            cursor = _next_session(cursor)
            if cursor is None:
                missing = True
                break
        entry_px = lookup.get((row.ticker, entry))
        exit_px = lookup.get((row.ticker, exit_day))
        if missing or not entry_px or exit_px is None:
            values.append(np.nan)
        else:
            values.append(exit_px / entry_px - 1)
    return pd.Series(values, index=panel.index)


def _newey_west_t(values: pd.Series, lags: int) -> float:
    path = Path(__file__).resolve().parent / "mre" / "timeseries.py"
    spec = spec_from_file_location("_k2_newey_west", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return float(module.newey_west_t(values, lags))


def _p_value(t_stat: float) -> float | None:
    if t_stat is None or not math.isfinite(t_stat):
        return None
    return float(math.erfc(abs(t_stat) / math.sqrt(2)))


def _daily_excess(frame: pd.DataFrame) -> pd.Series:
    """Signal names pay the round trip. The equal-weight pool is the benchmark and pays nothing,
    otherwise the cost cancels out of the difference."""
    rows = []
    for day, part in frame.groupby("date", sort=True):
        signal = part.loc[part["signal"]]
        if signal.empty or not part["forward"].notna().any():
            continue
        chosen = float(signal["forward"].mean()) - ROUND_TRIP
        base = float(part["forward"].mean())
        rows.append((day, chosen - base))
    if not rows:
        return pd.Series(dtype=float)
    return pd.Series({day: value for day, value in rows})


def evaluate(finra: pd.DataFrame, opens: pd.DataFrame, missing: list[str]) -> dict:
    if finra.empty or opens.empty:
        return {"status": "insufficient", "reason": "missing_finra_or_opens", "missing": missing,
                "weight": 0, "probability": None}
    close = opens[["date", "ticker", "收盘"]]
    built = dp_position.compute(finra, close)
    built["FINRA卖空成交占比"] = built["short"] / built["total"].replace(0, np.nan)
    ready = built.dropna(subset=["暗池仓位"]).copy()
    if ready.empty:
        return {"status": "insufficient", "reason": "position_warmup", "missing": missing,
                "weight": 0, "probability": None}
    ready["signal"] = ready["暗池仓位"] > 0
    sessions = pd.DatetimeIndex(sorted(opens["date"].unique()))
    dates = pd.DatetimeIndex(sorted(ready["date"].unique()))
    split = dates[int(len(dates) * 0.70)]
    horizons = {}
    for horizon in HORIZONS:
        work = ready.copy()
        work["forward"] = forward_return(work, opens, horizon)
        work = work.dropna(subset=["forward"])
        if work.empty:
            horizons[horizon] = {"status": "insufficient", "reason": "no_forward"}
            continue
        discovery, validation = split_cohorts(pd.DatetimeIndex(work["date"]), None, split,
                                               sessions=sessions, holding_sessions=horizon)
        work["cohort"] = np.where(discovery, "discovery", np.where(validation, "validation", "span"))
        phases = {}
        for name in ("discovery", "validation"):
            part = work.loc[work["cohort"].eq(name)]
            excess = _daily_excess(part) if len(part) else pd.Series(dtype=float)
            excess = excess.dropna()
            if len(excess) < 30:
                phases[name] = {"status": "insufficient", "days": int(len(excess)), "probability": None}
                continue
            t_stat = _newey_west_t(excess, horizon - 1)
            p_value = _p_value(t_stat)
            phases[name] = {
                "status": "observation",
                "days": int(len(excess)),
                "windows": int(len(excess)) // horizon,
                "mean_excess_after_cost": float(excess.mean()),
                "newey_west_t": t_stat,
                "p": p_value,
                "passes_0_01": bool(p_value is not None and p_value < 0.01 and excess.mean() > 0),
                "probability": None,
            }
        horizons[horizon] = {"split": str(pd.Timestamp(split).date()), "phases": phases, "weight": 0}
    latest = built.sort_values("date").groupby("ticker").tail(1)
    snapshot = []
    for row in latest.itertuples(index=False):
        snapshot.append({
            "ticker": row.ticker,
            "date": pd.Timestamp(row.date).date().isoformat(),
            "FINRA卖空成交占比": None if pd.isna(row.FINRA卖空成交占比) else float(row.FINRA卖空成交占比),
            "暗池仓位": None if pd.isna(row.暗池仓位) else float(row.暗池仓位),
            "净卖空方向": row.净卖空方向,
        })
    passed = any(item.get("phases", {}).get("validation", {}).get("passes_0_01") for item in horizons.values())
    confirmed = any(
        item.get("phases", {}).get("validation", {}).get("passes_0_01")
        and item.get("phases", {}).get("discovery", {}).get("passes_0_01")
        for item in horizons.values())
    return {
        "status": "observation",
        "weight": 0,
        "promoted": False,
        "validation_passed": passed,
        "confirmed": confirmed,
        "hypothesis": "暗池仓位>0 次日开盘做多。这是观察，不是空头持仓。",
        "cost": "单边 0.10%，来回 0.20%，只从信号组扣；基准是同池等权，不扣成本",
        "missing": missing,
        "horizons": horizons,
        "latest": snapshot,
        "probability": None,
    }


def render(result: dict) -> str:
    lines = [
        "# 暗池仓位信号（K2，2026-12）",
        "",
        "观察，正式权重 0。没有改评分。不构成投资建议。",
        "",
        result["hypothesis"] if "hypothesis" in result else "数据不足，没有回测。",
        "",
        "FINRA 卖空成交占比 = data/finra_short 的 short ÷ total。它不是场外卖出方向，也不等于空头持仓。",
        f"成本：{result.get('cost', '—')}。发现期和验证期按真实入场、退出日分开。重叠收益用 Newey–West。",
        f"缺数据：{', '.join(result.get('missing') or []) or '无'}。这些名字没有补造。",
        "",
    ]
    for horizon, item in (result.get("horizons") or {}).items():
        lines.append(f"## {horizon} 日")
        lines.append("")
        phases = item.get("phases") or {}
        if not phases:
            lines.append(f"不可用：{item.get('reason', '样本不足')}。")
            lines.append("")
            continue
        lines.append(f"切分日 {item.get('split')}。")
        lines.append("")
        lines.append("| 阶段 | 天数 | 约合独立窗口 | 成本后超额 | Newey–West t | p |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for name in ("discovery", "validation"):
            phase = phases.get(name) or {}
            if phase.get("status") != "observation":
                lines.append(f"| {name} | {phase.get('days', 0)} | — | — | — | 样本不足 |")
            else:
                p_text = "—" if phase["p"] is None else f"{phase['p']:.4g}"
                t_text = "—" if phase["newey_west_t"] is None or not math.isfinite(phase["newey_west_t"]) else f"{phase['newey_west_t']:.2f}"
                lines.append(
                    f"| {name} | {phase['days']} | {phase['windows']} | {phase['mean_excess_after_cost']:.4%} | "
                    f"{t_text} | {p_text} |"
                )
        lines.append("")
    lines.append("最新一天只列已有文件。仓位是净卖空的 20 日累计，不是持仓报告。")
    lines.append("")
    lines.append("| 代码 | 日期 | FINRA卖空成交占比 | 暗池仓位 | 净卖空方向 |")
    lines.append("|---|---|---:|---:|---|")
    for row in result.get("latest") or []:
        ratio = "—" if row["FINRA卖空成交占比"] is None else f"{row['FINRA卖空成交占比']:.2%}"
        position = "—" if row["暗池仓位"] is None else f"{row['暗池仓位']:.0f}"
        lines.append(f"| {row['ticker']} | {row['date']} | {ratio} | {position} | {row['净卖空方向']} |")
    if result.get("confirmed"):
        lines += ["", "同一持有期的发现期和验证期都 p<0.01 且超额为正。仍保持观察，不改正式权重。", ""]
    elif result.get("validation_passed"):
        lines += ["", "**结论：结果不稳，没有确认。** 验证期有一组 p<0.01，但发现期没有同样的效果，"
                  "持有期互相重叠，独立窗口很少。维持观察，0 票，不改正式权重。", ""]
    else:
        lines += ["", "没有一组验证期同时超额为正且 p<0.01。信号维持观察。", ""]
    return "\n".join(lines)


def run(finra_dir: Path, kline_dir: Path) -> dict:
    finra, missing = load_finra(finra_dir)
    opens = load_opens(kline_dir, tuple(name for name in UNIVERSE if name not in missing))
    result = evaluate(finra, opens, missing)
    result["report"] = render(result)
    return result
