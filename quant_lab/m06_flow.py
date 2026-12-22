"""M06 主力资金观察引擎。

只读研究。正式权重恒为 0。成交方向是估计，不是已确认的机构身份。
不联网、不读密钥、不写数据库、不改 SQM 权重。

逐笔动态门槛只在调用方提供成交明细时计算。``data/flow`` 里的
「大单净买」来自既有汇总，本模块不会把它重新标成动态门槛的结果。
"""
from __future__ import annotations

import hashlib
import json
import math
from datetime import date, datetime, time as dt_time
from pathlib import Path

import numpy as np
import pandas as pd

SCHEMA = "sqrc-m06-flow-1"
ANALYSIS_SCHEMA = "sqrc.analysis_result.v1"
MODEL_VERSION = "m06-flow-0.4.0"
WEIGHT = 0
HORIZONS = (1, 3, 5, 10, 20, 60)
MIN_PRINTS = 20
PERCENTILE = 0.95
SESSION_SHARE = 0.002
ADV_SHARE = 0.0015
QUOTE_MAX_AGE_S = 1.0
SPLIT_GAP_S = 2.0
CLUSTER_WINDOW_S = 30.0
COST_BPS = 10.0
MIN_STUDY_N = 30
SKIP_CONDITIONS = {"T", "U", "W", "4", "7", "9", "B", "C", "G", "H", "M", "N", "P", "Q", "R", "V", "Z"}
UNIVERSE = ("TSLA", "NVDA", "SPCX", "VST", "SPY", "QQQ")

STATES = (
    "疑似底部吸筹",
    "资金流入与价格突破",
    "买方衰竭",
    "疑似高位派发",
    "卖压释放",
    "资金方向不明确",
)


def load_flow_csv(path: str | Path) -> pd.DataFrame:
    """读取仓库里已有的日频资金流文件。只读，不复制数据库。"""
    frame = pd.read_csv(path)
    if "日期" not in frame.columns:
        raise ValueError("flow csv missing 日期")
    frame["日期"] = pd.to_datetime(frame["日期"], errors="coerce")
    return frame.dropna(subset=["日期"]).sort_values("日期")


def analyze(
    daily: pd.DataFrame | None = None,
    tape: pd.DataFrame | None = None,
    quotes: pd.DataFrame | None = None,
    *,
    ticker: str = "",
    source: str = "supplied",
    as_of: str | None = None,
    adv: float | None = None,
    slot_history: pd.DataFrame | None = None,
    wyckoff_label: str | None = None,
    schwab_authorized: bool = False,
    opens: pd.DataFrame | None = None,
) -> dict:
    """Assemble one observation. ``schwab_authorized`` is ignored on purpose.

    Schwab/TOS stays unavailable until a separate connection review says it
    is accepted. This function never treats a caller flag as that review.
    """
    unavailable = []
    sources = []
    if source == "schwab":
        unavailable.append({"source": "schwab_tos", "reason": "awaiting_connection_acceptance"})
        daily, tape, quotes = None, None, None
    elif source == "alpaca_tape":
        sources.append({"name": "alpaca", "note": "调用方声明为 Alpaca 逐笔。本模块未联网核对。"})
    elif source == "repo_flow_csv":
        sources.append({"name": "repo_flow_csv", "note": "仓库已有 data/flow 日频汇总。"})
    else:
        sources.append({"name": source, "note": "调用方提供的表，不是本模块新抓的数据。"})

    for name, present in (
        ("finra_ats", daily is not None and "ats份额" in getattr(daily, "columns", [])),
        ("sec_13f", False),
        ("sec_form4", False),
    ):
        if not present:
            unavailable.append({"source": name, "reason": "not_in_supplied_frame"})

    daily, daily_gate = _gate_daily(daily, as_of)
    tape, tape_gate = _gate_tape(tape, as_of)
    quotes = _gate_quotes(quotes, as_of)
    direction = _empty_direction()
    large = {"available": False, "reason": "no_tape", "realtime": False}
    dark = {"off_exchange_share": None, "ats_share": None, "direction": "unknown",
            "note": "没有逐笔时，不能把场外成交量解释为买入或卖出。"}
    curves = {"available": False, "reason": "no_tape"}
    if tape is not None and len(tape):
        labeled = classify_direction(tape, quotes, as_of=as_of)
        large = large_trade_report(labeled, adv=adv, slot_history=slot_history)
        direction = direction_report(labeled)
        dark = dark_pool_from_tape(labeled)
        curves = active_flow_curve(labeled)
        curves["dynamic_large_net"] = large.get("dynamic_large_net")
        curves["dynamic_large_buy"] = large.get("dynamic_large_buy")
        curves["dynamic_large_sell"] = large.get("dynamic_large_sell")
        curves["ordinary_active_net"] = curves.get("net_notional")
    elif daily is not None and "场外占比" in daily.columns and len(daily):
        dark = dark_pool_from_daily(daily)

    horizons = horizon_trends(daily) if daily is not None and len(daily) else {"available": False, "reason": "no_daily"}
    state = behavior_state(daily, direction)
    cross = wyckoff_cross_check(state["name"], wyckoff_label)
    study = incremental_study(daily, opens=opens) if daily is not None and len(daily) else {"status": "insufficient", "reason": "no_daily"}
    quality = _quality(daily_gate, tape_gate, bool(tape is not None and len(tape)))
    separated = _separated(dark, direction, daily)
    snapshot = _flow_snapshot(daily, as_of)
    payload = {
        "schema": SCHEMA,
        "domain": "M06",
        "model_version": MODEL_VERSION,
        "status": "observation",
        "weight": WEIGHT,
        "ticker": ticker,
        "as_of": as_of,
        "realtime": False,
        "quality": quality,
        "gates": {"daily": daily_gate, "tape": tape_gate},
        "sources": sources,
        "unavailable": unavailable,
        "large_trade": large,
        "direction": direction,
        "active_flow": curves,
        "separated": separated,
        "horizons": horizons,
        "dark_pool": dark,
        "state": state,
        "wyckoff_cross_check": cross,
        "backtest": study,
        "snapshot": snapshot,
        "history_note": (
            "data/flow 的大单净买是既有固定门槛汇总。"
            "动态门槛只使用同一交易时段里、该笔成交之前的成交，不含未来成交。"
        ),
    }
    payload["analysis_result"] = to_analysis_result(payload)
    payload["report_zh"] = chinese_report(payload)
    return payload


def classify_direction(trades: pd.DataFrame, quotes: pd.DataFrame | None = None, *, max_quote_age_s: float = QUOTE_MAX_AGE_S, as_of: str | None = None) -> pd.DataFrame:
    """Lee–Ready where a fresh quote exists, otherwise tick rule on lit prints.

    Off-exchange prints without a fresh uncrossed quote stay ``unknown``.
    They are not forced through the tick rule. Duplicates and abnormal prints
    do not enter the signed sum.
    """
    frame = trades.copy()
    if "time" in frame.columns:
        frame["time"] = pd.to_datetime(frame["time"])
        frame = frame.sort_values("time")
    elif isinstance(frame.index, pd.DatetimeIndex):
        frame = frame.sort_index()
        frame = frame.reset_index(names="time")
    else:
        raise ValueError("tape needs a time column or a datetime index")
    frame["price"] = pd.to_numeric(frame["price"], errors="coerce")
    frame["size"] = pd.to_numeric(frame["size"], errors="coerce")
    frame["dollars"] = frame["price"] * frame["size"]
    frame, _gate = _gate_tape(frame, as_of)
    frame["duplicate"] = _duplicate_mask(frame)
    frame["off_exchange"] = _off_exchange(frame)
    segments = [_segment(value) for value in frame["time"]]
    frame["session_date"] = [item[0] for item in segments]
    frame["segment"] = [item[1] for item in segments]
    frame["reason"] = _print_reasons(frame)
    _attach_quotes(frame, quotes, max_quote_age_s)
    tick = _lit_tick_signs(frame)
    sides = []
    methods = []
    for pos in range(len(frame)):
        row = frame.iloc[pos]
        if row["reason"] in {"invalid", "abnormal", "duplicate", "excluded_condition", "cancelled", "correction"}:
            sides.append("unknown")
            methods.append("excluded")
            continue
        quote_ok = bool(row.get("quote_ok"))
        if row["off_exchange"]:
            side, method = _quote_side(row) if quote_ok else ("unknown", "no_fresh_quote")
        elif quote_ok and _quote_side(row)[0] != "inside":
            side, method = _quote_side(row)
        elif quote_ok:
            side = _sign_to_side(tick[pos])
            method = "lee_ready_tick" if side != "unknown" else "unknown"
        else:
            side = _sign_to_side(tick[pos])
            method = "tick_rule" if side != "unknown" else "unknown"
        sides.append(side)
        methods.append(method)
    frame["side"] = sides
    frame["method"] = methods
    return frame


def large_trade_report(frame: pd.DataFrame, *, adv: float | None = None, slot_history: pd.DataFrame | None = None) -> dict:
    usable = frame.loc[_signable_row(frame)].copy()
    flags, rule, methods = _causal_large_flags(usable, adv=adv, slot_history=slot_history)
    usable = usable.copy()
    usable["large"] = flags.to_numpy()
    splits = suspect_splits(usable)
    usable["suspect_split"] = splits
    large = usable.loc[usable["large"] & ~usable["suspect_split"]]
    dynamic_buy = _side_notional(large, "buy")
    dynamic_sell = _side_notional(large, "sell")
    frequency = float(usable["large"].mean()) if len(usable) else None
    cluster = _cluster_rate(large)
    impact = _impact(usable)
    return {
        "available": rule != "unavailable",
        "causal": True,
        "realtime": False,
        "rule": rule,
        "weight": WEIGHT,
        "fixed_dollar_threshold": None,
        "methods": methods,
        "n": int(len(usable)),
        "large_count": int(usable["large"].sum()) if len(usable) else 0,
        "large_frequency": frequency,
        "cluster_rate": cluster,
        "suspect_split_count": int(usable["suspect_split"].sum()) if len(usable) else 0,
        "dynamic_large_buy": dynamic_buy,
        "dynamic_large_sell": dynamic_sell,
        "dynamic_large_net": dynamic_buy - dynamic_sell,
        "impact": impact,
        "note": "动态大单净额只统计同一盘前、盘中或盘后里、当时已发生的大单。它不是普通主动成交净额，也不是机构净流入。",
    }


def suspect_splits(frame: pd.DataFrame) -> pd.Series:
    flag = pd.Series(False, index=frame.index)
    if frame.empty or "side" not in frame.columns:
        return flag
    times = pd.to_datetime(frame["time"])
    sizes = frame["size"].to_numpy()
    sides = frame["side"].tolist()
    start = 0
    rows = list(frame.index)
    for pos in range(1, len(frame) + 1):
        split = pos == len(frame)
        if not split:
            gap = (times.iloc[pos] - times.iloc[pos - 1]).total_seconds()
            same = sides[pos] == sides[pos - 1] and sides[pos] in {"buy", "sell"}
            same_segment = True
            if "segment" in frame.columns:
                same_segment = frame["segment"].iloc[pos] == frame["segment"].iloc[pos - 1]
            split = gap > SPLIT_GAP_S or not same or not same_segment
        if not split:
            continue
        run = rows[start:pos]
        if len(run) >= 3 and sides[start] in {"buy", "sell"}:
            chunk = sizes[start:pos]
            med = float(np.median(chunk))
            if med > 0 and np.max(np.abs(chunk - med) / med) <= 0.25:
                flag.loc[run] = True
        start = pos
    return flag


def dark_pool_from_tape(frame: pd.DataFrame) -> dict:
    use = frame.loc[frame["reason"] != "duplicate"] if "reason" in frame.columns else frame
    dollars = use["dollars"].where(use["price"].gt(0) & use["size"].gt(0), 0.0)
    total = float(dollars.sum())
    off = dollars.loc[use["off_exchange"].fillna(False).astype(bool)]
    off_total = float(off.sum())
    known = use["off_exchange"].fillna(False) & use["side"].isin(["buy", "sell"])
    return {
        "off_exchange_share": (off_total / total) if total else None,
        "ats_share": None,
        "finra_delay": "unavailable",
        "direction": "unknown" if not bool(known.any()) else "partial_quote_match",
        "known_off_exchange_notional": float(dollars.loc[known].sum()) if bool(known.any()) else 0.0,
        "note": "代码 D 同时包含 ATS 和内部化。没有 FINRA ATS 报表时不把场外占比叫做暗池占比，也不把未知方向解释成买入或卖出。",
    }


def dark_pool_from_daily(daily: pd.DataFrame) -> dict:
    frame = _normalize_daily(daily)
    share = float(frame["场外占比"].iloc[-1]) if "场外占比" in frame.columns and pd.notna(frame["场外占比"].iloc[-1]) else None
    history = frame["场外占比"].iloc[:-1].tail(20) if "场外占比" in frame.columns else pd.Series(dtype=float)
    anomaly = None
    if share is not None and len(history) >= 5 and float(history.median()) > 0:
        anomaly = share / float(history.median()) - 1
    return {
        "off_exchange_share": share,
        "ats_share": None,
        "finra_delay": "unavailable",
        "direction": "unknown",
        "change_vs_prior_median": anomaly,
        "note": "日频场外占比不能还原 ATS，也不能还原买卖方向。",
    }


def direction_report(frame: pd.DataFrame) -> dict:
    use = frame.loc[frame["reason"] != "duplicate"] if "reason" in frame.columns else frame
    dollars = use["dollars"].where(use["price"].gt(0) & use["size"].gt(0), 0.0)
    buy = float(dollars.loc[use["side"].eq("buy")].sum())
    sell = float(dollars.loc[use["side"].eq("sell")].sum())
    unknown = float(dollars.loc[use["side"].eq("unknown")].sum())
    known = buy + sell
    shares = np.where(use["side"].eq("buy"), use["size"], np.where(use["side"].eq("sell"), -use["size"], np.nan))
    cvd = float(np.nansum(shares))
    total = buy + sell + unknown
    return {
        "status": "observation",
        "weight": WEIGHT,
        "buy_notional": buy,
        "sell_notional": sell,
        "unknown_notional": unknown,
        "unknown_share": (unknown / total) if total else None,
        "estimated_active_net_notional": buy - sell,
        "cvd_shares": cvd,
        "coverage": (known / total) if total else None,
        "identity": "estimate_not_institution",
        "note": "主动买卖和 CVD 只统计方向已知的成交。未知方向不记成零，也不称为已确认的机构净流入。",
    }


def horizon_trends(daily: pd.DataFrame) -> dict:
    frame = _normalize_daily(daily)
    if frame.empty or "大单净买" not in frame.columns:
        return {"available": False, "reason": "missing_large_net"}
    out = {"available": True, "weight": WEIGHT, "windows": {}}
    net = frame["大单净买"].astype(float)
    turnover = frame["成交额"].astype(float) if "成交额" in frame.columns else pd.Series(np.nan, index=frame.index)
    close = frame["收盘"].astype(float) if "收盘" in frame.columns else pd.Series(np.nan, index=frame.index)
    signs = np.sign(net.to_numpy())
    streak, streak_side = _streak(signs)
    for horizon in HORIZONS:
        window = frame.tail(max(horizon * 2, horizon))
        if "日期" in window.columns:
            keep = [ _session_bounds(pd.Timestamp(value).date())[0] is not None for value in window["日期"]]
            window = window.loc[keep].tail(horizon)
        window_net = window["大单净买"].astype(float) if len(window) else pd.Series(dtype=float)
        window_turn = window["成交额"].astype(float) if "成交额" in window.columns and len(window) else pd.Series(dtype=float)
        gaps = _session_gaps(window["日期"]) if "日期" in window.columns and len(window) else 0
        sessions = int(window_net.notna().sum()) if len(window_net) else 0
        enough = sessions >= horizon and gaps == 0
        item = {"horizon": horizon, "enough": enough, "sessions": sessions, "gaps": gaps}
        if enough:
            cumulative = float(window_net.sum())
            base = float(window_turn.sum()) if window_turn.notna().all() else None
            item.update({
                "cumulative_large_net": cumulative,
                "cumulative_over_turnover": (cumulative / base) if base else None,
                "slope": _slope(window_net.to_numpy()),
                "price_change": _window_price(window),
            })
            price = item["price_change"]
            if price is None or base is None:
                item["divergence"] = "unknown"
            elif price > 0.02 and cumulative < 0:
                item["divergence"] = "price_up_flow_down"
            elif price < -0.02 and cumulative > 0:
                item["divergence"] = "price_down_flow_up"
            else:
                item["divergence"] = "none"
        else:
            item["reason"] = "trading_day_gap" if gaps else "insufficient_history"
        out["windows"][str(horizon)] = item
    out["consecutive_days"] = streak
    out["consecutive_side"] = streak_side
    out["acceptance"] = _acceptance(frame)
    out["volume_structure"] = _volume_structure(frame)
    return out


def behavior_state(daily: pd.DataFrame | None, direction: dict) -> dict:
    unknown_share = direction.get("unknown_share")
    if unknown_share is not None and unknown_share > 0.5:
        return _state("资金方向不明确", "unknown_direction_majority")
    if daily is None or not len(daily):
        return _state("资金方向不明确", "no_daily")
    frame = _normalize_daily(daily)
    if len(frame) < 21 or "大单净买" not in frame.columns or "收盘" not in frame.columns:
        return _state("资金方向不明确", "insufficient_history")
    net = frame["大单净买"].astype(float)
    close = frame["收盘"].astype(float)
    turnover = frame["成交额"].astype(float) if "成交额" in frame.columns else None
    last = float(net.iloc[-1])
    five_net = float(net.tail(5).sum())
    five_turn = float(turnover.tail(5).sum()) if turnover is not None else None
    five_pct = five_net / five_turn if five_turn else None
    price20 = float(close.iloc[-1] / close.iloc[-21] - 1)
    prior_high = float(close.iloc[-21:-1].max())
    breakout = bool(close.iloc[-1] >= prior_high)
    day_return = float(close.iloc[-1] / close.iloc[-2] - 1)
    volume = turnover
    stall = False
    quiet = False
    if volume is not None and volume.tail(21).notna().all() and volume.iloc[-21:-1].mean() > 0:
        base = float(volume.iloc[-21:-1].mean())
        stall = bool(volume.iloc[-1] > 1.5 * base and abs(day_return) < 0.005 and last < 0)
        quiet = bool(volume.iloc[-1] <= volume.tail(6).iloc[:-1].mean() and net.tail(4).iloc[:-1].lt(0).all() and last > 0)
    if five_pct is not None and five_pct < -0.002 and price20 > 0.02:
        return _state("疑似高位派发", "flow_down_price_up")
    if stall:
        return _state("买方衰竭", "heavy_volume_price_stall")
    if last > 0 and breakout:
        return _state("资金流入与价格突破", "positive_print_and_breakout")
    if five_pct is not None and five_pct > 0.002 and price20 < -0.02:
        return _state("疑似底部吸筹", "flow_up_price_down")
    if quiet:
        return _state("卖压释放", "outflow_streak_then_positive_on_lighter_volume")
    return _state("资金方向不明确", "no_candidate_rule")


def wyckoff_cross_check(state_name: str, wyckoff_label: str | None) -> dict:
    if not wyckoff_label:
        agreement = "not_compared"
    else:
        label = str(wyckoff_label)
        accumulation = state_name == "疑似底部吸筹" and any(word in label for word in ("吸筹", "SOS", "LPS", "弹簧"))
        distribution = state_name == "疑似高位派发" and any(word in label for word in ("派发", "UTAD", "SOW"))
        if accumulation or distribution:
            agreement = "agree"
        elif state_name in {"疑似底部吸筹", "疑似高位派发"}:
            agreement = "disagree"
        else:
            agreement = "not_compared"
    return {
        "wyckoff_label": wyckoff_label,
        "agreement": agreement,
        "added_to_score": False,
        "weight": WEIGHT,
        "note": "与威科夫互相验证，不重复计分。",
    }


def incremental_study(daily: pd.DataFrame, horizon: int = 5, min_n: int = MIN_STUDY_N, opens: pd.DataFrame | None = None) -> dict:
    """Enter at the next NYSE session open. Close prices are never a substitute."""
    frame = _normalize_daily(daily)
    if frame.empty or "大单净买" not in frame.columns:
        return {"status": "insufficient", "reason": "missing_columns", "weight": WEIGHT}
    book, open_source = _open_book(frame, opens)
    if book is None:
        return {"status": "insufficient", "reason": "missing_executable_open", "weight": WEIGHT, "note": "没有下一交易日开盘价，不用收盘价代替。"}
    forward = _next_open_returns(frame, book, horizon)
    signal = frame["大单净买"].astype(float).gt(0) & forward.notna()
    valid = forward.notna()
    result = {
        "status": "observation",
        "weight": WEIGHT,
        "horizon": horizon,
        "entry": "next_session_open",
        "exit": f"open_after_{horizon}_sessions",
        "open_source": open_source,
        "adjustment": "unknown",
        "cost_bps": COST_BPS,
        "n_valid": int(valid.sum()),
        "n_signal": int(signal.sum()),
        "last_rows_withheld": horizon + 1,
        "probability": None,
        "significance": {"status": "not_computed", "method": "newey_west", "promotes_weight": False},
    }
    if int(signal.sum()) < min_n or int(valid.sum()) < min_n:
        result["status"] = "insufficient"
        result["reason"] = "sample_below_30"
        return result
    gross = float(forward.loc[signal].mean() - forward.loc[valid].mean())
    cost = COST_BPS / 10000.0
    positions = np.flatnonzero(valid.to_numpy())
    cut = max(min_n, int(len(positions) * 0.7))
    outside = positions[cut:]
    result.update({
        "incremental_gross": gross,
        "incremental_after_cost": gross - cost,
        "false_positive_rate": float((forward.loc[signal] <= 0).mean()),
        "persistence_lag1": _persistence(frame["大单净买"].astype(float)),
        "in_sample_n": int(len(positions[:cut])),
        "out_of_sample_n": int(len(outside)),
        "out_of_sample_incremental": _subset_increment(forward, signal, outside),
        "divergence": _divergence_effect(frame, forward, horizon) if "收盘" in frame.columns else {"status": "insufficient", "reason": "missing_close"},
        "liquidity": _liquidity_precision(frame, forward, signal),
        "significance": _significance(forward.loc[signal], horizon),
        "note": "重叠持有用 Newey-West。这不是上涨或下跌概率，也不能升权。",
    })
    return result


def chinese_report(payload: dict) -> str:
    state = payload["state"]["name"]
    direction = payload["direction"]
    lines = [
        "M06 主力资金观察",
        f"模型 {payload['model_version']}。状态：观察。正式权重：0。",
        f"标的：{payload.get('ticker') or '未指定'}。数据时点：{payload.get('as_of') or '未提供'}。",
        "这不是买卖指令。估计的成交方向不是已确认的机构净流入。",
        f"候选状态：{state}。原因：{payload['state']['reason']}。",
    ]
    if direction.get("unknown_share") is not None:
        lines.append(
            "方向已知的主动买额 "
            f"{direction['buy_notional']:.0f}，主动卖额 {direction['sell_notional']:.0f}，"
            f"未知方向 {direction['unknown_notional']:.0f}。"
        )
    else:
        lines.append("没有逐笔方向估计。不把缺失写成中性流入。")
    large = payload["large_trade"]
    if large.get("available"):
        lines.append(
            f"大单规则：{large['rule']}。大单 {large['large_count']} 笔，"
            f"频率 {large['large_frequency']}。疑似拆单 {large['suspect_split_count']} 笔。"
            "没有使用全市场统一的固定金额门槛。"
        )
    else:
        lines.append("没有足够逐笔，动态大单门槛不可用。")
    dark = payload["dark_pool"]
    lines.append(
        "暗池：场外占比 "
        f"{dark.get('off_exchange_share')}。ATS 份额：{dark.get('ats_share') or '不可用'}。"
        f"场外方向：{dark.get('direction') or 'unknown'}。不能把暗池成交量直接当成买入或卖出。"
    )
    windows = (payload.get("horizons") or {}).get("windows") or {}
    for key in ("1", "3", "5", "10", "20", "60"):
        item = windows.get(key) or {}
        if item.get("enough"):
            lines.append(f"{key} 日大单净买累计 {item['cumulative_large_net']:.0f}，背离 {item['divergence']}。")
        else:
            lines.append(f"{key} 日累计不可用（历史不足）。")
    study = payload["backtest"]
    if study.get("status") == "insufficient":
        lines.append("回测样本不足，不给上涨或下跌概率。")
    else:
        lines.append(
            "回测只报告观察差值，不是概率。"
            f" 成本后增量 {study.get('incremental_after_cost')}。"
            f" 样本外次数 {study.get('out_of_sample_n')}。"
        )
    cross = payload["wyckoff_cross_check"]
    lines.append(f"威科夫对照：{cross['agreement']}。没有把对照结果加进分数。")
    for item in payload["unavailable"]:
        lines.append(f"不可用：{item['source']}（{item['reason']}）。")
    ordinary = (payload.get("active_flow") or {}).get("ordinary_active_net")
    dynamic = (payload.get("large_trade") or {}).get("dynamic_large_net")
    if ordinary is None and dynamic is None:
        lines.append("没有逐笔。动态大单净额和普通主动成交净额都不可用，不互相顶替。")
    else:
        lines.append(f"普通主动成交净额 {ordinary}。动态大单净额 {dynamic}。这两个数不相同，也都不是机构净流入。")
    lines.append("图和正文用同一份过滤后的快照。日频图是固定门槛汇总，不叫动态大单。")
    lines.append(f"数据质量：{payload.get('quality')}。新鲜度按美东交易日历，不是固定日历日。不是实时行情。")
    study = payload["backtest"]
    if study.get("open_source"):
        lines.append(f"回测开盘价来源：{study['open_source']}。复权状态：未知。")
    if (study.get("significance") or {}).get("method") == "newey_west" and study.get("status") != "insufficient":
        lines.append("统计检验是 Newey-West，对应重叠持有。没有给出上涨或下跌概率。")
    return "\n".join(lines)


def charts(payload: dict, daily: pd.DataFrame | None = None, tape: pd.DataFrame | None = None) -> dict[str, str]:
    """Draw only the filtered snapshot already used by the report. Extra frames are ignored."""
    del daily
    snap = payload.get("snapshot") or {}
    net = [float(value) for value in snap.get("large_net") or []]
    close = [float(value) for value in snap.get("close") or []]
    frame = pd.DataFrame({"收盘": close, "大单净买": net}) if net and close else pd.DataFrame()
    payload["chart_rows"] = int(snap.get("n") or 0)
    payload["chart_snapshot_id"] = snap.get("snapshot_id")
    drawings = {
        "flow_trend.svg": _line_svg("固定门槛大单净买（过滤后快照，观察）", net),
        "large_print_distribution.svg": _hist_svg(tape),
        "cumulative_20.svg": _line_svg("20日固定门槛大单净买累计", _rolling_sum(net, 20)),
        "cumulative_60.svg": _line_svg("60日固定门槛大单净买累计", _rolling_sum(net, 60)),
        "price_flow_divergence.svg": _divergence_svg(frame),
        "top_bottom.svg": _state_svg(frame),
    }
    payload["charts"] = sorted(drawings)
    return drawings


def write_charts(directory: str | Path, payload: dict, daily: pd.DataFrame | None = None, tape: pd.DataFrame | None = None) -> dict[str, str]:
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    written = {}
    for name, text in charts(payload, daily, tape).items():
        path = folder / name
        path.write_text(text, encoding="utf-8")
        written[name] = str(path)
    return written


def dump_json(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default)


def _empty_direction() -> dict:
    return {
        "status": "unavailable",
        "weight": WEIGHT,
        "buy_notional": None,
        "sell_notional": None,
        "unknown_notional": None,
        "unknown_share": None,
        "estimated_active_net_notional": None,
        "cvd_shares": None,
        "coverage": None,
        "identity": "estimate_not_institution",
        "note": "没有逐笔，不能估计主动方向。",
    }


def _off_exchange(frame: pd.DataFrame) -> pd.Series:
    if "off_exchange" in frame.columns:
        return frame["off_exchange"].fillna(False).astype(bool)
    if "exchange" not in frame.columns:
        return pd.Series(False, index=frame.index)
    return frame["exchange"].astype(str).str.upper().isin({"D", "OFF", "OFF_EXCHANGE"})


def _attach_quotes(frame: pd.DataFrame, quotes: pd.DataFrame | None, max_age_s: float) -> None:
    frame["quote_ok"] = False
    frame["bid"] = np.nan
    frame["ask"] = np.nan
    if quotes is None or quotes.empty:
        return
    book = quotes.copy()
    if "time" not in book.columns:
        book = book.reset_index(names="time")
    book["time"] = pd.to_datetime(book["time"])
    book = book.sort_values("time")[["time", "bid", "ask"]].rename(columns={"time": "quote_time"})
    left = frame.sort_values("time").copy()
    left["_row"] = left.index
    left = left.drop(columns=[column for column in ("bid", "ask", "quote_ok") if column in left.columns])
    matched = pd.merge_asof(left, book, left_on="time", right_on="quote_time", direction="backward")
    age_s = (pd.to_datetime(matched["time"]) - pd.to_datetime(matched["quote_time"])).dt.total_seconds()
    same_segment = [
        _segment(left_time) == _segment(right_time)
        for left_time, right_time in zip(matched["time"], matched["quote_time"])
        if True
    ]
    ok = matched["bid"].gt(0) & matched["ask"].gt(matched["bid"]) & age_s.ge(0) & age_s.le(max_age_s) & pd.Series(same_segment, index=matched.index)
    frame.loc[matched["_row"], "bid"] = matched["bid"].to_numpy()
    frame.loc[matched["_row"], "ask"] = matched["ask"].to_numpy()
    frame.loc[matched["_row"], "quote_ok"] = ok.fillna(False).to_numpy()


def _quote_side(row) -> tuple[str, str]:
    price, bid, ask = float(row["price"]), float(row["bid"]), float(row["ask"])
    if price >= ask:
        return "buy", "quote"
    if price <= bid:
        return "sell", "quote"
    return "inside", "inside"


def _lit_tick_signs(frame: pd.DataFrame) -> list[int]:
    signs = [0] * len(frame)
    last = 0
    previous = None
    current = None
    excluded = {"invalid", "abnormal", "duplicate", "excluded_condition", "cancelled", "correction"}
    for pos in range(len(frame)):
        row = frame.iloc[pos]
        key = (row.get("session_date"), row.get("segment"))
        if key != current:
            current = key
            previous = None
            last = 0
        if row["reason"] in excluded or row["off_exchange"] or not (row["price"] > 0):
            continue
        price = float(row["price"])
        if previous is None:
            previous = price
            continue
        delta = price - previous
        if delta > 0:
            last = 1
        elif delta < 0:
            last = -1
        signs[pos] = last
        previous = price
    return signs


def _sign_to_side(sign: int) -> str:
    if sign > 0:
        return "buy"
    if sign < 0:
        return "sell"
    return "unknown"


def _slot_mask(frame: pd.DataFrame, history: pd.DataFrame | None) -> pd.Series | None:
    if history is None or history.empty or "slot" not in history.columns or "p90_dollars" not in history.columns:
        return None
    slots = pd.to_datetime(frame["time"]).dt.strftime("%H:%M")
    lookup = dict(zip(history["slot"].astype(str), history["p90_dollars"].astype(float)))
    values = slots.map(lookup)
    if values.notna().sum() == 0:
        return None
    return frame["dollars"].ge(values)


def _cluster_rate(large: pd.DataFrame) -> float | None:
    if len(large) < 2:
        return 0.0 if len(large) else None
    times = pd.to_datetime(large["time"]).sort_values()
    hits = 0
    values = list(times)
    for pos, stamp in enumerate(values):
        if any(i != pos and abs((other - stamp).total_seconds()) <= CLUSTER_WINDOW_S for i, other in enumerate(values)):
            hits += 1
    return hits / len(values)


def _impact(frame: pd.DataFrame) -> dict:
    if "large" not in frame.columns or frame.empty:
        return {"buy": None, "sell": None}
    ordered = frame.sort_values("time")
    nxt = ordered["price"].shift(-1)
    change = nxt / ordered["price"] - 1
    out = {}
    for side in ("buy", "sell"):
        mask = ordered["large"] & ~ordered["suspect_split"] & ordered["side"].eq(side) & change.notna()
        out[side] = float(change.loc[mask].median()) if int(mask.sum()) else None
    return out


def _normalize_daily(daily: pd.DataFrame) -> pd.DataFrame:
    frame = daily.copy()
    if "日期" in frame.columns:
        frame["日期"] = pd.to_datetime(frame["日期"])
        frame = frame.sort_values("日期")
    return frame.reset_index(drop=True)


def _streak(signs: np.ndarray) -> tuple[int, str]:
    if len(signs) == 0 or signs[-1] == 0:
        return 0, "flat"
    last = signs[-1]
    count = 0
    for value in signs[::-1]:
        if value != last:
            break
        count += 1
    return count, "in" if last > 0 else "out"


def _slope(values: np.ndarray) -> float | None:
    clean = np.asarray(values, dtype=float)
    if len(clean) < 2 or not np.isfinite(clean).all():
        return None
    x_axis = np.arange(len(clean), dtype=float)
    variance = float(np.var(x_axis))
    if variance == 0:
        return 0.0
    return float(np.cov(x_axis, clean, ddof=0)[0, 1] / variance)


def _window_price(window: pd.DataFrame) -> float | None:
    if window is None or len(window) < 2 or "收盘" not in window.columns:
        return None
    last = float(window["收盘"].iloc[-1])
    first = float(window["收盘"].iloc[0])
    if not math.isfinite(last) or not math.isfinite(first) or first == 0:
        return None
    return last / first - 1


def _price_change(close: pd.Series, horizon: int) -> float | None:
    if len(close) <= horizon or not np.isfinite(close.iloc[-1]) or not np.isfinite(close.iloc[-1 - horizon]):
        return None
    base = float(close.iloc[-1 - horizon])
    if base == 0:
        return None
    return float(close.iloc[-1] / base - 1)


def _acceptance(frame: pd.DataFrame) -> dict:
    if not {"收盘", "最高", "最低"}.issubset(frame.columns):
        return {"available": False, "reason": "missing_range"}
    last = frame.iloc[-1]
    span = float(last["最高"]) - float(last["最低"])
    if span <= 0:
        return {"available": False, "reason": "zero_range"}
    position = (float(last["收盘"]) - float(last["最低"])) / span
    return {"available": True, "close_location": position, "upper_half": position >= 0.5}


def _volume_structure(frame: pd.DataFrame) -> dict:
    if "成交额" not in frame.columns or "收盘" not in frame.columns or len(frame) < 21:
        return {"available": False}
    volume = frame["成交额"].astype(float)
    close = frame["收盘"].astype(float)
    base = float(volume.iloc[-21:-1].mean())
    day = float(close.iloc[-1] / close.iloc[-2] - 1) if close.iloc[-2] else None
    return {
        "available": True,
        "heavy_stall": bool(base > 0 and volume.iloc[-1] > 1.5 * base and day is not None and abs(day) < 0.005),
        "light_decline": bool(base > 0 and volume.iloc[-1] < 0.7 * base and day is not None and day < 0),
    }


def _state(name: str, reason: str) -> dict:
    return {"name": name, "reason": reason, "weight": WEIGHT, "candidates": list(STATES)}


def _persistence(net: pd.Series) -> float | None:
    sign = np.sign(net.to_numpy())
    if len(sign) < MIN_STUDY_N + 1:
        return None
    left, right = sign[:-1], sign[1:]
    if np.std(left) == 0 or np.std(right) == 0:
        return None
    return float(np.corrcoef(left, right)[0, 1])


def _subset_increment(forward: pd.Series, signal: pd.Series, positions: np.ndarray) -> float | None:
    if len(positions) < 5:
        return None
    chosen = forward.iloc[positions]
    flagged = signal.iloc[positions]
    if int(flagged.sum()) < 5:
        return None
    return float(chosen.loc[flagged].mean() - chosen.mean())


def _divergence_effect(frame: pd.DataFrame, forward: pd.Series, horizon: int) -> dict:
    close = frame["收盘"].astype(float)
    past = close / close.shift(horizon) - 1
    net = frame["大单净买"].astype(float).rolling(horizon).sum()
    mask = past.notna() & net.notna() & forward.notna() & ((past > 0) & (net < 0) | (past < 0) & (net > 0))
    if int(mask.sum()) < MIN_STUDY_N:
        return {"status": "insufficient", "n": int(mask.sum())}
    return {"status": "observation", "n": int(mask.sum()), "mean_forward": float(forward.loc[mask].mean()), "weight": WEIGHT}


def _liquidity_precision(frame: pd.DataFrame, forward: pd.Series, signal: pd.Series) -> dict:
    if "成交额" not in frame.columns:
        return {"available": False, "reason": "missing_turnover"}
    baseline = frame["成交额"].astype(float).rolling(60, min_periods=20).median().shift(1)
    liquid = baseline.notna() & frame["成交额"].astype(float).gt(baseline)
    illiquid = baseline.notna() & ~liquid
    return {
        "available": True,
        "liquid_precision": _precision(forward, signal & liquid),
        "illiquid_precision": _precision(forward, signal & illiquid),
        "note": "精度是方向估计后未来收益为正的比例，不是校准概率。分组只用当时已知道的历史成交额。",
    }


def _precision(forward: pd.Series, mask: pd.Series) -> dict:
    chosen = forward.loc[mask.fillna(False)].dropna()
    if len(chosen) < MIN_STUDY_N:
        return {"status": "insufficient", "n": int(len(chosen))}
    return {"status": "observation", "n": int(len(chosen)), "positive_share": float((chosen > 0).mean())}


def _rolling_sum(values: list[float], window: int) -> list[float | None]:
    out: list[float | None] = []
    for pos in range(len(values)):
        if pos + 1 < window:
            out.append(None)
        else:
            out.append(float(sum(values[pos + 1 - window:pos + 1])))
    return out


def _line_svg(title: str, values: list[float | None]) -> str:
    clean = [(pos, value) for pos, value in enumerate(values) if value is not None and math.isfinite(float(value))]
    width, height = 640, 280
    if len(clean) < 2:
        return _svg_message(title, "数据不足，不画趋势。")
    ys = [value for _, value in clean]
    low, high = min(ys), max(ys)
    span = high - low or 1.0
    def xy(pos, value):
        x_pos = 40 + (width - 60) * pos / max(len(values) - 1, 1)
        y_pos = 30 + (height - 60) * (1 - (value - low) / span)
        return f"{x_pos:.1f},{y_pos:.1f}"
    points = " ".join(xy(pos, value) for pos, value in clean)
    return (
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{width}' height='{height}'>"
        f"<rect width='100%' height='100%' fill='white'/>"
        f"<text x='20' y='20'>{_xml(title)} · 权重 0</text>"
        f"<polyline fill='none' stroke='#1d4e89' stroke-width='2' points='{points}'/>"
        "</svg>"
    )


def _hist_svg(tape: pd.DataFrame | None) -> str:
    title = "大单金额分布（观察）"
    if tape is None or "dollars" not in tape.columns and "price" not in tape.columns:
        return _svg_message(title, "没有逐笔，不画分布。")
    dollars = tape["dollars"] if "dollars" in tape.columns else tape["price"] * tape["size"]
    values = [float(item) for item in dollars if pd.notna(item) and item > 0]
    if len(values) < 5:
        return _svg_message(title, "逐笔太少，不画分布。")
    logs = np.log10(np.asarray(values))
    counts, _edges = np.histogram(logs, bins=8)
    width, height = 640, 280
    peak = max(int(counts.max()), 1)
    bars = []
    for pos, count in enumerate(counts):
        bar_h = (height - 60) * (count / peak)
        x_pos = 40 + pos * 70
        y_pos = height - 30 - bar_h
        bars.append(f"<rect x='{x_pos}' y='{y_pos:.1f}' width='50' height='{bar_h:.1f}' fill='#1d4e89'/>")
    return (
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{width}' height='{height}'>"
        f"<rect width='100%' height='100%' fill='white'/>"
        f"<text x='20' y='20'>{_xml(title)} · 权重 0</text>"
        + "".join(bars) + "</svg>"
    )


def _svg_message(title: str, message: str) -> str:
    return (
        "<svg xmlns='http://www.w3.org/2000/svg' width='640' height='280'>"
        "<rect width='100%' height='100%' fill='white'/>"
        f"<text x='20' y='40'>{_xml(title)}</text>"
        f"<text x='20' y='80'>{_xml(message)}</text></svg>"
    )


def _xml(text: str) -> str:
    return (text.replace("&", "&").replace("<", "<").replace(">", ">"))


def _json_default(value):
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    raise TypeError(type(value).__name__)


def to_analysis_result(payload: dict) -> dict:
    """Map one flow observation onto the shared V3 envelope."""
    from quant_lab.analysis_result import build_analysis_result

    net = (payload.get("direction") or {}).get("estimated_active_net_notional")
    if net is None:
        direction = None
    elif net > 0:
        direction = "up"
    elif net < 0:
        direction = "down"
    else:
        direction = "flat"
    snapshot_id = (payload.get("snapshot") or {}).get("snapshot_id")
    return build_analysis_result(
        domain="资金",
        instrument_id=payload.get("ticker") or None,
        signal_time=payload.get("as_of"),
        snapshot_ids=[snapshot_id] if snapshot_id else [],
        algorithm_id="m06-flow",
        algorithm_version=payload["model_version"],
        parameters={
            "percentile": PERCENTILE,
            "session_share": SESSION_SHARE,
            "adv_share": ADV_SHARE,
            "min_prints": MIN_PRINTS,
            "quote_max_age_s": QUOTE_MAX_AGE_S,
            "cost_bps": COST_BPS,
        },
        direction=direction,
        evidence=[{
            "name": "filtered_flow_snapshot",
            "snapshot_id": snapshot_id,
            "algorithm_version": payload["model_version"],
            "unit": "USD",
            "confirmation": "observation",
        }],
        coverage={"quality": payload.get("quality"), "realtime": False},
        missing=[item["source"] for item in payload.get("unavailable") or []],
        invalidation="未经验证。权重为 0。不作为交易指令。",
    )


def validate_repo_universe(root: str | Path = "data/flow", as_of: str = "2026-12-22") -> dict:
    """Check the six stored names with kline opens. Does not call Alpaca or read keys."""
    folder = Path(root)
    kline = folder.parent / "kline"
    names = []
    for symbol in UNIVERSE:
        path = folder / f"{symbol}.csv"
        if not path.exists():
            names.append({"ticker": symbol, "status": "missing", "live_alpaca": False})
            continue
        daily = load_flow_csv(path)
        opens = _read_opens(kline / f"{symbol}.csv")
        result = analyze(daily, ticker=symbol, source="repo_flow_csv", as_of=as_of, opens=opens)
        study = result["backtest"]
        names.append({
            "ticker": symbol,
            "status": "observation",
            "rows": int(result["snapshot"]["n"]),
            "last_date": (result["snapshot"]["dates"] or [None])[-1],
            "quality": result["quality"],
            "expected_session": result["gates"]["daily"].get("expected_session"),
            "weight": result["weight"],
            "vote_weight": result["analysis_result"]["vote_weight"],
            "schema": result["analysis_result"]["schema"],
            "probability": result["analysis_result"]["probability"],
            "realtime": result["realtime"],
            "backtest": study["status"],
            "backtest_reason": study.get("reason"),
            "open_source": study.get("open_source"),
            "significance": (study.get("significance") or {}).get("method"),
            "chart_rows": charts(result) and result["chart_rows"],
            "chart_snapshot_id": result.get("chart_snapshot_id"),
            "snapshot_id": result["snapshot"]["snapshot_id"],
            "ats_share": result["dark_pool"].get("ats_share"),
            "mixed_into_institutional_net": result["separated"]["mixed_into_institutional_net"],
            "future_dropped": result["gates"]["daily"]["future_dropped"],
            "live_alpaca": False,
        })
    return {
        "as_of": as_of,
        "source": "repo_flow_csv",
        "live_fetch": False,
        "names": names,
        "alpaca_tape": accept_alpaca_tape(),
    }


def accept_alpaca_tape(symbols: tuple[str, ...] = UNIVERSE, start: str = "2026-12-19", end: str = "2026-12-19 16:00:00") -> dict:
    """Run tape acceptance only when Alpaca keys are already authorized. Never prints secrets."""
    from quant_lab.alpaca_data import has_keys, trades

    if not has_keys():
        return {
            "status": "unavailable",
            "reason": "alpaca_authorization_not_present",
            "live_fetch": False,
            "symbols": list(symbols),
            "note": "当前环境没有 Alpaca 授权。未读取密钥，未编造逐笔。",
        }
    checked = []
    for symbol in symbols:
        tape = trades(symbol, start, end)
        if tape is None or tape.empty:
            checked.append({"ticker": symbol, "status": "empty", "weight": WEIGHT})
            continue
        tape = tape.reset_index(names="time")
        result = analyze(tape=tape, ticker=symbol, source="alpaca_tape", as_of=end)
        checked.append({
            "ticker": symbol,
            "status": result["status"],
            "weight": result["weight"],
            "prints": int(len(tape)),
            "realtime": result["realtime"],
            "dynamic_large_net": result["large_trade"].get("dynamic_large_net"),
            "ordinary_active_net": (result.get("active_flow") or {}).get("ordinary_active_net"),
        })
    return {"status": "checked", "live_fetch": True, "symbols": checked, "weight": WEIGHT}


def active_flow_curve(frame: pd.DataFrame) -> dict:
    use = frame.loc[frame["reason"].eq("")] if "reason" in frame.columns else frame
    buy = float(use.loc[use["side"].eq("buy"), "dollars"].sum()) if len(use) else 0.0
    sell = float(use.loc[use["side"].eq("sell"), "dollars"].sum()) if len(use) else 0.0
    unknown = float(use.loc[use["side"].eq("unknown"), "dollars"].sum()) if len(use) else 0.0
    return {
        "available": True,
        "buy_notional": buy,
        "sell_notional": sell,
        "net_notional": buy - sell,
        "unknown_notional": unknown,
        "cumulative_net_last": buy - sell,
        "identity": "active_estimate_not_institution",
    }


def _signable_row(frame: pd.DataFrame) -> pd.Series:
    ok = ~frame["duplicate"] & frame["price"].gt(0) & frame["size"].gt(0)
    if "reason" in frame.columns:
        ok = ok & frame["reason"].eq("")
    return ok


def _duplicate_mask(frame: pd.DataFrame) -> pd.Series:
    keys = [column for column in ("time", "price", "size", "exchange", "trade_id") if column in frame.columns]
    return frame.duplicated(keys, keep="first")


def _print_reasons(frame: pd.DataFrame) -> list[str]:
    corrected = set()
    if "corrects" in frame.columns and "trade_id" in frame.columns:
        corrected = {str(item) for item in frame["corrects"].dropna().astype(str) if item and item != "nan"}
    reasons = []
    last_price = None
    last_key = None
    for row in frame.itertuples(index=False):
        key = (getattr(row, "session_date", None), getattr(row, "segment", None))
        if key != last_key:
            last_price = None
            last_key = key
        trade_id = str(getattr(row, "trade_id", ""))
        if bool(getattr(row, "duplicate", False)):
            reasons.append("duplicate")
            continue
        if trade_id and trade_id in corrected:
            reasons.append("cancelled")
            continue
        if getattr(row, "cancelled", False) is True:
            reasons.append("cancelled")
            continue
        conditions = _condition_set(getattr(row, "conditions", []))
        if conditions & SKIP_CONDITIONS:
            reasons.append("excluded_condition")
            continue
        price, size = getattr(row, "price", None), getattr(row, "size", None)
        invalid = not _positive_number(price) or not _positive_number(size)
        if invalid:
            reasons.append("invalid")
            continue
        price = float(price)
        if last_price is not None and abs(price / last_price - 1) > 0.10:
            reasons.append("abnormal")
            continue
        reasons.append("")
        last_price = price
    return reasons


def _condition_set(value) -> set[str]:
    if isinstance(value, (list, tuple, set)):
        return {str(item) for item in value}
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return set()
    text = str(value).strip()
    if not text or text == "nan":
        return set()
    return {text}


def _positive_number(value) -> bool:
    return isinstance(value, (int, float, np.floating)) and math.isfinite(float(value)) and float(value) > 0


def _causal_large_flags(usable: pd.DataFrame, *, adv: float | None, slot_history: pd.DataFrame | None):
    flags = pd.Series(False, index=usable.index)
    methods = {
        "notional_percentile": {"available": False, "causal": True, "percentile": PERCENTILE},
        "relative_to_session": {"available": False, "causal": True, "share": SESSION_SHARE},
        "relative_to_adv": {
            "available": bool(adv is not None and adv > 0),
            "threshold": None if not adv else ADV_SHARE * float(adv),
            "note": "只接受此前已完成时段的日均成交额。",
        },
        "same_slot_history": {"available": False, "reason": "no_prior_slot_history"},
    }
    if usable.empty:
        return flags, "unavailable", methods
    ordered = usable.sort_values("time").copy()
    if "session_date" not in ordered.columns or "segment" not in ordered.columns:
        segments = [_segment(value) for value in ordered["time"]]
        ordered["session_date"] = [item[0] for item in segments]
        ordered["segment"] = [item[1] for item in segments]
    ordered["_key"] = list(zip(ordered["session_date"], ordered["segment"]))
    last_threshold = None
    for _key, index in ordered.groupby("_key", sort=False).groups.items():
        part = ordered.loc[list(index)]
        history: list[float] = []
        session = part["session_date"].iloc[0]
        slots = _prior_slots(slot_history, session)
        for idx, row in part.iterrows():
            value = float(row["dollars"])
            votes = 0
            available = 0
            if len(history) >= MIN_PRINTS:
                cutoff = float(np.quantile(history, PERCENTILE))
                last_threshold = cutoff
                votes += int(value >= cutoff)
                votes += int(value >= SESSION_SHARE * float(sum(history)))
                available += 2
            if adv is not None and adv > 0:
                votes += int(value >= ADV_SHARE * float(adv))
                available += 1
            minute = pd.Timestamp(row["time"]).strftime("%H:%M")
            if slots and minute in slots:
                votes += int(value >= slots[minute])
                available += 1
                methods["same_slot_history"] = {"available": True, "causal": True}
            flags.loc[idx] = available > 0 and (votes >= 1 if available == 1 else votes >= 2)
            history.append(value)
    if last_threshold is not None:
        methods["notional_percentile"]["available"] = True
        methods["notional_percentile"]["last_threshold"] = last_threshold
        methods["relative_to_session"]["available"] = True
    rule = "causal_same_session" if last_threshold is not None or methods["relative_to_adv"]["available"] else "unavailable"
    return flags, rule, methods


def _prior_slots(history: pd.DataFrame | None, session) -> dict[str, float] | None:
    if history is None or history.empty or "session" not in history.columns or "slot" not in history.columns:
        return None
    prior = history.loc[pd.to_datetime(history["session"]).dt.date < session]
    if prior.empty:
        return None
    prior = prior.sort_values("session")
    return {str(slot): float(level) for slot, level in zip(prior["slot"], prior["p90_dollars"])}


def _gate_daily(daily: pd.DataFrame | None, as_of: str | None) -> tuple[pd.DataFrame | None, dict]:
    info = {"future_dropped": 0, "stale": False, "non_session_dropped": 0, "calendar": None}
    if daily is None:
        return None, info
    frame = _normalize_daily(daily)
    if as_of is None or "日期" not in frame.columns:
        return frame, info
    mask = []
    for day in pd.to_datetime(frame["日期"]).dt.date:
        opened, _closed, _half, source = _session_bounds(day)
        info["calendar"] = source
        if source == "calendar_range_unknown":
            mask.append(False)
            info["future_dropped"] += 1
            continue
        if opened is None:
            info["non_session_dropped"] += 1
            mask.append(False)
            continue
        if not _session_closed(day, as_of):
            info["future_dropped"] += 1
            mask.append(False)
            continue
        mask.append(True)
    frame = frame.loc[mask].reset_index(drop=True)
    if len(frame):
        info.update(_freshness(pd.to_datetime(frame["日期"]).max().date(), as_of))
    return frame, info


def _gate_tape(tape: pd.DataFrame | None, as_of: str | None) -> tuple[pd.DataFrame | None, dict]:
    info = {"future_dropped": 0, "stale": False, "sessions": 0}
    if tape is None:
        return None, info
    frame = tape.copy()
    if "time" not in frame.columns:
        return frame, info
    frame["time"] = pd.to_datetime(frame["time"])
    stamp, date_only = _asof_parts(as_of)
    if stamp is not None:
        future = frame["time"].dt.date > stamp.date() if date_only else frame["time"] > stamp
        info["future_dropped"] = int(future.sum())
        frame = frame.loc[~future]
        if len(frame):
            last = pd.Timestamp(frame["time"].max())
            if last.tzinfo is not None:
                last = last.tz_convert("America/New_York")
            info.update(_freshness(last.date(), as_of))
    info["sessions"] = int(frame["time"].dt.date.nunique()) if len(frame) else 0
    return frame, info


def _gate_quotes(quotes: pd.DataFrame | None, as_of: str | None) -> pd.DataFrame | None:
    gated, _info = _gate_tape(quotes, as_of)
    return gated


def _asof_parts(as_of: str | None) -> tuple[pd.Timestamp | None, bool]:
    if as_of is None:
        return None, False
    text = str(as_of)
    return pd.Timestamp(as_of), "T" not in text and " " not in text


def _quality(daily_gate: dict, tape_gate: dict, has_tape: bool) -> str:
    if daily_gate.get("calendar") == "calendar_range_unknown" or tape_gate.get("calendar") == "calendar_range_unknown":
        return "calendar_unavailable"
    if daily_gate.get("future_dropped") or tape_gate.get("future_dropped"):
        return "future_removed"
    if daily_gate.get("stale") or tape_gate.get("stale"):
        return "stale"
    if has_tape:
        return "tape_not_realtime"
    return "daily_snapshot_not_realtime"


def _separated(dark: dict, direction: dict, daily: pd.DataFrame | None) -> dict:
    ats = {"available": False, "reason": "finra_ats_not_in_frame"}
    if daily is not None and "ats份额" in daily.columns and len(daily):
        ats = {"available": True, "share": float(daily["ats份额"].iloc[-1])}
    return {
        "off_exchange": {"share": dark.get("off_exchange_share"), "direction": dark.get("direction")},
        "finra_ats": ats,
        "institutional_holdings": {"available": False, "reason": "sec_13f_not_in_frame"},
        "active_direction": {
            "buy_notional": direction.get("buy_notional"),
            "sell_notional": direction.get("sell_notional"),
            "net_notional": direction.get("estimated_active_net_notional"),
            "unknown_notional": direction.get("unknown_notional"),
        },
        "mixed_into_institutional_net": False,
    }


def _significance(sample: pd.Series, horizon: int) -> dict:
    values = sample.dropna()
    count = int(len(values))
    lags = max(int(horizon) - 1, 0)
    if count < MIN_STUDY_N:
        return {"status": "insufficient", "method": "newey_west", "n": count, "lags": lags, "promotes_weight": False, "probability": None}
    report = _load_newey_west()(values.to_numpy(dtype=float), lags)
    t_value = report["t"]
    p_value = report["p"]
    return {
        "status": "descriptive" if math.isfinite(t_value) else "insufficient_variance",
        "method": "newey_west",
        "n": count,
        "lags": int(report["lags"]),
        "t": None if not math.isfinite(t_value) else float(t_value),
        "two_sided_p": None if not math.isfinite(p_value) else float(p_value),
        "independence_assumed": False,
        "overlapping_returns": True,
        "promotes_weight": False,
        "probability": None,
    }


def _divergence_svg(frame: pd.DataFrame) -> str:
    if frame.empty or "收盘" not in frame.columns or "大单净买" not in frame.columns:
        return _svg_message("价格与资金背离", "没有价格或资金序列，不画。")
    close = frame["收盘"].astype(float)
    flow = frame["大单净买"].astype(float).cumsum()
    return _two_line_svg("价格与资金背离（观察，权重 0）", close.tolist(), flow.tolist())


def _state_svg(frame: pd.DataFrame) -> str:
    if frame.empty or "收盘" not in frame.columns or len(frame) < 21:
        return _svg_message("顶部底部观察", "历史不足，不把缺失画成顶或底。")
    marks = []
    for end in range(21, len(frame) + 1):
        state = behavior_state(frame.iloc[:end], {"unknown_share": None})
        if state["name"] in {"疑似底部吸筹", "疑似高位派发"}:
            marks.append(end - 1)
    return _line_svg(f"顶部底部观察标记 {len(marks)} 个，权重 0", frame["收盘"].astype(float).tolist())


def _two_line_svg(title: str, left: list[float], right: list[float]) -> str:
    if len(left) < 2 or len(right) < 2:
        return _svg_message(title, "数据不足，不画。")
    def scale(values):
        low, high = min(values), max(values)
        span = high - low or 1.0
        return [(value - low) / span for value in values]
    width, height = 640, 280
    def points(values):
        scaled = scale(values)
        out = []
        for pos, value in enumerate(scaled):
            x_pos = 40 + (width - 60) * pos / max(len(values) - 1, 1)
            y_pos = 30 + (height - 60) * (1 - value)
            out.append(f"{x_pos:.1f},{y_pos:.1f}")
        return " ".join(out)
    return (
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{width}' height='{height}'>"
        f"<rect width='100%' height='100%' fill='white'/>"
        f"<text x='20' y='20'>{_xml(title)}</text>"
        f"<polyline fill='none' stroke='#1d4e89' stroke-width='2' points='{points(left)}'/>"
        f"<polyline fill='none' stroke='#9a3412' stroke-width='2' points='{points(right)}'/>"
        "</svg>"
    )


def _load_newey_west():
    """Load the shared HAC function without importing quant_lab.mre (that pulls SciPy)."""
    import importlib.util

    cached = getattr(_load_newey_west, "fn", None)
    if cached is not None:
        return cached
    path = Path(__file__).resolve().parent / "mre" / "timeseries.py"
    spec = importlib.util.spec_from_file_location("_m06_newey_west", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _load_newey_west.fn = module.newey_west
    return module.newey_west


def _side_notional(frame: pd.DataFrame, side: str) -> float:
    if frame.empty or "side" not in frame.columns:
        return 0.0
    return float(frame.loc[frame["side"].eq(side), "dollars"].sum())


def _flow_snapshot(daily: pd.DataFrame | None, as_of: str | None) -> dict:
    if daily is None or len(daily) == 0:
        return {"n": 0, "dates": [], "large_net": [], "close": [], "snapshot_id": None, "as_of": as_of, "series": "repo_fixed_threshold_large_net"}
    frame = _normalize_daily(daily)
    large = [float(value) for value in frame["大单净买"]] if "大单净买" in frame.columns else []
    close = [float(value) for value in frame["收盘"]] if "收盘" in frame.columns else []
    dates = [str(pd.Timestamp(value).date()) for value in frame["日期"]] if "日期" in frame.columns else []
    blob = json.dumps({"dates": dates, "large_net": large, "close": close}, sort_keys=True)
    return {
        "n": int(len(frame)),
        "dates": dates,
        "large_net": large,
        "close": close,
        "as_of": as_of,
        "snapshot_id": hashlib.sha256(blob.encode()).hexdigest()[:16],
        "series": "repo_fixed_threshold_large_net",
    }


def _parameters_hash() -> str:
    blob = json.dumps({
        "percentile": PERCENTILE,
        "session_share": SESSION_SHARE,
        "adv_share": ADV_SHARE,
        "min_prints": MIN_PRINTS,
        "quote_max_age_s": QUOTE_MAX_AGE_S,
        "cost_bps": COST_BPS,
    }, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def _to_et(value) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        return stamp.tz_localize("America/New_York")
    return stamp.tz_convert("America/New_York")


def _session_bounds(day: date):
    from apps.sqrc_data_mcp.schemas import nyse_session_bounds

    return nyse_session_bounds(day)


def _session_closed(day: date, as_of: str) -> bool:
    opened, closed, _half, source = _session_bounds(day)
    if source == "calendar_range_unknown" or opened is None or closed is None:
        return False
    return _to_et(as_of).to_pydatetime() >= closed


def _expected_session(as_of: str) -> tuple[date | None, str]:
    local = _to_et(as_of).date()
    source = "builtin_nyse_fallback"
    for offset in range(0, 14):
        day = date.fromordinal(local.toordinal() - offset)
        opened, closed, _half, source = _session_bounds(day)
        if source == "calendar_range_unknown":
            return None, source
        if opened is None or closed is None:
            continue
        if _to_et(as_of).to_pydatetime() >= closed:
            return day, source
    return None, source


def _freshness(last_day: date, as_of: str) -> dict:
    expected, source = _expected_session(as_of)
    if expected is None:
        return {"stale": False, "expected_session": None, "calendar": source, "last_session": last_day.isoformat()}
    return {
        "stale": last_day < expected,
        "expected_session": expected.isoformat(),
        "last_session": last_day.isoformat(),
        "calendar": source,
    }


def _segment(value) -> tuple[date | None, str]:
    if value is None or pd.isna(value):
        return None, "missing"
    local = _to_et(value)
    opened, closed, _half, source = _session_bounds(local.date())
    if source == "calendar_range_unknown":
        return local.date(), "calendar_unknown"
    if opened is None or closed is None:
        return local.date(), "closed"
    moment = local.to_pydatetime()
    if opened <= moment < closed:
        return local.date(), "regular"
    pre_start = opened.replace(hour=4, minute=0, second=0, microsecond=0)
    post_end = datetime.combine(closed.date(), dt_time(20, 0), tzinfo=closed.tzinfo)
    if pre_start <= moment < opened:
        return local.date(), "premarket"
    if closed <= moment < post_end:
        return local.date(), "postmarket"
    return local.date(), "closed"


def _read_opens(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    frame = pd.read_csv(path, usecols=["日期", "Open"])
    frame["日期"] = pd.to_datetime(frame["日期"], errors="coerce")
    return frame.dropna(subset=["日期"]).rename(columns={"Open": "开盘"})


def _open_book(frame: pd.DataFrame, opens: pd.DataFrame | None) -> tuple[pd.DataFrame | None, str]:
    if opens is not None:
        book = opens.copy()
        if "Open" in book.columns and "开盘" not in book.columns:
            book = book.rename(columns={"Open": "开盘"})
        source = "kline_open"
    elif "开盘" in frame.columns:
        book = frame[["日期", "开盘"]].copy()
        source = "supplied_open"
    else:
        return None, "missing"
    book["日期"] = pd.to_datetime(book["日期"], errors="coerce")
    book["开盘"] = pd.to_numeric(book["开盘"], errors="coerce")
    book = book.dropna(subset=["日期", "开盘"])
    if book.empty:
        return None, "missing"
    return book, source


def _next_open_returns(frame: pd.DataFrame, book: pd.DataFrame, horizon: int) -> pd.Series:
    """Entry is the next NYSE session open. A missing session is not filled by a later open."""
    lookup: dict[date, float] = {}
    for _, row in book.sort_values("日期").iterrows():
        day = pd.Timestamp(row["日期"]).date()
        opened, _closed, _half, source = _session_bounds(day)
        if source == "calendar_range_unknown" or opened is None:
            continue
        lookup[day] = float(row["开盘"])
    values = []
    for day in pd.to_datetime(frame["日期"]).dt.date:
        entry_day = _next_nyse_session(day)
        exit_day = entry_day
        for _step in range(horizon):
            exit_day = _next_nyse_session(exit_day) if exit_day is not None else None
        if entry_day not in lookup or exit_day not in lookup:
            values.append(np.nan)
            continue
        entry = lookup[entry_day]
        values.append(lookup[exit_day] / entry - 1 if entry else np.nan)
    return pd.Series(values, index=frame.index)


def _next_nyse_session(day: date | None) -> date | None:
    if day is None:
        return None
    cursor = day.fromordinal(day.toordinal() + 1)
    for _ in range(14):
        opened, _closed, _half, source = _session_bounds(cursor)
        if source == "calendar_range_unknown":
            return None
        if opened is not None:
            return cursor
        cursor = cursor.fromordinal(cursor.toordinal() + 1)
    return None


def _session_gaps(dates) -> int:
    days = [pd.Timestamp(value).date() for value in dates]
    sessions = [day for day in days if _session_bounds(day)[0] is not None]
    if len(sessions) < 2:
        return 0
    expected = []
    cursor = sessions[0]
    while cursor <= sessions[-1]:
        opened, _closed, _half, source = _session_bounds(cursor)
        if source == "calendar_range_unknown":
            return len(sessions)
        if opened is not None:
            expected.append(cursor)
        cursor = cursor.fromordinal(cursor.toordinal() + 1)
    return len(set(expected) - set(sessions))


