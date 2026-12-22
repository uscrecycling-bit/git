"""M07 期权观察引擎。

只读仓库里已经落地的期权汇总。正式权重为 0。
没有期权逐笔时，不把成交量或未平仓量写成 Call/Put 大单。
不联网、不读密钥、不建库、不改 SQM。
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from quant_lab.analysis_result import build_analysis_result
from quant_lab.m06_flow import (
    UNIVERSE,
    _next_open_returns,
    _session_bounds,
    _session_closed,
    load_flow_csv,
)

MODEL_VERSION = "m07-options-0.1.0"
WEIGHT = 0
IV_LOOKBACK = 252
VOLUME_LOOKBACK = 20
ABNORMAL_VOLUME = 2.0
NEAR_DTE = 30
FAR_DTE = 45
MIN_STUDY_N = 30
COST_BPS = 10.0


def analyze(
    ticker: str,
    *,
    as_of: str,
    root: str | Path = "data",
    flow: pd.DataFrame | None = None,
    opens: pd.DataFrame | None = None,
) -> dict:
    folder = Path(root)
    frames = {
        "hist": _load_dated(folder / "options_hist" / f"{ticker}.csv", as_of),
        "chain": _load_dated(folder / "options_chain" / f"{ticker}.csv", as_of),
        "oi": _load_dated(folder / "options_oi" / f"{ticker}.csv", as_of),
        "feat": _load_dated(folder / "options_feat" / f"{ticker}.csv", as_of, date_column="date"),
        "unusual": _load_unusual(folder / "options_unusual", ticker, as_of),
    }
    unavailable = []
    for name, frame in frames.items():
        if frame is None:
            unavailable.append({"source": name, "reason": "file_missing"})
    unavailable.extend([
        {"source": "option_prints", "reason": "no_authorized_option_tape"},
        {"source": "schwab_tos", "reason": "awaiting_connection_acceptance"},
        {"source": "strike_greeks", "reason": "no_strike_level_chain"},
    ])
    activity = _activity(frames["hist"])
    iv = _iv_stats(frames["hist"] if frames["hist"] is not None else frames["feat"])
    greeks = _stored_greeks(frames["chain"])
    term = _term_structure(frames["hist"], frames["unusual"])
    behavior = _behavior(frames["hist"], frames["oi"])
    large = {
        "available": False,
        "reason": "no_option_prints",
        "call_blocks": None,
        "put_blocks": None,
        "note": "期权链成交量和未平仓量不是逐笔大单。没有逐笔，就不报告 Call 或 Put 大单。",
    }
    premium = {
        "available": False,
        "reason": "no_signed_option_prints",
        "inflow": None,
        "outflow": None,
        "note": "没有带买卖方向的权利金，不能估计流入或流出。",
    }
    screened = _screened_notional(frames["unusual"])
    study = _joint_backtest(flow, opens, frames["hist"])
    relations = _relations(flow, behavior, term, activity)
    payload = {
        "model_version": MODEL_VERSION,
        "status": "observation",
        "weight": WEIGHT,
        "ticker": ticker,
        "as_of": as_of,
        "realtime": False,
        "unavailable": unavailable,
        "large_orders": large,
        "premium": premium,
        "screened_notional": screened,
        "activity": activity,
        "iv": iv,
        "greeks": greeks,
        "term": term,
        "behavior": behavior,
        "relations": relations,
        "backtest": study,
    }
    payload["analysis_result"] = _analysis_result(payload)
    payload["report_zh"] = chinese_report(payload)
    return payload


def chinese_report(payload: dict) -> str:
    lines = [
        "M07 期权观察",
        f"模型 {payload['model_version']}。状态：观察。正式权重：0。",
        f"标的：{payload.get('ticker')}。数据时点：{payload.get('as_of')}。",
        "这不是买卖指令。成交量不是大单，未平仓量变化也不是已确认的建仓或平仓。",
        payload["large_orders"]["note"],
        payload["premium"]["note"],
    ]
    activity = payload["activity"]
    if activity.get("available"):
        lines.append(
            f"最近成交：看涨 {activity['call_volume']}，看跌 {activity['put_volume']}。"
            f" 相对过去中位数的倍数：看涨 {activity['call_volume_ratio']}，看跌 {activity['put_volume_ratio']}。"
        )
    else:
        lines.append("没有可用的历史成交量，不把缺失写成正常。")
    iv = payload["iv"]
    if iv.get("available"):
        lines.append(
            f"ATM IV {iv['atm_iv']}。IV Rank {iv['iv_rank']}。IV Percentile {iv['iv_percentile']}。"
            f" 样本 {iv['lookback_n']}，只用当时已有的历史。"
        )
    else:
        lines.append(f"IV 不可用：{iv.get('reason')}。")
    greeks = payload["greeks"]
    lines.append(
        f"GEX：{greeks.get('gex') if greeks.get('available') else '不可用'}。"
        " 这是仓库里的汇总，不是重新计算的逐行权价敞口。"
        " Vanna、Charm、Max Pain 没有逐行权价数据，不可用。"
    )
    if greeks.get("call_wall") is not None:
        lines.append(f"记录的 Call 墙 {greeks['call_wall']}，Put 墙 {greeks['put_wall']}。这不是完整持仓分布。")
    term = payload["term"]
    lines.append(term["note"])
    lines.append(f"行为候选：{payload['behavior']['label']}。{payload['behavior']['note']}")
    for item in payload["relations"]:
        lines.append(f"联合观察：{item['name']} = {item['state']}。{item['note']}")
    study = payload["backtest"]
    if study.get("status") == "insufficient":
        lines.append(f"联合回测不足：{study.get('reason')}。不给上涨或下跌概率。")
    else:
        lines.append(
            "联合回测只报告观察差值，使用下一交易日开盘。"
            f" 成本后增量 {study.get('incremental_after_cost')}。"
            f" 误报率 {study.get('false_positive_rate')}。"
            " 没有概率。"
        )
    return "\n".join(lines)


def charts(payload: dict) -> dict[str, str]:
    activity = payload.get("activity") or {}
    iv = payload.get("iv") or {}
    history = activity.get("history") or []
    call = [row["call_volume"] for row in history]
    put = [row["put_volume"] for row in history]
    ivs = iv.get("history") or []
    return {
        "option_volume.svg": _lines("看涨与看跌成交量（不是大单）", call, put),
        "iv_history.svg": _line("ATM IV（观察）", ivs),
        "strike_distribution.svg": _message("持仓分布", "没有逐行权价未平仓量，不画假的分布。"),
        "option_large_orders.svg": _message("期权大单", "没有逐笔成交，不把成交量画成大单。"),
    }


def write_charts(directory: str | Path, payload: dict) -> dict[str, str]:
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    written = {}
    for name, text in charts(payload).items():
        path = folder / name
        path.write_text(text, encoding="utf-8")
        written[name] = str(path)
    return written


def validate_universe(root: str | Path = "data", as_of: str = "2026-12-22") -> dict:
    names = []
    for ticker in UNIVERSE:
        flow_path = Path(root) / "flow" / f"{ticker}.csv"
        open_path = Path(root) / "kline" / f"{ticker}.csv"
        flow = load_flow_csv(flow_path) if flow_path.exists() else None
        opens = None
        if open_path.exists():
            opens = pd.read_csv(open_path, usecols=["日期", "Open"]).rename(columns={"Open": "开盘"})
        result = analyze(ticker, as_of=as_of, root=root, flow=flow, opens=opens)
        names.append({
            "ticker": ticker,
            "weight": result["weight"],
            "vote_weight": result["analysis_result"]["vote_weight"],
            "schema": result["analysis_result"]["schema"],
            "probability": result["analysis_result"]["probability"],
            "large_orders": result["large_orders"]["available"],
            "premium": result["premium"]["available"],
            "vanna": result["greeks"]["vanna"],
            "charm": result["greeks"]["charm"],
            "max_pain": result["greeks"]["max_pain"],
            "gex_available": result["greeks"]["available"],
            "iv_available": result["iv"]["available"],
            "backtest": result["backtest"]["status"],
            "realtime": False,
        })
    return {"as_of": as_of, "live_fetch": False, "names": names}


def _load_dated(path: Path, as_of: str, date_column: str = "日期") -> pd.DataFrame | None:
    if not path.exists():
        return None
    frame = pd.read_csv(path)
    column = date_column if date_column in frame.columns else "日期"
    if column not in frame.columns:
        return frame.iloc[0:0]
    frame[column] = pd.to_datetime(frame[column], errors="coerce")
    frame = frame.dropna(subset=[column]).sort_values(column)
    frame = frame.rename(columns={column: "日期"})
    mask = []
    for day in frame["日期"].dt.date:
        opened, _closed, _half, source = _session_bounds(day)
        if source == "calendar_range_unknown" or opened is None or not _session_closed(day, as_of):
            mask.append(False)
        else:
            mask.append(True)
    return frame.loc[mask].reset_index(drop=True)


def _load_unusual(folder: Path, ticker: str, as_of: str) -> pd.DataFrame | None:
    if not folder.exists():
        return None
    rows = []
    for path in sorted(folder.glob("*.csv")):
        try:
            day = pd.Timestamp(path.stem).date()
        except ValueError:
            continue
        opened, _closed, _half, source = _session_bounds(day)
        if source == "calendar_range_unknown" or opened is None or not _session_closed(day, as_of):
            continue
        frame = pd.read_csv(path)
        if "代码" not in frame.columns:
            continue
        part = frame.loc[frame["代码"].astype(str).eq(ticker)].copy()
        if part.empty:
            continue
        part["日期"] = pd.Timestamp(day)
        rows.append(part)
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def _activity(hist: pd.DataFrame | None) -> dict:
    if hist is None or hist.empty or "看涨成交" not in hist.columns:
        return {"available": False, "reason": "missing_volume_history"}
    call = pd.to_numeric(hist["看涨成交"], errors="coerce")
    put = pd.to_numeric(hist["看跌成交"], errors="coerce")
    call_ratio = _causal_ratio(call)
    put_ratio = _causal_ratio(put)
    history = []
    for day, call_value, put_value in zip(hist["日期"], call, put):
        history.append({
            "date": str(pd.Timestamp(day).date()),
            "call_volume": None if pd.isna(call_value) else float(call_value),
            "put_volume": None if pd.isna(put_value) else float(put_value),
        })
    return {
        "available": True,
        "call_volume": history[-1]["call_volume"],
        "put_volume": history[-1]["put_volume"],
        "call_volume_ratio": None if pd.isna(call_ratio.iloc[-1]) else float(call_ratio.iloc[-1]),
        "put_volume_ratio": None if pd.isna(put_ratio.iloc[-1]) else float(put_ratio.iloc[-1]),
        "call_abnormal": bool(call_ratio.iloc[-1] >= ABNORMAL_VOLUME) if pd.notna(call_ratio.iloc[-1]) else False,
        "put_abnormal": bool(put_ratio.iloc[-1] >= ABNORMAL_VOLUME) if pd.notna(put_ratio.iloc[-1]) else False,
        "history": history[-60:],
        "identity": "chain_volume_not_a_print",
    }


def _causal_ratio(values: pd.Series) -> pd.Series:
    ratios = []
    raw = values.to_numpy(dtype=float)
    for pos, value in enumerate(raw):
        window = raw[max(0, pos - VOLUME_LOOKBACK):pos]
        window = window[np.isfinite(window)]
        if len(window) < VOLUME_LOOKBACK or not math.isfinite(value):
            ratios.append(np.nan)
            continue
        base = float(np.median(window))
        ratios.append(value / base if base > 0 else np.nan)
    return pd.Series(ratios, index=values.index)


def _iv_stats(frame: pd.DataFrame | None) -> dict:
    column = "ATM_IV" if frame is not None and "ATM_IV" in frame.columns else None
    if frame is None or column is None:
        return {"available": False, "reason": "missing_atm_iv", "history": []}
    iv = pd.to_numeric(frame[column], errors="coerce")
    current = iv.iloc[-1]
    prior = iv.iloc[:-1].tail(IV_LOOKBACK).dropna()
    if not math.isfinite(float(current)) or len(prior) < 30:
        return {"available": False, "reason": "iv_history_below_30", "history": []}
    current = float(current)
    low, high = float(prior.min()), float(prior.max())
    rank = None if high == low else (current - low) / (high - low)
    percentile = float((prior.to_numpy() <= current).mean())
    return {
        "available": True,
        "atm_iv": current,
        "iv_rank": rank,
        "iv_percentile": percentile,
        "lookback_n": int(len(prior)),
        "uses_future": False,
        "history": [None if pd.isna(value) else float(value) for value in iv.tail(60)],
    }


def _stored_greeks(chain: pd.DataFrame | None) -> dict:
    empty = {
        "available": False,
        "gex": None,
        "vanna": None,
        "charm": None,
        "max_pain": None,
        "call_wall": None,
        "put_wall": None,
        "reason": "missing_chain_aggregate",
        "note": "Vanna、Charm、Max Pain 需要逐行权价希腊值或未平仓量。汇总 GEX 不能倒推它们。",
    }
    if chain is None or chain.empty or "GEX" not in chain.columns:
        return empty
    row = chain.iloc[-1]
    gex = pd.to_numeric(pd.Series([row["GEX"]]), errors="coerce").iloc[0]
    empty.update({
        "available": bool(pd.notna(gex)),
        "gex": None if pd.isna(gex) else float(gex),
        "call_wall": _number(row.get("Call墙")),
        "put_wall": _number(row.get("Put墙")),
        "source": "repo_options_chain",
        "assumption": "沿用文件中的汇总，不重新假设做市商持仓方向。",
    })
    return empty


def _term_structure(hist: pd.DataFrame | None, unusual: pd.DataFrame | None) -> dict:
    tenor = None
    if hist is not None and not hist.empty and "IV到期天数" in hist.columns:
        value = pd.to_numeric(hist["IV到期天数"], errors="coerce").iloc[-1]
        tenor = None if pd.isna(value) else float(value)
    near = far = None
    if unusual is not None and not unusual.empty and "到期天数" in unusual.columns:
        days = pd.to_numeric(unusual["到期天数"], errors="coerce")
        near = int((days <= NEAR_DTE).sum())
        far = int((days >= FAR_DTE).sum())
    return {
        "single_tenor_days": tenor,
        "near_screen_count": near,
        "far_screen_count": far,
        "near_far_book": "unavailable",
        "note": "历史文件只有一个 IV 期限。筛选名单里的远近月不是全部期权的资金结构。",
    }


def _behavior(hist: pd.DataFrame | None, oi: pd.DataFrame | None) -> dict:
    if oi is None or oi.empty or "看涨未平仓" not in oi.columns:
        return {"label": "资金方向不明确", "note": "没有连续未平仓量，不能区分建仓、平仓、对冲或投机。"}
    if len(oi) < 2:
        return {"label": "资金方向不明确", "note": "未平仓量少于两天，不把一天的存量解释成建仓。"}
    call_change = float(oi["看涨未平仓"].iloc[-1] - oi["看涨未平仓"].iloc[-2])
    put_change = float(oi["看跌未平仓"].iloc[-1] - oi["看跌未平仓"].iloc[-2])
    abnormal = False
    if hist is not None and not hist.empty:
        activity = _activity(hist)
        abnormal = bool(activity.get("call_abnormal") or activity.get("put_abnormal"))
    if abnormal and call_change > 0:
        label = "疑似看涨建仓"
    elif abnormal and call_change < 0:
        label = "疑似看涨平仓"
    elif abnormal and put_change > 0:
        label = "疑似看跌建仓"
    else:
        label = "不能区分对冲与投机"
    return {
        "label": label,
        "call_oi_change": call_change,
        "put_oi_change": put_change,
        "note": "未平仓量变化只是候选。它不能证明客户是投机、对冲还是做市。",
    }


def _screened_notional(unusual: pd.DataFrame | None) -> dict:
    if unusual is None or unusual.empty or "成交额(百万$)" not in unusual.columns:
        return {"available": False, "reason": "no_screen"}
    values = pd.to_numeric(unusual["成交额(百万$)"], errors="coerce")
    return {
        "available": True,
        "notional_million": float(values.sum()),
        "rows": int(values.notna().sum()),
        "identity": "unusual_screen_not_tape",
        "note": "这是筛选名单的名义金额，不是全市场逐笔，也没有买卖方向。",
    }


def _relations(flow: pd.DataFrame | None, behavior: dict, term: dict, activity: dict) -> list[dict]:
    items = []
    far = term.get("far_screen_count")
    items.append({
        "name": "底部吸筹与远期看涨",
        "state": "unavailable" if not far else "screen_only",
        "note": "没有逐笔远期看涨大单。筛选名单不能证明吸筹。",
    })
    put_abnormal = bool(activity.get("put_abnormal"))
    items.append({
        "name": "顶部派发与看跌异常",
        "state": "candidate" if put_abnormal else "not_observed",
        "note": "看跌成交量异常不是派发，也不是逐笔大单。",
    })
    items.append({
        "name": "价格与股票资金背离",
        "state": "see_m06_horizons" if flow is not None else "unavailable",
        "note": "价格和股票大单净买的背离以 M06 过滤后的窗口为准，这里不重复计分。",
    })
    items.append({
        "name": "到期前后价格风险",
        "state": "unavailable",
        "note": "没有完整到期分布，不能用几条筛选记录断言到期风险。",
    })
    items.append({
        "name": "行为候选",
        "state": behavior["label"],
        "note": behavior["note"],
    })
    return items


def _joint_backtest(flow: pd.DataFrame | None, opens: pd.DataFrame | None, hist: pd.DataFrame | None) -> dict:
    if flow is None or opens is None or hist is None:
        return {"status": "insufficient", "reason": "missing_flow_open_or_option_history", "weight": WEIGHT, "probability": None}
    left = flow.copy()
    left["日期"] = pd.to_datetime(left["日期"])
    right = hist[["日期", "看涨成交", "看跌成交"]].copy()
    right["日期"] = pd.to_datetime(right["日期"])
    frame = left.merge(right, on="日期", how="inner").sort_values("日期")
    if "大单净买" not in frame.columns:
        return {"status": "insufficient", "reason": "missing_flow_column", "weight": WEIGHT, "probability": None}
    book = opens.copy()
    book["日期"] = pd.to_datetime(book["日期"])
    book["开盘"] = pd.to_numeric(book["Open"] if "Open" in book.columns else book["开盘"], errors="coerce")
    forward = _next_open_returns(frame, book.rename(columns={"开盘": "开盘"}), 5)
    call = pd.to_numeric(frame["看涨成交"], errors="coerce")
    put = pd.to_numeric(frame["看跌成交"], errors="coerce")
    ratio = put / call.replace(0, np.nan)
    prior = ratio.shift(1).rolling(60, min_periods=60).median()
    signal = ratio.gt(prior) & frame["大单净买"].astype(float).lt(0) & forward.notna()
    valid = forward.notna()
    result = {
        "status": "observation",
        "weight": WEIGHT,
        "entry": "next_session_open",
        "horizon": 5,
        "probability": None,
        "n_signal": int(signal.sum()),
        "n_valid": int(valid.sum()),
        "definition": "看跌/看涨成交量高于此前60日中位数，且当日大单净买为负。成交量不是大单。",
    }
    if int(signal.sum()) < MIN_STUDY_N or int(valid.sum()) < MIN_STUDY_N:
        result["status"] = "insufficient"
        result["reason"] = "sample_below_30"
        return result
    gross = float(forward.loc[signal].mean() - forward.loc[valid].mean())
    positions = np.flatnonzero(valid.to_numpy())
    cut = max(MIN_STUDY_N, int(len(positions) * 0.7))
    outside = positions[cut:]
    result.update({
        "incremental_gross": gross,
        "incremental_after_cost": gross - COST_BPS / 10000.0,
        "false_positive_rate": float((forward.loc[signal] <= 0).mean()),
        "out_of_sample_n": int(len(outside)),
        "out_of_sample_incremental": _subset_increment(forward, signal, outside),
        "note": "样本外只是时间后段。权重保持 0。",
    })
    return result


def _subset_increment(forward: pd.Series, signal: pd.Series, positions: np.ndarray) -> float | None:
    if len(positions) < 5:
        return None
    chosen = forward.index[positions]
    part_signal = signal.loc[chosen]
    part_forward = forward.loc[chosen]
    if int(part_signal.sum()) < 5:
        return None
    return float(part_forward.loc[part_signal].mean() - part_forward.mean())


def _analysis_result(payload: dict) -> dict:
    return build_analysis_result(
        domain="期权",
        instrument_id=payload.get("ticker"),
        signal_time=payload.get("as_of"),
        snapshot_ids=[],
        algorithm_id="m07-options",
        algorithm_version=payload["model_version"],
        parameters={"abnormal_volume": ABNORMAL_VOLUME, "iv_lookback": IV_LOOKBACK, "cost_bps": COST_BPS},
        direction=None,
        evidence=[{
            "name": "stored_option_aggregates",
            "algorithm_version": payload["model_version"],
            "unit": "contracts_or_stored_gex",
            "confirmation": "observation",
        }],
        coverage={"realtime": False, "option_tape": False},
        missing=[item["source"] for item in payload["unavailable"]],
        invalidation="未经验证。期权成交量不是大单。权重为 0。",
    )


def _number(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if not math.isfinite(number) else number


def _line(title: str, values: list[float]) -> str:
    clean = [value for value in values if value is not None]
    if len(clean) < 2:
        return _message(title, "数据不足，不画。")
    return _lines(title, clean, None)


def _lines(title: str, left: list[float], right: list[float] | None) -> str:
    if len(left) < 2:
        return _message(title, "数据不足，不画。")

    def points(values: list[float]) -> str:
        low, high = min(values), max(values)
        span = high - low or 1.0
        out = []
        for pos, value in enumerate(values):
            x_pos = 40 + 560 * pos / max(len(values) - 1, 1)
            y_pos = 40 + 200 * (1 - (value - low) / span)
            out.append(f"{x_pos:.1f},{y_pos:.1f}")
        return " ".join(out)

    extra = ""
    if right:
        clean = [value for value in right if value is not None]
        if len(clean) >= 2:
            extra = f"<polyline fill='none' stroke='#9a3412' stroke-width='2' points='{points(clean)}'/>"
    return (
        "<svg xmlns='http://www.w3.org/2000/svg' width='640' height='280'>"
        "<rect width='100%' height='100%' fill='white'/>"
        f"<text x='20' y='20'>{_xml(title)} · 权重 0</text>"
        f"<polyline fill='none' stroke='#1d4e89' stroke-width='2' points='{points(left)}'/>"
        f"{extra}</svg>"
    )


def _message(title: str, message: str) -> str:
    return (
        "<svg xmlns='http://www.w3.org/2000/svg' width='640' height='280'>"
        "<rect width='100%' height='100%' fill='white'/>"
        f"<text x='20' y='40'>{_xml(title)}</text>"
        f"<text x='20' y='80'>{_xml(message)}</text></svg>"
    )


def _xml(text: str) -> str:
    return text.replace("&", "&").replace("<", "<").replace(">", ">")
