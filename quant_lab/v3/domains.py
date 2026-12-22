"""SQRC V3.0 Ten Professional Analysis Domains (`AnalysisResult` adapters over existing modules).

Domains (all diagnostic / observation with `vote_weight=0.0`; NEVER modify SQM weights):
1. `market_regime` (市场环境)
2. `trend` (趋势识别)
3. `bottom` (底部识别)
4. `top` (顶部识别)
5. `breakout_growth` (突破成长)
6. `capital_flow` (主力资金)
7. `options` (期权分析)
8. `sentiment` (市场情绪)
9. `valuation` (智能估值)
10. `risk_control` (风险控制)
"""
from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np
import pandas as pd

from .contracts import (
    DOMAIN_IDS,
    AnalysisResult,
    DataSnapshot,
    EvidenceItem,
    SnapshotBundle,
    compute_parameters_hash,
)


def _finite(val: Any) -> float | None:
    try:
        x = float(val)
        return round(x, 6) if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def _provenance_for(snaps: list[DataSnapshot]) -> dict[str, Any]:
    sources = [s.source for s in snaps if s.source]
    as_ofs = sorted({s.as_of for s in snaps if s.as_of})
    coverages = [float(s.quality.coverage) for s in snaps]
    statuses = [s.quality.status for s in snaps]
    if not statuses:
        overall = "missing"
    elif all(st == "ok" for st in statuses):
        overall = "ok"
    elif any(st == "invalid" for st in statuses):
        overall = "invalid"
    elif all(st in {"missing", "unavailable"} for st in statuses):
        overall = "missing"
    elif any(st == "stale" for st in statuses):
        overall = "stale"
    else:
        overall = "partial"
    return {
        "sources": sources,
        "as_of": as_ofs[-1] if as_ofs else None,
        "as_of_range": as_ofs,
        "coverage": round(sum(coverages) / len(coverages), 4) if coverages else 0.0,
        "quality_status": overall,
        "is_realtime": False,
    }


def _unavailable_result(
    *,
    domain: str,
    bundle: SnapshotBundle,
    snaps: list[DataSnapshot],
    algorithm_id: str,
    algorithm_version: str,
    params: dict[str, Any],
    missing_fields: tuple[str, ...],
    invalidation: str,
    signal_style: str = "diagnostic",
) -> AnalysisResult:
    prov = _provenance_for(snaps)
    return AnalysisResult(
        domain=domain,
        instrument_id=bundle.instrument_id,
        symbol=bundle.symbol,
        signal_time=prov["as_of"],
        snapshot_ids=tuple(s.snapshot_id for s in snaps),
        algorithm_id=algorithm_id,
        algorithm_version=algorithm_version,
        parameters_hash=compute_parameters_hash(params),
        status="unavailable",
        direction="unavailable",
        score=None,
        probability=None,
        confidence=None,
        evidence=(),
        valid_until=None,
        invalidation=invalidation,
        coverage=0.0,
        missing_fields=missing_fields,
        data_quality_status=prov["quality_status"],
        provenance=prov,
        signal_style=signal_style,
        vote_weight=0.0,
        probability_calibrated=False,
    )


def _compute_tech(history: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    from apps.sqrc_quant_bot.analysis import indicators

    return indicators(history)


# 1. 市场环境 (market_regime)
def run_market_regime(bundle: SnapshotBundle, *, oneil: dict[str, Any] | None = None) -> AnalysisResult:
    from quant_lab.unified_model.gate import market_gate, panic_subsiding, vol_factor

    snap = bundle.get("market_context")
    snaps = [snap] if snap is not None else []
    params = {"oneil_provided": oneil is not None}
    algo_id, algo_ver = "sqrc.v3.market_regime.sqm_gate_adapter", "1.0.0"
    if snap is None or snap.quality.status in {"missing", "unavailable", "invalid"}:
        return _unavailable_result(
            domain="market_regime", bundle=bundle, snaps=snaps,
            algorithm_id=algo_id, algorithm_version=algo_ver, params=params,
            missing_fields=("vol_family", "spy_oos", "w3data"),
            invalidation="市场环境数据缺失或失效，闸门默认谨慎减半",
            signal_style="regime",
        )
    raw = bundle.raw_frames.get("market_context") or {}
    panic = panic_subsiding(raw.get("vol_family"), asof=snap.as_of)
    vol = vol_factor(raw.get("spy_forecast"), asof=snap.as_of)
    above200 = snap.payload.get("above_200d")
    flush = bool(snap.payload.get("breadth_flush", False))
    gate = market_gate(above200, flush, panic, vol, oneil=oneil)
    cap = float(gate["仓位上限"])
    direction = "bullish" if gate["状态"] == "开放" else ("bearish" if gate["状态"] == "关闭" else "neutral")
    ev = [
        EvidenceItem("market_gate_state", gate["状态"], "enum", snap.snapshot_id, snap.source, snap.as_of, algo_ver, "confirmed", "；".join(gate["理由"])),
        EvidenceItem("position_cap", cap, "ratio_0_1", snap.snapshot_id, snap.source, snap.as_of, algo_ver, "confirmed"),
        EvidenceItem("above_200d_breadth", above200, "ratio_0_1", snap.snapshot_id, snap.source, snap.as_of, algo_ver, "confirmed" if above200 is not None else "unavailable"),
        EvidenceItem("vix_term_ratio", panic.get("比值"), "ratio", snap.snapshot_id, snap.source, panic.get("日期") or snap.as_of, algo_ver, "confirmed" if panic.get("可用") else "unavailable"),
    ]
    prov = _provenance_for(snaps)
    return AnalysisResult(
        domain="market_regime",
        instrument_id=bundle.instrument_id,
        symbol=bundle.symbol,
        signal_time=snap.as_of,
        snapshot_ids=(snap.snapshot_id,),
        algorithm_id=algo_id,
        algorithm_version=algo_ver,
        parameters_hash=compute_parameters_hash(params),
        status="observation",
        direction=direction,
        score=round(cap * 100.0, 2),
        probability=None,
        confidence=None,
        evidence=tuple(ev),
        valid_until=snap.as_of,
        invalidation="广度跌破 40% 且无恐慌消退/广度冲洗时闸门关闭",
        coverage=snap.quality.coverage,
        missing_fields=snap.quality.missing_fields,
        data_quality_status=prov["quality_status"],
        provenance=prov,
        signal_style="regime",
        vote_weight=0.0,
    )


# 2. 趋势识别 (trend)
def run_trend(bundle: SnapshotBundle) -> AnalysisResult:
    snap = bundle.get("kline")
    history = bundle.raw_frames.get("kline")
    snaps = [snap] if snap is not None else []
    params = {"sma_windows": [20, 60, 200], "elliott_every": 1}
    algo_id, algo_ver = "sqrc.v3.trend.ma_weinstein_elliott", "1.0.0"
    if snap is None or history is None or history.empty or snap.quality.status in {"missing", "invalid", "unavailable"}:
        return _unavailable_result(
            domain="trend", bundle=bundle, snaps=snaps,
            algorithm_id=algo_id, algorithm_version=algo_ver, params=params,
            missing_fields=("kline_ohlcv",),
            invalidation="缺少有效日线 OHLCV，无法识别趋势或波浪",
            signal_style="trend_following",
        )
    _, tech = _compute_tech(history)
    close = _finite(history["Close"].iloc[-1])
    sma20, sma60, sma200 = tech.get("SMA20"), tech.get("SMA60"), tech.get("SMA200")
    adx = tech.get("ADX14")

    stage_label = "历史不足"
    try:
        from scripts import resonance_board as rb
        stage_label = str(rb.stage(history) or "历史不足")
    except (ImportError, ValueError, KeyError, IndexError):
        pass

    wave_label, wave_dir, wave_prov = "", "", True
    try:
        from quant_lab.elliott import label_series
        labels = label_series(history, every=1)
        if not labels.empty:
            w = labels.iloc[-1]
            wave_label = str(w.get("label", ""))
            wave_dir = str(w.get("dir", ""))
            wave_prov = bool(w.get("provisional", True))
    except (ImportError, ValueError, KeyError, IndexError):
        pass

    checks = [c for c in (sma20, sma60, sma200) if c is not None]
    above_count = sum(1 for ma in checks if close is not None and close > ma)
    if not checks or close is None:
        direction, score = "neutral", None
    elif above_count == len(checks) and len(checks) >= 2:
        direction, score = "bullish", round(60.0 + min(40.0, (adx or 15.0)), 2)
    elif above_count == 0 and len(checks) >= 2:
        direction, score = "bearish", round(max(0.0, 40.0 - min(40.0, (adx or 15.0))), 2)
    else:
        direction, score = "neutral", 50.0

    missing = tuple(k for k in ("SMA20", "SMA60", "SMA200", "ADX14") if tech.get(k) is None)
    cov = (4 - len(missing)) / 4.0
    ev = [
        EvidenceItem("close", close, "USD", snap.snapshot_id, snap.source, snap.as_of, algo_ver, "confirmed"),
        EvidenceItem("SMA20_60_200", {"SMA20": sma20, "SMA60": sma60, "SMA200": sma200}, "USD", snap.snapshot_id, snap.source, snap.as_of, algo_ver, "confirmed" if not missing else "provisional"),
        EvidenceItem("ADX14", adx, "index", snap.snapshot_id, snap.source, snap.as_of, algo_ver, "confirmed" if adx is not None else "unavailable"),
        EvidenceItem("weinstein_stage", stage_label, "stage", snap.snapshot_id, snap.source, snap.as_of, algo_ver, "confirmed"),
        EvidenceItem("elliott_wave", {"label": wave_label or "数据不足", "direction": wave_dir or "不足", "provisional": wave_prov}, "wave", snap.snapshot_id, snap.source, snap.as_of, algo_ver, "provisional"),
    ]
    prov = _provenance_for(snaps)
    inval = f"收盘跌破 SMA60 ({sma60:.2f})" if (direction == "bullish" and sma60) else (
        f"收盘站回 SMA60 ({sma60:.2f})" if (direction == "bearish" and sma60) else "等待均线排列或阶段确认"
    )
    return AnalysisResult(
        domain="trend",
        instrument_id=bundle.instrument_id,
        symbol=bundle.symbol,
        signal_time=snap.as_of,
        snapshot_ids=(snap.snapshot_id,),
        algorithm_id=algo_id,
        algorithm_version=algo_ver,
        parameters_hash=compute_parameters_hash(params),
        status="observation",
        direction=direction,
        score=score,
        probability=None,
        confidence=None,
        evidence=tuple(ev),
        valid_until=snap.as_of,
        invalidation=inval,
        coverage=cov,
        missing_fields=missing,
        data_quality_status=prov["quality_status"],
        provenance=prov,
        signal_style="trend_following",
        vote_weight=0.0,
    )


# 3. 底部识别 (bottom)
def run_bottom(bundle: SnapshotBundle) -> AnalysisResult:
    snap = bundle.get("kline")
    history = bundle.raw_frames.get("kline")
    snaps = [snap] if snap is not None else []
    params = {"rsi_oversold": 30.0, "lookback_60d": 60}
    algo_id, algo_ver = "sqrc.v3.bottom.wyckoff_oversold_diagnostic", "1.0.0"
    if snap is None or history is None or history.empty or snap.quality.status in {"missing", "invalid", "unavailable"}:
        return _unavailable_result(
            domain="bottom", bundle=bundle, snaps=snaps,
            algorithm_id=algo_id, algorithm_version=algo_ver, params=params,
            missing_fields=("kline_ohlcv",),
            invalidation="缺少有效日线 OHLCV，无法做底部诊断",
            signal_style="mean_reversion",
        )
    _, tech = _compute_tech(history)
    close = _finite(history["Close"].iloc[-1])
    rsi = tech.get("RSI14")
    support = tech.get("support")
    low60 = _finite(history["Low"].tail(60).min()) if len(history) >= 20 else None
    dist_low60 = ((close / low60) - 1.0) if (close and low60 and low60 > 0) else None
    wyckoff_text = "未识别"
    try:
        from scripts import resonance_board as rb
        wyckoff_text = str(rb.wyckoff(history) or "未识别")
    except (ImportError, ValueError, KeyError, IndexError):
        pass

    bottom_hits = 0
    if rsi is not None and rsi <= 30.0:
        bottom_hits += 1
    if dist_low60 is not None and dist_low60 <= 0.05:
        bottom_hits += 1
    if any(k in wyckoff_text for k in ("弹簧", "Spring", "吸筹", "恐慌抛售", "底")):
        bottom_hits += 1

    direction = "bullish" if bottom_hits >= 2 else "neutral"
    score = round(min(100.0, bottom_hits * 33.33), 2)
    missing = tuple(k for k, v in (("RSI14", rsi), ("low60", low60)) if v is None)
    ev = [
        EvidenceItem("RSI14", rsi, "index", snap.snapshot_id, snap.source, snap.as_of, algo_ver, "confirmed" if rsi is not None else "unavailable"),
        EvidenceItem("distance_to_60d_low", round(dist_low60, 4) if dist_low60 is not None else None, "ratio", snap.snapshot_id, snap.source, snap.as_of, algo_ver, "confirmed" if dist_low60 is not None else "unavailable"),
        EvidenceItem("wyckoff_event", wyckoff_text, "label", snap.snapshot_id, snap.source, snap.as_of, algo_ver, "provisional"),
        EvidenceItem("support_level", support, "USD", snap.snapshot_id, snap.source, snap.as_of, algo_ver, "provisional" if support is not None else "unavailable"),
    ]
    prov = _provenance_for(snaps)
    inval = f"跌破 60 日低点 {low60:.2f} 则底部观察失效" if low60 else "创新低则底部观察失效"
    return AnalysisResult(
        domain="bottom",
        instrument_id=bundle.instrument_id,
        symbol=bundle.symbol,
        signal_time=snap.as_of,
        snapshot_ids=(snap.snapshot_id,),
        algorithm_id=algo_id,
        algorithm_version=algo_ver,
        parameters_hash=compute_parameters_hash(params),
        status="observation",
        direction=direction,
        score=score,
        probability=None,
        confidence=None,
        evidence=tuple(ev),
        valid_until=snap.as_of,
        invalidation=inval,
        coverage=(2 - len(missing)) / 2.0,
        missing_fields=missing,
        data_quality_status=prov["quality_status"],
        provenance=prov,
        signal_style="mean_reversion",
        vote_weight=0.0,
    )


# 4. 顶部识别 (top)
def run_top(bundle: SnapshotBundle) -> AnalysisResult:
    snap = bundle.get("kline")
    history = bundle.raw_frames.get("kline")
    snaps = [snap] if snap is not None else []
    params = {"rsi_overbought": 75.0, "dist_rvol": 1.5}
    algo_id, algo_ver = "sqrc.v3.top.wyckoff_distribution_diagnostic", "1.0.0"
    if snap is None or history is None or history.empty or snap.quality.status in {"missing", "invalid", "unavailable"}:
        return _unavailable_result(
            domain="top", bundle=bundle, snaps=snaps,
            algorithm_id=algo_id, algorithm_version=algo_ver, params=params,
            missing_fields=("kline_ohlcv",),
            invalidation="缺少有效日线 OHLCV，无法做顶部/派发诊断",
            signal_style="event",
        )
    _, tech = _compute_tech(history)
    rsi = tech.get("RSI14")
    rvol = tech.get("RVOL20")
    close = _finite(history["Close"].iloc[-1])
    prev_close = _finite(history["Close"].iloc[-2]) if len(history) > 1 else None
    down_day = bool(close is not None and prev_close is not None and close < prev_close)
    wyckoff_text = "未识别"
    try:
        from scripts import resonance_board as rb
        wyckoff_text = str(rb.wyckoff(history) or "未识别")
    except (ImportError, ValueError, KeyError, IndexError):
        pass

    top_hits = 0
    if rsi is not None and rsi >= 75.0:
        top_hits += 1
    if down_day and rvol is not None and rvol >= 1.5:
        top_hits += 1
    if any(k in wyckoff_text for k in ("派发", "上冲回落", "Upthrust", "抢购高潮", "顶")):
        top_hits += 1

    direction = "bearish" if top_hits >= 2 else "neutral"
    score = round(min(100.0, top_hits * 33.33), 2)
    missing = tuple(k for k, v in (("RSI14", rsi), ("RVOL20", rvol)) if v is None)
    ev = [
        EvidenceItem("RSI14", rsi, "index", snap.snapshot_id, snap.source, snap.as_of, algo_ver, "confirmed" if rsi is not None else "unavailable"),
        EvidenceItem("distribution_day_check", bool(down_day and (rvol or 0) >= 1.5), "bool", snap.snapshot_id, snap.source, snap.as_of, algo_ver, "confirmed" if rvol is not None else "unavailable"),
        EvidenceItem("wyckoff_event", wyckoff_text, "label", snap.snapshot_id, snap.source, snap.as_of, algo_ver, "provisional"),
    ]
    prov = _provenance_for(snaps)
    resistance = tech.get("resistance")
    inval = f"放量站稳阻力 {resistance:.2f} 上方则顶部派发警示解除" if resistance else "放量创阶段新高则顶部警示解除"
    return AnalysisResult(
        domain="top",
        instrument_id=bundle.instrument_id,
        symbol=bundle.symbol,
        signal_time=snap.as_of,
        snapshot_ids=(snap.snapshot_id,),
        algorithm_id=algo_id,
        algorithm_version=algo_ver,
        parameters_hash=compute_parameters_hash(params),
        status="observation",
        direction=direction,
        score=score,
        probability=None,
        confidence=None,
        evidence=tuple(ev),
        valid_until=snap.as_of,
        invalidation=inval,
        coverage=(2 - len(missing)) / 2.0,
        missing_fields=missing,
        data_quality_status=prov["quality_status"],
        provenance=prov,
        signal_style="event",
        vote_weight=0.0,
    )


# 5. 突破成长 (breakout_growth)
def run_breakout_growth(bundle: SnapshotBundle) -> AnalysisResult:
    snap = bundle.get("kline")
    history = bundle.raw_frames.get("kline")
    snaps = [snap] if snap is not None else []
    params = {"turtle_systems": ["S1", "S2"], "vcp": True}
    algo_id, algo_ver = "sqrc.v3.breakout.turtle_vcp_adapter", "1.0.0"
    if snap is None or history is None or history.empty or snap.quality.status in {"missing", "invalid", "unavailable"}:
        return _unavailable_result(
            domain="breakout_growth", bundle=bundle, snaps=snaps,
            algorithm_id=algo_id, algorithm_version=algo_ver, params=params,
            missing_fields=("kline_ohlcv",),
            invalidation="缺少有效日线 OHLCV，无法计算海龟/VCP 突破",
            signal_style="trend_following",
        )
    _, tech = _compute_tech(history)
    turtle_states: dict[str, dict[str, Any]] = {}
    try:
        from quant_lab.turtle import replay
        for sys_name in ("S1", "S2"):
            st = replay(history, system=sys_name)
            turtle_states[sys_name] = {k: st.get(k) for k in ("event", "entry_high", "exit_low", "stop", "N", "units")}
    except (ImportError, ValueError, KeyError, IndexError):
        pass

    vcp_label = "未识别"
    try:
        from scripts import resonance_board as rb
        vcp_label = str(rb.vcp(history) or "未识别")
    except (ImportError, ValueError, KeyError, IndexError):
        pass

    s1_ev = str((turtle_states.get("S1") or {}).get("event") or "")
    s2_ev = str((turtle_states.get("S2") or {}).get("event") or "")
    has_breakout = any("买" in e or "突破" in e or "入场" in e for e in (s1_ev, s2_ev)) or ("VCP" in vcp_label and "未" not in vcp_label)
    has_exit = any("卖" in e or "离场" in e or "止损" in e for e in (s1_ev, s2_ev))
    direction = "bullish" if has_breakout and not has_exit else ("bearish" if has_exit else "neutral")
    score = 75.0 if direction == "bullish" else (25.0 if direction == "bearish" else 50.0)
    stop_ref = (turtle_states.get("S1") or {}).get("stop") or (turtle_states.get("S2") or {}).get("stop")
    ev = [
        EvidenceItem("turtle_S1", turtle_states.get("S1") or {}, "turtle_state", snap.snapshot_id, snap.source, snap.as_of, algo_ver, "confirmed" if "S1" in turtle_states else "unavailable"),
        EvidenceItem("turtle_S2", turtle_states.get("S2") or {}, "turtle_state", snap.snapshot_id, snap.source, snap.as_of, algo_ver, "confirmed" if "S2" in turtle_states else "unavailable"),
        EvidenceItem("minervini_vcp", vcp_label, "label", snap.snapshot_id, snap.source, snap.as_of, algo_ver, "provisional"),
        EvidenceItem("RVOL20", tech.get("RVOL20"), "ratio", snap.snapshot_id, snap.source, snap.as_of, algo_ver, "confirmed" if tech.get("RVOL20") is not None else "unavailable"),
    ]
    prov = _provenance_for(snaps)
    inval = f"跌破海龟模型止损位 {float(stop_ref):.2f} 则突破观察失效" if stop_ref is not None else "跌破突破阳线低点或 10 日低点失效"
    return AnalysisResult(
        domain="breakout_growth",
        instrument_id=bundle.instrument_id,
        symbol=bundle.symbol,
        signal_time=snap.as_of,
        snapshot_ids=(snap.snapshot_id,),
        algorithm_id=algo_id,
        algorithm_version=algo_ver,
        parameters_hash=compute_parameters_hash(params),
        status="observation",
        direction=direction,
        score=score,
        probability=None,
        confidence=None,
        evidence=tuple(ev),
        valid_until=snap.as_of,
        invalidation=inval,
        coverage=1.0 if turtle_states else 0.5,
        missing_fields=() if turtle_states else ("turtle_S1_S2",),
        data_quality_status=prov["quality_status"],
        provenance=prov,
        signal_style="trend_following",
        vote_weight=0.0,
    )


# 6. 主力资金 (capital_flow)
def run_capital_flow(bundle: SnapshotBundle) -> AnalysisResult:
    snap = bundle.get("flow")
    frame = bundle.raw_frames.get("flow")
    snaps = [snap] if snap is not None else []
    params = {"windows": [1, 5, 20]}
    algo_id, algo_ver = "sqrc.v3.capital_flow.multi_window_eod", "1.0.0"
    if snap is None or frame is None or frame.empty or snap.quality.status in {"missing", "invalid", "unavailable"}:
        return _unavailable_result(
            domain="capital_flow", bundle=bundle, snaps=snaps,
            algorithm_id=algo_id, algorithm_version=algo_ver, params=params,
            missing_fields=("flow_daily",),
            invalidation="缺少日线主力资金派生快照，不虚构盘中大单",
            signal_style="diagnostic",
        )
    windows: dict[str, dict[str, float | None]] = {}
    for w in (1, 5, 20):
        if len(frame) >= w:
            tail = frame.tail(w)
            windows[f"{w}d"] = {
                col: _finite(pd.to_numeric(tail[col], errors="coerce").sum(min_count=1))
                for col in ("大单净买", "特大单净买", "主动净流入", "场外大宗")
                if col in tail.columns
            }
    ref_large = (windows.get("5d") or windows.get("1d") or {}).get("大单净买")
    ref_active = (windows.get("5d") or windows.get("1d") or {}).get("主动净流入")
    if ref_large is None and ref_active is None:
        direction, score = "neutral", None
    elif (ref_large or 0.0) > 0 and (ref_active or 0.0) >= 0:
        direction, score = "bullish", 65.0
    elif (ref_large or 0.0) < 0 and (ref_active or 0.0) <= 0:
        direction, score = "bearish", 35.0
    else:
        direction, score = "neutral", 50.0
    ev = [
        EvidenceItem("flow_windows", windows, "USD", snap.snapshot_id, snap.source, snap.as_of, algo_ver, "confirmed", "日度派生汇总，非真实机构身份，非盘中逐笔实时流"),
        EvidenceItem("sample_sessions", int(len(frame)), "sessions", snap.snapshot_id, snap.source, snap.as_of, algo_ver, "confirmed"),
    ]
    prov = _provenance_for(snaps)
    return AnalysisResult(
        domain="capital_flow",
        instrument_id=bundle.instrument_id,
        symbol=bundle.symbol,
        signal_time=snap.as_of,
        snapshot_ids=(snap.snapshot_id,),
        algorithm_id=algo_id,
        algorithm_version=algo_ver,
        parameters_hash=compute_parameters_hash(params),
        status="observation",
        direction=direction,
        score=score,
        probability=None,
        confidence=None,
        evidence=tuple(ev),
        valid_until=snap.as_of,
        invalidation="5日累计大单净买与主动净流入同步翻向则资金观察失效",
        coverage=snap.quality.coverage,
        missing_fields=snap.quality.missing_fields,
        data_quality_status=prov["quality_status"],
        provenance=prov,
        signal_style="diagnostic",
        vote_weight=0.0,
    )


# 7. 期权分析 (options)
def run_options(bundle: SnapshotBundle) -> AnalysisResult:
    snap = bundle.get("options_unusual")
    snaps = [snap] if snap is not None else []
    params = {"top_n": 5}
    algo_id, algo_ver = "sqrc.v3.options.eod_unusual_snapshot", "1.0.0"
    if snap is None or snap.quality.status in {"missing", "invalid", "unavailable"} or not snap.payload.get("count"):
        return _unavailable_result(
            domain="options", bundle=bundle, snaps=snaps,
            algorithm_id=algo_id, algorithm_version=algo_ver, params=params,
            missing_fields=("options_unusual_contracts",),
            invalidation="仓库日度期权异动快照无该标的记录；无逐笔期权链时绝不宣称盘中大单",
            signal_style="event",
        )
    contracts = snap.payload.get("top_contracts") or []
    call_m = sum(float(c.get("notional_m") or 0.0) for c in contracts if "涨" in str(c.get("direction")))
    put_m = sum(float(c.get("notional_m") or 0.0) for c in contracts if "跌" in str(c.get("direction")))
    if call_m > put_m * 1.5 and call_m > 0:
        direction, score = "bullish", 65.0
    elif put_m > call_m * 1.5 and put_m > 0:
        direction, score = "bearish", 35.0
    else:
        direction, score = "neutral", 50.0
    ev = [
        EvidenceItem("unusual_count", int(snap.payload.get("count", 0)), "contracts", snap.snapshot_id, snap.source, snap.as_of, algo_ver, "provisional", "日度异动汇总，无法区分单腿押注与对冲"),
        EvidenceItem("notional_call_vs_put_m", {"call_m": round(call_m, 3), "put_m": round(put_m, 3)}, "USD_millions", snap.snapshot_id, snap.source, snap.as_of, algo_ver, "provisional"),
    ]
    prov = _provenance_for(snaps)
    return AnalysisResult(
        domain="options",
        instrument_id=bundle.instrument_id,
        symbol=bundle.symbol,
        signal_time=snap.as_of,
        snapshot_ids=(snap.snapshot_id,),
        algorithm_id=algo_id,
        algorithm_version=algo_ver,
        parameters_hash=compute_parameters_hash(params),
        status="observation",
        direction=direction,
        score=score,
        probability=None,
        confidence=None,
        evidence=tuple(ev),
        valid_until=snap.as_of,
        invalidation="合约到期或次日未平仓量显著回落则期权异动观察失效",
        coverage=snap.quality.coverage,
        missing_fields=snap.quality.missing_fields,
        data_quality_status=prov["quality_status"],
        provenance=prov,
        signal_style="event",
        vote_weight=0.0,
    )


# 8. 市场情绪 (sentiment)
def run_sentiment(bundle: SnapshotBundle) -> AnalysisResult:
    snap = bundle.get("sentiment")
    snaps = [snap] if snap is not None else []
    params = {"fear_threshold": 25.0, "greed_threshold": 75.0}
    algo_id, algo_ver = "sqrc.v3.sentiment.fear_greed_aaii", "1.0.0"
    if snap is None or snap.quality.status in {"missing", "invalid", "unavailable"} or snap.payload.get("score") is None:
        return _unavailable_result(
            domain="sentiment", bundle=bundle, snaps=snaps,
            algorithm_id=algo_id, algorithm_version=algo_ver, params=params,
            missing_fields=("fear_greed_score",),
            invalidation="个股恐惧贪婪快照缺失，不推测情绪档位",
            signal_style="mean_reversion",
        )
    fg = float(snap.payload["score"])
    # Contrarian sentiment observation: extreme fear -> bullish contrarian, extreme greed -> bearish caution
    direction = "bullish" if fg <= 25.0 else ("bearish" if fg >= 75.0 else "neutral")
    ev = [
        EvidenceItem("fear_greed_score", fg, "score_0_100", snap.snapshot_id, snap.source, snap.as_of, algo_ver, "confirmed", f"档位：{snap.payload.get('label', '未知')}"),
        EvidenceItem("five_sessions_ago", snap.payload.get("five_sessions_ago"), "score_0_100", snap.snapshot_id, snap.source, snap.as_of, algo_ver, "confirmed" if snap.payload.get("five_sessions_ago") is not None else "unavailable"),
    ]
    if "aaii" in snap.payload:
        ev.append(EvidenceItem("market_aaii", snap.payload["aaii"], "percent", snap.snapshot_id, "data/aaii.csv", snap.payload["aaii"].get("as_of"), algo_ver, "confirmed"))
    prov = _provenance_for(snaps)
    return AnalysisResult(
        domain="sentiment",
        instrument_id=bundle.instrument_id,
        symbol=bundle.symbol,
        signal_time=snap.as_of,
        snapshot_ids=(snap.snapshot_id,),
        algorithm_id=algo_id,
        algorithm_version=algo_ver,
        parameters_hash=compute_parameters_hash(params),
        status="observation",
        direction=direction,
        score=round(fg, 2),
        probability=None,
        confidence=None,
        evidence=tuple(ev),
        valid_until=snap.as_of,
        invalidation="恐惧贪婪回归 35–65 中性区则极端情绪观察解除",
        coverage=snap.quality.coverage,
        missing_fields=snap.quality.missing_fields,
        data_quality_status=prov["quality_status"],
        provenance=prov,
        signal_style="mean_reversion",
        vote_weight=0.0,
    )


# 9. 智能估值 (valuation)
def run_valuation(bundle: SnapshotBundle) -> AnalysisResult:
    snap = bundle.get("valuation")
    snaps = [snap] if snap is not None else []
    params = {"f_score_strong": 7.0, "value_rank_high": 0.70}
    algo_id, algo_ver = "sqrc.v3.valuation.sec_pit_value_quality", "1.0.0"
    if snap is None or snap.quality.status in {"missing", "invalid", "unavailable"}:
        return _unavailable_result(
            domain="valuation", bundle=bundle, snaps=snaps,
            algorithm_id=algo_id, algorithm_version=algo_ver, params=params,
            missing_fields=("sec_pit_cashflow", "value_rank"),
            invalidation="缺少 SEC 按申报日 PIT 财报或价值因子记录，不虚构估值区间",
            signal_style="valuation",
        )
    f_score = snap.payload.get("f_score")
    f_items = snap.payload.get("f_items")
    val_rank = snap.payload.get("value_rank")
    cf_status = str(snap.payload.get("cashflow_status") or "未知")
    in_top20 = snap.payload.get("in_value_top20")

    is_trap = "负" in cf_status or "警示" in cf_status or "⚠️" in cf_status
    if is_trap:
        direction = "bearish"
    elif in_top20 or ((val_rank is not None and float(val_rank) >= 0.70) and (f_score is None or float(f_score) >= 6.0)):
        direction = "bullish"
    else:
        direction = "neutral"

    score_parts: list[float] = []
    if f_score is not None and f_items and float(f_items) > 0:
        score_parts.append(100.0 * float(f_score) / float(f_items))
    if val_rank is not None:
        vr = float(val_rank)
        score_parts.append(vr * 100.0 if vr <= 1.0 else vr)
    score = round(sum(score_parts) / len(score_parts), 2) if score_parts else None
    ev = [
        EvidenceItem("cashflow_status", cf_status, "label", snap.snapshot_id, snap.source, snap.as_of, algo_ver, "confirmed"),
        EvidenceItem("piotroski_f_score", {"f_score": f_score, "f_items": f_items}, "score_0_9", snap.snapshot_id, snap.source, snap.as_of, algo_ver, "confirmed" if f_score is not None else "unavailable"),
        EvidenceItem("w3_value_rank", val_rank, "percentile", snap.snapshot_id, snap.source, snap.as_of, algo_ver, "confirmed" if val_rank is not None else "unavailable"),
        EvidenceItem("in_value_top20", in_top20, "bool", snap.snapshot_id, snap.source, snap.as_of, algo_ver, "confirmed" if in_top20 is not None else "unavailable"),
    ]
    prov = _provenance_for(snaps)
    return AnalysisResult(
        domain="valuation",
        instrument_id=bundle.instrument_id,
        symbol=bundle.symbol,
        signal_time=snap.as_of,
        snapshot_ids=(snap.snapshot_id,),
        algorithm_id=algo_id,
        algorithm_version=algo_ver,
        parameters_hash=compute_parameters_hash(params),
        status="observation",
        direction=direction,
        score=score,
        probability=None,
        confidence=None,
        evidence=tuple(ev),
        valid_until=snap.as_of,
        invalidation="新一期 SEC 申报显示经营现金流转负或盈利收益率跌出前 20% 时失效",
        coverage=snap.quality.coverage,
        missing_fields=snap.quality.missing_fields,
        data_quality_status=prov["quality_status"],
        provenance=prov,
        signal_style="valuation",
        vote_weight=0.0,
    )


# 10. 风险控制 (risk_control)
def run_risk_control(bundle: SnapshotBundle) -> AnalysisResult:
    from quant_lab.unified_model.discipline import MAX_SINGLE, RISK_PER_TRADE

    snap = bundle.get("kline")
    history = bundle.raw_frames.get("kline")
    snaps = [snap] if snap is not None else []
    params = {"max_single": MAX_SINGLE, "risk_per_trade": RISK_PER_TRADE, "max_stop_pct": 0.08}
    algo_id, algo_ver = "sqrc.v3.risk.atr_drawdown_discipline", "1.0.0"
    if snap is None or history is None or history.empty or snap.quality.status in {"missing", "invalid", "unavailable"}:
        return _unavailable_result(
            domain="risk_control", bundle=bundle, snaps=snaps,
            algorithm_id=algo_id, algorithm_version=algo_ver, params=params,
            missing_fields=("kline_ohlcv",),
            invalidation="缺少有效日线 OHLCV，无法估算波动、回撤与风险预算",
            signal_style="risk",
        )
    _, tech = _compute_tech(history)
    close = _finite(history["Close"].iloc[-1])
    atr14 = tech.get("ATR14")
    atr_pct = round(float(atr14) / float(close), 6) if (atr14 is not None and close and close > 0) else None
    support = tech.get("support")
    if support is not None and close and close > 0 and support < close:
        stop_dist = min(0.08, max(0.01, (close - support * 0.99) / close))
    else:
        stop_dist = 0.08
    suggested_cap = round(min(RISK_PER_TRADE / stop_dist, MAX_SINGLE), 4)
    rolling_max = history["Close"].tail(252).cummax()
    dd = (history["Close"].tail(252) / rolling_max - 1.0)
    max_dd_252 = _finite(dd.min()) if not dd.empty else None
    ann_vol_20 = _finite(history["Close"].pct_change().tail(20).std() * math.sqrt(252)) if len(history) >= 21 else None

    # Risk score (0=low risk, 100=high risk) — explicitly NOT a return probability!
    risk_score = round(min(100.0, ((ann_vol_20 or 0.30) * 100.0)), 2)
    direction = "bearish" if (ann_vol_20 is not None and ann_vol_20 >= 0.60) else "neutral"
    missing = tuple(k for k, v in (("ATR14", atr14), ("ann_vol_20", ann_vol_20)) if v is None)
    ev = [
        EvidenceItem("ATR14_pct", atr_pct, "ratio", snap.snapshot_id, snap.source, snap.as_of, algo_ver, "confirmed" if atr_pct is not None else "unavailable"),
        EvidenceItem("annualized_vol_20d", ann_vol_20, "ratio", snap.snapshot_id, snap.source, snap.as_of, algo_ver, "confirmed" if ann_vol_20 is not None else "unavailable"),
        EvidenceItem("max_drawdown_252d", max_dd_252, "ratio", snap.snapshot_id, snap.source, snap.as_of, algo_ver, "confirmed" if max_dd_252 is not None else "unavailable"),
        EvidenceItem("stop_distance_pct", round(stop_dist, 4), "ratio", snap.snapshot_id, snap.source, snap.as_of, algo_ver, "confirmed"),
        EvidenceItem("risk_budget_single_cap", suggested_cap, "position_weight", snap.snapshot_id, snap.source, snap.as_of, algo_ver, "confirmed", "遵循既有 SQM 纪律上限（1% 单笔风险 / 10% 单股上限），非自动下单"),
    ]
    prov = _provenance_for(snaps)
    return AnalysisResult(
        domain="risk_control",
        instrument_id=bundle.instrument_id,
        symbol=bundle.symbol,
        signal_time=snap.as_of,
        snapshot_ids=(snap.snapshot_id,),
        algorithm_id=algo_id,
        algorithm_version=algo_ver,
        parameters_hash=compute_parameters_hash(params),
        status="observation",
        direction=direction,
        score=risk_score,
        probability=None,
        confidence=None,
        evidence=tuple(ev),
        valid_until=snap.as_of,
        invalidation="止损位破位或 20 日年化波动翻倍时需重估单股风险预算",
        coverage=(2 - len(missing)) / 2.0,
        missing_fields=missing,
        data_quality_status=prov["quality_status"],
        provenance=prov,
        signal_style="risk",
        vote_weight=0.0,
    )


DOMAIN_RUNNERS: dict[str, Callable[[SnapshotBundle], AnalysisResult]] = {
    "market_regime": run_market_regime,
    "trend": run_trend,
    "bottom": run_bottom,
    "top": run_top,
    "breakout_growth": run_breakout_growth,
    "capital_flow": run_capital_flow,
    "options": run_options,
    "sentiment": run_sentiment,
    "valuation": run_valuation,
    "risk_control": run_risk_control,
}


def run_all_domains(bundle: SnapshotBundle, *, domains: tuple[str, ...] = DOMAIN_IDS) -> dict[str, AnalysisResult]:
    """Run all 10 (or selected) professional V3 analysis domains over one immutable SnapshotBundle."""
    results: dict[str, AnalysisResult] = {}
    for domain_id in domains:
        if domain_id not in DOMAIN_RUNNERS:
            raise ValueError(f"unknown domain: {domain_id!r}")
        results[domain_id] = DOMAIN_RUNNERS[domain_id](bundle)
    return results
