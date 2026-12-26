"""Deterministic read-only analysis over existing SQRC modules."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from .data import Dataset, RepositoryReader, normalize_symbol


def _number(value: Any) -> float | None:
    try:
        x = float(value)
        return round(x, 6) if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def _last(frame: pd.DataFrame, column: str) -> float | None:
    return _number(frame[column].iloc[-1]) if column in frame and len(frame) else None


def indicators(history: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Reuse tech_report.indicators; add the bot's requested SMA60 and RVOL."""
    from scripts.tech_report import indicators as existing_indicators
    from scripts.tech_report import swing_levels

    d = existing_indicators(history.copy())
    d["SMA60"] = d["Close"].rolling(60, min_periods=60).mean()
    d["RVOL20"] = d["Volume"] / d["VOL20"].shift(1).replace(0, np.nan)
    resistance, support = swing_levels(d, window=5, lookback=120)
    spot = float(d["Close"].iloc[-1])
    levels = {
        "support": _number(support.loc[support < spot].max()) if (support < spot).any() else None,
        "resistance": _number(resistance.loc[resistance > spot].min()) if (resistance > spot).any() else None,
    }
    last = d.iloc[-1]
    values = {key: _number(last.get(key)) for key in
              ("SMA20", "SMA60", "SMA200", "RSI14", "MACD", "MACD_signal", "ADX14", "ATR14", "RVOL20", "OBV", "OBV_SLOPE20")}
    values.update(levels)
    values["coverage"] = {"SMA20": int(d["Close"].notna().sum()) >= 20,
                           "SMA60": int(d["Close"].notna().sum()) >= 60,
                           "SMA200": int(d["Close"].notna().sum()) >= 200,
                           "RVOL20": int(d["Volume"].notna().sum()) >= 21}
    return d, values


def _flow_row(dataset: Dataset) -> dict[str, Any]:
    if dataset.frame is None:
        return {"status": dataset.status, "source": dataset.source, "as_of": dataset.as_of, "detail": dataset.detail}
    frame = dataset.frame
    row = frame.iloc[-1]
    fields = ("主动净流入", "大单净买", "特大单净买", "成交额", "场外占比", "场外大宗", "拆单净买")
    values = {name: _number(row.get(name)) for name in fields if name in row}
    windows: dict[str, dict[str, float | None]] = {}
    agg_fields = ("主动净流入", "大单净买", "特大单净买", "场外大宗", "成交额")
    for days in (1, 5, 20):
        if len(frame) >= days:
            tail = frame.tail(days)
            windows[f"{days}d"] = {
                name: _number(pd.to_numeric(tail[name], errors="coerce").sum(min_count=1))
                for name in agg_fields if name in tail.columns
            }
    streak = 0
    if "大单净买" in frame.columns and len(frame):
        series = pd.to_numeric(frame["大单净买"], errors="coerce").dropna()
        if not series.empty:
            last_val = float(series.iloc[-1])
            if last_val != 0:
                sign = 1 if last_val > 0 else -1
                for val in reversed(series.tolist()):
                    if (val > 0 and sign > 0) or (val < 0 and sign < 0):
                        streak += sign
                    else:
                        break
    return {
        "status": dataset.status,
        "source": dataset.source,
        "as_of": dataset.as_of,
        "detail": dataset.detail,
        "values": values,
        "windows": windows,
        "sample_sessions": int(len(frame)),
        "large_order_streak": streak,
    }


def _sentiment_row(dataset: Dataset, market_dataset: Dataset | None = None) -> dict[str, Any]:
    result: dict[str, Any]
    if dataset.frame is None:
        result = {"status": dataset.status, "source": dataset.source, "as_of": dataset.as_of, "detail": dataset.detail}
    else:
        row = dataset.frame.iloc[-1]
        drivers = str(row.get("驱动") or "").strip()
        result = {
            "status": dataset.status,
            "source": dataset.source,
            "as_of": dataset.as_of,
            "score": _number(row.get("分数")),
            "label": str(row.get("档位", "未知")),
            "v2_score": _number(row.get("v2对照")),
            "five_sessions_ago": _number(row.get("5日前")),
            "ret_20d": _number(row.get("20日涨跌")),
            "drivers": drivers if drivers and drivers.lower() != "nan" else "",
            "detail": dataset.detail,
        }
    if market_dataset is not None and market_dataset.frame is not None and not market_dataset.frame.empty:
        mrow = market_dataset.frame.iloc[-1]
        result["market_aaii"] = {
            "source": market_dataset.source,
            "as_of": market_dataset.as_of,
            "bullish": _number(mrow.get("bullish")),
            "neutral": _number(mrow.get("neutral")),
            "bearish": _number(mrow.get("bearish")),
        }
    return result


def _valuation_row(dataset: Dataset) -> dict[str, Any]:
    if dataset.frame is None or dataset.frame.empty:
        return {"status": dataset.status, "source": dataset.source, "as_of": dataset.as_of, "detail": dataset.detail}
    row = dataset.frame.iloc[-1]
    return {
        "status": dataset.status,
        "source": dataset.source,
        "as_of": dataset.as_of,
        "filing_date": str(row.get("filing_date") or "") or None,
        "cashflow_status": str(row.get("cashflow_status") or "未知"),
        "operating_cashflow": _number(row.get("operating_cashflow")),
        "net_income": _number(row.get("net_income")),
        "f_score": _number(row.get("f_score")),
        "f_items": _number(row.get("f_items")),
        "value_rank": _number(row.get("value_rank")),
        "profitability_rank": _number(row.get("profitability_rank")),
        "accrual_rank": _number(row.get("accrual_rank")),
        "in_value_top20": bool(row.get("in_value_top20")) if pd.notna(row.get("in_value_top20")) else None,
        "detail": dataset.detail,
    }


def _options_unusual_row(dataset: Dataset) -> dict[str, Any]:
    if dataset.frame is None or dataset.frame.empty:
        return {
            "status": dataset.status,
            "source": dataset.source,
            "as_of": dataset.as_of,
            "count": 0,
            "total_notional_m": 0.0,
            "top_contracts": [],
            "detail": dataset.detail,
        }
    frame = dataset.frame.copy()
    notional_col = "成交额(百万$)"
    if notional_col in frame.columns:
        frame["_notional"] = pd.to_numeric(frame[notional_col], errors="coerce").fillna(0.0)
        frame = frame.sort_values("_notional", ascending=False)
    else:
        frame["_notional"] = 0.0
    contracts = []
    for _, r in frame.head(5).iterrows():
        contracts.append({
            "direction": str(r.get("方向") or "未知"),
            "strike": _number(r.get("行权价")),
            "expiry": str(r.get("到期") or "未知"),
            "dte": _number(r.get("到期天数")),
            "otm_pct": _number(r.get("虚值%")),
            "vol_oi": _number(r.get("量/仓")),
            "notional_m": _number(r.get(notional_col)),
        })
    return {
        "status": dataset.status,
        "source": dataset.source,
        "as_of": dataset.as_of,
        "count": int(len(frame)),
        "total_notional_m": _number(frame["_notional"].sum()),
        "top_contracts": contracts,
        "detail": dataset.detail,
    }


def compute_snapshot_hash(card: dict[str, Any]) -> str:
    """Deterministic content fingerprint over immutable snapshot identity and 4D values.

    Changes whenever close, freshness/data_quality, indicators, flow, sentiment, valuation,
    or options_unusual change — even if (ticker, as_of, data_source) stay identical.
    """
    import hashlib
    import json

    elliott = card.get("elliott") if isinstance(card.get("elliott"), dict) else {}
    elliott_clean = {k: v for k, v in elliott.items() if k != "pivots"}
    payload = {
        "ticker": str(card.get("ticker", "")).upper(),
        "result_status": card.get("result_status"),
        "as_of": card.get("as_of"),
        "data_source": card.get("data_source"),
        "data_quality": card.get("data_quality"),
        "close": card.get("close"),
        "change_pct": card.get("change_pct"),
        "indicators": card.get("indicators"),
        "flow": card.get("flow"),
        "sentiment": card.get("sentiment"),
        "valuation": card.get("valuation"),
        "options_unusual": card.get("options_unusual"),
        "elliott": elliott_clean,
        "turtle": card.get("turtle"),
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class AnalysisService:
    def __init__(self, reader: RepositoryReader | None = None, *, market_data_provider=None, prefer_schwab: bool = False):
        self.reader = reader or RepositoryReader()
        self.market_data_provider = market_data_provider
        self.prefer_schwab = bool(prefer_schwab)

    def market_data_status(self) -> dict[str, Any]:
        """Expose safe provider selection; existing repository/Alpaca-Yahoo path stays default."""
        from .provider_router import select_market_data_provider
        return select_market_data_provider(schwab=self.market_data_provider,
                                           fallback=type("ExistingProvider", (), {"name": "repository_alpaca_yahoo"})(),
                                           prefer_schwab=self.prefer_schwab)

    def market_data_request(self, kind: str, symbol: str, **params) -> dict[str, Any]:
        """Route quote/history/options through Schwab only after explicit verified opt-in."""
        ticker = normalize_symbol(symbol)
        if kind not in {"quote", "history", "option_chain"}:
            raise ValueError("unsupported_market_data_kind")
        route = self.market_data_status()
        if route.get("provider") == "schwab":
            method = {"quote": self.market_data_provider.quote,
                      "history": self.market_data_provider.history,
                      "option_chain": self.market_data_provider.option_chain}[kind]
            result = method(ticker, **params)
            return {"ticker": ticker, "kind": kind, "provider": "schwab",
                    "source": result.get("source", "schwab"), "as_of": result.get("as_of"),
                    "quality": result.get("quality", "unverified_provider_snapshot"),
                    "result_status": result.get("status", "provider_error"),
                    "data": result.get("data"), "license_verified": bool(result.get("license_verified"))}
        if kind == "history":
            data = self.reader.history(ticker)
            return {"ticker": ticker, "kind": kind, "provider": "existing_fallback",
                    "source": data.source, "as_of": data.as_of, "quality": data.status,
                    "result_status": data.status, "frame": data.frame, "message": data.detail}
        return {"ticker": ticker, "kind": kind, "provider": "existing_fallback",
                "source": "repository_snapshot", "as_of": None, "quality": "not_available",
                "result_status": "not_available", "data": None}

    def analyze_with_history(self, raw_symbol: str) -> tuple[dict[str, Any], pd.DataFrame | None]:
        ticker = normalize_symbol(raw_symbol)
        routed = self.market_data_request("history", ticker)
        if routed.get("provider") == "schwab":
            return {"ticker": ticker, "result_status": "provider_snapshot",
                    "source": routed["source"], "as_of": routed["as_of"],
                    "data_quality": routed["quality"], "provider_data": routed.get("data"),
                    "message": "Schwab provider snapshot; full SQRC indicators require normalized history adapter."}
        data = self.reader.history(ticker)
        if data.frame is None:
            card = {"ticker": ticker, "result_status": data.status, "message": data.detail,
                    "source": data.source, "as_of": data.as_of}
            card["snapshot_hash"] = compute_snapshot_hash(card)
            return card, None
        if data.status in {"future", "invalid", "calendar_unavailable"}:
            card = {"ticker": ticker, "result_status": data.status, "message": data.detail,
                    "source": data.source, "as_of": data.as_of}
            card["snapshot_hash"] = compute_snapshot_hash(card)
            return card, None
        history = data.frame.copy()
        enriched, tech = indicators(history)
        latest = history.iloc[-1]
        wave: dict[str, Any] = {"status": "unavailable"}
        turtle: dict[str, Any] = {}
        methods: dict[str, str] = {}
        try:
            from quant_lab.elliott import label_series, zigzag
            labels = label_series(history, every=1)
            if not labels.empty:
                w = labels.iloc[-1]
                wave = {"status": "available" if str(w.get("label", "")) else "insufficient_history",
                        "label": str(w.get("label", "")), "direction": str(w.get("dir", "")),
                        "wave": str(w.get("wave", "")), "provisional": bool(w.get("provisional", True)),
                        "weak": bool(w.get("weak", False)), "model": "quant_lab.elliott.label_series"}
            pivots = zigzag(history)
            wave["pivots"] = pivots
        except (ValueError, KeyError, IndexError) as exc:
            wave = {"status": "error", "detail": type(exc).__name__}
            pivots = pd.DataFrame(columns=["pos", "price", "kind", "confirm"])
        try:
            from quant_lab.turtle import replay
            for system in ("S1", "S2"):
                state = replay(history, system=system)
                turtle[system] = {key: state.get(key) for key in ("date", "close", "N", "entry_high", "exit_low", "event", "units", "stop", "avg")}
                turtle[system]["model"] = "quant_lab.turtle.replay"
        except (ValueError, KeyError, IndexError) as exc:
            turtle = {"status": "error", "detail": type(exc).__name__}
        try:
            from scripts import resonance_board as rb
            wyckoff = rb.wyckoff(history) or "历史不足或未识别到规则事件"
            stage = rb.stage(history) or "历史不足以分阶段"
            vcp = rb.vcp(history) or "未识别到 VCP 条件"
            methods = {
                "Murphy": "趋势与支撑阻力观察：" + ("价格在 SMA20 上方" if tech["SMA20"] and latest["Close"] > tech["SMA20"] else "趋势位置待确认"),
                "Wyckoff": str(wyckoff),
                "Weinstein": str(stage),
                "Minervini": str(vcp),
                "O'Neil": "相对 SPY 强弱和成交量突破需独立显示；RS 百分位未计算，不虚构排名。",
            }
        except (ValueError, KeyError, IndexError, ImportError) as exc:
            methods = {name: f"模块不可用（{type(exc).__name__}）" for name in ("Murphy", "Wyckoff", "Weinstein", "Minervini", "O'Neil")}
        flow = _flow_row(self.reader.flow(ticker))
        market_sent = self.reader.market_sentiment() if hasattr(self.reader, "market_sentiment") else None
        sentiment = _sentiment_row(self.reader.sentiment(ticker), market_sent)
        valuation = _valuation_row(self.reader.valuation(ticker)) if hasattr(self.reader, "valuation") else {"status": "missing"}
        options_unusual = _options_unusual_row(self.reader.options_unusual(ticker)) if hasattr(self.reader, "options_unusual") else {"status": "missing", "count": 0, "top_contracts": []}
        card = {"ticker": ticker, "result_status": "snapshot", "as_of": data.as_of,
                "session": "daily_snapshot", "feed": "Alpaca-derived repository snapshot",
                "data_source": data.source, "freshness": "historical snapshot; not live",
                "data_quality": data.status, "data_quality_detail": data.detail,
                "close": _number(latest["Close"]),
                "change_pct": _number(latest["Close"] / history["Close"].iloc[-2] - 1) if len(history) > 1 else None,
                "indicators": tech,
                "flow": flow, "sentiment": sentiment, "valuation": valuation,
                "options_unusual": options_unusual,
                "elliott": wave, "turtle": turtle,
                "methods": methods, "signal_type": {"mean_reversion": "观察；未经此处独立回测",
                                                       "trend_following": "观察；未经此处独立回测"},
                "validated_status": "观察", "formal_weight": 0,
                "warning": "分析卡为研究观察，不是买卖指令；模型权重、胜率和真实持仓不由本机器人推断。"}
        card["snapshot_hash"] = compute_snapshot_hash(card)
        return card, history

    def analyze(self, raw_symbol: str) -> dict[str, Any]:
        card, _ = self.analyze_with_history(raw_symbol)
        return card


def render_text(card: dict[str, Any]) -> str:
    """Render partial snapshots without assuming optional fields are present."""
    if card.get("result_status") != "snapshot":
        return f"{card.get('ticker', '?')}：{card.get('message', '数据不可用')}（{card.get('result_status', 'unknown')}）"
    indicators = card.get("indicators") if isinstance(card.get("indicators"), dict) else {}

    def fmt(value):
        try:
            return "数据不足" if value is None else f"{float(value):.2f}"
        except (TypeError, ValueError):
            return "数据不足"

    close = fmt(card.get("close"))
    flow = card.get("flow") if isinstance(card.get("flow"), dict) else {}
    sentiment = card.get("sentiment") if isinstance(card.get("sentiment"), dict) else {}
    valuation = card.get("valuation") if isinstance(card.get("valuation"), dict) else {}
    options_u = card.get("options_unusual") if isinstance(card.get("options_unusual"), dict) else {}
    elliott = card.get("elliott") if isinstance(card.get("elliott"), dict) else {}
    turtle = card.get("turtle") if isinstance(card.get("turtle"), dict) else {}
    val_summary = (
        f"状态 {valuation.get('cashflow_status', '未知')} | F分数 {fmt(valuation.get('f_score'))}/{fmt(valuation.get('f_items'))} | 申报日 {valuation.get('filing_date') or valuation.get('as_of') or '未知'}"
        if valuation.get("status") == "snapshot" else "数据不足"
    )
    opt_summary = (
        f"{options_u.get('count', 0)} 笔（合计 {fmt(options_u.get('total_notional_m'))}M$，截至 {options_u.get('as_of') or '未知'}）"
        if options_u.get("count") else "无当日异动记录"
    )
    lines = [f"📊 {card.get('ticker', '?')} 行情卡 · 截至 {card.get('as_of') or '未知'}（仓库日线快照，不是实时）",
             f"数据质量：{card.get('data_quality', '未知')}；{card.get('data_quality_detail', '')}",
             f"收盘 {close} | SMA20/60/200 {fmt(indicators.get('SMA20'))}/{fmt(indicators.get('SMA60'))}/{fmt(indicators.get('SMA200'))}",
             f"RSI14 {fmt(indicators.get('RSI14'))} | MACD {fmt(indicators.get('MACD'))} | ADX14 {fmt(indicators.get('ADX14'))} | ATR14 {fmt(indicators.get('ATR14'))} | RVOL20 {fmt(indicators.get('RVOL20'))} | OBV斜率20 {fmt(indicators.get('OBV_SLOPE20'))}",
             f"支撑 {fmt(indicators.get('support'))} | 阻力 {fmt(indicators.get('resistance'))}",
             f"资金快照：{flow.get('status', '未知')}，截至 {flow.get('as_of') or '未知'}；"
             f"主动净流入 {_flow_value(flow, '主动净流入')}，大单净买 {_flow_value(flow, '大单净买')}；"
             f"恐惧贪婪：{sentiment.get('score') if sentiment.get('score') is not None else '数据不足'} "
             f"({sentiment.get('label', '未知')})，截至 {sentiment.get('as_of') or '未知'}",
             f"估值质量：{val_summary}；期权异动：{opt_summary}",
             f"波浪：{elliott.get('label') or elliott.get('status') or '数据不足'}（{elliott.get('direction') or '方向不足'}，暂定={elliott.get('provisional', True)}）",
             f"海龟 S1：{(turtle.get('S1') or {}).get('event') or '无新事件'}；S2：{(turtle.get('S2') or {}).get('event') or '无新事件'}",
             "观察 0 票；不构成交易指令。"]
    return "\n".join(lines)


def _flow_value(flow: dict[str, Any], key: str) -> str:
    value = flow.get("values", {}).get(key)
    return "数据不足" if value is None else f"{value:,.0f}"


