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
    row = dataset.frame.iloc[-1]
    fields = ("主动净流入", "大单净买", "特大单净买", "成交额", "场外占比")
    return {"status": dataset.status, "source": dataset.source, "as_of": dataset.as_of, "detail": dataset.detail,
            "values": {name: _number(row.get(name)) for name in fields if name in row}}


def _sentiment_row(dataset: Dataset) -> dict[str, Any]:
    if dataset.frame is None:
        return {"status": dataset.status, "source": dataset.source, "as_of": dataset.as_of, "detail": dataset.detail}
    row = dataset.frame.iloc[-1]
    return {"status": dataset.status, "source": dataset.source, "as_of": dataset.as_of,
            "score": _number(row.get("分数")), "label": str(row.get("档位", "未知")),
            "five_sessions_ago": _number(row.get("5日前")),
            "detail": dataset.detail}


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

    def analyze(self, raw_symbol: str) -> dict[str, Any]:
        ticker = normalize_symbol(raw_symbol)
        routed = self.market_data_request("history", ticker)
        if routed.get("provider") == "schwab":
            return {"ticker": ticker, "result_status": "provider_snapshot",
                    "source": routed["source"], "as_of": routed["as_of"],
                    "data_quality": routed["quality"], "provider_data": routed.get("data"),
                    "message": "Schwab provider snapshot; full SQRC indicators require normalized history adapter."}
        data = self.reader.history(ticker)
        if data.frame is None:
            return {"ticker": ticker, "result_status": data.status, "message": data.detail,
                    "source": data.source, "as_of": data.as_of}
        if data.status in {"future", "invalid", "calendar_unavailable"}:
            return {"ticker": ticker, "result_status": data.status, "message": data.detail,
                    "source": data.source, "as_of": data.as_of}
        history = data.frame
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
        sentiment = _sentiment_row(self.reader.sentiment(ticker))
        return {"ticker": ticker, "result_status": "snapshot", "as_of": data.as_of,
                "session": "daily_snapshot", "feed": "Alpaca-derived repository snapshot",
                "data_source": data.source, "freshness": "historical snapshot; not live",
                "data_quality": data.status, "data_quality_detail": data.detail,
                "close": _number(latest["Close"]),
                "change_pct": _number(latest["Close"] / history["Close"].iloc[-2] - 1) if len(history) > 1 else None,
                "indicators": tech,
                "flow": flow, "sentiment": sentiment, "elliott": wave, "turtle": turtle,
                "methods": methods, "signal_type": {"mean_reversion": "观察；未经此处独立回测",
                                                       "trend_following": "观察；未经此处独立回测"},
                "validated_status": "观察", "formal_weight": 0,
                "warning": "分析卡为研究观察，不是买卖指令；模型权重、胜率和真实持仓不由本机器人推断。"}


def render_text(card: dict[str, Any]) -> str:
    if card.get("result_status") != "snapshot":
        return f"{card.get('ticker', '?')}：{card.get('message', '数据不可用')}（{card.get('result_status', 'unknown')}）"
    i = card["indicators"]
    fmt = lambda x: "数据不足" if x is None else f"{x:.2f}"
    lines = [f"📊 {card['ticker']} 行情卡 · 截至 {card['as_of']}（仓库日线快照，不是实时）",
             f"数据质量：{card.get('data_quality', '未知')}；{card.get('data_quality_detail', '')}",
             f"收盘 {card['close']:.2f} | SMA20/60/200 {fmt(i['SMA20'])}/{fmt(i['SMA60'])}/{fmt(i['SMA200'])}",
             f"RSI14 {fmt(i['RSI14'])} | MACD {fmt(i['MACD'])} | ADX14 {fmt(i['ADX14'])} | ATR14 {fmt(i['ATR14'])} | RVOL20 {fmt(i['RVOL20'])} | OBV斜率20 {fmt(i['OBV_SLOPE20'])}",
             f"支撑 {fmt(i['support'])} | 阻力 {fmt(i['resistance'])}",
             f"资金快照：{card['flow']['status']}，截至 {card['flow']['as_of'] or '未知'}；"
             f"主动净流入 {_flow_value(card['flow'], '主动净流入')}，大单净买 {_flow_value(card['flow'], '大单净买')}；"
             f"恐惧贪婪：{card['sentiment'].get('score') if card['sentiment'].get('score') is not None else '数据不足'} "
             f"({card['sentiment'].get('label', '未知')})，截至 {card['sentiment']['as_of'] or '未知'}",
             f"波浪：{card['elliott'].get('label') or card['elliott'].get('status')}（{card['elliott'].get('direction') or '方向不足'}，暂定={card['elliott'].get('provisional', True)}）",
             f"海龟 S1：{card['turtle'].get('S1', {}).get('event') or '无新事件'}；S2：{card['turtle'].get('S2', {}).get('event') or '无新事件'}",
             "观察 0 票；不构成交易指令。"]
    return "\n".join(lines)


def _flow_value(flow: dict[str, Any], key: str) -> str:
    value = flow.get("values", {}).get(key)
    return "数据不足" if value is None else f"{value:,.0f}"

