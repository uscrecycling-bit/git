"""Provisional, deduplicated alerts over explicit repository levels and Turtle rules."""
from __future__ import annotations

from pathlib import Path
import threading

import pandas as pd

from .analysis import AnalysisService
from .stream import FlowAccumulator


class AlertEngine:
    def __init__(self, service: AnalysisService, root: Path, tickers: list[str]):
        self.service = service
        self.root = Path(root)
        self.tickers = {t.upper().replace(".", "-") for t in tickers}
        self.flows = {t: FlowAccumulator() for t in self.tickers}
        self._last_close: dict[str, float] = {}
        self._sent: set[str] = set()
        self._lock = threading.Lock()

    def on_event(self, event: dict) -> list[dict]:
        ticker = str(event.get("S", "")).upper().replace(".", "-")
        if ticker not in self.tickers:
            return []
        if event.get("T") == "t":
            self.flows[ticker].add(event)
            return []
        if event.get("T") != "b":
            return []
        try:
            price = float(event["c"])
            stamp = str(event["t"])
        except (KeyError, TypeError, ValueError):
            return []
        card = self.service.analyze(ticker)
        if card.get("result_status") != "snapshot":
            return []
        previous = self._last_close.get(ticker)
        self._last_close[ticker] = price
        alerts = []
        levels = {"支撑观察": card["indicators"].get("support"),
                  "阻力观察": card["indicators"].get("resistance")}
        systems = card.get("turtle", {})
        for system in ("S1", "S2"):
            state = systems.get(system, {})
            levels[f"{system}突破观察"] = state.get("entry_high")
            levels[f"{system}退出线观察"] = state.get("exit_low")
            levels[f"{system}止损观察"] = state.get("stop")
        for label, level in levels.items():
            if level is None:
                continue
            try:
                level = float(level)
            except (TypeError, ValueError):
                continue
            crossed = previous is not None and ((previous < level <= price) or (previous > level >= price))
            if crossed:
                key = f"{ticker}|{label}|{stamp[:10]}|{level:.6f}"
                with self._lock:
                    if key in self._sent:
                        continue
                    self._sent.add(key)
                alerts.append({"ticker": ticker, "event": label, "price": price, "level": level,
                               "timestamp": stamp, "feed": "Alpaca WebSocket", "status": "盘中暂定观察",
                               "flow": self.flows[ticker].snapshot()})
        return alerts


def render_alert(alert: dict) -> str:
    return (f"🔔 {alert['ticker']} {alert['event']}（盘中暂定观察，非买卖指令）\n"
            f"价格 {alert['price']:.4f} / 参考位 {alert['level']:.4f}\n"
            f"来源 {alert['feed']} · 时间 {alert['timestamp']}\n"
            f"盘中主动净额估算 {alert['flow']['active_tick_net']:.0f}；大单净额估算 {alert['flow']['large_order_net']:.0f}；"
            f"截至 {alert['flow']['last_event_at'] or '暂无'}。方向为 tick-rule 估算，尚未验证。")

