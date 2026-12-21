"""Fail-closed, directional observation alerts with persistent deduplication."""
from __future__ import annotations

import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
import threading
from zoneinfo import ZoneInfo

from .analysis import AnalysisService
from .stream import FlowAccumulator, parse_time

ET = ZoneInfo("America/New_York")


class AlertEngine:
    MAX_EVENT_AGE_SECONDS = 120

    def __init__(self, service: AnalysisService, root: Path, tickers: list[str], feed: str = "unknown"):
        self.service = service
        self.root = Path(root)
        self.tickers = {t.upper().replace(".", "-") for t in tickers}
        self.flows = {t: FlowAccumulator() for t in self.tickers}
        self.feed = feed
        self.state_path = self.root / ".sqrc_bot_runtime" / "alert_state.json"
        self._last_close: dict[str, float] = {}
        self._last_event_at: dict[str, datetime] = {}
        self._sent = self._load_sent()
        self._lock = threading.RLock()

    def _load_sent(self) -> set[str]:
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
            return set(map(str, data.get("sent", [])))
        except (OSError, ValueError, TypeError):
            return set()

    def _persist(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.state_path.with_suffix(".tmp")
        temp.write_text(json.dumps({"sent": sorted(self._sent)[-5000:]}, ensure_ascii=False), encoding="utf-8")
        os.replace(temp, self.state_path)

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
        except (KeyError, TypeError, ValueError):
            return []
        if not math.isfinite(price) or price <= 0:
            return []
        stamp = str(event.get("t", ""))
        event_time = parse_time(stamp)
        if event.get("_backfill"):
            if event_time is not None:
                with self._lock:
                    previous_time = self._last_event_at.get(ticker)
                    if previous_time is None or event_time > previous_time:
                        self._last_event_at[ticker] = event_time
                        self._last_close[ticker] = price
            return []
        received = parse_time(event.get("_received_at", ""))
        if event_time is None or received is None:
            return []
        age = max(0.0, (received - event_time).total_seconds())
        if (received - event_time).total_seconds() < -5:
            return []
        feed = str(event.get("_feed", self.feed))
        if (feed == "delayed_sip" or age > self.MAX_EVENT_AGE_SECONDS
                or not bool(event.get("_gap_clear", False))):
            return []
        with self._lock:
            previous_time = self._last_event_at.get(ticker)
            if previous_time and event_time <= previous_time:
                return []
            self._last_event_at[ticker] = event_time
            previous = self._last_close.get(ticker)
            self._last_close[ticker] = price
        if previous is None:
            return []
        card = self.service.analyze(ticker)
        if card.get("result_status") != "snapshot" or card.get("data_quality") != "fresh":
            return []
        levels = card.get("indicators", {})
        systems = card.get("turtle", {})
        crossings: list[tuple[str, float]] = []
        support = levels.get("support")
        resistance = levels.get("resistance")
        for label, value in (("支撑收复", support), ("支撑下破", support),
                             ("阻力上破", resistance), ("阻力回落", resistance)):
            try:
                level = float(value)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(level):
                continue
            if label == "支撑收复" and previous < level <= price:
                crossings.append((label, level))
            elif label == "支撑下破" and previous > level >= price:
                crossings.append((label, level))
            elif label == "阻力上破" and previous < level <= price:
                crossings.append((label, level))
            elif label == "阻力回落" and previous > level >= price:
                crossings.append((label, level))
        for system in ("S1", "S2"):
            state = systems.get(system, {})
            units = int(state.get("units") or 0)
            entry = state.get("entry_high")
            exit_line = state.get("exit_low")
            stop = state.get("stop")
            try:
                if units == 0 and entry is not None and math.isfinite(float(entry)) and previous < float(entry) <= price:
                    crossings.append((f"{system}模型入场线突破观察", float(entry)))
                if units > 0:
                    for label, value in ((f"{system}退出线观察", exit_line), (f"{system}止损观察", stop)):
                        if value is not None and math.isfinite(float(value)) and previous > float(value) >= price:
                            crossings.append((label, float(value)))
            except (TypeError, ValueError):
                continue
        output = []
        session = event_time.astimezone(ET).date().isoformat()
        for label, level in crossings:
            key = f"{ticker}|{label}|{session}|{level:.6f}"
            with self._lock:
                if key in self._sent:
                    continue
                self._sent.add(key)
                self._persist()
            output.append({"ticker": ticker, "event": label, "price": price, "level": level,
                           "timestamp": stamp, "received_at": event.get("_received_at"), "latency_seconds": age,
                           "feed": feed, "status": "盘中暂定观察", "flow": self.flows[ticker].snapshot()})
        return output


def render_alert(alert: dict) -> str:
    turnover = alert["flow"].get("turnover")
    flow_text = "数据不足" if turnover is None else f"{turnover:.0f}"
    return (f"🔔 {alert['ticker']} {alert['event']}（盘中暂定观察，非买卖指令）\n"
            f"价格 {alert['price']:.4f} / 参考位 {alert['level']:.4f}\n"
            f"实际 feed {alert['feed']} · 事件时间 {alert['timestamp']} · 接收时间 {alert['received_at']} · 延迟 {alert['latency_seconds']:.1f}s\n"
            f"盘中 tick-rule 估算成交额 {flow_text}；方向不代表机构净买卖，尚未验证。")

