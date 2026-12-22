"""P2 fail-closed stock block-order, option block-order, and anomaly alert detector.

Design guarantees:
- Live alerts (`is_realtime=True`) fire ONLY for verified, entitled, non-delayed, non-future,
  fresh stream events during regular sessions (or explicitly tagged extended sessions).
- Historical repository scans (`scan_eod_block_anomalies`) read real committed data from
  `data/flow/`, `data/options_unusual/`, and `data/kline/` and ALWAYS report
  `is_realtime=False` so EOD snapshots are never mistaken for live tape.
- Never fabricates stock block orders, institutional identities, or option sweeps.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import math
from typing import Any

from .data import RepositoryReader, is_regular_session, normalize_symbol

VERIFIED_REALTIME_FEEDS = frozenset({"sip", "iex", "schwab_live", "opra_live"})
NON_REALTIME_FEEDS = frozenset({"delayed_sip", "historical_snapshot", "simulated", "unknown", ""})


def _parse_iso_utc(raw: Any) -> datetime | None:
    if not raw or not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return None
    return dt.astimezone(timezone.utc)


def _finite_pos(value: Any) -> float | None:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) and num > 0 else None


def _finite_num(value: Any) -> float | None:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


@dataclass
class BlockAlertConfig:
    min_stock_block_notional: float = 250_000.0
    min_option_block_notional: float = 100_000.0
    min_option_vol_oi: float = 3.0
    min_bar_rvol: float = 2.5
    min_bar_move_pct: float = 0.03
    max_event_age_seconds: float = 120.0
    max_future_skew_seconds: float = 5.0
    allow_extended_hours: bool = False


@dataclass
class BlockOrderAnomalyDetector:
    """Fail-closed live detector for stock blocks, option blocks, and bar anomalies."""

    config: BlockAlertConfig = field(default_factory=BlockAlertConfig)
    _seen_keys: set[str] = field(default_factory=set)
    _suppressed: list[dict[str, Any]] = field(default_factory=list)

    @property
    def suppressed_events(self) -> list[dict[str, Any]]:
        return list(self._suppressed)

    def _suppress(self, ticker: str, event_type: str, reason: str) -> list[dict[str, Any]]:
        self._suppressed.append({"ticker": ticker, "event_type": event_type, "reason": reason})
        if len(self._suppressed) > 500:
            del self._suppressed[:-500]
        return []

    def _gate_live_event(self, event: dict[str, Any], ticker: str, event_type: str) -> tuple[bool, datetime | None, str]:
        if event.get("_backfill"):
            return False, None, "backfill_event"
        feed = str(event.get("_feed") or "").strip().lower()
        if feed in NON_REALTIME_FEEDS or feed not in VERIFIED_REALTIME_FEEDS:
            return False, None, "feed_not_verified"
        if not bool(event.get("_feed_verified")):
            return False, None, "feed_not_verified"
        if not bool(event.get("_entitlement_verified")):
            return False, None, "entitlement_unverified"
        event_time = _parse_iso_utc(event.get("t"))
        received_at = _parse_iso_utc(event.get("_received_at"))
        if event_time is None or received_at is None:
            return False, None, "invalid_timestamp"
        lag = (received_at - event_time).total_seconds()
        if lag < -self.config.max_future_skew_seconds:
            return False, None, "future_timestamp"
        if lag > self.config.max_event_age_seconds:
            return False, None, "stale_event"
        if not self.config.allow_extended_hours and not is_regular_session(event_time):
            return False, None, "outside_regular_session"
        return True, event_time, feed

    def _dedup(self, key: str) -> bool:
        if key in self._seen_keys:
            return False
        self._seen_keys.add(key)
        if len(self._seen_keys) > 5000:
            self._seen_keys = set(sorted(self._seen_keys)[-2500:])
        return True

    def on_event(self, event: dict[str, Any]) -> list[dict[str, Any]]:
        raw_symbol = str(event.get("S") or event.get("underlying") or "").strip()
        try:
            ticker = normalize_symbol(raw_symbol)
        except ValueError:
            return []
        kind = str(event.get("T") or "")
        if kind not in {"t", "ot", "b"}:
            return []

        ok, event_time, feed = self._gate_live_event(event, ticker, kind)
        if not ok or event_time is None:
            return self._suppress(ticker, kind, feed)

        ts_iso = event_time.isoformat()
        if kind == "t":
            price = _finite_pos(event.get("p"))
            size = _finite_pos(event.get("s"))
            if price is None or size is None:
                return []
            notional = price * size
            if notional < self.config.min_stock_block_notional:
                return []
            bid = _finite_pos(event.get("bid"))
            ask = _finite_pos(event.get("ask"))
            if bid is not None and ask is not None and ask >= bid:
                side = "ask_side" if price >= ask else "bid_side" if price <= bid else "mid"
            else:
                side = "unknown"
            dedup_key = f"stock_block:{ticker}:{ts_iso}:{event.get('i', '')}:{price:.4f}:{int(size)}"
            if not self._dedup(dedup_key):
                return []
            return [{
                "alert_type": "stock_block_trade",
                "ticker": ticker,
                "is_realtime": True,
                "feed": feed,
                "event_time": ts_iso,
                "price": round(price, 4),
                "size": int(size),
                "notional_usd": round(notional, 2),
                "quote_side": side,
                "status": "observation_only",
                "warning": "仅实时大单成交观察，不推断具体机构身份，不构成交易指令。",
            }]

        if kind == "ot":
            price = _finite_pos(event.get("p"))
            contracts = _finite_pos(event.get("s"))
            if price is None or contracts is None:
                return []
            notional = price * contracts * 100.0
            oi = _finite_pos(event.get("oi"))
            vol_oi = (contracts / oi) if oi else None
            triggered = notional >= self.config.min_option_block_notional or (
                vol_oi is not None and vol_oi >= self.config.min_option_vol_oi and notional >= 25_000.0
            )
            if not triggered:
                return []
            contract_symbol = str(event.get("option_symbol") or event.get("contract") or "unknown")
            dedup_key = f"option_block:{ticker}:{contract_symbol}:{ts_iso}:{event.get('i', '')}:{int(contracts)}"
            if not self._dedup(dedup_key):
                return []
            return [{
                "alert_type": "option_block_trade",
                "ticker": ticker,
                "is_realtime": True,
                "feed": feed,
                "event_time": ts_iso,
                "option_symbol": contract_symbol,
                "right": str(event.get("right") or "unknown").upper(),
                "strike": _finite_pos(event.get("strike")),
                "expiry": str(event.get("expiry") or "unknown"),
                "price": round(price, 4),
                "contracts": int(contracts),
                "notional_usd": round(notional, 2),
                "vol_oi_ratio": round(vol_oi, 2) if vol_oi is not None else None,
                "status": "observation_only",
                "warning": "仅期权大单成交观察，无法判断对冲还是方向押注，不构成交易指令。",
            }]

        # kind == "b" (live bar anomaly)
        open_p = _finite_pos(event.get("o"))
        close_p = _finite_pos(event.get("c"))
        volume = _finite_pos(event.get("v"))
        avg_vol = _finite_pos(event.get("avg_volume"))
        if open_p is None or close_p is None:
            return []
        move_pct = (close_p - open_p) / open_p
        rvol = (volume / avg_vol) if (volume is not None and avg_vol is not None) else None
        reasons: list[str] = []
        if abs(move_pct) >= self.config.min_bar_move_pct:
            reasons.append(f"bar_move={move_pct:+.2%}")
        if rvol is not None and rvol >= self.config.min_bar_rvol:
            reasons.append(f"bar_rvol={rvol:.2f}x")
        if not reasons:
            return []
        dedup_key = f"bar_anomaly:{ticker}:{ts_iso}:{','.join(reasons)}"
        if not self._dedup(dedup_key):
            return []
        return [{
            "alert_type": "price_volume_anomaly",
            "ticker": ticker,
            "is_realtime": True,
            "feed": feed,
            "event_time": ts_iso,
            "open": round(open_p, 4),
            "close": round(close_p, 4),
            "move_pct": round(move_pct, 6),
            "rvol": round(rvol, 2) if rvol is not None else None,
            "reasons": reasons,
            "status": "observation_only",
            "warning": "仅价量异常观察，不构成交易指令。",
        }]


def scan_eod_block_anomalies(
    reader: RepositoryReader,
    raw_symbol: str,
    *,
    min_rvol: float = 2.0,
    min_daily_move_pct: float = 0.05,
    min_large_order_usd: float = 50_000_000.0,
) -> dict[str, Any]:
    """Scan real committed EOD stock flow, unusual options, and price/volume anomalies.

    Always sets `is_realtime=False` so repository EOD snapshots are never presented as live flow.
    """
    ticker = normalize_symbol(raw_symbol)
    anomalies: list[dict[str, Any]] = []
    sources: dict[str, Any] = {}

    hist = reader.history(ticker)
    sources["kline"] = {"source": hist.source, "as_of": hist.as_of, "status": hist.status}
    if hist.frame is not None and len(hist.frame) >= 2:
        df = hist.frame
        close_now = _finite_pos(df["Close"].iloc[-1])
        close_prev = _finite_pos(df["Close"].iloc[-2])
        if close_now and close_prev:
            ret = close_now / close_prev - 1.0
            if abs(ret) >= min_daily_move_pct:
                anomalies.append({
                    "kind": "eod_price_move",
                    "as_of": hist.as_of,
                    "detail": f"日涨跌幅 {ret:+.2%}（超过 ±{min_daily_move_pct:.0%} 观察阈值）",
                    "value": round(ret, 6),
                })
        if len(df) >= 21:
            vol_now = _finite_pos(df["Volume"].iloc[-1])
            vol_avg = _finite_pos(df["Volume"].iloc[-21:-1].mean())
            if vol_now and vol_avg:
                rvol = vol_now / vol_avg
                if rvol >= min_rvol:
                    anomalies.append({
                        "kind": "eod_volume_spike",
                        "as_of": hist.as_of,
                        "detail": f"相对20日均量 RVOL={rvol:.2f}x（≥{min_rvol:.1f}x）",
                        "value": round(rvol, 2),
                    })

    flow_ds = reader.flow(ticker)
    sources["flow"] = {"source": flow_ds.source, "as_of": flow_ds.as_of, "status": flow_ds.status}
    if flow_ds.frame is not None and not flow_ds.frame.empty:
        row = flow_ds.frame.iloc[-1]
        large = _finite_num(row.get("大单净买"))
        xlarge = _finite_num(row.get("特大单净买"))
        off_block = _finite_num(row.get("场外大宗"))
        if large is not None and abs(large) >= min_large_order_usd:
            anomalies.append({
                "kind": "eod_stock_large_order",
                "as_of": flow_ds.as_of,
                "detail": f"日线大单净买 {large / 1e6:+.2f}M$（场外大宗 {off_block / 1e6:.2f}M$）" if off_block is not None else f"日线大单净买 {large / 1e6:+.2f}M$",
                "value": round(large, 2),
            })
        if xlarge is not None and abs(xlarge) >= min_large_order_usd:
            anomalies.append({
                "kind": "eod_stock_xlarge_order",
                "as_of": flow_ds.as_of,
                "detail": f"日线特大单净买 {xlarge / 1e6:+.2f}M$",
                "value": round(xlarge, 2),
            })

    opt_ds = reader.options_unusual(ticker) if hasattr(reader, "options_unusual") else None
    if opt_ds is not None:
        sources["options_unusual"] = {"source": opt_ds.source, "as_of": opt_ds.as_of, "status": opt_ds.status}
        if opt_ds.frame is not None and not opt_ds.frame.empty:
            for _, r in opt_ds.frame.head(5).iterrows():
                notional_m = _finite_num(r.get("成交额(百万$)"))
                vol_oi = _finite_num(r.get("量/仓"))
                anomalies.append({
                    "kind": "eod_option_unusual",
                    "as_of": opt_ds.as_of,
                    "detail": (
                        f"期权异动 {r.get('方向', '未知')} 行权价 {r.get('行权价', '?')} "
                        f"到期 {r.get('到期', '?')}（DTE {r.get('到期天数', '?')}），"
                        f"量/仓 {vol_oi if vol_oi is not None else '未知'}，成交额 {notional_m if notional_m is not None else '未知'}M$"
                    ),
                    "value": notional_m,
                })

    return {
        "ticker": ticker,
        "is_realtime": False,
        "data_mode": "repository_eod_snapshot",
        "live_feed_status": "not_connected",
        "sources": sources,
        "anomalies": anomalies,
        "warning": "以上为仓库日度历史快照异动观察（非盘中实时股票/期权大单流），不构成交易指令。",
    }


def render_block_anomaly_report(result: dict[str, Any]) -> str:
    ticker = result.get("ticker", "?")
    mode = "实时流（已验源）" if result.get("is_realtime") else "仓库日度快照（非实时）"
    lines = [
        f"🚨 {ticker} 股票大单 / 期权大单与异常预警观察 · 模式：{mode}",
        f"实时大单流状态：{result.get('live_feed_status', 'not_connected')}（未接通已验源实时流前绝不伪造盘中大单）",
    ]
    sources = result.get("sources") or {}
    for key, label in (("kline", "日线"), ("flow", "主力资金"), ("options_unusual", "期权异动")):
        info = sources.get(key)
        if isinstance(info, dict):
            lines.append(f"- {label}来源：{info.get('source') or '无'} · 截至 {info.get('as_of') or '未知'} · 状态 {info.get('status') or '未知'}")
    anomalies = result.get("anomalies") or []
    if anomalies:
        lines.append("已检出异动观察：")
        for item in anomalies:
            lines.append(f"- [{item.get('as_of') or '未知'}] {item.get('detail')}")
    else:
        lines.append("当前快照未检出超过观察阈值的股票大单、期权异动或价量异常。")
    lines.append(str(result.get("warning") or "仅观察，不构成交易指令。"))
    return "\n".join(lines)
