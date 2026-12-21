"""股票与期权逐笔大单识别（研究观察，不是交易指令）。

只消费已经落到内存里的逐笔成交和报价。没有逐笔时不会用日线、快照、
未平仓或期权链增量去伪造大单。聚合只表示时间与价格接近，不能证明同一机构。

下游事件字段见 EVENT_FIELDS。本模块不读取密钥、不下单、不推送 Discord。
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

NY = "America/New_York"
CONTRACT_VERSION = "2026-12-21"
SPLIT_DISCLAIMER = "连续成交仅因时间与价格接近被聚合，不能证明同一机构、同一账户或同一父单。"

# CTA/UTP 公开条件码里，不应当作主动成交方向的类别。未知代码仍可按报价分类。
AUCTION_CONDITIONS = {"O", "5", "6", "M", "Q"}
NO_DIRECTION_CONDITIONS = {"U", "W", "4", "7", "9", "B", "C", "G", "H", "M", "N", "P", "Q", "R", "V", "Z"}
OFF_EXCHANGE = "D"

EVENT_FIELDS = (
    "event_id", "event_type", "asset_class", "symbol", "underlying", "timestamp",
    "session", "session_source", "price", "size", "notional", "direction",
    "direction_method", "direction_confidence", "direction_reason", "venue_class",
    "possible_split", "split_disclaimer", "component_trade_ids", "threshold",
    "coverage", "option", "windows", "research_only", "not_a_trade_instruction",
    "institutional_flow_claim", "contract_version",
)


@dataclass(frozen=True)
class LargeTradeConfig:
    """初始阈值为研究观察参数，不是已检验的交易规则。"""

    stock_min_notional: float = 1_000_000.0
    option_min_premium: float = 250_000.0
    percentile: float = 0.99
    min_history: int = 50
    bucket_minutes: int = 30
    max_quote_age: pd.Timedelta = pd.Timedelta(seconds=1)
    split_gap: pd.Timedelta = pd.Timedelta(milliseconds=500)
    split_price_bps: float = 10.0
    combo_gap: pd.Timedelta = pd.Timedelta(seconds=2)
    inside_spread_policy: str = "unknown"
    off_exchange_direction: str = "unknown"
    allow_default_multiplier: bool = False
    default_option_multiplier: float = 100.0
    calibrate_liquidity: bool = False
    adv_clip: tuple[float, float] = (0.5, 3.0)
    vol_clip: tuple[float, float] = (0.75, 1.5)
    feed: str = "unspecified"
    realtime: bool | None = None
    rate_limit_per_minute: int = 30

    def __post_init__(self):
        if self.inside_spread_policy not in {"unknown", "tick_rule"}:
            raise ValueError("inside_spread_policy 只能是 unknown 或 tick_rule")
        if not 0 < self.percentile < 1:
            raise ValueError("percentile 必须在 (0, 1)")
        if self.min_history < 1:
            raise ValueError("min_history 至少为 1")


@dataclass
class MarketMetadata:
    """调用方保证 adv、波动率和 RVOL 基线只含事件之前的数据。"""

    adv: dict | None = None
    reference_adv: float | None = None
    vol: dict | None = None
    reference_vol: float | None = None
    rvol_baseline: dict | None = None
    history: pd.DataFrame | None = None


@dataclass
class DetectionResult:
    events: list[dict] = field(default_factory=list)
    withheld: list[dict] = field(default_factory=list)
    pending_trade_ids: list[str] = field(default_factory=list)
    coverage: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "events": self.events, "withheld": self.withheld,
            "pending_trade_ids": self.pending_trade_ids, "coverage": self.coverage,
        }


def parse_option_symbol(symbol: str) -> dict | None:
    """解析 OCC 形态代码。失败就返回 None，不用链上其他字段补。"""
    import re
    text = str(symbol or "").upper().replace(" ", "")
    match = re.fullmatch(r"([A-Z]{1,6})(\d{6})([CP])(\d{8})", text)
    if not match:
        return None
    root, yymmdd, right, strike = match.groups()
    year, month, day = 2000 + int(yymmdd[:2]), int(yymmdd[2:4]), int(yymmdd[4:6])
    if not (1 <= month <= 12 and 1 <= day <= 31):
        return None
    return {
        "underlying": root,
        "expiration": f"{year:04d}-{month:02d}-{day:02d}",
        "strike": int(strike) / 1000.0,
        "right": "call" if right == "C" else "put",
    }


def _conditions(value) -> list[str]:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return []
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, (list, tuple, set)):
        return [str(item) for item in value if str(item)]
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none"}:
        return []
    if text.startswith("["):
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, list):
            return [str(item) for item in parsed if str(item)]
    return [part for part in text.replace(";", ",").split(",") if part]


def _missing(value) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _as_timestamp(value) -> tuple[pd.Timestamp, bool]:
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        return ts.tz_localize(NY), True
    return ts.tz_convert(NY), False


def _frame_with_timestamp(frame: pd.DataFrame | None) -> tuple[pd.DataFrame, bool]:
    if frame is None or len(frame) == 0:
        return pd.DataFrame(), False
    data = frame.copy()
    if "timestamp" not in data.columns:
        data["timestamp"] = data.index
        data = data.reset_index(drop=True)
    stamps, assumed = [], False
    for value in data["timestamp"]:
        stamp, naive = _as_timestamp(value)
        stamps.append(stamp)
        assumed = assumed or naive
    data["timestamp"] = stamps
    return data.reset_index(drop=True), assumed


def _money(value) -> float:
    return round(float(value), 2)


def _px(value) -> float:
    return round(float(value), 6)


def _session(ts: pd.Timestamp) -> str:
    day = ts.tz_convert(NY).normalize()
    if day + pd.Timedelta(hours=4) <= ts < day + pd.Timedelta(hours=9, minutes=30):
        return "premarket"
    if day + pd.Timedelta(hours=9, minutes=30) <= ts <= day + pd.Timedelta(hours=16):
        return "regular"
    if day + pd.Timedelta(hours=16) < ts <= day + pd.Timedelta(hours=20):
        return "afterhours"
    return "closed"


def _bucket(ts: pd.Timestamp, minutes: int) -> int:
    return (ts.hour * 60 + ts.minute) // minutes


def _feed_scope(feed: str) -> str:
    return {
        "sip": "consolidated_including_off_exchange",
        "iex": "iex_only_not_consolidated",
    }.get((feed or "unspecified").lower(), "unspecified_do_not_assume_coverage")


def _near(anchor: float, price: float, bps: float) -> bool:
    if anchor <= 0 or price <= 0:
        return False
    return abs(price - anchor) / anchor * 10_000 <= bps


def _looks_like_chain_snapshot(frame: pd.DataFrame | None) -> bool:
    if frame is None or len(frame) == 0:
        return False
    cols = {str(col).lower() for col in frame.columns}
    return bool(cols & {"oi", "open_interest"}) and not bool(cols & {"price", "bid", "ask", "premium"})


def _floor(symbol: str, asset: str, config: LargeTradeConfig, meta: MarketMetadata | None) -> tuple[float, str]:
    base = config.stock_min_notional if asset == "stock" else config.option_min_premium
    if not config.calibrate_liquidity:
        return base, "none"
    if meta is None or not meta.adv or not meta.reference_adv or symbol not in meta.adv:
        return base, "unavailable"
    ref = float(meta.reference_adv)
    if ref <= 0:
        return base, "unavailable"
    lo, hi = config.adv_clip
    ratio = min(hi, max(lo, float(meta.adv[symbol]) / ref))
    floor = base * ratio
    label = "liquidity"
    if meta.vol and meta.reference_vol and symbol in meta.vol and float(meta.reference_vol) > 0:
        vlo, vhi = config.vol_clip
        floor *= min(vhi, max(vlo, float(meta.vol[symbol]) / float(meta.reference_vol)))
        label = "liquidity_vol"
    return floor, label


def _prepare_trades(trades: pd.DataFrame | None) -> tuple[list[dict], bool]:
    frame, assumed = _frame_with_timestamp(trades)
    rows = []
    if frame.empty:
        return rows, assumed
    for seq, raw in frame.iterrows():
        symbol = str(raw.get("symbol") or "").upper()
        price, size = raw.get("price"), raw.get("size")
        if not symbol or _missing(price) or _missing(size):
            continue
        explicit = str(raw.get("asset_class") or "").lower()
        parsed = parse_option_symbol(symbol)
        asset = explicit if explicit in {"stock", "option"} else ("option" if parsed else "stock")
        action = str(raw.get("update") or raw.get("action") or "").lower()
        if action in {"nan", "none"}:
            action = ""
        stamp = raw["timestamp"]
        trade_id = raw.get("trade_id")
        if _missing(trade_id) or str(trade_id).strip() in {"", "<NA>", "nan", "None"}:
            trade_id = f"fp:{symbol}:{int(stamp.value)}:{price}:{size}:{raw.get('exchange') or ''}"
        received = raw.get("received_at")
        rows.append({
            "seq": int(seq),
            "trade_id": str(trade_id),
            "symbol": symbol,
            "asset_class": asset,
            "parsed": parsed if asset == "option" else None,
            "timestamp": stamp,
            "price": float(price),
            "size": float(size),
            "exchange": "" if _missing(raw.get("exchange")) else str(raw.get("exchange")),
            "conditions": _conditions(raw.get("conditions")),
            "action": action,
            "multiplier": None if _missing(raw.get("multiplier")) else float(raw.get("multiplier")),
            "received_at": None if _missing(received) else _as_timestamp(received)[0],
        })
    rows.sort(key=lambda item: (item["timestamp"], item["seq"]))
    return rows, assumed


def _clean(rows: list[dict]) -> tuple[list[dict], list[dict], dict]:
    records, cancelled, withheld = {}, set(), []
    counts = {"rows": len(rows), "duplicates": 0, "cancels": 0, "corrections": 0}
    for row in rows:
        tid, action = row["trade_id"], row["action"]
        if action in {"cancel", "error"}:
            counts["cancels"] += 1
            cancelled.add(tid)
            records.pop(tid, None)
            withheld.append({"trade_id": tid, "symbol": row["symbol"], "reason": "cancelled"})
            continue
        if tid in cancelled:
            withheld.append({"trade_id": tid, "symbol": row["symbol"], "reason": "cancelled"})
            continue
        if action in {"", "trade"} and tid in records:
            counts["duplicates"] += 1
            withheld.append({"trade_id": tid, "symbol": row["symbol"], "reason": "duplicate"})
            continue
        if action == "correction":
            counts["corrections"] += 1
        records[tid] = row
    survivors = sorted(records.values(), key=lambda item: (item["timestamp"], item["seq"]))
    return survivors, withheld, counts


def _quote_table(quotes: pd.DataFrame | None) -> dict[str, pd.DataFrame]:
    frame, _ = _frame_with_timestamp(quotes)
    if frame.empty or "symbol" not in frame.columns:
        return {}
    frame["symbol"] = frame["symbol"].astype(str).str.upper()
    return {str(symbol): group.sort_values("timestamp").reset_index(drop=True)
            for symbol, group in frame.groupby("symbol", sort=False)}


def _match_quote(tables: dict[str, pd.DataFrame], symbol: str, ts: pd.Timestamp):
    book = tables.get(symbol)
    if book is None or book.empty:
        return None
    position = int(book["timestamp"].searchsorted(ts, side="right")) - 1
    if position < 0:
        return None
    return book.iloc[position]


def _side(direction: str, method: str, confidence: str, reason: str, venue: str,
          matched: bool, age, quote_time) -> dict:
    return {
        "direction": direction, "direction_method": method, "direction_confidence": confidence,
        "direction_reason": reason, "venue_class": venue, "quote_matched": matched,
        "quote_age_ms": age, "quote_time": quote_time,
    }


def _direction(row: dict, quote, config: LargeTradeConfig, previous_price: float | None) -> dict:
    conds = set(row["conditions"])
    if conds & AUCTION_CONDITIONS:
        venue, blocked = "auction", "auction"
    elif conds & NO_DIRECTION_CONDITIONS:
        venue, blocked = "special", "special_condition"
    elif row["exchange"] == OFF_EXCHANGE and config.off_exchange_direction == "unknown":
        venue, blocked = "off_exchange", None
    elif "T" in conds:
        venue, blocked = "extended", None
    else:
        venue, blocked = "lit", None
    if quote is None:
        return _side("unknown", "none", "none", "no_quote", venue, False, None, None)
    qtime = quote["timestamp"]
    age = row["timestamp"] - qtime
    if age < pd.Timedelta(0):
        return _side("unknown", "none", "none", "quote_after_trade", venue, False, None, None)
    age_ms = age.total_seconds() * 1000
    if age > config.max_quote_age:
        return _side("unknown", "none", "none", "stale_quote", venue, False, age_ms, qtime)
    try:
        bid, ask = float(quote.get("bid")), float(quote.get("ask"))
    except (TypeError, ValueError):
        return _side("unknown", "none", "none", "invalid_quote", venue, False, age_ms, qtime)
    if not (bid > 0 and ask > 0) or bid > ask:
        return _side("unknown", "none", "none", "invalid_quote", venue, False, age_ms, qtime)
    if blocked:
        return _side("unknown", "none", "none", blocked, venue, True, age_ms, qtime)
    if bid == ask:
        return _side("unknown", "none", "none", "locked_quote", venue, False, age_ms, qtime)
    price = row["price"]
    # 报价规则与 darkpool_direction.match_quotes 相同：只用成交前的 NBBO。
    # 场外成交即使打在买一/卖一，也只给低置信，并且不进入主动净额。
    if price >= ask:
        return _side("buy", "quote_at_or_before", "low" if venue == "off_exchange" else "high",
                     "off_exchange_at_or_above_ask" if venue == "off_exchange" else "at_or_above_ask",
                     venue, True, age_ms, qtime)
    if price <= bid:
        return _side("sell", "quote_at_or_before", "low" if venue == "off_exchange" else "high",
                     "off_exchange_at_or_below_bid" if venue == "off_exchange" else "at_or_below_bid",
                     venue, True, age_ms, qtime)
    if config.inside_spread_policy == "tick_rule" and previous_price is not None and price != previous_price:
        direction = "buy" if price > previous_price else "sell"
        reason = "tick_up_inside_spread" if direction == "buy" else "tick_down_inside_spread"
        return _side(direction, "tick_rule", "low", reason, venue, True, age_ms, qtime)
    return _side("unknown", "none", "none", "inside_spread", venue, True, age_ms, qtime)


def _history_arrays(history: pd.DataFrame | None) -> list[tuple[str, pd.Timestamp, float]]:
    frame, _ = _frame_with_timestamp(history)
    if frame.empty:
        return []
    rows = []
    for _, raw in frame.iterrows():
        symbol, notion = str(raw.get("symbol") or "").upper(), raw.get("notional")
        if symbol and not _missing(notion):
            rows.append((symbol, raw["timestamp"], float(notion)))
    rows.sort(key=lambda item: item[1])
    return rows


def _samples_for(history, row, config: LargeTradeConfig, running: dict) -> list[float]:
    bucket = _bucket(row["timestamp"], config.bucket_minutes)
    samples = list(running.get((row["symbol"], bucket), []))
    for symbol, stamp, notion in history:
        if symbol == row["symbol"] and stamp < row["timestamp"] and _bucket(stamp, config.bucket_minutes) == bucket:
            samples.append(notion)
    return samples


def _percentile_hit(notional: float, samples: list[float], config: LargeTradeConfig):
    if len(samples) < config.min_history:
        return False, None, len(samples)
    cutoff = float(np.quantile(np.asarray(samples, dtype=float), config.percentile))
    return notional >= cutoff, cutoff, len(samples)


def _option_economics(row: dict, config: LargeTradeConfig):
    if row["asset_class"] != "option":
        return row["price"] * row["size"], True, None
    if row["multiplier"] is not None and row["multiplier"] > 0:
        return row["price"] * row["size"] * row["multiplier"], True, None
    if config.allow_default_multiplier:
        return row["price"] * row["size"] * config.default_option_multiplier, False, None
    return None, False, "option_multiplier_unverified"


def _cluster(prints: list[dict], config: LargeTradeConfig) -> list[list[dict]]:
    groups, current = [], []

    def close():
        if current:
            groups.append(list(current))
            current.clear()

    for row in prints:
        if not current:
            current.append(row)
            continue
        anchor, prev = current[0], current[-1]
        same = (
            row["symbol"] == anchor["symbol"]
            and prev["timestamp"] <= row["timestamp"] <= prev["timestamp"] + config.split_gap
            and _near(anchor["price"], row["price"], config.split_price_bps)
            and row["venue_class"] == anchor["venue_class"]
            and row["direction"] == anchor["direction"]
            and row["asset_class"] == anchor["asset_class"]
        )
        if same:
            current.append(row)
        else:
            close()
            current.append(row)
    close()
    return groups


def _window_bounds(end: pd.Timestamp) -> dict[str, pd.Timestamp]:
    return {
        "1m": end - pd.Timedelta(minutes=1), "5m": end - pd.Timedelta(minutes=5),
        "15m": end - pd.Timedelta(minutes=15), "day": end.tz_convert(NY).normalize(),
    }


def _rvol(symbol: str, start: pd.Timestamp, end: pd.Timestamp, notional: float, baseline: dict | None):
    if not baseline:
        return None, True
    cursor, last, total = start.floor("min"), end.floor("min"), 0.0
    while cursor <= last:
        minute = cursor.hour * 60 + cursor.minute
        if (symbol, minute) in baseline:
            total += float(baseline[(symbol, minute)])
        elif f"{symbol}:{minute}" in baseline:
            total += float(baseline[f"{symbol}:{minute}"])
        else:
            return None, True
        cursor += pd.Timedelta(minutes=1)
    if total <= 0:
        return None, True
    return round(notional / total, 6), False


def _stats(prints, start, end, large_ids, symbol, baseline) -> dict:
    chosen = [row for row in prints if row["symbol"] == symbol and start < row["timestamp"] <= end]
    buy = sell = unknown = large_notional = 0.0
    for row in chosen:
        if row["trade_id"] in large_ids:
            large_notional += row["notional"]
        if row["counts_in_net"] and row["direction"] == "buy":
            buy += row["notional"]
        elif row["counts_in_net"] and row["direction"] == "sell":
            sell += row["notional"]
        else:
            unknown += row["notional"]
    change = 0.0 if len(chosen) < 2 else chosen[-1]["price"] - chosen[0]["price"]
    rvol, gap = _rvol(symbol, start, end, buy + sell + unknown, baseline)
    return {
        "start": start.isoformat(), "end": end.isoformat(), "print_count": len(chosen),
        "buy_notional": _money(buy), "sell_notional": _money(sell), "unknown_notional": _money(unknown),
        "active_net": _money(buy - sell), "large_notional": _money(large_notional),
        "price_change": _px(change), "rvol": rvol, "rvol_gap": gap, "window_type": "trailing_through_event",
    }


def _event_id(event_type: str, symbol: str, trade_ids: list[str]) -> str:
    raw = "|".join([event_type, symbol, *sorted(trade_ids)])
    return hashlib.sha256(raw.encode()).hexdigest()[:20]


def _event_from_cluster(cluster, config, prints, large_ids, meta) -> dict:
    last = cluster[-1]
    notional = sum(row["notional"] for row in cluster)
    size = sum(row["size"] for row in cluster)
    price = sum(row["price"] * row["size"] for row in cluster) / size if size else last["price"]
    event_type = "aggregated_print" if len(cluster) > 1 else "large_print"
    ids = [row["trade_id"] for row in cluster]
    parsed = last.get("parsed")
    option = None
    if last["asset_class"] == "option":
        option = {
            "underlying": None if not parsed else parsed["underlying"],
            "expiration": None if not parsed else parsed["expiration"],
            "strike": None if not parsed else parsed["strike"],
            "right": None if not parsed else parsed["right"],
            "multiplier": last.get("multiplier_used"),
            "multiplier_verified": bool(last["multiplier_verified"]),
            "premium": _money(notional),
            "structure_hint": "unknown",
            "directional_bias_claimed": False,
        }
    baseline = None if meta is None else meta.rvol_baseline
    end = last["timestamp"]
    latency = None if last.get("received_at") is None else (last["received_at"] - end).total_seconds() * 1000
    return {
        "event_id": _event_id(event_type, last["symbol"], ids),
        "event_type": event_type,
        "asset_class": last["asset_class"],
        "symbol": last["symbol"],
        "underlying": last["symbol"] if last["asset_class"] == "stock" else (None if not parsed else parsed["underlying"]),
        "timestamp": end.isoformat(),
        "session": _session(end),
        "session_source": "clock_et",
        "price": _px(price),
        "size": round(float(size), 4),
        "notional": _money(notional),
        "direction": last["direction"],
        "direction_method": last["direction_method"],
        "direction_confidence": last["direction_confidence"],
        "direction_reason": last["direction_reason"],
        "venue_class": last["venue_class"],
        "possible_split": len(cluster) > 1,
        "split_disclaimer": SPLIT_DISCLAIMER if len(cluster) > 1 else "",
        "component_trade_ids": ids,
        "threshold": {
            "absolute_floor": _money(last["floor"]),
            "absolute_hit": bool(notional >= last["floor"] or any(row["notional"] >= row["floor"] for row in cluster)),
            "percentile_cutoff": None if last["percentile_cutoff"] is None else _money(last["percentile_cutoff"]),
            "percentile_hit": bool(any(row["percentile_hit"] for row in cluster)),
            "history_n": int(min(row["history_n"] for row in cluster)),
            "percentile_available": bool(last["percentile_available"]),
            "calibration": last["calibration"],
        },
        "coverage": {
            "feed": config.feed,
            "feed_scope": _feed_scope(config.feed),
            "realtime_flag": config.realtime,
            "latency_ms": None if latency is None else round(latency, 3),
            "quote_matched": bool(last["quote_matched"]),
            "quote_age_ms": None if last.get("quote_age_ms") is None else round(float(last["quote_age_ms"]), 3),
            "multiplier_verified": None if last["asset_class"] != "option" else bool(last["multiplier_verified"]),
            "timezone_assumed": bool(last.get("timezone_assumed", False)),
            "entitlement_verified": False,
        },
        "option": option,
        "windows": {name: _stats(prints, start, end, large_ids, last["symbol"], baseline)
                    for name, start in _window_bounds(end).items()},
        "research_only": True,
        "not_a_trade_instruction": True,
        "institutional_flow_claim": False,
        "contract_version": CONTRACT_VERSION,
    }


def _apply_structure_hints(events, prints, config: LargeTradeConfig) -> None:
    option_prints = [row for row in prints if row["asset_class"] == "option" and row.get("parsed")]
    for event in events:
        option = event["option"]
        if event["asset_class"] != "option" or not option or not option.get("right"):
            continue
        end = pd.Timestamp(event["timestamp"])
        opposite = "put" if option["right"] == "call" else "call"
        floor = config.option_min_premium * 0.5
        hit = any(
            row["parsed"]["underlying"] == option["underlying"] and row["parsed"]["right"] == opposite
            and end - config.combo_gap <= row["timestamp"] <= end and row["notional"] >= floor
            for row in option_prints
        )
        option["structure_hint"] = "possible_combo_or_hedge" if hit else "unknown"
        option["directional_bias_claimed"] = False


def detect(trades: pd.DataFrame | None, quotes: pd.DataFrame | None = None,
           config: LargeTradeConfig | None = None, metadata: MarketMetadata | None = None,
           asof=None, flush: bool = True) -> DetectionResult:
    """无未来信息地识别大单。报价只用成交时点之前（含同时）的最后一笔。"""
    config = config or LargeTradeConfig()
    if _looks_like_chain_snapshot(trades):
        return DetectionResult(coverage={
            "prints": 0, "options_status": "rejected_chain_snapshot", "events": 0, "feed": config.feed,
            "feed_scope": _feed_scope(config.feed), "note": "未平仓或链快照不能当作逐笔大单",
            "institutional_flow_claim": False,
        })
    rows, assumed_tz = _prepare_trades(trades)
    survivors, withheld, counts = _clean(rows)
    tables = _quote_table(quotes)
    history = _history_arrays(None if metadata is None else metadata.history)
    running, previous, annotated = {}, {}, []
    for row in survivors:
        economics, verified, block = _option_economics(row, config)
        if block:
            withheld.append({"trade_id": row["trade_id"], "symbol": row["symbol"], "reason": block, "asset_class": "option"})
            continue
        side = _direction(row, _match_quote(tables, row["symbol"], row["timestamp"]), config, previous.get(row["symbol"]))
        if row["asset_class"] == "option" and not side["quote_matched"]:
            withheld.append({"trade_id": row["trade_id"], "symbol": row["symbol"], "reason": "option_without_quote", "asset_class": "option"})
            continue
        floor, calibration = _floor(row["symbol"], row["asset_class"], config, metadata)
        samples = _samples_for(history, row, config, running)
        hit, cutoff, count = _percentile_hit(float(economics), samples, config)
        bucket = _bucket(row["timestamp"], config.bucket_minutes)
        enriched = {
            **row, **side, "notional": float(economics), "floor": floor, "calibration": calibration,
            "percentile_hit": hit, "percentile_cutoff": cutoff, "history_n": count,
            "percentile_available": count >= config.min_history,
            "multiplier_verified": verified if row["asset_class"] == "option" else True,
            "multiplier_used": None if row["asset_class"] != "option" else (
                row["multiplier"] if verified else config.default_option_multiplier),
            "timezone_assumed": assumed_tz,
            "counts_in_net": side["venue_class"] in {"lit", "extended"} and side["direction"] in {"buy", "sell"},
        }
        annotated.append(enriched)
        running.setdefault((row["symbol"], bucket), []).append(float(economics))
        if side["venue_class"] in {"lit", "extended"}:
            previous[row["symbol"]] = row["price"]
    watermark = None if asof is None else _as_timestamp(asof)[0]
    pending, closed = [], []
    for cluster in _cluster(annotated, config):
        last = cluster[-1]["timestamp"]
        open_cluster = (not flush) and (watermark is None or watermark - last < config.split_gap)
        if open_cluster:
            pending.extend(row["trade_id"] for row in cluster)
        else:
            closed.append(cluster)
    chosen = []
    large_ids = set()
    for cluster in closed:
        notional = sum(row["notional"] for row in cluster)
        last = cluster[-1]
        alert = notional >= last["floor"] or any(row["notional"] >= row["floor"] or row["percentile_hit"] for row in cluster)
        if alert:
            chosen.append(cluster)
            large_ids.update(row["trade_id"] for row in cluster)
    events = [_event_from_cluster(cluster, config, annotated, large_ids, metadata) for cluster in chosen]
    _apply_structure_hints(events, annotated, config)
    known = sum(row["direction"] in {"buy", "sell"} for row in annotated)
    matched = sum(bool(row["quote_matched"]) for row in annotated)
    coverage = {
        "prints": len(annotated), "rows": counts["rows"], "duplicates": counts["duplicates"],
        "cancels": counts["cancels"], "corrections": counts["corrections"],
        "quote_match_rate": None if not annotated else round(matched / len(annotated), 6),
        "direction_known_rate": None if not annotated else round(known / len(annotated), 6),
        "direction_unknown_rate": None if not annotated else round(1 - known / len(annotated), 6),
        "large_events": len(events), "pending": len(pending), "feed": config.feed,
        "feed_scope": _feed_scope(config.feed), "realtime_flag": config.realtime,
        "timezone_assumed": assumed_tz,
        "options_withheld": sum(item.get("reason") in {"option_without_quote", "option_multiplier_unverified"} for item in withheld),
        "options_status": "evaluated" if any(row["asset_class"] == "option" for row in annotated) else (
            "withheld" if any(item.get("asset_class") == "option" for item in withheld) else "no_option_tape"),
        "entitlement_verified": False, "institutional_flow_claim": False,
    }
    return DetectionResult(events, withheld, pending, coverage)


def validate_event(event: dict) -> None:
    missing = [key for key in EVENT_FIELDS if key not in event]
    if missing:
        raise ValueError(f"事件缺少字段: {missing}")
    if event["institutional_flow_claim"] is not False or event["not_a_trade_instruction"] is not True:
        raise ValueError("事件不得声称机构净买卖或交易指令")
    if event["direction"] not in {"buy", "sell", "unknown"}:
        raise ValueError("方向只能是 buy、sell 或 unknown")
    option = event["option"]
    if option is not None:
        if option.get("directional_bias_claimed"):
            raise ValueError("期权事件不能把 call/put 写成看涨看跌")
        if option.get("structure_hint") not in {"unknown", "possible_combo_or_hedge"}:
            raise ValueError("期权结构只能标 unknown 或 possible_combo_or_hedge")
        if option.get("right") in {"call", "put"} and option.get("structure_hint") not in {"unknown", "possible_combo_or_hedge"}:
            raise ValueError("非法期权结构")
    if event["possible_split"] and not event["split_disclaimer"]:
        raise ValueError("拆单聚合必须带限制说明")


class LargeTradeBook:
    """会话内状态机。同一批逐笔重复送入不会重复出事件；撤销会补一条 retraction。

    这不是常驻服务，也不提供单实例锁。跨进程部署由后续监控任务负责。
    """

    def __init__(self, config: LargeTradeConfig | None = None, metadata: MarketMetadata | None = None):
        self.config = config or LargeTradeConfig()
        self.metadata = metadata
        self.trades: list[dict] = []
        self.quotes: list[dict] = []
        self._hashes: dict[str, str | None] = {}
        self._deliveries: list[pd.Timestamp] = []

    def update(self, trades: pd.DataFrame | None = None, quotes: pd.DataFrame | None = None,
               asof=None, flush: bool = False) -> dict:
        self.trades.extend(_json_rows(trades))
        self.quotes.extend(_json_rows(quotes))
        result = detect(_rows_frame(self.trades), _rows_frame(self.quotes), self.config, self.metadata, asof=asof, flush=flush)
        live = {event["event_id"]: event for event in result.events}
        delivered, throttled, retractions = [], [], []
        for event_id, event in live.items():
            validate_event(event)
            digest = _digest(event)
            previous = self._hashes.get(event_id, "missing")
            if previous == digest:
                continue
            outgoing = event
            if previous not in {"missing", None}:
                outgoing = {**event, "event_type": "correction", "replaces_event_id": event_id,
                            "event_id": f"corr:{event_id}:{digest[:8]}"}
            self._hashes[event_id] = digest
            if self._throttled(event):
                throttled.append({**outgoing, "delivery": "throttled"})
            else:
                delivered.append(outgoing)
                self._deliveries.append(pd.Timestamp(event["timestamp"]))
        for event_id, digest in list(self._hashes.items()):
            if digest is None or event_id in live:
                continue
            retractions.append(_retraction(event_id))
            self._hashes[event_id] = None
        return {"events": delivered, "throttled": throttled, "retractions": retractions,
                "pending_trade_ids": result.pending_trade_ids, "coverage": result.coverage}

    def _throttled(self, event: dict) -> bool:
        now = pd.Timestamp(event["timestamp"])
        self._deliveries = [stamp for stamp in self._deliveries if stamp >= now - pd.Timedelta(minutes=1)]
        return len(self._deliveries) >= self.config.rate_limit_per_minute

    def state_dict(self) -> dict:
        return {
            "contract_version": CONTRACT_VERSION, "trades": self.trades, "quotes": self.quotes,
            "hashes": self._hashes, "deliveries": [stamp.isoformat() for stamp in self._deliveries],
        }

    @classmethod
    def from_state(cls, state: dict, config: LargeTradeConfig | None = None,
                   metadata: MarketMetadata | None = None) -> "LargeTradeBook":
        book = cls(config, metadata)
        book.trades = list(state.get("trades") or [])
        book.quotes = list(state.get("quotes") or [])
        book._hashes = dict(state.get("hashes") or {})
        book._deliveries = [pd.Timestamp(item) for item in state.get("deliveries") or []]
        return book


def _digest(event: dict) -> str:
    payload = {key: event[key] for key in EVENT_FIELDS}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def _retraction(event_id: str) -> dict:
    return {
        "event_id": f"retract:{event_id}", "event_type": "retraction", "replaces_event_id": event_id,
        "research_only": True, "not_a_trade_instruction": True, "institutional_flow_claim": False,
        "direction": "unknown", "reason": "print_removed_by_cancel_or_correction",
        "contract_version": CONTRACT_VERSION,
    }


def _json_rows(frame: pd.DataFrame | None) -> list[dict]:
    data, _ = _frame_with_timestamp(frame)
    if data.empty:
        return []
    rows = []
    for _, raw in data.iterrows():
        item = {}
        for key, value in raw.items():
            if _missing(value):
                item[key] = None
            elif isinstance(value, pd.Timestamp):
                item[key] = value.isoformat()
            elif isinstance(value, (np.floating, float)):
                item[key] = float(value)
            elif isinstance(value, (np.integer, int)) and not isinstance(value, bool):
                item[key] = int(value)
            elif isinstance(value, (list, tuple)):
                item[key] = list(value)
            else:
                item[key] = value if isinstance(value, (str, bool)) else str(value)
        rows.append(item)
    return rows


def _rows_frame(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows) if rows else pd.DataFrame()
