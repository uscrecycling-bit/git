"""原创合成样本上的大单回放。不读取行情、密钥或授权数据。

样本外时段只用来报告，不拿来改阈值。和现有基线
`alpaca_data.classify` 的 tick rule + 100 万美元金额门槛比较方向误报和覆盖。
"""
from __future__ import annotations

import pandas as pd

from quant_lab import alpaca_data
from quant_lab.large_trade import LargeTradeConfig, MarketMetadata, detect

SPLIT = pd.Timestamp("2024-06-03 12:30", tz="America/New_York")


def _ny(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz="America/New_York")


def _quote(symbol: str, at: pd.Timestamp, bid: float, ask: float, shift_ms: int = -50) -> dict:
    return {"symbol": symbol, "timestamp": at + pd.Timedelta(milliseconds=shift_ms), "bid": bid, "ask": ask,
            "bid_size": 10, "ask_size": 10}


def build_synthetic():
    """返回成交、报价、标签、历史种子。标签在生成时写死，检测器看不到。"""
    trades, quotes, labels = [], [], []

    def add(trade, quote, **label):
        trades.append(trade)
        if quote is not None:
            quotes.append(quote)
        labels.append({"trade_id": trade["trade_id"], "cohort": "discovery" if trade["timestamp"] < SPLIT else "validation", **label})

    primer_at = _ny("2024-06-03 09:31:00")
    add({"symbol": "ZZZ", "timestamp": primer_at, "price": 100.0, "size": 10, "exchange": "Q",
         "conditions": [], "trade_id": "primer", "asset_class": "stock"},
        _quote("ZZZ", primer_at, 99.9, 100.2), should_alert=False, true_direction="unknown", true_split=False)

    buy_at = _ny("2024-06-03 09:45:00")
    add({"symbol": "ZZZ", "timestamp": buy_at, "price": 101.0, "size": 20_000, "exchange": "Q",
         "conditions": [], "trade_id": "large-buy", "asset_class": "stock",
         "received_at": buy_at + pd.Timedelta(milliseconds=25)},
        _quote("ZZZ", buy_at, 100.8, 101.0), should_alert=True, true_direction="buy", true_split=False)

    sell_at = _ny("2024-06-03 10:00:00")
    add({"symbol": "ZZZ", "timestamp": sell_at, "price": 100.0, "size": 15_000, "exchange": "Q",
         "conditions": [], "trade_id": "large-sell", "asset_class": "stock"},
        _quote("ZZZ", sell_at, 100.0, 100.2), should_alert=True, true_direction="sell", true_split=False)

    inside_at = _ny("2024-06-03 10:10:00")
    add({"symbol": "ZZZ", "timestamp": inside_at, "price": 100.05, "size": 20_000, "exchange": "Q",
         "conditions": [], "trade_id": "inside", "asset_class": "stock"},
        _quote("ZZZ", inside_at, 100.0, 100.10), should_alert=True, true_direction="unknown", true_split=False)

    bare_at = _ny("2024-06-03 10:20:00")
    add({"symbol": "ZZZ", "timestamp": bare_at, "price": 50.0, "size": 30_000, "exchange": "Q",
         "conditions": [], "trade_id": "no-quote", "asset_class": "stock"},
        None, should_alert=True, true_direction="unknown", true_split=False)

    stale_at = _ny("2024-06-03 10:30:00")
    add({"symbol": "ZZZ", "timestamp": stale_at, "price": 80.0, "size": 20_000, "exchange": "Q",
         "conditions": [], "trade_id": "stale", "asset_class": "stock"},
        _quote("ZZZ", stale_at, 79.5, 80.0, shift_ms=-5_000), should_alert=True, true_direction="unknown", true_split=False)

    dup_at = _ny("2024-06-03 10:40:00")
    dup = {"symbol": "ZZZ", "timestamp": dup_at, "price": 90.0, "size": 20_000, "exchange": "Q",
           "conditions": [], "trade_id": "dup", "asset_class": "stock"}
    add(dup, _quote("ZZZ", dup_at, 89.8, 90.0), should_alert=True, true_direction="buy", true_split=False)
    trades.append(dict(dup))

    cancel_at = _ny("2024-06-03 10:50:00")
    add({"symbol": "ZZZ", "timestamp": cancel_at, "price": 70.0, "size": 20_000, "exchange": "Q",
         "conditions": [], "trade_id": "cancel-me", "asset_class": "stock"},
        _quote("ZZZ", cancel_at, 69.8, 70.0), should_alert=False, true_direction="buy", true_split=False)
    trades.append({"symbol": "ZZZ", "timestamp": cancel_at + pd.Timedelta(milliseconds=10), "price": 70.0,
                   "size": 20_000, "exchange": "Q", "conditions": [], "trade_id": "cancel-me",
                   "asset_class": "stock", "update": "cancel"})

    small_at = _ny("2024-06-03 11:00:00")
    add({"symbol": "ZZZ", "timestamp": small_at, "price": 10.0, "size": 10, "exchange": "Q",
         "conditions": [], "trade_id": "small", "asset_class": "stock"},
        _quote("ZZZ", small_at, 9.9, 10.0), should_alert=False, true_direction="buy", true_split=False)

    auction_at = _ny("2024-06-03 11:10:00")
    add({"symbol": "ZZZ", "timestamp": auction_at, "price": 60.0, "size": 20_000, "exchange": "Q",
         "conditions": ["6"], "trade_id": "auction", "asset_class": "stock"},
        _quote("ZZZ", auction_at, 59.8, 60.0), should_alert=True, true_direction="unknown", true_split=False)

    off_at = _ny("2024-06-03 11:20:00")
    add({"symbol": "ZZZ", "timestamp": off_at, "price": 40.0, "size": 30_000, "exchange": "D",
         "conditions": [], "trade_id": "off", "asset_class": "stock"},
        _quote("ZZZ", off_at, 40.0, 40.1), should_alert=True, true_direction="sell", true_split=False)

    special_at = _ny("2024-06-03 11:30:00")
    add({"symbol": "ZZZ", "timestamp": special_at, "price": 30.0, "size": 40_000, "exchange": "Q",
         "conditions": ["W"], "trade_id": "special", "asset_class": "stock"},
        _quote("ZZZ", special_at, 29.9, 30.0), should_alert=True, true_direction="unknown", true_split=False)

    split_at = _ny("2024-06-03 11:40:00")
    for index, delta in enumerate((0, 100, 200)):
        at = split_at + pd.Timedelta(milliseconds=delta)
        add({"symbol": "ZZZ", "timestamp": at, "price": 25.0, "size": 16_000, "exchange": "Q",
             "conditions": [], "trade_id": f"split-{index}", "asset_class": "stock"},
            _quote("ZZZ", at, 24.9, 25.0), should_alert=True, true_direction="buy", true_split=True)

    left = _ny("2024-06-03 12:00:00")
    right = left + pd.Timedelta(seconds=2)
    add({"symbol": "ZZZ", "timestamp": left, "price": 55.0, "size": 30_000, "exchange": "Q",
         "conditions": [], "trade_id": "gap-left", "asset_class": "stock"},
        _quote("ZZZ", left, 54.8, 55.0), should_alert=True, true_direction="buy", true_split=False)
    add({"symbol": "ZZZ", "timestamp": right, "price": 55.0, "size": 30_000, "exchange": "Q",
         "conditions": [], "trade_id": "gap-right", "asset_class": "stock"},
        _quote("ZZZ", right, 54.8, 55.0), should_alert=True, true_direction="buy", true_split=False)

    look_at = _ny("2024-06-03 12:10:00")
    add({"symbol": "ZZZ", "timestamp": look_at, "price": 100.0, "size": 20_000, "exchange": "Q",
         "conditions": [], "trade_id": "lookahead", "asset_class": "stock"},
        _quote("ZZZ", look_at, 99.4, 99.5, shift_ms=-100), should_alert=True, true_direction="buy", true_split=False)
    quotes.append(_quote("ZZZ", look_at, 100.0, 100.2, shift_ms=5))

    call = "ZZZ240621C00100000"
    put = "ZZZ240621P00100000"
    call_at = _ny("2024-06-03 14:00:00")
    put_at = call_at + pd.Timedelta(seconds=1)
    add({"symbol": call, "timestamp": call_at, "price": 5.0, "size": 600, "exchange": "C",
         "conditions": [], "trade_id": "call", "asset_class": "option", "multiplier": 100},
        _quote(call, call_at, 4.9, 5.0), should_alert=True, true_direction="buy", true_split=False)
    add({"symbol": put, "timestamp": put_at, "price": 5.0, "size": 600, "exchange": "C",
         "conditions": [], "trade_id": "put", "asset_class": "option", "multiplier": 100},
        _quote(put, put_at, 4.9, 5.0), should_alert=True, true_direction="buy", true_split=False)
    naked_at = _ny("2024-06-03 14:05:00")
    add({"symbol": call, "timestamp": naked_at, "price": 6.0, "size": 500, "exchange": "C",
         "conditions": [], "trade_id": "naked-option", "asset_class": "option", "multiplier": 100},
        None, should_alert=False, true_direction="unknown", true_split=False)

    coin_at = _ny("2024-06-03 13:00:00")
    for index, delta in enumerate((0, 200)):
        at = coin_at + pd.Timedelta(milliseconds=delta)
        add({"symbol": "ZZZ", "timestamp": at, "price": 48.0, "size": 25_000, "exchange": "Q",
             "conditions": [], "trade_id": f"coin-{index}", "asset_class": "stock"},
            _quote("ZZZ", at, 47.8, 48.0), should_alert=True, true_direction="buy", true_split=False)

    vals = [float(v) for v in pd.Series(range(80)).mul(190_000 / 79).add(10_000)]
    history = []
    for index, notion in enumerate(vals):
        history.append({"symbol": "PCT", "timestamp": _ny("2024-06-02 15:00:00") + pd.Timedelta(seconds=index),
                        "notional": notion})
    history.append({"symbol": "PCT", "timestamp": _ny("2024-06-04 15:00:00"), "notional": 50_000_000})
    hit_at = _ny("2024-06-03 15:00:05")
    miss_at = _ny("2024-06-03 15:00:20")
    add({"symbol": "PCT", "timestamp": hit_at, "price": 10.0, "size": 19_900, "exchange": "Q",
         "conditions": [], "trade_id": "pct-hit", "asset_class": "stock"},
        _quote("PCT", hit_at, 9.9, 10.0), should_alert=True, true_direction="buy", true_split=False)
    add({"symbol": "PCT", "timestamp": miss_at, "price": 10.0, "size": 10_000, "exchange": "Q",
         "conditions": [], "trade_id": "pct-miss", "asset_class": "stock"},
        _quote("PCT", miss_at, 9.9, 10.0), should_alert=False, true_direction="buy", true_split=False)
    return pd.DataFrame(trades), pd.DataFrame(quotes), pd.DataFrame(labels), pd.DataFrame(history)


def _events_by_trade(events: list[dict]) -> dict[str, dict]:
    found = {}
    for event in events:
        for trade_id in event["component_trade_ids"]:
            found[trade_id] = event
    return found


def _score(events: list[dict], labels: pd.DataFrame, cohort: str) -> dict:
    rows = labels[labels["cohort"].eq(cohort)]
    found = _events_by_trade(events)
    expected = rows[rows["should_alert"]]
    recalled = sum(trade_id in found for trade_id in expected["trade_id"])
    false_direction = 0
    false_positive = 0
    considered = []
    for event in events:
        ids = event["component_trade_ids"]
        matched = rows[rows["trade_id"].isin(ids)]
        if matched.empty or not bool(matched["should_alert"].any()):
            # 别的时段的事件不记入这一段
            if labels[labels["trade_id"].isin(ids)]["cohort"].eq(cohort).any() and not bool(matched["should_alert"].any()):
                false_positive += 1
            continue
        if not matched["cohort"].eq(cohort).any():
            continue
        considered.append(event)
        if event["direction"] in {"buy", "sell"}:
            truth = set(matched["true_direction"])
            if truth != {event["direction"]}:
                false_direction += 1
    split_false = 0
    for event in considered:
        matched = rows[rows["trade_id"].isin(event["component_trade_ids"])]
        if event["possible_split"] and not bool(matched["true_split"].all()):
            split_false += 1
    alerts = max(1, len(considered))
    return {
        "labels": int(len(rows)),
        "expected_alerts": int(len(expected)),
        "recalled": int(recalled),
        "recall": 1.0 if expected.empty else recalled / len(expected),
        "events": len(considered),
        "false_positive": false_positive,
        "false_positive_rate": false_positive / alerts,
        "false_direction": false_direction,
        "false_direction_rate": false_direction / alerts,
        "split_false_positive": split_false,
    }


def _baseline_events(trades: pd.DataFrame, floor: float) -> list[dict]:
    records = {}
    cancelled = set()
    ordered = trades.sort_values("timestamp")
    for _, row in ordered.iterrows():
        if row.get("asset_class") == "option":
            continue
        tid = str(row["trade_id"])
        action = str(row.get("update") or "")
        if action == "cancel":
            cancelled.add(tid)
            records.pop(tid, None)
            continue
        if tid in cancelled or tid in records:
            continue
        records[tid] = row
    if not records:
        return []
    frame = pd.DataFrame(records.values()).set_index("timestamp").sort_index()
    classified = alpaca_data.classify(frame)
    events = []
    for tid, row in records.items():
        stamp = row["timestamp"]
        if stamp not in classified.index:
            continue
        item = classified.loc[stamp]
        if isinstance(item, pd.DataFrame):
            item = item.iloc[-1]
        notional = float(item["dollars"])
        if notional < floor:
            continue
        side = int(item["side"])
        events.append({
            "event_id": f"baseline:{tid}",
            "component_trade_ids": [tid],
            "direction": {1: "buy", -1: "sell"}.get(side, "unknown"),
            "possible_split": False,
            "notional": notional,
            "source": "alpaca_data.classify",
        })
    return events


def run_synthetic_evaluation(config: LargeTradeConfig | None = None) -> dict:
    config = config or LargeTradeConfig(feed="sip", realtime=False)
    trades, quotes, labels, history = build_synthetic()
    result = detect(trades, quotes, config, MarketMetadata(history=history), flush=True)
    without_future_quote = quotes[quotes["timestamp"] <= _ny("2024-06-03 12:10:00")].copy()
    held_out = detect(trades[trades["trade_id"].ne("lookahead") | trades["timestamp"].le(_ny("2024-06-03 12:10:00"))],
                      without_future_quote, config, MarketMetadata(history=history[history["timestamp"] < SPLIT]), flush=True)
    # 上面的对照只验证 lookahead 那一笔的方向不被之后的报价改变。
    main_hit = _events_by_trade(result.events).get("lookahead", {})
    alt_hit = _events_by_trade(held_out.events).get("lookahead", {})
    quote_stable = main_hit.get("direction") == alt_hit.get("direction") == "buy"
    history_past = history[history["timestamp"] < _ny("2024-06-03 15:00:05")]
    past_only = detect(trades[trades["trade_id"].eq("pct-hit")], quotes, config, MarketMetadata(history=history_past), flush=True)
    with_future = detect(trades[trades["trade_id"].eq("pct-hit")], quotes, config, MarketMetadata(history=history), flush=True)
    percentile_stable = bool(past_only.events and with_future.events and past_only.events[0]["threshold"]["percentile_hit"]
                             and with_future.events[0]["threshold"]["percentile_hit"])
    detector = {name: _score(result.events, labels, name) for name in ("discovery", "validation")}
    stock_labels = labels[~labels["trade_id"].isin(["call", "put", "naked-option"])].copy()
    baseline = {name: _score(_baseline_events(trades, config.stock_min_notional), stock_labels, name)
                for name in ("discovery", "validation")}
    known = []
    found = _events_by_trade(result.events)
    if "coin-0" in found and found["coin-0"]["possible_split"] and "coin-1" in found["coin-0"]["component_trade_ids"]:
        known.append({
            "case": "coincidental_adjacent_prints",
            "what": "两笔同向大单相距 200 毫秒被标成可能拆单，算法不能证明它们属于同一机构。",
            "detected_possible_split": True,
            "true_split": False,
        })
    known.append({
        "case": "percentile_cold_start",
        "what": "同一时段历史样本少于 min_history 时，只用绝对金额，分位阈值标成不可用。",
        "percentile_available_requires": config.min_history,
    })
    put_event = found.get("put")
    return {
        "method": "grok_large_trade_v1",
        "baseline": "alpaca_data.classify tick rule + stock_min_notional",
        "contract_version": "2026-12-21",
        "research_only": True,
        "not_a_trade_instruction": True,
        "no_sqm_weight_change": True,
        "secrets_read": False,
        "resident_service": False,
        "discord": False,
        "orders": False,
        "discovery": {"detector": detector["discovery"], "baseline": baseline["discovery"]},
        "validation": {"detector": detector["validation"], "baseline": baseline["validation"]},
        "detector_vs_baseline": {
            "detector_false_direction": detector["discovery"]["false_direction"] + detector["validation"]["false_direction"],
            "baseline_false_direction": baseline["discovery"]["false_direction"] + baseline["validation"]["false_direction"],
            "detector_recall": {"discovery": detector["discovery"]["recall"], "validation": detector["validation"]["recall"]},
            "baseline_recall": {"discovery": baseline["discovery"]["recall"], "validation": baseline["validation"]["recall"]},
            "note": "基线会用 tick rule 给价差内、竞价和场外成交标方向；本检测器这些情况保持 unknown。基线不聚合拆单，也不看期权逐笔。",
        },
        "no_lookahead_quote": quote_stable,
        "no_lookahead_percentile": percentile_stable,
        "option_bias_claimed": bool(put_event and put_event["option"]["directional_bias_claimed"]),
        "option_structure_hint": None if not put_event else put_event["option"]["structure_hint"],
        "known_failure_cases": known,
        "coverage": result.coverage,
        "event_count": len(result.events),
    }
