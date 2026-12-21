import json

import pandas as pd
import pytest

from quant_lab.large_trade import (
    EVENT_FIELDS, LargeTradeBook, LargeTradeConfig, MarketMetadata, detect, parse_option_symbol, validate_event,
)


def ny(text):
    return pd.Timestamp(text, tz="America/New_York")


def frame(rows):
    return pd.DataFrame(rows)


def stock(trade_id, at, price, size, bid, ask, **extra):
    trade = {"symbol": "ZZZ", "timestamp": ny(at), "price": price, "size": size, "exchange": "Q",
             "conditions": [], "trade_id": trade_id, "asset_class": "stock", **extra}
    quote = None if bid is None else {"symbol": "ZZZ", "timestamp": ny(at) - pd.Timedelta(milliseconds=20),
                                      "bid": bid, "ask": ask}
    return trade, quote


def test_quote_match_buy_sell_and_unknown_inside_spread():
    buy, buy_q = stock("b", "2024-06-03 10:00:00", 100, 20_000, 99.8, 100)
    sell, sell_q = stock("s", "2024-06-03 10:05:00", 99, 20_000, 99, 99.2)
    inside, inside_q = stock("i", "2024-06-03 10:10:00", 100.05, 20_000, 100, 100.1)
    result = detect(frame([buy, sell, inside]), frame([buy_q, sell_q, inside_q]))
    got = {event["component_trade_ids"][0]: event for event in result.events}
    assert got["b"]["direction"] == "buy" and got["b"]["direction_confidence"] == "high"
    assert got["s"]["direction"] == "sell"
    assert got["i"]["direction"] == "unknown" and got["i"]["direction_reason"] == "inside_spread"
    assert all(event["institutional_flow_claim"] is False for event in result.events)
    for event in result.events:
        validate_event(event)


def test_future_quote_is_not_used():
    trade, old = stock("t", "2024-06-03 12:10:00", 100, 20_000, 99.4, 99.5)
    future = {"symbol": "ZZZ", "timestamp": ny("2024-06-03 12:10:00.005"), "bid": 100.0, "ask": 100.2}
    result = detect(frame([trade]), frame([old, future]))
    assert result.events[0]["direction"] == "buy"
    assert result.events[0]["direction_reason"] == "at_or_above_ask"


def test_missing_or_stale_quote_stays_unknown():
    bare, _ = stock("bare", "2024-06-03 10:20:00", 50, 30_000, None, None)
    stale, quote = stock("stale", "2024-06-03 10:30:00", 80, 20_000, 79.5, 80)
    quote["timestamp"] = ny("2024-06-03 10:29:50")
    result = detect(frame([bare, stale]), frame([quote]))
    reasons = {event["component_trade_ids"][0]: event["direction_reason"] for event in result.events}
    assert reasons == {"bare": "no_quote", "stale": "stale_quote"}


def test_duplicate_cancel_and_correction_are_not_double_counted():
    trade, quote = stock("dup", "2024-06-03 10:40:00", 90, 20_000, 89.8, 90)
    cancelled, cancelled_q = stock("gone", "2024-06-03 10:50:00", 70, 20_000, 69.8, 70)
    cancel = {**cancelled, "timestamp": ny("2024-06-03 10:50:00.010"), "update": "cancel"}
    early_cancel = {**cancelled, "trade_id": "early", "timestamp": ny("2024-06-03 10:49:00"), "update": "cancel"}
    late = {**cancelled, "trade_id": "early", "timestamp": ny("2024-06-03 10:49:01")}
    corrected, corrected_q = stock("fix", "2024-06-03 10:55:00", 90, 20_000, 89.8, 90)
    smaller = {**corrected, "timestamp": ny("2024-06-03 10:55:00.100"), "size": 10, "update": "correction"}
    result = detect(frame([trade, trade, cancelled, cancel, early_cancel, late, corrected, smaller]),
                    frame([quote, cancelled_q, corrected_q]))
    ids = [trade_id for event in result.events for trade_id in event["component_trade_ids"]]
    assert ids.count("dup") == 1
    assert "gone" not in ids and "early" not in ids and "fix" not in ids
    assert result.coverage["duplicates"] == 1
    assert result.coverage["cancels"] == 2


def test_auction_off_exchange_and_special_have_no_direction():
    rows, quotes = [], []
    for trade_id, extra in (("auc", {"conditions": ["6"]}), ("off", {"exchange": "D"}), ("avg", {"conditions": ["W"]})):
        trade, quote = stock(trade_id, "2024-06-03 11:10:00", 60, 20_000, 59.8, 60)
        trade.update(extra)
        trade["timestamp"] = ny("2024-06-03 11:10:00") + pd.Timedelta(minutes=len(rows))
        quote["timestamp"] = trade["timestamp"] - pd.Timedelta(milliseconds=20)
        rows.append(trade)
        quotes.append(quote)
    result = detect(frame(rows), frame(quotes))
    got = {event["component_trade_ids"][0]: event for event in result.events}
    assert got["auc"]["direction"] == "unknown" and got["auc"]["venue_class"] == "auction"
    assert got["avg"]["direction"] == "unknown" and got["avg"]["venue_class"] == "special"
    assert got["off"]["direction"] == "buy" and got["off"]["direction_confidence"] == "low"
    assert got["off"]["venue_class"] == "off_exchange"
    assert got["off"]["windows"]["1m"]["active_net"] == 0
    assert got["off"]["windows"]["1m"]["unknown_notional"] == pytest.approx(got["off"]["notional"])


def test_consecutive_prints_aggregate_without_claiming_one_institution():
    rows, quotes = [], []
    for index, delta in enumerate((0, 100, 200)):
        trade, quote = stock(f"p{index}", "2024-06-03 11:40:00", 25, 16_000, 24.9, 25)
        trade["timestamp"] = ny("2024-06-03 11:40:00") + pd.Timedelta(milliseconds=delta)
        quote["timestamp"] = trade["timestamp"] - pd.Timedelta(milliseconds=10)
        rows.append(trade)
        quotes.append(quote)
    sell, sell_q = stock("other", "2024-06-03 11:40:00.300", 25, 16_000, 25, 25.1)
    far, far_q = stock("far", "2024-06-03 11:40:02", 25, 40_000, 24.9, 25)
    result = detect(frame(rows + [sell, far]), frame(quotes + [sell_q, far_q]))
    split = [event for event in result.events if event["possible_split"]]
    assert len(split) == 1
    assert split[0]["notional"] == pytest.approx(1_200_000)
    assert "不能证明同一机构" in split[0]["split_disclaimer"]
    assert "other" not in {trade_id for event in result.events for trade_id in event["component_trade_ids"]}
    assert any(event["component_trade_ids"] == ["far"] and not event["possible_split"] for event in result.events)


def test_option_requires_quote_and_multiplier_and_does_not_call_direction():
    contract = "ZZZ240621C00100000"
    at = ny("2024-06-03 14:00:00")
    trade = {"symbol": contract, "timestamp": at, "price": 5, "size": 600, "exchange": "C",
             "trade_id": "call", "asset_class": "option", "multiplier": 100}
    quote = {"symbol": contract, "timestamp": at - pd.Timedelta(milliseconds=10), "bid": 4.9, "ask": 5}
    put = {**trade, "symbol": "ZZZ240621P00100000", "trade_id": "put", "timestamp": at + pd.Timedelta(seconds=1)}
    put_q = {**quote, "symbol": put["symbol"], "timestamp": put["timestamp"] - pd.Timedelta(milliseconds=10)}
    naked = {**trade, "trade_id": "naked", "timestamp": at + pd.Timedelta(minutes=1)}
    unverified = {**trade, "trade_id": "nomult", "multiplier": None, "timestamp": at + pd.Timedelta(minutes=2)}
    result = detect(frame([trade, put, naked, unverified]), frame([quote, put_q]))
    assert [event["trade_id"] if False else event["component_trade_ids"][0] for event in result.events] == ["call", "put"]
    assert result.events[0]["notional"] == pytest.approx(300_000)
    assert result.events[0]["option"]["right"] == "call"
    assert result.events[0]["option"]["directional_bias_claimed"] is False
    assert result.events[0]["option"]["structure_hint"] == "unknown"
    assert result.events[1]["option"]["structure_hint"] == "possible_combo_or_hedge"
    reasons = {item["trade_id"]: item["reason"] for item in result.withheld}
    assert reasons["naked"] == "option_without_quote"
    assert reasons["nomult"] == "option_multiplier_unverified"
    assert parse_option_symbol(contract)["strike"] == 100


def test_chain_snapshot_is_rejected():
    snap = frame([{"symbol": "ZZZ", "oi": 10, "open_interest": 10, "strike": 100}])
    result = detect(snap, None)
    assert result.events == []
    assert result.coverage["options_status"] == "rejected_chain_snapshot"


def test_percentile_ignores_future_seed_and_current_print():
    history = [{"symbol": "PCT", "timestamp": ny("2024-06-02 15:00:00") + pd.Timedelta(seconds=i),
                "notional": float(10_000 + i * (190_000 / 79))} for i in range(80)]
    future = {"symbol": "PCT", "timestamp": ny("2024-06-04 15:00:00"), "notional": 50_000_000}
    hit, hit_q = stock("hit", "2024-06-03 15:00:05", 10, 19_900, 9.9, 10)
    hit["symbol"] = hit_q["symbol"] = "PCT"
    miss, miss_q = stock("miss", "2024-06-03 15:00:20", 10, 10_000, 9.9, 10)
    miss["symbol"] = miss_q["symbol"] = "PCT"
    meta = MarketMetadata(history=frame(history + [future]))
    result = detect(frame([hit, miss]), frame([hit_q, miss_q]), metadata=meta)
    got = {event["component_trade_ids"][0]: event for event in result.events}
    assert set(got) == {"hit"}
    assert got["hit"]["threshold"]["percentile_hit"] is True
    assert got["hit"]["threshold"]["absolute_hit"] is False
    cold = MarketMetadata(history=frame(history[:10]))
    assert detect(frame([hit]), frame([hit_q]), metadata=cold).events == []


def test_liquidity_and_volatility_raise_the_floor():
    trade, quote = stock("t", "2024-06-03 10:00:00", 100, 15_000, 99.8, 100)
    meta = MarketMetadata(adv={"ZZZ": 2_000}, reference_adv=1_000, vol={"ZZZ": 0.4}, reference_vol=0.2)
    config = LargeTradeConfig(calibrate_liquidity=True)
    assert detect(frame([trade]), frame([quote]), config, meta).events == []
    assert detect(frame([trade]), frame([quote])).events


def test_windows_do_not_include_future_prints_and_rvol_gap_is_explicit():
    first, first_q = stock("a", "2024-06-03 10:00:00", 100, 100, 99.8, 100)
    second, second_q = stock("b", "2024-06-03 10:00:30", 99, 20_000, 99, 99.2)
    future, future_q = stock("c", "2024-06-03 10:03:00", 101, 20_000, 100.8, 101)
    meta = MarketMetadata(rvol_baseline={(symbol, minute): 500_000 for symbol, minute in
                                        (("ZZZ", 9 * 60 + 59), ("ZZZ", 10 * 60), ("ZZZ", 10 * 60 + 1),
                                         ("ZZZ", 10 * 60 + 2), ("ZZZ", 10 * 60 + 3))})
    result = detect(frame([first, second, future]), frame([first_q, second_q, future_q]), metadata=meta)
    event = next(item for item in result.events if item["component_trade_ids"] == ["b"])
    assert event["windows"]["1m"]["print_count"] == 2
    assert event["windows"]["1m"]["sell_notional"] == pytest.approx(1_980_000)
    assert event["windows"]["1m"]["buy_notional"] == pytest.approx(10_000)
    assert event["windows"]["5m"]["print_count"] == 2
    assert event["windows"]["1m"]["rvol_gap"] is False
    no_base = detect(frame([second]), frame([second_q]))
    assert no_base.events[0]["windows"]["1m"]["rvol"] is None
    assert no_base.events[0]["windows"]["1m"]["rvol_gap"] is True


def test_feed_session_and_naive_timezone_labels():
    trade, quote = stock("t", "2024-06-03 08:00:00", 100, 20_000, 99.8, 100)
    trade["conditions"] = ["T"]
    trade["timestamp"] = pd.Timestamp("2024-06-03 08:00:00")
    quote["timestamp"] = pd.Timestamp("2024-06-03 07:59:59")
    result = detect(frame([trade]), frame([quote]), LargeTradeConfig(feed="iex", realtime=False))
    event = result.events[0]
    assert event["session"] == "premarket"
    assert event["coverage"]["feed_scope"] == "iex_only_not_consolidated"
    assert event["coverage"]["timezone_assumed"] is True
    assert event["direction"] == "buy"
    assert set(EVENT_FIELDS).issubset(event)


def test_book_is_idempotent_throttled_and_retracts_without_secrets():
    trade, quote = stock("t", "2024-06-03 10:00:00", 100, 20_000, 99.8, 100)
    other, other_q = stock("u", "2024-06-03 10:00:10", 101, 20_000, 100.8, 101)
    later, later_q = stock("v", "2024-06-03 10:02:00", 102, 20_000, 101.8, 102)
    book = LargeTradeBook(LargeTradeConfig(rate_limit_per_minute=1))
    asof = ny("2024-06-03 10:00:05")
    pending = book.update(frame([trade]), frame([quote]), asof=trade["timestamp"], flush=False)
    assert pending["events"] == [] and pending["pending_trade_ids"] == ["t"]
    first = book.update(asof=asof, flush=False)
    assert [event["component_trade_ids"] for event in first["events"]] == [["t"]]
    again = book.update(frame([trade]), frame([quote]), asof=asof, flush=False)
    assert again["events"] == [] and again["retractions"] == []
    limited = book.update(frame([other]), frame([other_q]), asof=ny("2024-06-03 10:00:12"), flush=False)
    assert limited["events"] == [] and limited["throttled"][0]["delivery"] == "throttled"
    third = book.update(frame([later]), frame([later_q]), asof=ny("2024-06-03 10:02:05"), flush=False)
    assert [event["component_trade_ids"] for event in third["events"]] == [["v"]]
    cancel = book.update(frame([{**trade, "update": "cancel", "timestamp": ny("2024-06-03 10:03:00")}]),
                         asof=ny("2024-06-03 10:03:01"), flush=True)
    assert cancel["retractions"] and cancel["retractions"][0]["replaces_event_id"]
    state = book.state_dict()
    text = json.dumps(state)
    assert "APCA" not in text and "SECRET" not in text
    restored = LargeTradeBook.from_state(json.loads(text), LargeTradeConfig(rate_limit_per_minute=1))
    quiet = restored.update(asof=ny("2024-06-03 10:03:01"), flush=True)
    assert quiet["events"] == [] and quiet["retractions"] == []


def test_tick_rule_fallback_is_low_confidence_and_opt_in():
    trade, quote = stock("t", "2024-06-03 10:00:00", 100, 100, 99.8, 100.2)
    nxt, nxt_q = stock("n", "2024-06-03 10:00:01", 100.05, 20_000, 99.9, 100.2)
    result = detect(frame([trade, nxt]), frame([quote, nxt_q]), LargeTradeConfig(inside_spread_policy="tick_rule"))
    event = next(item for item in result.events if item["component_trade_ids"] == ["n"])
    assert event["direction"] == "buy"
    assert event["direction_method"] == "tick_rule"
    assert event["direction_confidence"] == "low"
