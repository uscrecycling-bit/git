"""Alpaca free-tier feeds, SIP delay, IEX cap, and holiday quiet mode."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd

from quant_lab import alpaca_tier as tier
from quant_lab.iex_live_stream import IEX_URL, IexLiveStream
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT


def setup_function():
    tier.reset_for_tests()


def test_env_free_selects_iex_and_indicative(monkeypatch):
    monkeypatch.setenv("SQRC_ALPACA_TIER", "free")
    assert tier.is_free() is True
    assert tier.stock_feed() == "iex"
    assert tier.option_feed() == "indicative"
    assert tier.option_ws_allowed() is False
    assert PRODUCTION_WEIGHT == 0.0


def test_auto_detects_subscription_errors(monkeypatch):
    monkeypatch.setenv("SQRC_ALPACA_TIER", "auto")
    assert tier.is_free() is False
    assert tier.note_http(403, "subscription does not permit querying OPRA data")
    assert tier.is_free() is True
    assert tier.option_feed() == "indicative"
    tier.reset_for_tests()
    assert tier.note_http(403, "subscription does not permit querying recent SIP data")
    assert tier.stock_feed() == "iex"


def test_iex_cap_is_30():
    names = [f"S{i}" for i in range(40)]
    assert len(tier.iex_cap(names)) == 30


def test_sip_history_end_is_at_least_15_minutes_old(monkeypatch):
    monkeypatch.setenv("SQRC_ALPACA_TIER", "free")
    end = tier.sip_history_end(datetime.now(timezone.utc))
    assert datetime.now(timezone.utc) - end >= timedelta(minutes=15)


def test_iex_stream_url_and_cap():
    assert IEX_URL.endswith("/v2/iex")
    stream = IexLiveStream()
    stream.set_symbols([f"T{i}" for i in range(40)])
    assert len(stream._symbols) == 30


def test_holiday_prepare_does_not_need_live_session(monkeypatch):
    monkeypatch.setenv("SQRC_ALPACA_TIER", "free")
    from quant_lab import live_tape as lt

    tape = lt.Tape(["SPY"])
    text = tape.feed_status_text()
    assert "免费档" in text
    assert "延迟" in text
