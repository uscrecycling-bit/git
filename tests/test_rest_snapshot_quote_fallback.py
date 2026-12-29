"""Live OPRA REST snapshot fallback for far-dated / unsubscribed option prints."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import live_window as lw  # noqa: E402
from quant_lab import alpaca_data as ad  # noqa: E402
from quant_lab import live_tape as lt  # noqa: E402
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT  # noqa: E402

DAY = pd.Timestamp.now(tz=ad.NY).strftime("%Y-%m-%d")
BOUNDS = (pd.Timestamp(f"{DAY} 09:30", tz=ad.NY), pd.Timestamp(f"{DAY} 16:00", tz=ad.NY))
FAR_PUT = "AVGO270917P00330000"
FAR_CALL = "AVGO271217C00560000"


def make_tape(tmp_path: Path) -> lt.Tape:
    t = lt.Tape(["AVGO"])
    t.nbbo_dir = tmp_path / "nbbo"
    t.dark_dir = tmp_path / "dark"
    t.ocim01_dir = tmp_path / "ocim01"
    t.reset_stock(DAY, BOUNDS)
    t.reset_option(DAY, BOUNDS)
    t.paths = {"AVGO": pd.Series([350.0], index=[BOUNDS[0]])}
    t.set_watchlist(["AVGO", "QQQ", "SPY", "NVDA"])
    t.option_live = lambda: True
    t.active = lambda: True
    t.enable_rest_snapshot_fallback()
    return t


def snapshot_payload(symbol: str, bid: float, ask: float, quote_ns: int) -> dict:
    return {
        "snapshots": {
            symbol: {
                "latestQuote": {
                    "bp": bid,
                    "ap": ask,
                    "t": pd.Timestamp(int(quote_ns), tz="UTC").isoformat(),
                    "bs": 8,
                    "as": 9,
                },
                "impliedVolatility": 0.412,
                "greeks": {
                    "delta": -0.37,
                    "gamma": 0.012,
                    "theta": -0.08,
                    "vega": 0.21,
                    "rho": -0.04,
                },
            }
        }
    }


class FakeHttp:
    def __init__(self, payload=None, error=None):
        self.payload = payload or {}
        self.error = error
        self.calls = 0
        self.seen: list[list[str]] = []

    def __call__(self, symbols, timeout=2.0):
        self.calls += 1
        self.seen.append(list(symbols))
        if self.error is not None:
            raise self.error
        snaps = (self.payload.get("snapshots") or {})
        return {"snapshots": {s: snaps[s] for s in symbols if s in snaps}}


def live_trade(tape: lt.Tape, symbol: str, price: float, size: int, age_s: float = 1.0, multi: bool = False):
    ns = time.time_ns() - int(age_s * 1_000_000_000)
    found = tape.option_trade({
        "symbol": symbol,
        "premium": price * size * 100,
        "size": size,
        "multi": multi,
        "time": pd.Timestamp(ns, tz="UTC").isoformat(),
        "price": price,
        "codes": "f" if multi else "",
    })
    assert found is not None
    tape.options.add([found])
    key = found[0]
    for row in tape.options.all():
        if (row.get("symbol"), row.get("ns"), row.get("price"), row.get("size")) == key:
            return row
    return found[1]


def test_production_weight_stays_zero():
    assert PRODUCTION_WEIGHT == 0.0
    assert lw.OCIM_V3_WEIGHT == 0.0
    assert lt.REST_SNAPSHOT_SOURCE == "snapshot"


def test_live_missing_quote_uses_rest_snapshot_and_resolves_direction(tmp_path):
    tape = make_tape(tmp_path)
    row = live_trade(tape, FAR_PUT, price=12.40, size=250)
    assert row["q"][0] is None and row["side"] == "unk"
    quote_ns = int(row["ns"]) - 80_000_000  # causal snapshot: quote_ts <= trade_ts
    http = FakeHttp(snapshot_payload(FAR_PUT, bid=12.10, ask=12.40, quote_ns=quote_ns))
    tape.rest_snapshots.http = http

    filled = tape.fill_rest_snapshot_fallback([row])
    assert filled == 1
    assert http.calls == 1
    assert row["q"][0] == 12.10 and row["q"][1] == 12.40
    assert row["quote_source"] == "snapshot"
    assert row["quote_age_ms"] == 80
    assert row["iv"] == 0.412
    assert row["delta"] == -0.37
    assert row["greeks"]["vega"] == 0.21
    assert row["side"] == "bear"  # put lifted at the ask

    tape.record_ocim01_trades([{
        "symbol": FAR_PUT, "premium": 12.40 * 250 * 100, "size": 250, "multi": False,
        "time": row["ns"], "price": 12.40, "codes": "", "trade_id": "live-1",
    }], received_at=row["ns"] + 10)
    tape.made = (-1, 0.0, -1)
    tape.combine()
    slim = tape.state()["options"][0]
    assert slim["bid"] == 12.10 and slim["ask"] == 12.40
    assert slim["quote_source"] == "snapshot"
    assert slim["iv"] == 0.412 and slim["delta"] == -0.37
    assert slim["ocim_direction"] == "BEAR"
    assert slim["side"] == "bear"

    rec = next(iter(tape.ocim01.values()))
    assert rec["bid"] == 12.10 and rec["ask"] == 12.40
    assert rec["quote_source"] == "snapshot"
    assert rec["iv"] == 0.412 and rec["delta"] == -0.37
    assert rec["greeks"]["rho"] == -0.04
    tape.persist_ocim01_sidecar(force=True)
    from quant_lab.ocim_v3.recording import load_jsonl
    saved = load_jsonl(tmp_path / "ocim01" / f"{DAY}.jsonl")
    assert any(x.get("quote_source") == "snapshot" and x.get("bid") == 12.10 for x in saved)


def test_repeat_hits_within_ttl_reuse_one_http_call(tmp_path):
    tape = make_tape(tmp_path)
    row = live_trade(tape, FAR_CALL, price=8.80, size=300)
    quote_ns = int(row["ns"]) - 40_000_000
    http = FakeHttp(snapshot_payload(FAR_CALL, bid=8.50, ask=8.80, quote_ns=quote_ns))
    tape.rest_snapshots.http = http

    assert tape.fill_rest_snapshot_fallback([row]) == 1
    row["iv"] = None
    row["delta"] = None
    assert tape.fill_rest_snapshot_fallback([row]) == 1
    tape.fill_rest_snapshot_fallback([row])
    assert http.calls == 1
    assert tape.rest_snapshots.http_calls == 1


def test_delayed_live_print_uses_rest_snapshot_within_poll_window(tmp_path):
    tape = make_tape(tmp_path)
    row = live_trade(tape, FAR_PUT, price=12.40, size=250, age_s=45.0)
    quote_ns = int(row["ns"]) + 80_000_000  # latest snapshot is after the delayed print
    http = FakeHttp(snapshot_payload(FAR_PUT, bid=12.10, ask=12.40, quote_ns=quote_ns))
    tape.rest_snapshots.http = http

    filled = tape.fill_rest_snapshot_fallback([row])
    assert filled == 1  # Greeks may still fill
    assert http.calls == 1
    assert row["q"][0] is None and row["side"] == "unk"
    assert row.get("post_trade_quote", {}).get("quote_ts") == quote_ns


def test_historical_or_replay_trade_does_not_call_rest_snapshot(tmp_path):
    tape = make_tape(tmp_path)
    http = FakeHttp(snapshot_payload(FAR_PUT, bid=12.10, ask=12.40, quote_ns=time.time_ns()))
    tape.rest_snapshots.http = http

    stale = live_trade(tape, FAR_PUT, price=12.40, size=250, age_s=180.0)
    assert tape.fill_rest_snapshot_fallback([stale]) == 0
    assert http.calls == 0
    assert stale["q"][0] is None and stale["side"] == "unk"

    tape.replay_history = True
    fresh = live_trade(tape, FAR_CALL, price=8.80, size=300, age_s=1.0)
    assert tape.fill_rest_snapshot_fallback([fresh]) == 0
    assert http.calls == 0
    assert fresh["side"] == "unk"

    tape.replay_history = False
    delayed = live_trade(tape, FAR_PUT, price=12.40, size=250, age_s=45.0)
    tape.record_ocim01_trades([{
        "symbol": FAR_PUT, "premium": 12.40 * 250 * 100, "size": 250, "multi": False,
        "time": delayed["ns"], "price": 12.40, "codes": "", "trade_id": "restart-1",
    }], received_at=int(delayed["ns"]) + 10)
    tape.persist_ocim01_sidecar(force=True)

    restarted = make_tape(tmp_path)  # reset_option already restores today's OCIM-01 sidecar
    restart_http = FakeHttp(snapshot_payload(FAR_PUT, bid=12.10, ask=12.40, quote_ns=time.time_ns()))
    restarted.rest_snapshots.http = restart_http
    missing = [r for r in restarted.options.all() if r.get("symbol") == FAR_PUT]
    assert missing and missing[0]["q"][0] is None
    restarted.restore_option_prints_from_ocim01()
    restarted.fill_rest_snapshot_fallback()
    assert restart_http.calls == 0
    missing = [r for r in restarted.options.all() if r.get("symbol") == FAR_PUT]
    assert missing and missing[0]["q"][0] is None and missing[0]["side"] == "unk"


def test_rest_timeout_degrades_to_unknown_without_crashing(tmp_path):
    tape = make_tape(tmp_path)
    row = live_trade(tape, FAR_PUT, price=12.40, size=250)
    tape.rest_snapshots.http = FakeHttp(error=TimeoutError("snapshot timed out"))
    filled = tape.fill_rest_snapshot_fallback([row])
    assert filled == 0
    assert row["q"][0] is None and row["q"][1] is None
    assert row["side"] == "unk"
    tape.made = (-1, 0.0, -1)
    tape.combine()
    slim = tape.state()["options"][0]
    assert slim["side"] == "unk"
    assert slim["ocim_direction"] in (None, "", "UNKNOWN")
    assert slim["bid"] is None and slim["ask"] is None


def test_post_trade_snapshot_does_not_set_direction(tmp_path):
    tape = make_tape(tmp_path)
    row = live_trade(tape, FAR_PUT, price=12.40, size=250)
    quote_ns = int(row["ns"]) + 80_000_000
    tape.rest_snapshots.http = FakeHttp(snapshot_payload(FAR_PUT, bid=12.10, ask=12.40, quote_ns=quote_ns))
    tape.fill_rest_snapshot_fallback([row])
    assert row["q"][0] is None
    assert row["side"] == "unk"
    assert row.get("iv") == 0.412
