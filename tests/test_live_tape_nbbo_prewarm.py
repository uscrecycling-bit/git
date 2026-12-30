"""Pre-trade OPRA snapshot warming, causal quote lookup, and NBBO sidecar persistence."""
from __future__ import annotations

import io
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from quant_lab import alpaca_data as ad
from quant_lab import live_nbbo as nbbo
from quant_lab import live_tape as lt
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT

DAY = "2026-12-23"
BOUNDS = (pd.Timestamp(f"{DAY} 09:30", tz=ad.NY), pd.Timestamp(f"{DAY} 16:00", tz=ad.NY))
AT = "2026-12-23T15:00:00.500000000Z"


def make_tape(tmp_path: Path | None = None) -> lt.Tape:
    t = lt.Tape(["SPY"])
    t.reset_stock(DAY, BOUNDS)
    t.reset_option(DAY, BOUNDS)
    t.paths = {
        "NVDA": pd.Series([200.0], index=[BOUNDS[0]]),
        "SPY": pd.Series([700.0], index=[BOUNDS[0]]),
        "QQQ": pd.Series([500.0], index=[BOUNDS[0]]),
    }
    t.ratio = {"SPX": 10.0}
    t.set_watchlist(["QQQ", "SPY", "SPX", "NVDA", "TSLA", "IWM", "MU", "GOOGL", "AVGO", "VST", "SMH", "SPCX"])
    if tmp_path is not None:
        t.nbbo_dir = tmp_path / "nbbo"
    return t


def occ(ticker, right, strike, exp="2027-01-15"):
    return f"{ticker}{exp[2:4]}{exp[5:7]}{exp[8:]}{right}{int(round(strike * 1000)):08d}"


def alpaca_quote(bid, ask, ts_ns, bs=12, az=15):
    return {
        "bp": bid,
        "ap": ask,
        "t": pd.Timestamp(int(ts_ns), tz="UTC").isoformat(),
        "bs": bs,
        "as": az,
    }


def snapshot_payload(quotes: dict) -> dict:
    return {"snapshots": {sym: {"latestQuote": q} for sym, q in quotes.items()}}


def trade_leg(tape, ticker, right, strike, price, size, ns, multi=True):
    symbol = occ(ticker, right, strike)
    found = tape.option_trade({
        "symbol": symbol, "premium": price * size * 100, "size": size, "multi": multi,
        "time": pd.Timestamp(ns, tz="UTC").isoformat(), "price": price, "codes": "f",
    })
    assert found is not None
    tape.options.add([found])
    return found[1]


def combine(tape):
    tape.made = (-1, 0.0)
    tape.combine()
    return tape.orders


def test_production_weight_stays_zero():
    assert PRODUCTION_WEIGHT == 0.0


def test_snapshot_prewarmer_parses_latest_quote_into_causal_history():
    tape = make_tape()
    ns = lt.sides.trade_ns(AT)
    q_ns = ns - 80_000_000
    n = tape.ingest_snapshot_quotes(snapshot_payload({
        occ("NVDA", "C", 200): alpaca_quote(9.90, 10.10, q_ns),
        occ("NVDA", "C", 210): alpaca_quote(6.00, 6.20, q_ns),
        "BAD": {"latestQuote": {"bp": 1.0}},  # missing ask/ts: skip, never fabricate
    })["snapshots"])
    assert n == 2
    hist = list(tape.quotes[occ("NVDA", "C", 200)])
    assert hist and hist[-1][0] == [9.90, 10.10, q_ns]
    assert tape.quote_sizes[occ("NVDA", "C", 200)] == (12, 15)
    assert occ("NVDA", "C", 200) in tape.quotes
    assert "BAD" not in tape.quotes or not tape.quotes["BAD"]


def test_causal_lookup_keeps_pretrade_quote_after_later_snapshot():
    tape = make_tape()
    trade_ns = lt.sides.trade_ns("2026-12-23T12:35:01.000000000Z")
    pre_ns = lt.sides.trade_ns("2026-12-23T12:35:00.200000000Z")
    post_ns = lt.sides.trade_ns("2026-12-23T12:35:02.000000000Z")
    symbol = occ("NVDA", "C", 200)
    tape.ingest_snapshot_quotes({symbol: {"latestQuote": alpaca_quote(9.90, 10.10, pre_ns)}})
    tape.ingest_snapshot_quotes({symbol: {"latestQuote": alpaca_quote(11.00, 11.20, post_ns)}})
    got = tape.lookup_causal_quote(symbol, trade_ns, max_age_ms=1500)
    assert got == [9.90, 10.10, pre_ns]
    # Quote is 0.8s before the trade, inside the 1.5s gate. The later snapshot must not replace it.
    assert tape.quote(symbol, trade_ns, 10.10, 1500) == [9.90, 10.10, pre_ns]
    fresh_trade = pre_ns + 80_000_000
    assert tape.quote(symbol, fresh_trade, 10.10, 1500) == [9.90, 10.10, pre_ns]
    future_only = tape.lookup_causal_quote(symbol, pre_ns - 1, max_age_ms=5000)
    assert future_only is None


def test_prewarm_fetches_watchlist_snapshots_with_strike_band(monkeypatch):
    tape = make_tape()
    tape.option_live = lambda: True
    seen = []

    def fake_get(url, params, session=None):
        seen.append((url, dict(params)))
        root = url.rsplit("/", 1)[-1]
        ns = lt.sides.trade_ns(AT) - 50_000_000
        if root == "NVDA":
            return snapshot_payload({occ("NVDA", "C", 200): alpaca_quote(9.90, 10.10, ns)})
        if root in {"SPX", "SPXW"}:
            return snapshot_payload({f"{root}270115C07000000": alpaca_quote(20.0, 20.4, ns)})
        return {"snapshots": {}}

    monkeypatch.setattr(lt.ad, "_get", fake_get)
    stored = tape.prewarm_chain(session=object())
    assert stored >= 1
    urls = [u for u, _ in seen]
    assert any(u.endswith("/snapshots/NVDA") for u in urls)
    assert any(u.endswith("/snapshots/SPX") for u in urls)
    assert any(u.endswith("/snapshots/SPXW") for u in urls)
    nvda = next(p for u, p in seen if u.endswith("/snapshots/NVDA"))
    assert nvda["feed"] == "opra"
    assert nvda["expiration_date_gte"] == DAY
    assert "strike_price_gte" in nvda and "strike_price_lte" in nvda
    assert tape.lookup_causal_quote(occ("NVDA", "C", 200), lt.sides.trade_ns(AT), max_age_ms=3000)


def test_prewarm_falls_back_without_strike_filter_when_spot_unknown(monkeypatch):
    tape = make_tape()
    tape.option_live = lambda: True
    tape.paths = {}
    seen = []

    def fake_get(url, params, session=None):
        seen.append(dict(params))
        return {"snapshots": {}}

    monkeypatch.setattr(lt.ad, "_get", fake_get)
    tape.prewarm_chain(session=object())
    assert seen
    assert all("strike_price_gte" not in p and "strike_price_lte" not in p for p in seen)


def test_history_replay_does_not_prewarm_live_snapshots(monkeypatch):
    tape = make_tape()
    tape.replay_history = True
    tape.option_live = lambda: True
    monkeypatch.setattr(lt.ad, "_get", lambda *a, **k: (_ for _ in ()).throw(AssertionError("live snapshot on history")))
    assert tape.prewarm_chain(session=object()) == 0


def test_vertical_and_synthetic_need_causal_prewarm_quotes():
    tape = make_tape()
    ns = lt.sides.trade_ns(AT)
    q_ns = ns - 80_000_000
    tape.ingest_snapshot_quotes({
        occ("NVDA", "C", 200): {"latestQuote": alpaca_quote(9.90, 10.10, q_ns)},
        occ("NVDA", "C", 210): {"latestQuote": alpaca_quote(6.00, 6.20, q_ns)},
        occ("NVDA", "P", 200): {"latestQuote": alpaca_quote(8.00, 8.20, q_ns)},
    })
    trade_leg(tape, "NVDA", "C", 200, 10.10, 1500, ns)
    trade_leg(tape, "NVDA", "C", 210, 6.00, 1500, ns)
    vertical = combine(tape)[0]
    assert vertical["ocim_structure"] == "VERTICAL"
    assert vertical["ocim_direction"] == "BULL"

    tape_s = make_tape()
    tape_s.ingest_snapshot_quotes({
        occ("NVDA", "C", 200): {"latestQuote": alpaca_quote(9.90, 10.10, q_ns)},
        occ("NVDA", "P", 200): {"latestQuote": alpaca_quote(8.00, 8.20, q_ns)},
    })
    trade_leg(tape_s, "NVDA", "C", 200, 10.10, 1500, ns)
    trade_leg(tape_s, "NVDA", "P", 200, 8.00, 1500, ns)
    synth = combine(tape_s)[0]
    assert synth["ocim_structure"] in {"SYNTHETIC", "RISK_REVERSAL"}
    assert synth["ocim_direction"] == "BULL"

    tape_u = make_tape()
    trade_leg(tape_u, "NVDA", "C", 200, 10.10, 1500, ns)
    trade_leg(tape_u, "NVDA", "C", 210, 6.00, 1500, ns)
    missing = combine(tape_u)[0]
    assert missing["ocim_direction"] == "UNKNOWN"
    assert missing["ocim_reason"] in {"MISSING_QUOTE", "MISSING_QUOTE_TS"}


def test_post_trade_snapshot_does_not_label_vertical():
    tape = make_tape()
    ns = lt.sides.trade_ns(AT)
    trade_leg(tape, "NVDA", "C", 200, 10.10, 1500, ns)
    trade_leg(tape, "NVDA", "C", 210, 6.00, 1500, ns)
    tape.ingest_snapshot_quotes({
        occ("NVDA", "C", 200): {"latestQuote": alpaca_quote(9.90, 10.10, ns + 40_000_000)},
        occ("NVDA", "C", 210): {"latestQuote": alpaca_quote(6.00, 6.20, ns + 40_000_000)},
    })
    order = combine(tape)[0]
    assert order["ocim_direction"] == "UNKNOWN"


def test_persistence_and_reload_keep_quote_and_ocim(tmp_path):
    tape = make_tape(tmp_path)
    ns = lt.sides.trade_ns(AT)
    q_ns = ns - 80_000_000
    tape.ingest_snapshot_quotes({
        occ("NVDA", "C", 200): {"latestQuote": alpaca_quote(9.90, 10.10, q_ns)},
        occ("NVDA", "C", 210): {"latestQuote": alpaca_quote(6.00, 6.20, q_ns)},
    })
    a = trade_leg(tape, "NVDA", "C", 200, 10.10, 1500, ns)
    b = trade_leg(tape, "NVDA", "C", 210, 6.00, 1500, ns)
    order = combine(tape)[0]
    assert order["ocim_direction"] == "BULL"
    saved = tape.persist_nbbo_sidecar(force=True)
    assert saved >= 2
    path = tape.nbbo_sidecar_path(DAY)
    loaded = nbbo.load_records(path)
    assert loaded
    rec = loaded[nbbo.trade_key(a["symbol"], a["ns"], a["price"], a["size"])]
    assert rec["bid"] == 9.90 and rec["ask"] == 10.10 and rec["quote_ts"] == q_ns
    assert rec["ocim_direction"] == "BULL"
    assert rec["ocim_strategy"] == "VERTICAL"

    restarted = make_tape(tmp_path)
    restarted.load_nbbo_sidecar(DAY)
    # Simulate restart: empty in-memory quote ring, restore from sidecar.
    row_a = trade_leg(restarted, "NVDA", "C", 200, 10.10, 1500, ns)
    row_b = trade_leg(restarted, "NVDA", "C", 210, 6.00, 1500, ns)
    assert row_a["q"][2] == q_ns and row_b["q"][0] == 6.00
    restored = combine(restarted)[0]
    assert restored["ocim_direction"] == "BULL"
    assert restored["quotes"][a["symbol"]][2] == q_ns


def test_reconcile_reload_does_not_wipe_persisted_causal_quote(tmp_path):
    import option_trades_store as os_

    tape = make_tape(tmp_path)
    ns = lt.sides.trade_ns(AT)
    q_ns = ns - 80_000_000
    tape.ingest_snapshot_quotes({
        occ("NVDA", "C", 200): {"latestQuote": alpaca_quote(9.90, 10.10, q_ns)},
        occ("NVDA", "C", 210): {"latestQuote": alpaca_quote(6.00, 6.20, q_ns)},
    })
    trade_leg(tape, "NVDA", "C", 200, 10.10, 1500, ns)
    trade_leg(tape, "NVDA", "C", 210, 6.00, 1500, ns)
    combine(tape)
    tape.persist_nbbo_sidecar(force=True)

    replay = make_tape(tmp_path)
    replay.replay_history = True
    replay.load_nbbo_sidecar(DAY)
    rows_csv = []
    for right, strike, price, size, bid, ask in (
        ("C", 200, 10.10, 1500, 9.90, 10.10),
        ("C", 210, 6.00, 1500, 6.00, 6.20),
    ):
        rows_csv.append(dict(zip(
            os_.COLS,
            [DAY, "10:00:00.500", "NVDA", occ("NVDA", right, strike), "2027-01-15", "看涨",
             strike, price, size, price * size * 100, "是", "f", bid, ask, "不明", 5000, "", "", ""],
            strict=True,
        )))
    buf = io.BytesIO()
    pd.DataFrame(rows_csv).to_csv(buf, index=False)
    replay.archive = lambda box, day: buf.getvalue() if box == "option_trades" else None
    replay.reconcile("option", DAY, BOUNDS)
    replay.apply_persisted_nbbo()
    for row in replay.options.all():
        assert row["q"][0] is not None and row["q"][2] == q_ns
    order = combine(replay)[0]
    assert order["ocim_direction"] == "BULL"


def test_windows_manifest_includes_live_nbbo():
    files = (Path(__file__).resolve().parents[1] / "windows" / "window-files.txt").read_text(encoding="utf-8").split()
    assert "quant_lab/live_nbbo.py" in files


def test_snapshot_params_omit_strikes_without_spot():
    with_spot = nbbo.snapshot_params(DAY, 200.0)
    assert with_spot["strike_price_gte"] < 200 < with_spot["strike_price_lte"]
    bare = nbbo.snapshot_params(DAY, None)
    assert "strike_price_gte" not in bare
