"""Dark-pool direction: keep saved evidence, longer NBBO lookback, ns dedupe, no close-ref guess."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from quant_lab import alpaca_data as ad  # noqa: E402
from quant_lab import dark_side_resolve as dsr  # noqa: E402
from quant_lab import darkpool_board as db  # noqa: E402
from quant_lab import live_flow_view as fv  # noqa: E402
from quant_lab import live_tape as lt  # noqa: E402
from quant_lab.live_record_io import (  # noqa: E402
    compress_finished_shard,
    override_now_et,
    write_day_records,
)

NY = "America/New_York"
BID, ASK = 99.90, 100.10  # mid 100.00
DAY = "2026-12-28"


def dp(price, bid=BID, ask=ASK, **kw):
    row = {"ticker": "SPY", "time": "10:00:00", "price": price, "size": 20000, "money": price * 20000,
           "q": (bid, ask) if bid is not None or ask is not None else None, "conditions": ["@"]}
    row.update(kw)
    return row


def test_midpoint_with_prev_resolves_tick():
    up = fv.dark_side(dp(100.00, prev=99.95))
    dn = fv.dark_side(dp(100.00, prev=100.05))
    assert (up["dir"], up["dir_source"], up["dir_confidence"]) == ("buy", "tick", "inferred")
    assert (dn["dir"], dn["dir_source"], dn["dir_confidence"]) == ("sell", "tick", "inferred")


def test_midpoint_without_prev_stays_unknown_until_tick_arrives():
    got = fv.dark_side(dp(100.00))
    assert (got["dir"], got["badge"], got["label"]) == ("unk", "MID", "Mid")
    filled = fv.dark_side(dp(100.00, prev=99.80))
    assert filled["dir"] == "buy" and filled["dir_source"] == "tick"


def test_quote_away_from_mid_is_high_confidence_quote():
    buy = fv.dark_side(dp(100.06))
    sell = fv.dark_side(dp(99.94))
    assert (buy["dir"], buy["dir_source"], buy["dir_confidence"]) == ("buy", "quote", "high")
    assert (sell["dir"], sell["dir_source"], sell["dir_confidence"]) == ("sell", "quote", "high")


def test_close_ref_does_not_force_side():
    got = fv.dark_side({"price": 100.0, "close_ref": 99.0, "money": 2e6})
    assert got["dir"] == "unk"
    assert dsr.close_ref_side({"price": 100.0, "close_ref": 99.0})["dir"] == "buy"


def test_stale_premarket_quote_within_extended_lookback(monkeypatch):
    t = pd.Timestamp(f"{DAY} 08:15:00", tz=NY)
    quote_t = t - pd.Timedelta(seconds=2.4)

    def paged(url, params, key, session=None):
        yield [{"t": quote_t.tz_convert("UTC").isoformat(), "bp": 680.1, "ap": 680.3}]

    monkeypatch.setattr(ad, "_paged", paged)
    got = db.prior_quote("SPY", t)
    assert got is not None
    assert got["bp"] == 680.1 and got["ap"] == 680.3
    assert got["quote_age_s"] == pytest.approx(2.4)
    assert db.quote_lookback_s(t) == db.QUOTE_LOOKBACK_EXT_S
    rth = pd.Timestamp(f"{DAY} 10:00:00", tz=NY)
    assert db.quote_lookback_s(rth) == db.QUOTE_LOOKBACK_RTH_S


def test_prior_quote_rejects_quote_at_execution_ns(monkeypatch):
    t = pd.Timestamp(f"{DAY} 10:00:00.500", tz=NY)

    def paged(url, params, key, session=None):
        yield [{"t": t.tz_convert("UTC").isoformat(), "bp": 9, "ap": 10}]

    monkeypatch.setattr(ad, "_paged", paged)
    assert db.prior_quote("X", t) is None


def test_restart_does_not_erase_saved_prev():
    tape = lt.Tape(["SPY"])
    ns = 1_000_000_050
    tape.dark.add([(("SPY", ns, 100.0, 20000.0), {
        "ns": ns, "time": "10:00:00", "ticker": "SPY", "price": 100.0, "size": 20000.0,
        "money": 2e6, "when": "", "side": "unk", "prev": 99.8, "prev_ns": ns - 20,
        "ultra": False, "q": (BID, ASK),
    })])
    tape.refresh_dark_prev()  # local dark_prints empty after restart
    assert tape.dark.all()[0]["prev"] == 99.8
    tape._note_print("SPY", ns - 5, 99.9)  # later local preceding trade wins
    tape.refresh_dark_prev()
    assert tape.dark.all()[0]["prev"] == 99.9
    assert tape.dark.all()[0]["prev_ns"] == ns - 5


def test_color_dark_keeps_saved_quote_when_relookup_fails(monkeypatch):
    tape = lt.Tape(["SPY"])
    tape.reset_stock(DAY, (pd.Timestamp(f"{DAY} 09:30", tz=NY), pd.Timestamp(f"{DAY} 16:00", tz=NY)))
    ns = int(pd.Timestamp(f"{DAY} 10:00:00", tz=NY).tz_convert("UTC").value)
    row = {"ns": ns, "time": "10:00:00", "ticker": "SPY", "price": 100.06, "size": 20000.0,
           "money": 2e6, "when": "", "side": "unk", "prev": None, "ultra": False,
           "q": (BID, ASK), "quote_source": "NBBO",
           "at": pd.Timestamp(ns, tz="UTC").tz_convert(NY)}
    tape.dark.add([(("SPY", ns, 100.06, 20000.0), row)])
    tape.colorless = tape.dark.all()
    monkeypatch.setattr(lt.db, "prior_quote", lambda *a, **k: None)

    class Pool:
        def map(self, fn, rows):
            return [fn(r) for r in rows]

    tape.color_dark(Pool())
    kept = tape.dark.all()[0]
    assert kept["q"] == (BID, ASK)
    assert fv.dark_side(lt.slim_dark(kept | {"id": 1}))["dir"] == "buy"


def test_dedupe_matches_missing_id_by_exact_ns_price_size():
    ns = 1_767_000_004_123_456_789  # not rounded to seconds
    with_id = {"ticker": "SPCX", "ns": ns, "price": 154.47, "size": 8000.0, "money": 1_235_760.0,
               "trade_id": "abc", "exchange": "D", "prev": 154.40, "q": (154.40, 154.50)}
    no_id = {"ticker": "SPCX", "ns": ns, "price": 154.47, "size": 8000.0, "money": 1_235_760.0,
             "trade_id": "", "exchange": "D"}
    other_ns = dict(no_id, ns=ns + 1)  # same second, different ns: not a duplicate
    found = lt.dedupe_found([
        (lt.dark_print_key("SPCX", ns, 154.47, 8000.0, "D", ""), no_id),
        (lt.dark_print_key("SPCX", ns, 154.47, 8000.0, "D", "abc"), with_id),
        (lt.dark_print_key("SPCX", ns + 1, 154.47, 8000.0, "D", ""), other_ns),
    ])
    assert len(found) == 2
    merged = found[0][1]
    assert merged["trade_id"] == "abc"
    assert merged["prev"] == 154.40
    tape = lt.Tape(["SPCX"])
    tape.dark.add(found)
    tape.dark.add([(lt.dark_print_key("SPCX", ns, 154.47, 8000.0, "D", ""), dict(no_id))])
    assert len(tape.dark.all()) == 2


def test_dedupe_merges_same_ns_price_size_even_with_different_ids():
    ns = 1_767_000_004_123_456_789
    a = {"ticker": "AMD", "ns": ns, "price": 484.0, "size": 2300.0, "money": 1_113_200.0,
         "trade_id": "a1", "exchange": "D", "prev": 483.5}
    b = {"ticker": "AMD", "ns": ns, "price": 484.0, "size": 2300.0, "money": 1_113_200.0,
         "trade_id": "a2", "exchange": "D", "q": (483.9, 484.1)}
    found = lt.dedupe_found([
        (lt.dark_print_key("AMD", ns, 484.0, 2300.0, "D", "a1"), a),
        (lt.dark_print_key("AMD", ns, 484.0, 2300.0, "D", "a2"), b),
    ])
    assert len(found) == 1
    merged = found[0][1]
    assert merged["prev"] == 483.5
    assert merged["q"] == (483.9, 484.1)
    tape = lt.Tape(["AMD"])
    tape.dark.add(found)
    tape.dark.add([(lt.dark_print_key("AMD", ns, 484.0, 2300.0, "D", "a2"), dict(b))])
    assert len(tape.dark.all()) == 1


def test_option_legs_same_price_are_not_dark_deduped():
    tape = lt.Tape(["SPY"])
    ns = 1_000_000_000
    for right, strike, symbol in (("P", 690, "SPY270115P00690000"), ("C", 710, "SPY270115C00710000")):
        tape.options.add([((symbol, ns, 6.0, 800.0), {
            "ns": ns, "ticker": "SPY", "symbol": symbol, "right": right, "strike": float(strike),
            "price": 6.0, "size": 800.0, "money": 480_000.0, "side": "unk",
        })])
    assert len(tape.options.all()) == 2


def test_tick_series_excludes_special_prints():
    assert dsr.tick_reference_ok({"p": 100, "c": ["@"]})
    assert not dsr.tick_reference_ok({"p": 100, "c": ["@", "W"]})
    assert not dsr.tick_reference_ok({"p": 100, "c": ["P"]})
    assert not dsr.tick_reference_ok({"p": 100, "c": ["Z"]})
    assert not dsr.tick_reference_ok({"p": 100, "u": "canceled", "c": ["@"]})
    tape = lt.Tape(["SPY"])
    tape._note_print("SPY", 10, 99.0, trade={"c": ["W"]})
    tape._note_print("SPY", 20, 99.5, trade={"c": ["@"]})
    assert tape.prev_different_price("SPY", 30, 100.0) == 99.5


def test_resolve_dark_dirs_retries_all_unresolved_not_only_newest(monkeypatch):
    tape = lt.Tape(["SPY"])
    tape.reset_stock(DAY, (pd.Timestamp(f"{DAY} 09:30", tz=NY), pd.Timestamp(f"{DAY} 16:00", tz=NY)))
    rows = []
    for i in range(12):
        ns = 1_000_000_000 + i
        row = {"ns": ns, "time": "10:00:00", "ticker": "SPY", "price": 100.0, "size": 20000.0,
               "money": 2e6, "when": "", "side": "unk", "prev": None, "ultra": False, "q": None,
               "at": pd.Timestamp(ns, tz="UTC").tz_convert(NY)}
        rows.append((("id", "SPY", f"t{i}"), row))
    tape.dark.add(rows)
    seen = []

    def fake_resolve(r, **kw):
        seen.append(r["ns"])
        r["prev"] = 99.5
        return dsr.apply_side_fields(r)

    monkeypatch.setattr(lt.dsr, "resolve_row", fake_resolve)

    class Pool:
        def map(self, fn, batch):
            return [fn(r) for r in batch]

    tape.resolve_dark_dirs(Pool())
    assert len(seen) == 12
    assert all(fv.dark_side(lt.slim_dark(r | {"id": 1}))["dir"] == "buy" for r in tape.dark.all())


def test_compress_rewrite_never_deletes_zst_first(tmp_path):
    from datetime import datetime
    from zoneinfo import ZoneInfo
    ET = ZoneInfo("America/New_York")
    override_now_et(datetime(2026, 12, 28, 10, 5, tzinfo=ET))
    ns = int(pd.Timestamp(f"{DAY} 10:15:00", tz=NY).tz_convert("UTC").value)
    recs = [{"ticker": "SPY", "ns": ns, "price": 1.0, "size": 1.0, "trade_id": "t1"}]
    write_day_records(tmp_path, DAY, recs)
    override_now_et(datetime(2026, 12, 28, 11, 0, tzinfo=ET))
    write_day_records(tmp_path, DAY, recs)
    zst = tmp_path / DAY / "10.jsonl.zst"
    gz = tmp_path / DAY / "10.jsonl.gz"
    dest = zst if zst.is_file() else gz
    assert dest.is_file()
    original = dest.read_bytes()
    # Rewrite the closed hour: dest must stay readable throughout; never unlinked first.
    write_day_records(tmp_path, DAY, recs + [{"ticker": "SPY", "ns": ns + 1, "price": 1.0, "size": 1.0}])
    dest2 = zst if zst.is_file() else gz
    assert dest2.is_file()
    assert dest2.read_bytes() != b""
    assert original  # previous compressed bytes existed before rewrite
    override_now_et(None)


def test_backfill_fsync_rejects_read_only_file_handles(tmp_path, monkeypatch):
    """Windows raises Errno 9 when fsync runs on a file opened read-only."""
    import os
    import stat

    import dark_dir_backfill as bf
    import quant_lab.live_record_io as lrio

    real_fsync = os.fsync

    def windows_fsync(fd):
        mode = os.fstat(fd).st_mode
        if stat.S_ISREG(mode):
            try:
                import fcntl
            except ImportError:
                fcntl = None
            if fcntl is not None:
                flags = fcntl.fcntl(fd, fcntl.F_GETFL)
                if (flags & os.O_ACCMODE) == os.O_RDONLY:
                    raise OSError(9, "Bad file descriptor")
        return real_fsync(fd)

    monkeypatch.setattr(lrio.os, "fsync", windows_fsync)
    day_dir = tmp_path / "dark"
    day_dir.mkdir()
    ns = int(pd.Timestamp(f"{DAY} 10:00:00", tz=NY).tz_convert("UTC").value)
    rec = {"ticker": "SPY", "ns": ns, "price": 100.0, "size": 20000.0, "money": 2e6,
           "time": "10:00:00", "side": "unk", "exchange": "D", "trade_id": "x1"}
    (day_dir / f"{DAY}.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")
    monkeypatch.setattr(bf.ad, "has_keys", lambda: True)

    def fake_resolve(row, **kw):
        row["prev"] = 99.5
        return dsr.apply_side_fields(row)

    monkeypatch.setattr(bf.dsr, "resolve_row", fake_resolve)
    stats = bf.backfill_day(DAY, tmp_path, allow_network=True)
    assert stats["unresolved_after"] == 0
    assert stats["buy"] == 1
    shards = [p for p in (day_dir / DAY).iterdir() if p.name[:2].isdigit()]
    assert shards


def test_backfill_script_does_not_log_keys(tmp_path, monkeypatch, capsys):
    import dark_dir_backfill as bf
    day_dir = tmp_path / "dark"
    day_dir.mkdir()
    ns = int(pd.Timestamp(f"{DAY} 10:00:00", tz=NY).tz_convert("UTC").value)
    rec = {"ticker": "SPY", "ns": ns, "price": 100.0, "size": 20000.0, "money": 2e6,
           "time": "10:00:00", "side": "unk", "exchange": "D", "trade_id": "x1"}
    (day_dir / f"{DAY}.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")
    monkeypatch.setenv("APCA_API_KEY_ID", "KEYID_SHOULD_NOT_APPEAR")
    monkeypatch.setenv("APCA_API_SECRET_KEY", "SECRET_SHOULD_NOT_APPEAR")
    monkeypatch.setattr(bf.ad, "has_keys", lambda: True)

    def fake_resolve(row, **kw):
        row["prev"] = 99.5
        return dsr.apply_side_fields(row)

    monkeypatch.setattr(bf.dsr, "resolve_row", fake_resolve)
    stats = bf.backfill_day(DAY, tmp_path, allow_network=True)
    out = capsys.readouterr().out
    assert "KEYID_SHOULD_NOT_APPEAR" not in out
    assert "SECRET_SHOULD_NOT_APPEAR" not in out
    assert stats["unresolved_before"] == 1
    assert stats["unresolved_after"] == 0
    assert stats["buy"] == 1


def test_backfill_scans_next_session_file_for_evening_prints(tmp_path, monkeypatch):
    import dark_dir_backfill as bf
    # Stock session rolls at 20:00 ET, so ET Dec 28 21:00 prints live in dark/2026-12-29.
    day_dir = tmp_path / "dark"
    day_dir.mkdir()
    ns = int(pd.Timestamp("2026-12-28 21:00:04", tz=NY).tz_convert("UTC").value)
    rec = {"ticker": "SPCX", "ns": ns, "price": 154.47, "size": 8000.0, "money": 1_235_760.0,
           "time": "21:00:04", "side": "unk", "exchange": "D", "trade_id": ""}
    (day_dir / "2026-12-29.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")
    monkeypatch.setattr(bf.ad, "has_keys", lambda: True)

    def fake_resolve(row, **kw):
        row["prev"] = 154.40
        return dsr.apply_side_fields(row)

    monkeypatch.setattr(bf.dsr, "resolve_row", fake_resolve)
    stats = bf.backfill_day("2026-12-28", tmp_path, allow_network=True)
    assert "2026-12-29" in stats["scanned"]
    assert stats["unresolved_after"] == 0
    assert stats["buy"] == 1
    slim = lt.slim_dark(rec | {"id": 1, "ultra": False, "prev": 154.40})
    assert fv.dark_row_visible(slim)
    assert fv.dark_side(slim)["badge"] == "BUY"
