"""夜盘时段按成交时刻重算；DPIM 为 ? 时用成交前 1.5 秒 NBBO 60/40 补方向。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from quant_lab import alpaca_data as ad  # noqa: E402
from quant_lab import live_tape as lt  # noqa: E402
from quant_lab.dark_quote_label import (  # noqa: E402
    apply_method1_if_unknown,
    classify_quote_6040,
    resolution_summary,
    session_from_ns,
    stamp_session,
    when_from_ns,
)
from quant_lab.dpim_labels import merge_labels  # noqa: E402
from quant_lab.dpim_resolve import classify_print, session_of  # noqa: E402
import live_window as lw  # noqa: E402
import dark_relabel_history as relabel  # noqa: E402

NY = "America/New_York"


def ns_at(day: str, clock: str) -> int:
    return int(pd.Timestamp(f"{day} {clock}", tz=NY).tz_convert("UTC").value)


def test_session_from_timestamp_not_stale_night_tag():
    regular = ns_at("2026-12-29", "10:00:00")
    post = ns_at("2026-12-29", "17:00:00")
    night = ns_at("2026-12-29", "21:05:00")
    pre = ns_at("2026-12-29", "08:00:00")
    assert session_from_ns(regular) == "regular"
    assert session_of(regular, "夜盘") == "regular"
    assert session_of(post, "夜盘") == "after_hours"
    assert session_of(night, "") == "overnight"
    assert session_of(pre, "夜盘") == "premarket"
    got = classify_print(
        price="100.10", bid="99.90", ask="100.10", trade_ns=regular,
        quote_ts=pd.Timestamp(regular - 200_000_000, tz="UTC").isoformat(),
        conditions=["@"], when="夜盘",
    )
    assert got["session"] == "regular"
    assert got["front"] == "BUY"


def test_dst_utc_session_boundaries():
    # 2026-03-09 is EDT (UTC-4); 2026-11-02 and 2026-12-29 are EST (UTC-5).
    assert session_from_ns(ns_at("2026-03-09", "09:30:00")) == "regular"
    assert session_from_ns(ns_at("2026-03-09", "09:29:59")) == "premarket"
    assert session_from_ns(ns_at("2026-11-02", "16:00:00")) == "after_hours"
    assert session_from_ns(ns_at("2026-12-29", "20:00:00")) == "overnight"
    assert session_from_ns(ns_at("2026-12-30", "03:59:59")) == "overnight"
    assert session_from_ns(ns_at("2026-12-30", "04:00:00")) == "premarket"
    # UTC clock must not be read as New York: 15:00 ET on 12/29 is 20:00 UTC.
    utc_as_if_et = int(pd.Timestamp("2026-12-29 20:00:00", tz="UTC").value)
    assert session_from_ns(utc_as_if_et) == "regular"
    assert when_from_ns(utc_as_if_et) == ""


def test_fetch_tags_regular_print_from_timestamp_even_if_bounds_rolled(monkeypatch):
    """12/29 10:00 ET must stay regular after the window has rolled to 12/30."""
    tape = lt.Tape(["GOOGL"])
    nxt = "2026-12-30"
    tape.reset_stock(nxt, (pd.Timestamp(f"{nxt} 09:30", tz=ad.NY), pd.Timestamp(f"{nxt} 16:00", tz=ad.NY)))
    rows = [
        {"t": "2026-12-29T15:00:00Z", "x": "D", "p": 190.0, "s": 10000, "c": ["@"]},  # 10:00 ET
        {"t": "2026-12-29T22:00:00Z", "x": "D", "p": 190.0, "s": 10000, "c": ["@"]},  # 17:00 ET
        {"t": "2026-12-30T02:05:00Z", "x": "D", "p": 190.0, "s": 10000, "c": ["@"]},  # 21:05 ET 12/29
    ]
    monkeypatch.setattr(lt.ad, "_paged", lambda *a, **k: iter([{"GOOGL": rows}]))
    tape.dark_trades(["GOOGL"], pd.Timestamp("2026-12-29 09:00", tz=ad.NY), pd.Timestamp("2026-12-30 04:00", tz=ad.NY))
    tagged = sorted((r["time"], r["when"]) for r in tape.dark.all())
    assert tagged == [("10:00:00", ""), ("17:00:00", "盘后"), ("21:05:00", "夜盘")]


def test_method1_sixty_forty_and_unknown_reasons():
    trade = ns_at("2026-12-29", "10:00:00.500")
    quote = trade - 200_000_000
    bull = classify_quote_6040(price=100.08, bid=100.00, ask=100.10, trade_ns=trade, quote_ts=quote, conditions=["@"])
    bear = classify_quote_6040(price=100.02, bid=100.00, ask=100.10, trade_ns=trade, quote_ts=quote, conditions=["@"])
    mid = classify_quote_6040(price=100.05, bid=100.00, ask=100.10, trade_ns=trade, quote_ts=quote, conditions=["@"])
    assert bull["label"] == "BULL" and bull["source"] == "quote_6040" and bull["confidence"] == "quote_6040"
    assert bear["label"] == "BEAR"
    assert mid["label"] == "MID"
    stale = classify_quote_6040(price=100.08, bid=100.00, ask=100.10, trade_ns=trade, quote_ts=trade - 1_501_000_000, conditions=["@"])
    assert stale["label"] == "?" and "stale_quote" in stale["reason"]
    outside = classify_quote_6040(price=100.20, bid=100.00, ask=100.10, trade_ns=trade, quote_ts=quote, conditions=["@"])
    assert outside["label"] == "?" and "outside_spread" in outside["reason"]
    locked = classify_quote_6040(price=100.00, bid=100.00, ask=100.00, trade_ns=trade, quote_ts=quote, conditions=["@"])
    assert locked["label"] == "?" and "locked" in locked["reason"]
    missing = classify_quote_6040(price=100.08, bid=None, ask=None, trade_ns=trade, quote_ts=None, conditions=["@"])
    assert missing["label"] == "?" and "missing_quote" in missing["reason"]
    special = classify_quote_6040(price=100.08, bid=100.00, ask=100.10, trade_ns=trade, quote_ts=quote, conditions=["@", "7"])
    assert special["label"] == "BULL" and special["confidence"] == "quote_special"
    ext = classify_quote_6040(
        price=100.08, bid=100.00, ask=100.10, trade_ns=ns_at("2026-12-29", "17:00:00.500"),
        quote_ts=ns_at("2026-12-29", "17:00:00.300"), conditions=["@"],
    )
    assert ext["label"] == "BULL" and ext["confidence"] == "quote_ext"
    both = classify_quote_6040(
        price=100.02, bid=100.00, ask=100.10, trade_ns=ns_at("2026-12-29", "21:00:00.500"),
        quote_ts=ns_at("2026-12-29", "21:00:00.200"), conditions=["W"],
    )
    assert both["label"] == "BEAR" and both["confidence"] == "quote_ext_special"


def test_method1_does_not_override_dpim_or_use_tick():
    trade = ns_at("2026-12-29", "10:00:00.500")
    row = {
        "ticker": "NVDA", "ns": trade, "price": 100.08, "size": 20000, "money": 2_001_600,
        "bid": 100.00, "ask": 100.10, "quote_ts": trade - 200_000_000, "conditions": ["@"],
        "when": "夜盘", "prev": 99.0, "dpim": {"front": "SELL", "source": "live"},
    }
    apply_method1_if_unknown(row)
    assert row["dpim"]["front"] == "SELL"
    assert row["label"] == "BEAR"
    unknown = dict(row)
    unknown["dpim"] = {"front": "?"}
    unknown["price"] = 100.05  # mid band; tick would say buy vs prev 99
    apply_method1_if_unknown(unknown)
    assert unknown["label"] == "MID"
    assert unknown["dpim"]["source"] == "quote_6040"
    no_quote = dict(unknown)
    no_quote["bid"] = no_quote["ask"] = no_quote["quote_ts"] = None
    no_quote["q"] = None
    no_quote["dpim"] = {"front": "?"}
    apply_method1_if_unknown(no_quote)
    assert no_quote["label"] == "?"
    assert no_quote["dpim"]["front"] == "?"


def test_live_payload_applies_method1_without_network(monkeypatch):
    monkeypatch.delenv("SQRC_DPIM_SHADOW", raising=False)
    monkeypatch.setattr(lw, "kick_market_refresh", lambda: None)
    src = lw.Demo()
    trade = ns_at("2026-12-29", "10:15:00.400")
    src.tape.dark.add([(("SPY", trade, 100.08, 20000.0), {
        "ns": trade, "time": "10:15:00", "ticker": "SPY", "price": 100.08, "size": 20000.0,
        "money": 2_001_600.0, "when": "夜盘", "side": "unk", "ultra": False,
        "bid": 100.00, "ask": 100.10, "quote_ts": trade - 150_000_000,
        "q": (100.00, 100.10), "conditions": ["@"], "trade_id": "m1",
    })])
    payload = lw.live_state_payload(src)
    hit = [r for r in payload["dark"] if r.get("trade_id") == "m1" or abs(float(r.get("price") or 0) - 100.08) < 1e-9]
    assert hit, payload["dark"][:3]
    row = hit[0]
    assert row["when"] == ""
    assert (row.get("dpim") or {}).get("front") in ("BUY", "BULL")
    assert row.get("label") in ("BULL", None) or (row.get("dpim") or {}).get("label") == "BULL"
    assert payload.get("dark_resolution", {}).get("classified_n", 0) >= 1
    unknown = [r for r in payload["dark"] if (r.get("dpim") or {}).get("front") == "?"]
    assert all((r.get("dpim") or {}).get("reason") or r.get("reason") for r in unknown)


def test_resolution_counts_method1_and_keeps_unknown():
    rows = [
        {"money": 2_000_000, "dpim": {"front": "BUY", "label": "BULL"}},
        {"money": 3_000_000, "dpim": {"front": "MID", "label": "MID"}},
        {"money": 4_000_000, "dpim": {"front": "?", "reason": "stale_quote"}},
        {"money": 100_000, "dpim": {"front": "BUY"}},
    ]
    got = resolution_summary(rows)
    assert got["n"] == 3
    assert got["classified_n"] == 2
    assert got["count_resolution"] == pytest.approx(2 / 3)
    assert got["unknown_reasons"]["stale_quote"] == 1


def test_relabel_script_dry_run_idempotent_and_offline(tmp_path, monkeypatch):
    day = "2026-12-29"
    root = tmp_path / "live"
    dark = root / "dark"
    dark.mkdir(parents=True)
    trade = ns_at(day, "10:00:00.500")
    post = ns_at(day, "17:00:00.500")
    prints = [
        {"ticker": "SPY", "ns": post, "price": 100.08, "size": 20000, "money": 2_001_600,
         "when": "夜盘", "conditions": ["@"], "bid": 100.00, "ask": 100.10,
         "quote_ts": post - 100_000_000, "trade_id": "a"},
        {"ticker": "SPY", "ns": post + 1_000_000, "price": 100.05, "size": 20000, "money": 2_001_000,
         "when": "夜盘", "conditions": ["@"], "trade_id": "b"},
    ]
    (dark / f"{day}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in prints), encoding="utf-8")
    labels = root / "dark_quote_labels"
    monkeypatch.setattr(relabel.ad, "has_keys", lambda: False)
    rc = relabel.main(["--data-root", str(root), "--labels", str(labels), "--day", day, "--dry-run", "--offline"])
    assert rc == 0
    assert not labels.exists() or not any(labels.glob("*.jsonl"))
    raw_before = (dark / f"{day}.jsonl").read_text(encoding="utf-8")
    rc = relabel.main(["--data-root", str(root), "--labels", str(labels), "--day", day, "--offline"])
    assert rc == 0
    assert (dark / f"{day}.jsonl").read_text(encoding="utf-8") == raw_before
    first = (labels / f"{day}.jsonl").read_text(encoding="utf-8")
    rc = relabel.main(["--data-root", str(root), "--labels", str(labels), "--day", day, "--offline"])
    assert rc == 0
    second = (labels / f"{day}.jsonl").read_text(encoding="utf-8")
    assert first == second
    saved = [json.loads(line) for line in first.splitlines() if line.strip()]
    fronts = {row["trade_id"]: row["label"] for row in saved}
    assert fronts["a"] == "BULL"
    assert fronts["b"] == "?"
    assert all(row["label"] in ("BULL", "BEAR", "MID", "?") for row in saved)


def test_html_keeps_unknown_and_has_resolution_button():
    html = (ROOT / "scripts" / "live_window_new.html").read_text(encoding="utf-8")
    assert "['all','全部'],['BUY','BULL'],['SELL','BEAR'],['res','分辨率'],['big','异常']" in html
    assert "darkLabel(lab)" in html
    assert "quote_6040" in html and "报价" in html
    assert "买/卖/中间价/?" not in html
    old = (ROOT / "scripts" / "live_window.html").read_text(encoding="utf-8")
    assert "BULL" in old and "BEAR" in old
    stamp_session({"ns": ns_at("2026-12-29", "10:00:00"), "when": "夜盘"})
