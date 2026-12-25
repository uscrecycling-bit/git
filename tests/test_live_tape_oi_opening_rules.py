"""录制端 meta 接线 + Unusual Whales 确认开仓公式 + 宽价差标记。"""
from __future__ import annotations

import io
import shutil
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from quant_lab import live_tape as lt  # noqa: E402
from quant_lab import option_sides as sd  # noqa: E402

HTML = (ROOT / "scripts" / "live_window.html").read_text(encoding="utf-8")
needs_openssl = pytest.mark.skipif(shutil.which("openssl") is None, reason="sides.enc 用 openssl 加解密")


# ---------- sides.enc meta ----------
def _zip_of(state: dict) -> bytes:
    z = io.BytesIO()
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("sides.enc", sd.seal(state))
    return z.getvalue()


def _patch_artifacts(monkeypatch, blob: bytes):
    import requests

    monkeypatch.setenv("APCA_API_SECRET_KEY", "s")
    monkeypatch.setenv("GITHUB_TOKEN", "t")
    monkeypatch.setenv("GITHUB_REPOSITORY", "a/b")

    class R:
        def __init__(self, body=None, content=b""):
            self.body, self.content = body, content

        def raise_for_status(self):
            pass

        def json(self):
            return self.body

    def get(url, params=None, **kw):
        if url == "zip":
            return R(content=blob)
        mine = params["name"].endswith("1012")
        return R({"artifacts": [{"expired": False, "archive_download_url": "zip",
                                 "workflow_run": {"head_branch": "main", "id": 1}}] if mine else []})

    monkeypatch.setattr(requests, "get", get)


@needs_openssl
def test_load_reads_meta_when_present(monkeypatch):
    k = sd.key("TSLA270115C00450000", 5, 18.6, 3000)
    meta = {k: {"symbol": "TSLA270115C00450000", "trade_ns": 5, "price": 18.6, "size": 3000,
                "quote_source": "ewma_fallback", "quote_lag_ms": 80, "prev_oi": 1200, "cum_vol": 4000}}
    _patch_artifacts(monkeypatch, b"")
    _patch_artifacts(monkeypatch, _zip_of({"quotes": {k: [18.2, 18.6, 4]}, "spans": [], "market": [], "meta": meta}))
    got = sd.load("2026-12-24")
    assert got["quotes"] == {k: [18.2, 18.6, 4]}
    assert got["meta"][k]["prev_oi"] == 1200 and got["meta"][k]["quote_source"] == "ewma_fallback"


@needs_openssl
def test_load_old_sides_without_meta_is_backward_compatible(monkeypatch):
    k = sd.key("QQQ270319P00650000", 5, 18.60, 30000.0)
    _patch_artifacts(monkeypatch, b"")
    _patch_artifacts(monkeypatch, _zip_of({"quotes": {k: [1, 2, 3]}, "spans": [["09:30:00", "10:00:00"]]}))
    got = sd.load("2026-12-24")
    assert got["quotes"] == {k: [1, 2, 3]} and got["meta"] == {}


def test_live_window_snapshot_loader_keeps_meta():
    src = (ROOT / "scripts" / "live_window.py").read_text(encoding="utf-8")
    assert 'out["meta"]' in src and '.get("meta")' in src
    assert 'open_sealed(f.read("sides.enc"))["quotes"]' not in src


# ---------- confirmed opening ----------
def test_confirmed_opening_true_false_boundary_and_missing_oi():
    # size > prev_oi - (cum_vol - size)  <=> cum_vol > prev_oi
    assert lt.confirmed_opening(1200, 1500, 4200) is True
    assert lt.confirmed_opening(500, 5000, 900) is False
    # boundary: cum_vol == prev_oi → size == prev_oi - (cum_vol - size) → False（严格大于）
    assert lt.confirmed_opening(400, 1000, 1000) is False
    assert lt.confirmed_opening(400, 1000, 1001) is True
    # missing prev_oi → False
    assert lt.confirmed_opening(5000, None, 9000) is False
    assert lt.confirmed_opening(5000, 0, 9000) is False
    # cum_vol unavailable → size > prev_oi
    assert lt.confirmed_opening(2000, 1500, None) is True
    assert lt.confirmed_opening(1500, 1500, None) is False
    assert lt.confirmed_opening(100, 1500, None) is False
    # cum_vol smaller than this trade is inconsistent → not confirmed
    assert lt.confirmed_opening(800, 100, 200) is False


def test_false_opening_is_never_called_closing():
    # UI only adds the badge when confirmed_opening is true
    assert "r.confirmed_opening)tr.children[at].append(openPill())" in HTML
    assert "Opening" in HTML
    assert "平仓" not in HTML[HTML.index("Opening") - 30: HTML.index("Opening") + 30]


# ---------- spread ----------
def test_spread_pct_and_wide_spread_threshold():
    tight = lt.spread_fields(9.8, 10.2)  # 0.4 / 10 = 4%
    assert tight["wide_spread"] is False and tight["spread_pct"] == pytest.approx(0.04)
    edge = lt.spread_fields(9.25, 10.75)  # 1.5 / 10 = 15% → not wide（> 15% 才算）
    assert edge["spread_pct"] == pytest.approx(0.15) and edge["wide_spread"] is False
    wide = lt.spread_fields(9.0, 12.0)  # 3 / 10.5
    assert wide["wide_spread"] is True and wide["spread_pct"] == pytest.approx(3 / 10.5, abs=1e-4)
    for bid, ask in ((None, 10), (10, None), (0, 10), (10, 0), (10, 10), (11, 10), (None, None)):
        got = lt.spread_fields(bid, ask)
        assert got == {"spread_pct": None, "wide_spread": False}, (bid, ask)


# ---------- tape wiring ----------
def _tape_with_leg(prev_hist=None):
    tape = lt.Tape([])
    tape.opt_day = tape.day = "2026-12-23"
    return tape


def test_recorded_meta_fills_prev_oi_when_history_missing():
    sym, ns, price, size = "AAPL270115C00260000", 1_766_500_000_000_000_000, 6.4, 2000
    meta = lt.index_recorded_meta({sd.key(sym, ns, price, size): {
        "symbol": sym, "trade_ns": ns, "price": price, "size": size,
        "quote_source": "ewma_fallback", "quote_lag_ms": 120, "prev_oi": 900, "cum_vol": 2600}})
    o = {
        "id": 1, "time": "10:00:00", "ticker": "AAPL", "name": "Call", "lean": "Bullish", "side": "bull",
        "multi": False, "money": price * size * 100, "ultra": False, "how": "", "ns": ns,
        "quotes": {sym: [6.1, 6.4, ns - 120_000_000]},
        "leg_ns": {sym: ns},
        "legs": [{"symbol": sym, "right": "C", "strike": 260.0, "exp": "2027-01-15", "size": size,
                  "money": price * size * 100, "act": 1, "at": 1.0}],
    }
    from datetime import date
    legs = lt.leg_details(o, 255.0, date(2026, 12, 23), {}, {}, meta)
    leg = legs[0]
    assert leg["prev_oi"] == 900
    assert leg["cum_vol"] == 2600
    assert leg["confirmed_opening"] is True
    assert leg["quote_source"] == "ewma_fallback"
    assert leg["quote_lag_ms"] == 120
    assert leg["size_gt_oi"] is True
    slim = lt.slim_order(o, spot=255.0, today=date(2026, 12, 23), meta_map=meta)
    assert slim["confirmed_opening"] is True and slim["all_opening_legs"] is True
    assert slim["quote_source"] == "ewma_fallback"
    assert "平仓" not in str(slim.get("confirmed_opening"))


def test_history_oi_wins_over_recorder_prev_oi():
    sym, ns, price, size = "AAPL270115C00260000", 1_766_500_000_000_000_000, 6.4, 2000
    meta = lt.index_recorded_meta({sd.key(sym, ns, price, size): {
        "symbol": sym, "trade_ns": ns, "price": price, "size": size,
        "quote_source": "live", "quote_lag_ms": 10, "prev_oi": 50, "cum_vol": 100}})
    o = {
        "id": 1, "time": "10:00:00", "ticker": "AAPL", "name": "Call", "lean": "Bullish", "side": "bull",
        "multi": False, "money": price * size * 100, "ultra": False, "how": "", "ns": ns,
        "quotes": {sym: [6.1, 6.4, ns - 1]}, "leg_ns": {sym: ns},
        "legs": [{"symbol": sym, "right": "C", "strike": 260.0, "exp": "2027-01-15", "size": size,
                  "money": price * size * 100, "act": 1, "at": 1.0}],
    }
    from datetime import date
    leg = lt.leg_details(o, 255.0, date(2026, 12, 23), {sym: 3000}, {sym: 5000}, meta)[0]
    assert leg["prev_oi"] == 5000
    # cum_vol 100 < size 2000 → inconsistent, not confirmed
    assert leg["confirmed_opening"] is False


def test_old_recording_without_meta_still_works():
    sym, ns, price, size = "AAPL270115C00260000", 1_766_500_000_000_000_000, 6.4, 2000
    o = {
        "id": 1, "time": "10:00:00", "ticker": "AAPL", "name": "Call", "lean": "Bullish", "side": "bull",
        "multi": False, "money": price * size * 100, "ultra": False, "how": "", "ns": ns,
        "quotes": {sym: [6.1, 6.4, ns - 1]}, "leg_ns": {sym: ns},
        "legs": [{"symbol": sym, "right": "C", "strike": 260.0, "exp": "2027-01-15", "size": size,
                  "money": price * size * 100, "act": 1, "at": 1.0}],
    }
    from datetime import date
    leg = lt.leg_details(o, 255.0, date(2026, 12, 23), {sym: 2500}, {sym: 1000}, {})[0]
    assert leg["prev_oi"] == 1000 and leg["quote_source"] is None
    assert leg["confirmed_opening"] is True  # no cum_vol → size > prev_oi
    slim = lt.slim_order(o, spot=255.0, today=date(2026, 12, 23))
    assert "confirmed_opening" in slim and "wide_spread" in slim and "spread_pct" in slim


def test_multi_leg_all_opening_legs():
    legs = [{"confirmed_opening": True}, {"confirmed_opening": True}]
    assert lt.order_opening_fields(legs)["all_opening_legs"] is True
    assert lt.order_opening_fields(legs)["confirmed_opening"] is True
    mixed = [{"confirmed_opening": True}, {"confirmed_opening": False}]
    got = lt.order_opening_fields(mixed)
    assert got["confirmed_opening"] is False and got["all_opening_legs"] is False
    none = [{"confirmed_opening": False}, {"confirmed_opening": False}]
    got = lt.order_opening_fields(none)
    assert got["confirmed_opening"] is False and got["all_opening_legs"] is False


def test_use_recorded_keeps_meta_and_old_quotes_only_payload():
    tape = lt.Tape([])
    tape.opt_day = "2026-12-23"
    tape.snapshots = lambda day: {"quotes": {}}
    tape.use_recorded()
    assert tape.recorded_meta == {}
    k = sd.key("TSLA270115C00450000", 9, 10.0, 1000)
    tape.snapshots = lambda day: {"quotes": {k: [9.0, 10.0, 8]}, "meta": {k: {
        "symbol": "TSLA270115C00450000", "trade_ns": 9, "price": 10.0, "size": 1000,
        "quote_source": "live", "prev_oi": 10, "cum_vol": 20}}}
    tape.use_recorded()
    assert tape.recorded_meta[k]["prev_oi"] == 10


# ---------- /data and /card ----------
def test_demo_data_and_card_expose_new_fields():
    import live_window as lw
    demo = lw.Demo()
    state = demo.state()
    assert state["options"]
    for o in state["options"]:
        assert "confirmed_opening" in o and "all_opening_legs" in o
        assert "wide_spread" in o and "spread_pct" in o
        for leg in o["legs"]:
            assert "confirmed_opening" in leg and "wide_spread" in leg and "spread_pct" in leg
            assert "quote_source" in leg
    by = {}
    for o in state["options"]:
        for leg in o["legs"]:
            if leg.get("quote_source") in ("live", "snapshot", "ewma_fallback") and o["ticker"] in ("AAPL", "META", "AMZN"):
                if (o["ticker"], leg["strike"]) in (("AAPL", 260.0), ("META", 620.0), ("AMZN", 230.0)):
                    by[o["ticker"]] = o
    assert by["AAPL"]["confirmed_opening"] is True
    assert by["META"]["wide_spread"] is True and by["META"]["confirmed_opening"] is False
    assert by["AMZN"]["legs"][0]["quote_source"] == "ewma_fallback"
    assert by["AMZN"]["legs"][0]["prev_oi"] == 900
    card = demo.card(by["AAPL"]["id"])
    assert card["confirmed_opening"] is True and card["legs"][0]["confirmed_opening"] is True
    card_m = demo.card(by["META"]["id"])
    assert card_m["wide_spread"] is True and card_m["legs"][0]["spread_pct"] == pytest.approx(0.2857, abs=1e-4)
    card_a = demo.card(by["AMZN"]["id"])
    assert card_a["legs"][0]["quote_source"] == "ewma_fallback"


def test_html_shows_badges_without_new_top_buttons():
    raw = (ROOT / "scripts" / "live_window.html").read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    assert HTML.count("<script") == 1
    nav = HTML[HTML.index("<nav>"):HTML.index("</nav>")]
    assert "确认开仓" not in nav and "宽价差" not in nav
    assert "Opening" in HTML and "Wide Spread" in HTML and "EWMA" in HTML
    assert "quote_source==='ewma_fallback'" in HTML
