"""DPIM label sidecar is merge-only, resumable, and never guesses without a quote."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import dpim_backfill as bf  # noqa: E402
from quant_lab.dpim_labels import day_counts, load_labels, merge_labels  # noqa: E402
from quant_lab.dpim_resolve import shadow_enabled  # noqa: E402


def test_shadow_flag_defaults_off(monkeypatch):
    monkeypatch.delenv("SQRC_DPIM_SHADOW", raising=False)
    assert shadow_enabled() is False
    monkeypatch.setenv("SQRC_DPIM_SHADOW", "1")
    assert shadow_enabled() is True


def test_merge_labels_does_not_overwrite_or_drop(tmp_path):
    folder = tmp_path / "labels"
    first = [{"key": "SPY|1|100|10|", "front": "BUY", "grade": "A", "ticker": "SPY", "ns": 1}]
    assert merge_labels(folder, "2026-12-29", first) == 1
    again = [{"key": "SPY|1|100|10|", "front": "SELL", "grade": "A", "ticker": "SPY", "ns": 1},
             {"key": "SPY|2|100|10|", "front": "?", "grade": "U", "ticker": "SPY", "ns": 2}]
    assert merge_labels(folder, "2026-12-29", again) == 1
    got = load_labels(folder, "2026-12-29")
    assert got["SPY|1|100|10|"]["front"] == "BUY"
    assert got["SPY|2|100|10|"]["front"] == "?"
    raw = (folder / "2026-12-29.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(raw) == 2


def test_backfill_labels_missing_quote_as_unknown_not_tick(tmp_path, monkeypatch):
    dark = tmp_path / "dark"
    dark.mkdir()
    # older than 15 minutes
    ns = 1_767_000_000_000_000_000
    row = {"ticker": "SPY", "ns": ns, "price": 100.10, "size": 20000, "money": 2_002_000,
           "conditions": ["@"], "prev": 99.0}
    (dark / "2026-12-29.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    labels = tmp_path / "labels"
    got = bf.backfill(tmp_path, labels, allow_network=False, now_ns=ns + 16 * 60 * 1_000_000_000)
    assert got["written"] == 1
    lab = load_labels(labels, "2026-12-29")
    only = next(iter(lab.values()))
    assert only["front"] == "?"
    assert only["grade"] in ("U", "X")
    assert only["side"] == 0
    counts = day_counts(labels, "2026-12-29")
    assert counts["n"] == 1 and counts["front"]["?"] == 1
    # second run is idempotent
    again = bf.backfill(tmp_path, labels, allow_network=False, now_ns=ns + 16 * 60 * 1_000_000_000)
    assert again["written"] == 0
    assert day_counts(labels, "2026-12-29")["n"] == 1


def test_after_close_gate_and_intraday_off(capsys):
    from datetime import datetime
    from zoneinfo import ZoneInfo
    ny = ZoneInfo("America/New_York")
    assert bf.after_close_ready(datetime(2026, 12, 31, 16, 19, tzinfo=ny)) is False
    assert bf.after_close_ready(datetime(2026, 12, 31, 16, 20, tzinfo=ny)) is True
    assert bf.after_close_ready(datetime(2026, 12, 31, 16, 20, tzinfo=ny), trading_day=False) is False
    assert bf.main(["--intraday", "--offline"]) == 0
    assert "默认关闭" in capsys.readouterr().out
    assert bf.main(["--after-close", "--offline"]) in (0,)


def test_recent_print_is_not_labeled_until_sip_lag(tmp_path):
    dark = tmp_path / "dark"
    dark.mkdir()
    ns = 1_767_000_000_000_000_000
    row = {"ticker": "QQQ", "ns": ns, "price": 400.0, "size": 10000, "money": 4_000_000}
    (dark / "2026-12-30.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    got = bf.backfill(tmp_path, tmp_path / "labels", allow_network=False, now_ns=ns + 60 * 1_000_000_000)
    assert got["written"] == 0 and got["skipped_recent"] == 1
