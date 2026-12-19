import hashlib
import importlib.util
from pathlib import Path

import pandas as pd
import pytest

from quant_lab import sp500_members as spm
from scripts import update_sp500_members as updater

ROOT = Path(__file__).resolve().parents[1]


def _csv(rows):
    tickers = ",".join(f"T{i}" for i in range(450))
    return "date,tickers\n" + "\n".join(f'{d},"{tickers}"' for d in rows)


def test_parse_snapshots_keeps_historical_and_removed_names():
    raw = "date,tickers\n1996-01-02,\"" + ",".join(f"T{i}" for i in range(449)) + ",OLD.CO\"\n2026-12-14,\"" + ",".join(f"T{i}" for i in range(449)) + ",NEW.CO\"\n"
    d = spm.parse_snapshots(raw)
    assert "OLD-CO" in d.iloc[0].set and "OLD-CO" not in d.iloc[-1].set
    assert "NEW-CO" in d.iloc[-1].set


def test_parse_keeps_last_duplicate_snapshot_and_accepts_historical_small_count():
    raw = 'date,tickers\n1996-01-02,"AAA,BBB"\n1996-01-02,"AAA,CCC"\n'
    parsed = spm.parse_snapshots(raw)
    assert len(parsed) == 1
    assert parsed.iloc[0]["set"] == {"AAA", "CCC"}


def test_parse_real_upstream_duplicate_date_fragment():
    fixture = Path(__file__).parent / "fixtures/sp500_duplicate_dates.csv"
    parsed = spm.parse_snapshots(fixture.read_bytes())
    assert parsed.date.is_unique
    assert parsed.iloc[0]["date"] == pd.Timestamp("2024-11-23")
    assert len(parsed.iloc[0]["set"]) > 490


def test_hybrid_uses_old_source_for_delisted_names_and_new_only_after_seam():
    seam = "2026-08-18"
    dates = ["1996-01-02", "2016-01-04", seam]
    # Use compact distinct 442-member snapshots to exercise the old feed's
    # legitimate historical row size without tripping a modern-size cutoff.
    old_rows = []
    for date in dates:
        tickers = ",".join(f"T{i}" for i in range(442))
        if date == "2016-01-04":
            tickers += ",AGN"
        old_rows.append(f'{date},"{tickers}"')
    new_rows = []
    for date in [*dates, "2026-08-19"]:
        tickers = ",".join(f"T{i}" for i in range(442))
        new_rows.append(f'{date},"{tickers}"')
    hybrid, audit = spm.splice_sources("date,tickers\n" + "\n".join(old_rows),
                                       "date,tickers\n" + "\n".join(new_rows), "2026-08-19")
    row = hybrid.loc[hybrid.date.eq(pd.Timestamp("2016-01-04"))].iloc[0]
    assert "AGN" in row["set"]
    assert hybrid.date.max() == pd.Timestamp("2026-08-19")
    assert audit["splice_date"] == seam


def test_splice_requires_matching_seam():
    dates = ["1996-01-02", "2026-08-18"]
    old_rows, new_rows = [], []
    for date in dates:
        old_rows.append(f'{date},"' + ",".join(f"T{i}" for i in range(450)) + '"')
        new_rows.append(f'{date},"' + ",".join(f"N{i}" if date.endswith("18") else f"T{i}" for i in range(450)) + '"')
    with pytest.raises(ValueError, match="disagree at splice"):
        spm.splice_sources("date,tickers\n" + "\n".join(old_rows),
                           "date,tickers\n" + "\n".join(new_rows), "2026-08-18")


def test_trading_day_gap_uses_supplied_alpaca_sessions():
    sessions = pd.DatetimeIndex(["2026-12-11", "2026-12-14", "2026-12-15"])
    assert spm.trading_day_gap("2026-12-11", sessions) == 2
    assert spm.trading_day_gap("2026-12-20", sessions) == 0


def test_manifest_pins_source_commit_and_content_hash():
    content = _csv(["1996-01-02", "2026-12-15"]).encode()
    frame = spm.parse_snapshots(content)
    m = spm.build_manifest(content, frame, "abc123", "2026-12-15", 0)
    assert m["source_commit"] == "abc123"
    assert m["sha256"] == hashlib.sha256(content).hexdigest()
    assert m["last_snapshot"] == m["latest_market_session"] == "2026-12-15"
    assert m["source_is_official_spdj"] is False


def test_update_command_refuses_stale_snapshot(tmp_path, monkeypatch):
    cache = tmp_path / "prices.pkl"
    sessions = pd.DatetimeIndex(["2026-12-04", "2026-12-07", "2026-12-08", "2026-12-09",
                                 "2026-12-10", "2026-12-11", "2026-12-14", "2026-12-15"])
    prices = {"Close": pd.DataFrame({"SPY": range(len(sessions))}, index=sessions)}
    pd.to_pickle({"prices": prices}, cache)
    content = _csv(["1996-01-02", "2026-08-18", "2026-12-04"]).encode()
    old = _csv(["1996-01-02", "2026-08-18"]).encode()
    monkeypatch.setattr(updater, "fetch_source", lambda _ref: ("abc123", content, old))
    output = tmp_path / "out.csv"
    with pytest.raises(SystemExit, match="stale by"):
        updater.main(["--price-cache", str(cache), "--output", str(output),
                      "--manifest", str(tmp_path / "manifest.json")])
    assert not output.exists()


def test_honest_eval_reads_csv_cache_without_network(tmp_path, monkeypatch):
    cache = tmp_path / "members.csv"
    cache.write_text(_csv(["1996-01-02", "2026-12-15"]), encoding="utf-8")
    monkeypatch.setenv("MEMBERS_CACHE", str(cache))
    spec = importlib.util.spec_from_file_location("honest_eval_members_test", ROOT / "examples/18_honest_eval.py")
    he = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(he)
    members = he.load_members()
    assert members.index.max() == pd.Timestamp("2026-12-15")
    assert len(members.iloc[-1]["set"]) == 450


def test_honest_eval_never_returns_empty_or_current_universe_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv("MEMBERS_CACHE", str(tmp_path / "missing.csv"))
    spec = importlib.util.spec_from_file_location("honest_eval_members_failure_test", ROOT / "examples/18_honest_eval.py")
    he = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(he)
    monkeypatch.delenv("MEMBERS_CACHE")
    class Response:
        def raise_for_status(self):
            raise RuntimeError("404")
    monkeypatch.setattr("requests.get", lambda *a, **k: Response())
    with pytest.raises(RuntimeError, match="refusing survivorship-biased fallback"):
        he.load_members()

