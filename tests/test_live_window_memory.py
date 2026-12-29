"""SQRC看盘: raw OCIM-01 stays on disk; restart memory stays bounded."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from quant_lab.live_record_io import append_day_records, iter_day_records  # noqa: E402
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT  # noqa: E402
from quant_lab.ocim_v3.recording import append_jsonl, build_record  # noqa: E402

DAY = "2026-12-28"
N_RECORDS = 100_000
N_LARGE = 2_500
RSS_BUDGET_MB = 350.0
TRACE_BUDGET_MB = 120.0


def _write_day(path: Path) -> None:
    ns0 = 1_798_473_600_000_000_123
    batch = []
    path.parent.mkdir(parents=True, exist_ok=True)
    for i in range(N_RECORDS):
        large = i < N_LARGE
        rec = build_record(
            source="synthetic",
            symbol="NVDA270115C00200000",
            price=10.10,
            size=1500 if large else 20 + (i % 3),
            execution_ts=ns0 + i * 1_000_000,
            received_at=ns0 + i * 1_000_000 + 40,
            bid=9.90,
            ask=10.10,
            quote_ts=ns0 + i * 1_000_000 - 40_000_000,
            trade_id=f"t{i}",
            condition="" if large else "f",
            underlying_price=140.0,
            iv=0.41,
            delta=0.55,
            oi=4200,
        )
        rec["iv"] = 0.41
        rec["delta"] = 0.55
        rec["underlying_price"] = 140.0
        rec["oi"] = 4200
        batch.append(rec)
        if len(batch) >= 2000:
            append_jsonl(path, batch)
            batch = []
    if batch:
        append_jsonl(path, batch)


def test_production_weight_stays_zero():
    assert PRODUCTION_WEIGHT == 0.0


def test_stream_iter_matches_full_fields(tmp_path):
    rec = build_record(
        source="live_8765",
        symbol="NVDA270115C00200000",
        price=10.10,
        size=1500,
        execution_ts=1_798_473_600_000_000_123,
        received_at=1_798_473_600_000_000_223,
        bid=9.90,
        ask=10.10,
        quote_ts=1_798_473_600_000_000_083,
        trade_id="keep-fields",
        condition="",
        underlying_price=140.0,
        iv=0.41,
        delta=0.55,
        oi=4200,
    )
    append_day_records(tmp_path, DAY, [rec])
    got = next(iter_day_records(tmp_path, DAY))
    assert got["trade_id"] == "keep-fields"
    assert got["bid"] == 9.90 and got["ask"] == 10.10
    assert got["quote_age_ms"] == rec["quote_age_ms"]
    assert got["underlying_price"] == 140.0
    assert got["iv"] == 0.41 and got["delta"] == 0.55 and got["oi"] == 4200
    assert got["exchange"] == rec["exchange"]
    assert got["condition"] == rec["condition"]


_CHILD = r"""
import gc, json, sys, tracemalloc
from pathlib import Path
ROOT = Path(sys.argv[1])
DAY = sys.argv[2]
tmp = Path(sys.argv[3])
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import pandas as pd
from quant_lab import alpaca_data as ad
from quant_lab import live_tape as lt

def rss_mb():
    with open("/proc/self/status", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
    return -1.0

bounds = (pd.Timestamp(f"{DAY} 09:30", tz=ad.NY), pd.Timestamp(f"{DAY} 16:00", tz=ad.NY))
tape = lt.Tape(["NVDA"])
tape.nbbo_dir = tmp / "nbbo"
tape.dark_dir = tmp / "dark"
tape.ocim01_dir = tmp / "ocim01"
tape.paths = {"NVDA": pd.Series([140.0], index=[bounds[0]])}
tape.ratio = {}
tape.set_watchlist(["NVDA"])
tape.option_live = lambda: False
tape.active = lambda: False
tape._allow_rest_snapshot = False
tape.reset_stock(DAY, bounds)
gc.collect()
tracemalloc.start()
tape.reset_option(DAY, bounds)
_current, peak = tracemalloc.get_traced_memory()
tracemalloc.stop()
gc.collect()
restored = tape.options.all()
raw = next(tape.iter_ocim01_raw(ticker="NVDA"))
print(json.dumps({
    "rss_mb": rss_mb(),
    "trace_peak_mb": peak / (1024 * 1024),
    "disk_n": sum(1 for _ in tape.iter_ocim01_raw()),
    "pending": len(tape.ocim01.pending()) if hasattr(tape.ocim01, "pending") else len(tape.ocim01.values()),
    "large_quotes": len(getattr(tape.ocim01, "large_quotes", {})),
    "restored": len(restored),
    "quotes_ok": all(row.get("q") and row["q"][0] == 9.90 and row["q"][1] == 10.10 and row["q"][2] <= row["ns"] for row in restored),
    "sides_ok": all(row.get("side") in {"bull", "bear", "mid"} for row in restored),
    "raw_ok": bool(raw.get("trade_id") and "quote_age_ms" in raw and "underlying_price" in raw),
}))
"""


def test_restart_streams_full_day_under_memory_budget(tmp_path):
    path = tmp_path / "ocim01" / f"{DAY}.jsonl"
    _write_day(path)
    assert path.stat().st_size > 50_000_000

    # Isolate RSS from the rest of the pytest process. Full-suite runners keep
    # hundreds of MB from earlier tests; the 350 MB budget is for this load.
    proc = subprocess.run(
        [sys.executable, "-c", _CHILD, str(ROOT), DAY, str(tmp_path)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    got = json.loads(proc.stdout.strip().splitlines()[-1])
    assert got["disk_n"] == N_RECORDS
    assert got["pending"] == 0
    assert got["large_quotes"] < N_LARGE * 3
    assert got["restored"] == N_LARGE
    assert got["quotes_ok"] and got["sides_ok"] and got["raw_ok"]
    assert got["trace_peak_mb"] < TRACE_BUDGET_MB, f"tracemalloc peak {got['trace_peak_mb']:.1f} MB"
    assert got["rss_mb"] < RSS_BUDGET_MB, f"steady RSS {got['rss_mb']:.1f} MB"
