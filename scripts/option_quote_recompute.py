"""Offline Massive NBBO fill for a past SQRC看盘 recording day.

Reads recorded option trades, queries Massive GET /v3/quotes/O:{OCC} at the
trade timestamp, and writes a sidecar. Raw OCIM-01 / NBBO files are not mutated.
Keys are never printed. Observation only. PRODUCTION_WEIGHT stays 0.0.

python scripts/option_quote_recompute.py --day 2026-12-28
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

from quant_lab.live_record_io import iter_day_records  # noqa: E402
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT  # noqa: E402
from quant_lab.ocim_v3.recording import default_ocim01_dir  # noqa: E402
from quant_lab.option_quote_backfill import (  # noqa: E402
    SOURCE_MASSIVE,
    MassiveQuoteProvider,
    RateLimiter,
    load_massive_key,
    quote_lag_ms,
    usable_for_direction,
)

assert PRODUCTION_WEIGHT == 0.0

SCHEMA = "sqrc-nbbo-recompute-v1"


def default_out_dir(root: Path | None = None) -> Path:
    base = Path(root) if root is not None else ROOT
    return base / "data" / "live_window" / "nbbo_recompute"


def trade_needs_quote(rec: dict) -> bool:
    if rec.get("bid") is None or rec.get("ask") is None or rec.get("quote_ts") is None:
        return True
    try:
        trade_ns = int(rec.get("execution_ts", rec.get("ns")))
        quote_ns = int(rec.get("quote_ts"))
    except (TypeError, ValueError):
        return True
    return quote_ns > trade_ns


def recompute_day(
    day: str,
    *,
    ocim_dir: Path | None = None,
    out_dir: Path | None = None,
    provider: MassiveQuoteProvider | None = None,
    limiter: RateLimiter | None = None,
    root: Path | None = None,
) -> dict:
    day = str(day)[:10]
    ocim_dir = Path(ocim_dir) if ocim_dir is not None else default_ocim01_dir(root or ROOT)
    out_dir = Path(out_dir) if out_dir is not None else default_out_dir(root or ROOT)
    provider = provider or MassiveQuoteProvider()
    limiter = limiter or RateLimiter()
    if not provider.available:
        return {"ok": False, "error": "missing_massive_key", "day": day, "filled": 0, "n": 0}
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{day}.jsonl"
    n = 0
    missing = 0
    filled = 0
    errors = 0
    usable_n = 0
    with out_path.open("w", encoding="utf-8") as fh:
        from quant_lab.live_record_io import load_day_records
        for rec in load_day_records(ocim_dir, day):
            if not isinstance(rec, dict):
                continue
            symbol = rec.get("symbol")
            trade_ns = rec.get("execution_ts", rec.get("ns"))
            price, size = rec.get("price"), rec.get("size")
            if not symbol or trade_ns is None or price is None or size is None:
                continue
            n += 1
            if not trade_needs_quote(rec):
                continue
            missing += 1
            if not limiter.wait(timeout_s=5.0):
                errors += 1
                continue
            try:
                quote = provider.fetch(str(symbol), int(trade_ns))
            except Exception:
                errors += 1
                continue
            row = {
                "schema": SCHEMA,
                "day": day,
                "symbol": symbol,
                "ns": int(trade_ns),
                "price": float(price),
                "size": float(size),
                "event_key": rec.get("event_key"),
                "quote_source": "rest",
                "production_weight": PRODUCTION_WEIGHT,
            }
            if not quote:
                row.update({"bid": None, "ask": None, "quote_ts": None, "quote_lag_ms": None, "usable": False})
            else:
                lag = quote.get("quote_lag_ms")
                if lag is None:
                    lag = quote_lag_ms(trade_ns, quote.get("quote_ts"))
                usable = usable_for_direction(trade_ns, quote.get("quote_ts"))
                row.update({
                    "bid": quote.get("bid"),
                    "ask": quote.get("ask"),
                    "quote_ts": quote.get("quote_ts"),
                    "bid_size": quote.get("bid_size"),
                    "ask_size": quote.get("ask_size"),
                    "quote_lag_ms": lag,
                    "usable": bool(usable),
                })
                filled += 1
                if usable:
                    usable_n += 1
            fh.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    return {
        "ok": True,
        "day": day,
        "n": n,
        "missing": missing,
        "filled": filled,
        "usable": usable_n,
        "errors": errors,
        "sidecar": str(out_path),
        "production_weight": PRODUCTION_WEIGHT,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", required=True)
    ap.add_argument("--ocim-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args(argv)
    if not load_massive_key():
        print("没有 MASSIVE_API_KEY，跳过")
        return 0
    got = recompute_day(args.day, ocim_dir=args.ocim_dir, out_dir=args.out_dir)
    print(
        f"recompute {got.get('day')} n={got.get('n')} missing={got.get('missing')} "
        f"filled={got.get('filled')} usable={got.get('usable')} errors={got.get('errors')}"
    )
    return 0 if got.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
