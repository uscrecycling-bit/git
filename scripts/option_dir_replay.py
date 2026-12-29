"""Replay single-leg option large orders and report '?' counts with reasons.

Reads local OCIM-01 JSONL (`data/live_window/ocim01/<day>.jsonl`) and optional
sqrc-data Parquet / CSV (`option_trades`, `option_tickets`, `option_ocim_trades`).
Observation only. Never fabricates quotes. PRODUCTION_WEIGHT stays 0.0.

  python scripts/option_dir_replay.py --day 2026-12-28
  python scripts/option_dir_replay.py --day 2026-12-28 --data-root /path/to/sqrc-data
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

from quant_lab.live_monitor import option_large_order_threshold, option_underlying  # noqa: E402
from quant_lab.live_nbbo import parse_occ_contract  # noqa: E402
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT  # noqa: E402
from quant_lab.option_dir_resolve import (  # noqa: E402
    apply_resolution,
    resolve_single_leg,
    summarize_rows,
)

assert PRODUCTION_WEIGHT == 0.0


def _iter_jsonl(path: Path):
    if not path.is_file():
        return
    opener = path.open
    if path.name.endswith(".gz"):
        import gzip
        opener = lambda p=path: gzip.open(p, "rt", encoding="utf-8")
    with opener(encoding="utf-8") if opener is path.open else opener() as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict):
                yield rec


def _iter_zst(path: Path):
    try:
        from quant_lab.live_record_io import load_path
    except Exception:
        return
    for rec in load_path(path) or ():
        if isinstance(rec, dict):
            yield rec


def _iter_csv(path: Path):
    if not path.is_file():
        return
    with path.open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            yield row


def _iter_parquet(path: Path):
    if not path.is_file():
        return
    try:
        import pyarrow.parquet as pq
    except ImportError:
        return
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=2048):
        for rec in batch.to_pylist():
            if isinstance(rec, dict):
                yield rec


def _iter_path(path: Path):
    name = path.name
    if name.endswith(".jsonl") or name.endswith(".jsonl.gz"):
        yield from _iter_jsonl(path)
    elif name.endswith(".jsonl.zst") or name.endswith(".zst"):
        yield from _iter_zst(path)
    elif path.suffix == ".csv":
        yield from _iter_csv(path)
    elif path.suffix == ".parquet" or name.endswith(".parquet"):
        yield from _iter_parquet(path)


def _read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _read_parquet(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    try:
        import pyarrow.parquet as pq
    except ImportError:
        return []
    table = pq.read_table(path)
    return table.to_pylist()


def _day_files(folder: Path, day: str) -> list[Path]:
    if not folder.is_dir():
        return []
    names = [
        folder / f"{day}.jsonl",
        folder / f"{day}.jsonl.gz",
        folder / f"{day}.jsonl.zst",
        folder / f"{day}.parquet",
        folder / f"{day}.csv",
    ]
    extra = (
        sorted(folder.glob(f"{day}.part*.parquet"))
        + sorted(folder.glob(f"{day}.part*.jsonl"))
        + sorted(folder.glob(f"{day}.part*.jsonl.zst"))
    )
    return [p for p in names + extra if p.is_file()]


def _load_path(path: Path) -> list[dict]:
    if path.suffix == ".jsonl" or path.name.endswith(".jsonl"):
        return _read_jsonl(path)
    if path.suffix == ".csv":
        return _read_csv(path)
    if path.suffix == ".parquet" or path.name.endswith(".parquet"):
        return _read_parquet(path)
    if path.name.endswith(".jsonl.gz"):
        import gzip

        rows = []
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(rec, dict):
                    rows.append(rec)
        return rows
    return []


def discover_sources(day: str, *, ocim: Path | None = None, data_root: Path | None = None, repo: Path = ROOT) -> dict[str, list[Path]]:
    found: dict[str, list[Path]] = {"ocim01": [], "option_trades": [], "option_tickets": [], "option_ocim_trades": []}
    local_ocim = ocim or (repo / "data" / "live_window" / "ocim01" / f"{day}.jsonl")
    if local_ocim.is_file():
        found["ocim01"].append(local_ocim)
    roots = [repo / "data", repo]
    if data_root:
        roots.insert(0, Path(data_root))
    for root in roots:
        for key, names in (
            ("option_trades", ("option_trades", "option_trades")),
            ("option_tickets", ("option_tickets",)),
            ("option_ocim_trades", ("option_ocim_trades", "ocim01")),
        ):
            for name in names:
                found[key].extend(_day_files(Path(root) / name, day))
    for key in found:
        uniq, seen = [], set()
        for path in found[key]:
            resolved = str(path.resolve()) if path.exists() else str(path)
            if resolved in seen:
                continue
            seen.add(resolved)
            uniq.append(path)
        found[key] = uniq
    return found


def _money(row: dict) -> float | None:
    for key in ("money", "premium", "notional"):
        try:
            if row.get(key) not in (None, ""):
                return float(row[key])
        except (TypeError, ValueError):
            continue
    try:
        price, size = float(row.get("price")), float(row.get("size"))
        mult = float(row.get("multiplier") or 100)
        return price * size * mult
    except (TypeError, ValueError):
        return None


def _ns(row: dict):
    for key in ("ns", "execution_ts", "trade_ns"):
        if row.get(key) not in (None, ""):
            try:
                return int(row[key])
            except (TypeError, ValueError):
                continue
    return None


def normalize_print(row: dict) -> dict | None:
    symbol = str(row.get("symbol") or row.get("contract") or row.get("合约") or "")
    parsed = parse_occ_contract(symbol) if symbol else None
    ticker = str(row.get("ticker") or row.get("underlying") or (parsed or {}).get("root") or "")
    ticker = option_underlying(ticker or symbol)
    right = str(row.get("right") or (parsed or {}).get("right") or "").upper()
    price = row.get("price", row.get("成交价"))
    size = row.get("size", row.get("张数"))
    try:
        price_f, size_f = float(price), float(size)
    except (TypeError, ValueError):
        return None
    ns = _ns(row)
    if ns is None or not symbol:
        return None
    money = _money(row)
    bid = row.get("bid", row.get("bid_price"))
    ask = row.get("ask", row.get("ask_price"))
    q_ns = row.get("quote_ts", row.get("quote_ts_ns", row.get("q_ns")))
    q = row.get("q")
    if isinstance(q, (list, tuple)) and len(q) >= 2:
        bid = bid if bid not in (None, "") else q[0]
        ask = ask if ask not in (None, "") else q[1]
        if len(q) > 2 and q_ns in (None, ""):
            q_ns = q[2]
    multi = row.get("multi")
    if multi in (None, ""):
        codes = str(row.get("codes") or row.get("condition") or "")
        multi = any(ch in codes for ch in "fghijlm")
    return {
        "symbol": symbol,
        "ticker": ticker,
        "right": right,
        "price": price_f,
        "size": size_f,
        "ns": int(ns),
        "money": money,
        "multi": bool(multi) if not isinstance(multi, str) else multi.lower() in {"1", "true", "yes"},
        "bid": None if bid in (None, "") else bid,
        "ask": None if ask in (None, "") else ask,
        "quote_ts": None if q_ns in (None, "") else q_ns,
        "q": [None if bid in (None, "") else bid, None if ask in (None, "") else ask, None if q_ns in (None, "") else q_ns],
        "codes": row.get("codes") or row.get("condition") or "",
        "how": row.get("how") or "",
        "exchange": row.get("exchange") or row.get("x") or "",
        "prev": row.get("prev") or row.get("prev_price"),
        "prev_close": row.get("prev_close") or row.get("prior_close") or row.get("prev_daily_close"),
        "quote_source": row.get("quote_source") or "",
        "side": row.get("side") or "unk",
    }


def is_single_leg_large(row: dict) -> bool:
    if row.get("multi"):
        return False
    money = row.get("money")
    if money is None:
        return False
    floor = option_large_order_threshold(row.get("ticker") or row.get("symbol") or "")
    return float(money) + 1e-9 >= float(floor)


def _quote_rank(row: dict) -> tuple:
    bid, ask, q_ns = row.get("bid"), row.get("ask"), row.get("quote_ts")
    trade_ns = row.get("ns")
    try:
        causal = (
            bid not in (None, "") and ask not in (None, "")
            and q_ns not in (None, "") and trade_ns is not None
            and int(q_ns) <= int(trade_ns)
        )
    except (TypeError, ValueError):
        causal = False
    return (1 if causal else 0, 1 if bid not in (None, "") and ask not in (None, "") else 0)


def merge_print(old: dict | None, new: dict) -> dict:
    """Keep the first trade identity, but fill a causal quote from any later copy."""
    if old is None:
        return new
    merged = dict(old)
    if _quote_rank(new) > _quote_rank(old):
        for key in ("bid", "ask", "quote_ts", "q", "quote_source"):
            if new.get(key) not in (None, "", [None, None, None]):
                merged[key] = new[key]
    for key in ("codes", "how", "exchange", "prev", "prev_close", "right", "ticker"):
        if merged.get(key) in (None, "") and new.get(key) not in (None, ""):
            merged[key] = new[key]
    if not merged.get("multi") and new.get("multi"):
        merged["multi"] = new["multi"]
    return merged


def _nbbo_paths(day: str, repo: Path, data_root: Path | None) -> list[Path]:
    folders = [repo / "data" / "live_window" / "nbbo"]
    if data_root:
        folders.insert(0, Path(data_root) / "nbbo")
        folders.insert(0, Path(data_root) / "live_window" / "nbbo")
    paths = []
    for folder in folders:
        paths.extend(_day_files(folder, day))
        direct = folder / f"{day}.jsonl"
        if direct.is_file() and direct not in paths:
            paths.append(direct)
    return paths


def _fill_quote(row: dict, bid, ask, quote_ts) -> None:
    row["bid"], row["ask"], row["quote_ts"] = bid, ask, quote_ts
    row["q"] = [bid, ask, quote_ts]
    row["quote_source"] = row.get("quote_source") or "NBBO_SIDECAR"


def _asof_with_duckdb(prints: list[dict], quotes: list[dict]) -> int | None:
    """Reuse main's DuckDB ASOF JOIN (quote_ts <= trade_ts). None if DuckDB is unavailable."""
    try:
        from quant_lab.duckdb_recompute import asof_match, duckdb_available
    except Exception:
        return None
    if not duckdb_available() or not prints:
        return None
    trades = []
    for i, row in enumerate(prints):
        trades.append({
            "event_key": str(i),
            "symbol": row["symbol"],
            "ticker": row.get("ticker") or "",
            "right": row.get("right"),
            "opt_right": "",
            "price": row["price"],
            "size": row["size"],
            "premium": row.get("money") or 0.0,
            "execution_ts": int(row["ns"]),
            "trade_ts": int(row["ns"]),
            "single_leg": not row.get("multi"),
            "before_side": "unk",
            "before_direction": "?",
            "before_dir_source": "",
            "how": row.get("how") or "",
            "condition": row.get("codes") or row.get("condition") or "",
        })
    try:
        matched = asof_match(trades, quotes)
    except Exception:
        return None
    filled = 0
    by_i = {int(item["event_key"]): item for item in matched}
    for i, row in enumerate(prints):
        if _quote_rank(row)[0]:
            continue
        hit = by_i.get(i) or {}
        if hit.get("bid") is None or hit.get("ask") is None or hit.get("quote_ts") is None:
            continue
        if int(hit["quote_ts"]) > int(row["ns"]):
            continue
        _fill_quote(row, hit["bid"], hit["ask"], hit["quote_ts"])
        filled += 1
    return filled


def attach_nbbo_asof(prints: list[dict], day: str, *, repo: Path = ROOT, data_root: Path | None = None) -> int:
    """Fill missing quotes from nbbo sidecar: exact trade key, else as-of quote_ts <= trade_ts."""
    by_key: dict[tuple, dict] = {}
    by_symbol: dict[str, list[tuple[int, float, float]]] = {}
    quote_events: list[dict] = []
    for path in _nbbo_paths(day, repo, data_root):
        for rec in _iter_path(path):
            symbol = str(rec.get("symbol") or "")
            bid, ask = rec.get("bid"), rec.get("ask")
            q_ns = rec.get("quote_ts", rec.get("ns"))
            if not symbol or bid in (None, "") or ask in (None, "") or q_ns in (None, ""):
                continue
            try:
                bid_f, ask_f, q_i = float(bid), float(ask), int(q_ns)
            except (TypeError, ValueError):
                continue
            if bid_f <= 0 or ask_f <= 0:
                continue
            trade_ns = rec.get("ns")
            price, size = rec.get("price"), rec.get("size")
            if trade_ns is not None and price is not None and size is not None and q_i <= int(trade_ns):
                by_key[(symbol, int(trade_ns), float(price), float(size))] = {
                    "bid": bid_f, "ask": ask_f, "quote_ts": q_i,
                }
            by_symbol.setdefault(symbol, []).append((q_i, bid_f, ask_f))
            quote_events.append({
                "symbol": symbol,
                "bid": bid_f,
                "ask": ask_f,
                "quote_ts": q_i,
                "bid_size": rec.get("bid_size"),
                "ask_size": rec.get("ask_size"),
                "quote_source": "nbbo",
            })
    filled = 0
    pending = []
    for row in prints:
        if _quote_rank(row)[0]:
            continue
        key = (row["symbol"], int(row["ns"]), float(row["price"]), float(row["size"]))
        hit = by_key.get(key)
        if hit:
            _fill_quote(row, hit["bid"], hit["ask"], hit["quote_ts"])
            filled += 1
        else:
            pending.append(row)
    duck_filled = _asof_with_duckdb(pending, quote_events)
    if duck_filled is not None:
        return filled + duck_filled
    for rows in by_symbol.values():
        rows.sort(key=lambda item: item[0])
    for row in pending:
        if _quote_rank(row)[0]:
            continue
        hist = by_symbol.get(row["symbol"]) or []
        chosen = None
        for q_i, bid_f, ask_f in hist:
            if q_i <= int(row["ns"]):
                chosen = (bid_f, ask_f, q_i)
            else:
                break
        if not chosen:
            continue
        _fill_quote(row, chosen[0], chosen[1], chosen[2])
        filled += 1
    return filled


def load_prints(day: str, *, ocim: Path | None = None, data_root: Path | None = None, repo: Path = ROOT) -> tuple[list[dict], dict]:
    sources = discover_sources(day, ocim=ocim, data_root=data_root, repo=repo)
    merged: dict[tuple, dict] = {}
    used = []
    raw_n = 0
    for key in ("ocim01", "option_ocim_trades", "option_trades", "option_tickets"):
        for path in sources[key]:
            saw = False
            for rec in _iter_path(path):
                raw_n += 1
                saw = True
                row = normalize_print(rec)
                if not row:
                    continue
                trade = (row["symbol"], row["ns"], row["price"], row["size"])
                merged[trade] = merge_print(merged.get(trade), row)
            if saw:
                used.append(str(path))
    prints = list(merged.values())
    prints.sort(key=lambda r: (r["ns"], r["symbol"], r["price"]))
    nbbo_filled = attach_nbbo_asof(prints, day, repo=repo, data_root=data_root)
    return prints, {"sources": used, "raw": raw_n, "normalized": len(prints), "nbbo_filled": nbbo_filled}


def attach_prev_and_close(prints: list[dict]) -> None:
    last_diff: dict[str, float] = {}
    last_px: dict[str, float] = {}
    closes: dict[str, float] = {}
    for row in prints:
        symbol = row["symbol"]
        if row.get("prev_close") not in (None, ""):
            try:
                closes[symbol] = float(row["prev_close"])
            except (TypeError, ValueError):
                pass
        elif symbol in closes and row.get("prev_close") in (None, ""):
            row["prev_close"] = closes[symbol]
        prev = last_diff.get(symbol)
        if row.get("prev") in (None, "") and prev is not None:
            row["prev"] = prev
        px = float(row["price"])
        if symbol in last_px and last_px[symbol] != px:
            last_diff[symbol] = last_px[symbol]
        last_px[symbol] = px


def classify_prints(prints: list[dict], *, mode: str) -> list[dict]:
    attach_prev_and_close(prints)
    singles = [dict(r) for r in prints if is_single_leg_large(r)]
    by_symbol: dict[str, list[dict]] = {}
    for row in prints:
        by_symbol.setdefault(row["symbol"], []).append(row)
    out = []
    for row in singles:
        resolved = resolve_single_leg(row, siblings=by_symbol.get(row["symbol"]), mode=mode)
        apply_resolution(row, resolved)
        if resolved.get("label"):
            row["side_label"] = resolved["label"]
        out.append(row)
    return out


def replay_day(
    day: str,
    *,
    ocim: Path | None = None,
    data_root: Path | None = None,
    repo: Path = ROOT,
    prints: list[dict] | None = None,
) -> dict:
    meta = {"sources": [], "raw": 0, "normalized": 0}
    if prints is None:
        loaded, meta = load_prints(day, ocim=ocim, data_root=data_root, repo=repo)
        prints = loaded
    else:
        prints = [normalize_print(r) or r for r in prints]
        prints = [r for r in prints if r.get("symbol") and r.get("ns") is not None]
        meta = {"sources": ["fixture"], "raw": len(prints), "normalized": len(prints)}
    baseline = classify_prints(prints, mode="baseline")
    improved = classify_prints(prints, mode="improved")
    return {
        "day": day,
        "production_weight": PRODUCTION_WEIGHT,
        "load": meta,
        "baseline": summarize_rows(baseline),
        "improved": summarize_rows(improved),
    }


def _print_report(report: dict) -> None:
    def block(title, summary):
        tiers = summary["tiers"]
        reasons = summary["unk_reasons"]
        print(f"{title}: n={summary['n']}  BULL {tiers['BULL']} / BEAR {tiers['BEAR']} / NEUT {tiers['NEUT']} / ? {tiers['?']}")
        print(f"  causal NBBO: {summary['causal_nbbo']}")
        print(f"  ? reasons: no_quote {reasons['no_quote']} / stale_quote {reasons['stale_quote']} / at_mid {reasons['at_mid']} / other {reasons['other']}")
        print(f"  dir_source: {summary['dir_source']}")
        calls, puts = summary["by_right"]["C"], summary["by_right"]["P"]
        print(f"  Calls: n={calls['n']} ?={calls['?']}   Puts: n={puts['n']} ?={puts['?']}")
        tickers = sorted(summary["by_ticker"].items(), key=lambda kv: (-kv[1]["?"], kv[0]))
        for ticker, slot in tickers:
            if not ticker:
                continue
            print(f"  {ticker}: n={slot['n']} ?={slot['?']} reasons={slot['reasons']}")

    print(f"day {report['day']}  sources={report['load']['sources'] or ['(none)']}  weight={report['production_weight']}")
    if not report["load"]["normalized"]:
        print("no local/archived prints found; pass --ocim / --data-root or use fixtures in tests")
    block("baseline", report["baseline"])
    block("improved", report["improved"])
    before, after = report["baseline"]["tiers"]["?"], report["improved"]["tiers"]["?"]
    print(f"? count: {before} → {after}  (delta {after - before})")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Replay single-leg option direction and count '?' reasons")
    parser.add_argument("--day", required=True)
    parser.add_argument("--ocim", type=Path, default=None)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    report = replay_day(args.day, ocim=args.ocim, data_root=args.data_root)
    slim = {k: v for k, v in report.items() if not k.endswith("_rows")}
    if args.json:
        print(json.dumps(slim, ensure_ascii=False, indent=2, default=str))
    else:
        _print_report(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
