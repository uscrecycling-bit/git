"""Audit SEC Parquet candidates before replacing the published snapshot."""
import argparse
from collections import defaultdict
from datetime import date, datetime
import hashlib
import json
import math
from pathlib import Path
import re

import pyarrow.parquet as pq

BASE = {"ticker", "filed", "field", "value"}
PROVENANCE = {"period_end", "accession", "accepted_at", "usable_from_session"}
FIELDS = {"EPS季度", "SUE", "净利润", "应计质量", "盈利能力", "股数", "资产增长"}


def day(value):
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value))


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def profile(path, *, strict):
    parquet = pq.ParquetFile(path)
    columns = set(parquet.schema_arrow.names)
    missing = (BASE | PROVENANCE if strict else BASE) - columns
    errors = {"missing_columns": sorted(missing)} if missing else {}
    if BASE - columns:
        return {"errors": errors}
    lineage = strict and not missing
    keys = {}
    distinct_values = defaultdict(set)
    coverage = defaultdict(set)
    field_coverage = defaultdict(set)
    tickers, years = set(), set()
    latest = None
    invalid = 0
    conflicts = 0
    for batch in parquet.iter_batches(columns=sorted(BASE | PROVENANCE if lineage else BASE)):
        for row in batch.to_pylist():
            try:
                ticker, field, value = row["ticker"], row["field"], row["value"]
                filed = day(row["filed"])
                if not isinstance(ticker, str) or not ticker.strip() or field not in FIELDS or not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
                    raise ValueError("invalid core value")
                if lineage:
                    end = day(row["period_end"])
                    accepted = row["accepted_at"]
                    if isinstance(accepted, str):
                        accepted = datetime.fromisoformat(accepted)
                    if not isinstance(accepted, datetime) or accepted.utcoffset() is None:
                        raise ValueError("missing acceptance time zone")
                    if not re.fullmatch(r"\d{10}-\d{2}-\d{6}", row["accession"] or ""):
                        raise ValueError("invalid accession")
                    # Daily signals use complete published dates only. Same-day use is
                    # deliberately disallowed, including anything accepted after close.
                    if not end <= filed < day(row["usable_from_session"]):
                        raise ValueError("invalid publication or period order")
                    from zoneinfo import ZoneInfo
                    if day(row["usable_from_session"]) <= accepted.astimezone(ZoneInfo("America/New_York")).date():
                        raise ValueError("signal session precedes availability")
                    key = (ticker, field, end, row["accession"])
                    signature = (value, filed, accepted, day(row["usable_from_session"]))
                    if key in keys and keys[key] != signature:
                        conflicts += 1
                    keys[key] = signature
                distinct_values[(ticker, filed, field)].add(value)
                tickers.add(ticker)
                years.add(filed.year)
                latest = filed if latest is None else max(filed, latest)
                field_coverage[field].add(ticker)
                coverage[(filed.year, field)].add(ticker)
            except (AttributeError, TypeError, ValueError, OverflowError):
                invalid += 1
    if invalid:
        errors["invalid_rows"] = invalid
    if conflicts:
        errors["conflicting_provenance_rows"] = conflicts
    if not tickers:
        errors["empty_snapshot"] = True
    result = {"errors": errors, "rows": parquet.metadata.num_rows, "tickers": len(tickers),
              "latest_filed": latest.isoformat() if latest else None,
              "distinct_filed_keys": len(distinct_values),
              "filed_keys_with_multiple_values": sum(len(v) > 1 for v in distinct_values.values()),
              "field_coverage": {f: len(v) for f, v in sorted(field_coverage.items())},
              "year_field_coverage": {str(y): {f: len(coverage[y, f]) for f in sorted(FIELDS)}
                                      for y in sorted(years)}}
    return result


def audit(candidate, previous, expected_digest):
    cand = profile(candidate, strict=True)
    prev = profile(previous, strict=False)
    errors = dict(cand["errors"])
    if prev["errors"]:
        errors["invalid_previous"] = prev["errors"]
    if digest(previous) != expected_digest:
        errors["previous_hash_mismatch"] = True
    if "tickers" in cand and prev.get("tickers"):
        if cand["tickers"] < prev["tickers"]:
            errors["lower_ticker_coverage"] = True
        if (cand["latest_filed"] or "") < (prev["latest_filed"] or ""):
            errors["latest_filed_regressed"] = True
        decreases = []
        for y, fields in prev["year_field_coverage"].items():
            for f, v in fields.items():
                new = cand["year_field_coverage"].get(y, {}).get(f, 0)
                if new < v:
                    decreases.append({"year": y, "field": f, "prior": v, "candidate": new})
        if decreases:
            errors["lower_year_field_coverage"] = decreases
    return {"status": "fail" if errors else "pass", "errors": errors,
            "candidate_sha256": digest(candidate), "candidate": cand, "previous": prev}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ("candidate", "previous", "manifest", "report"):
        ap.add_argument(arg, type=Path)
    args = ap.parse_args()
    try:
        expected = json.loads(args.manifest.read_text())["files"]["fundamentals"]["sha256_unzipped"]
        result = audit(args.candidate, args.previous, expected)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        result = {"status": "fail", "errors": {"unreadable_input": str(exc)}}
    args.report.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"SEC snapshot gate: {result['status']}; see {args.report}")
    return 0 if result["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
