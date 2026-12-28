"""Versioned sidecar output. Never overwrites raw historical CSVs."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

from quant_lab.ocim_v3.constants import CLASSIFIER_VERSION
from quant_lab.ocim_v3.types import Classification

SIDECAR_FIELDS = [
    "classifier_version",
    "group_id",
    "structure_type",
    "direction_label",
    "direction_source",
    "evidence_grade",
    "direction_confidence",
    "structure_confidence",
    "volatility_label",
    "greeks_source",
    "quote_age_ms",
    "net_delta",
    "delta_lower",
    "delta_upper",
    "known_ratio",
    "gross_premium",
    "net_debit_credit",
    "dollar_delta",
    "classified_at",
    "available_at",
    "reason_code",
    "print_ids",
    "allocated_quantities",
    "financing_candidate",
    "lambda_value",
    "quote_source",
    "notes",
    "raw_checksum",
    "sidecar_checksum",
]


def file_checksum(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def rows_checksum(rows: list[dict]) -> str:
    blob = json.dumps(rows, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()


def write_sidecar(
    sidecar_path: str | Path,
    rows: list[Classification] | list[dict],
    *,
    raw_path: str | Path | None = None,
    classifier_version: str = CLASSIFIER_VERSION,
) -> dict:
    """Write a versioned sidecar. Refuse to overwrite the raw file.

    Re-running with the same rows is idempotent: identical checksum, no raw mutation.
    """
    sidecar = Path(sidecar_path)
    raw = Path(raw_path) if raw_path is not None else None
    if raw is not None and sidecar.resolve() == raw.resolve():
        raise ValueError("sidecar path must not overwrite raw historical data")
    if sidecar.suffix.lower() == ".csv" and raw is not None and sidecar.name == raw.name and sidecar.parent == raw.parent:
        raise ValueError("sidecar must use a versioned derived filename")

    payload = [r.as_sidecar() if isinstance(r, Classification) else dict(r) for r in rows]
    raw_sum = file_checksum(raw) if raw is not None and raw.is_file() else ""
    for row in payload:
        row["classifier_version"] = classifier_version
        row["raw_checksum"] = raw_sum
    side_sum = rows_checksum(payload)
    for row in payload:
        row["sidecar_checksum"] = side_sum

    sidecar.parent.mkdir(parents=True, exist_ok=True)
    if sidecar.is_file():
        with sidecar.open(encoding="utf-8", newline="") as fh:
            old = list(csv.DictReader(fh))
        if old and old[0].get("sidecar_checksum") == side_sum and old[0].get("raw_checksum") == raw_sum:
            if raw is not None and raw.is_file() and file_checksum(raw) != raw_sum:
                raise RuntimeError("raw checksum changed during idempotent rewrite")
            return {"path": str(sidecar), "checksum": side_sum, "idempotent": True, "raw_checksum": raw_sum}

    with sidecar.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=SIDECAR_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in payload:
            writer.writerow({k: row.get(k, "") for k in SIDECAR_FIELDS})

    if raw is not None and raw.is_file() and file_checksum(raw) != raw_sum:
        raise RuntimeError("raw historical file was mutated")
    return {"path": str(sidecar), "checksum": side_sum, "idempotent": False, "raw_checksum": raw_sum}
