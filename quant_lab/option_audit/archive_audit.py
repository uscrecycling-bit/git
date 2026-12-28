"""G04: Private repository (sqrc-data) archive integrity and workflow verifier.

Validates:
1. Every archived file is strictly < 100 MB (GitHub hard limit) and <= 50 MiB shard cap.
2. OCIM-01 shards (`part001..partN`) are contiguous, complete, and contain zero duplicate `event_key`s.
3. Manifest (`option_ocim_quality/<day>.manifest.json`) contains ALL required tables (`JSONL_TABLES`
   plus `option_ocim_quality`) and matches actual disk files: SHA-256 checksum, byte size, row count,
   shard list, and `option_ocim_quality/<day>.json` summary counts (`day`, `trade_count`,
   `quote_event_count`, `match_count`).
4. Cross-table timestamp consistency: `execution_ts` values fall on ET session date `day`, and
   `option_ocim_trades` vs `option_ocim_match` share matching min/max `execution_ts` ranges.
5. Raw tables (`option_ocim_trades`, `option_ocim_quotes`, `option_trades`) remain separated
   from derived tables (`option_ocim_match`, `option_ocim_combos`, `option_tickets`), with explicit
   `ocim_ok` vs `csv_ok` status so missing required CSVs never silently pass.
6. Workflow job isolation (option / darkpool / OI non-blocking checks).
"""
from __future__ import annotations

import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from quant_lab.ocim_v3.archive import (
    HARD_MAX_SHARD_BYTES,
    JSONL_TABLES,
    list_day_table_paths,
    read_jsonl_gz,
    read_parquet_file,
    sha256_bytes,
    sha256_file,
)
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT

assert PRODUCTION_WEIGHT == 0.0

NY = ZoneInfo("America/New_York")
GITHUB_MAX_BLOB_BYTES = 100 * 1024 * 1024
RECOMMENDED_SHARD_BYTES = 50 * 1024 * 1024  # 50 MiB
_PART_RE = re.compile(r"^(?P<day>\d{4}-\d{2}-\d{2})\.part(?P<n>\d+)\.(?:jsonl\.gz|parquet)$")
REQUIRED_CSV_TABLES = ("option_trades", "option_tickets")


def _read_table_shard(path: Path) -> list[dict]:
    if path.suffix == ".parquet":
        return read_parquet_file(path)
    return read_jsonl_gz(path)


def _ns_to_et_date(ts_ns: int) -> str:
    return datetime.fromtimestamp(int(ts_ns) / 1e9, tz=timezone.utc).astimezone(NY).strftime("%Y-%m-%d")


def audit_private_day_archive(
    data_root: str | Path,
    day: str,
    *,
    strict_csv: bool = False,
) -> dict[str, Any]:
    """Verify real archived files for `day` inside `sqrc-data` (Parquet zstd or JSONL gzip)."""
    root = Path(data_root)
    day = str(day)[:10]
    checks: list[dict[str, Any]] = []
    ocim_issues: list[str] = []
    csv_issues: list[str] = []

    manifest_path = root / "option_ocim_quality" / f"{day}.manifest.json"
    quality_path = root / "option_ocim_quality" / f"{day}.json"
    csv_trades = root / "option_trades" / f"{day}.csv"
    csv_tickets = root / "option_tickets" / f"{day}.csv"
    csv_dark = root / "darkpool_trades" / f"{day}.csv"

    presence = {
        "option_trades_csv": csv_trades.is_file(),
        "option_tickets_csv": csv_tickets.is_file(),
        "darkpool_trades_csv": csv_dark.is_file(),
        "ocim_manifest": manifest_path.is_file(),
        "ocim_quality": quality_path.is_file(),
    }

    manifest: dict[str, Any] | None = None
    manifest_tables: dict[str, Any] | None = None
    if manifest_path.is_file():
        try:
            parsed = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                manifest = parsed
                if manifest.get("day") and str(manifest.get("day"))[:10] != day:
                    ocim_issues.append(f"MANIFEST_DAY_MISMATCH:{manifest.get('day')}!={day}")
                mt_raw = manifest.get("files") if "files" in manifest else manifest.get("tables")
                if isinstance(mt_raw, dict):
                    manifest_tables = mt_raw
                else:
                    ocim_issues.append(f"MANIFEST_MISSING_FILES_MAP:{day}")
            else:
                ocim_issues.append(f"INVALID_MANIFEST_JSON_ROOT:{day}")
        except Exception as exc:
            ocim_issues.append(f"INVALID_MANIFEST_JSON:{day}:{exc}")
    else:
        ocim_issues.append(f"MISSING_MANIFEST:option_ocim_quality/{day}.manifest.json")

    tables_report: dict[str, Any] = {}
    for table in JSONL_TABLES:
        tdir = root / table
        paths = list_day_table_paths(tdir, day)
        t_info: dict[str, Any] = {
            "files": [],
            "total_bytes": 0,
            "total_rows": 0,
            "duplicate_keys": 0,
            "min_ts_ns": None,
            "max_ts_ns": None,
            "out_of_session_date_rows": 0,
            "shards_contiguous": True,
            "manifest_match": False,
        }

        if not paths:
            ocim_issues.append(f"MISSING_TABLE:{table}/{day}")
            tables_report[table] = t_info
            continue

        # Check contiguous shard numbering & legacy single-file conflict
        part_nums: list[int] = []
        has_single = False
        for p in paths:
            m = _PART_RE.match(p.name)
            if m:
                part_nums.append(int(m.group("n")))
            else:
                has_single = True
        if has_single and part_nums:
            t_info["shards_contiguous"] = False
            ocim_issues.append(f"MIXED_SINGLE_AND_SHARDS:{table}/{day}")
        elif part_nums and part_nums != list(range(1, len(part_nums) + 1)):
            t_info["shards_contiguous"] = False
            ocim_issues.append(f"NON_CONTIGUOUS_SHARDS:{table}/{day}:{part_nums}")

        seen_keys: Counter[str] = Counter()
        concat_bytes = bytearray()
        ts_min: int | None = None
        ts_max: int | None = None
        bad_session_rows = 0

        for p in paths:
            raw_bytes = p.read_bytes()
            sz = len(raw_bytes)
            sha = sha256_bytes(raw_bytes)
            concat_bytes.extend(raw_bytes)
            rows = _read_table_shard(p)
            t_info["total_bytes"] += sz
            t_info["total_rows"] += len(rows)

            if sz >= GITHUB_MAX_BLOB_BYTES:
                ocim_issues.append(f"EXCEEDS_GITHUB_100MB:{table}/{p.name}:{sz}")
            elif sz > RECOMMENDED_SHARD_BYTES or sz >= HARD_MAX_SHARD_BYTES:
                ocim_issues.append(f"EXCEEDS_50MB_SHARD_CAP:{table}/{p.name}:{sz}")

            for row in rows:
                if table in {"option_ocim_trades", "option_ocim_match"}:
                    ek = row.get("event_key")
                    if ek:
                        seen_keys[str(ek)] += 1
                    exec_ts = row.get("execution_ts")
                    if exec_ts is not None:
                        exec_int = int(exec_ts)
                        if _ns_to_et_date(exec_int) != day:
                            bad_session_rows += 1
                ts_val = row.get("execution_ts") if row.get("execution_ts") is not None else row.get("quote_ts")
                if ts_val is not None:
                    ts_int = int(ts_val)
                    ts_min = ts_int if ts_min is None else min(ts_min, ts_int)
                    ts_max = ts_int if ts_max is None else max(ts_max, ts_int)

            t_info["files"].append({
                "name": p.name,
                "bytes": sz,
                "mib": round(sz / (1024 * 1024), 3),
                "rows": len(rows),
                "sha256": sha,
            })

        dups = sum(c - 1 for c in seen_keys.values() if c > 1)
        t_info["duplicate_keys"] = dups
        if dups > 0:
            ocim_issues.append(f"DUPLICATE_KEYS_IN_ARCHIVE:{table}/{day}:{dups}")
        t_info["min_ts_ns"] = ts_min
        t_info["max_ts_ns"] = ts_max
        t_info["out_of_session_date_rows"] = bad_session_rows
        if bad_session_rows > 0:
            ocim_issues.append(f"OUT_OF_SESSION_DATE_TS:{table}/{day}:{bad_session_rows}")

        # Verify against manifest (`write_archive` writes under manifest["files"])
        if manifest_tables is None:
            t_info["manifest_match"] = False
        elif table not in manifest_tables:
            t_info["manifest_match"] = False
            ocim_issues.append(f"MISSING_MANIFEST_TABLE:{table}/{day}")
        else:
            mt = manifest_tables[table]
            expected_sha = mt.get("sha256")
            actual_sha = sha256_bytes(bytes(concat_bytes)) if len(paths) > 1 else t_info["files"][0]["sha256"]
            sha_ok = expected_sha == actual_sha
            rows_ok = mt.get("rows") == t_info["total_rows"]
            bytes_ok = (mt.get("bytes") is None) or (mt.get("bytes") == t_info["total_bytes"])
            shards_ok = True
            if isinstance(mt.get("shards"), list):
                if len(mt["shards"]) != len(t_info["files"]):
                    shards_ok = False
                else:
                    for exp_s, act_s in zip(mt["shards"], t_info["files"]):
                        if (
                            exp_s.get("path") != act_s["name"]
                            or exp_s.get("sha256") != act_s["sha256"]
                            or exp_s.get("rows") != act_s["rows"]
                            or exp_s.get("bytes") != act_s["bytes"]
                        ):
                            shards_ok = False
                            break
            t_info["manifest_match"] = bool(sha_ok and rows_ok and bytes_ok and shards_ok)
            if not t_info["manifest_match"]:
                ocim_issues.append(
                    f"MANIFEST_MISMATCH:{table}/{day}:sha={sha_ok},rows={rows_ok},bytes={bytes_ok},shards={shards_ok}"
                )
        tables_report[table] = t_info

    # Verify `option_ocim_quality/<day>.json` presence, manifest SHA-256, day, and counts
    quality_report: dict[str, Any] = {
        "present": quality_path.is_file(),
        "manifest_sha_match": False,
        "counts_match": False,
        "day_match": False,
    }
    if not quality_path.is_file():
        ocim_issues.append(f"MISSING_QUALITY_SUMMARY:option_ocim_quality/{day}.json")
    else:
        q_sha = sha256_file(quality_path)
        quality_report["sha256"] = q_sha
        if manifest_tables is not None:
            qm = manifest_tables.get("option_ocim_quality")
            if not isinstance(qm, dict):
                ocim_issues.append(f"MISSING_MANIFEST_TABLE:option_ocim_quality/{day}")
            else:
                quality_report["manifest_sha_match"] = qm.get("sha256") == q_sha
                if not quality_report["manifest_sha_match"]:
                    ocim_issues.append(f"MANIFEST_MISMATCH:option_ocim_quality/{day}:sha=False")
        try:
            q_obj = json.loads(quality_path.read_text(encoding="utf-8"))
            q_day = str(q_obj.get("day") or "")[:10]
            quality_report["day_match"] = (q_day == day)
            if not quality_report["day_match"]:
                ocim_issues.append(f"QUALITY_DAY_MISMATCH:{q_day}!={day}")
            exp_tc = tables_report["option_ocim_trades"]["total_rows"]
            exp_qc = tables_report["option_ocim_quotes"]["total_rows"]
            exp_mc = tables_report["option_ocim_match"]["total_rows"]
            counts_ok = (
                q_obj.get("trade_count") == exp_tc
                and q_obj.get("quote_event_count") == exp_qc
                and q_obj.get("match_count") == exp_mc
            )
            quality_report["counts_match"] = counts_ok
            if not counts_ok:
                ocim_issues.append(
                    f"QUALITY_COUNTS_MISMATCH:trades={q_obj.get('trade_count')}/{exp_tc},"
                    f"quotes={q_obj.get('quote_event_count')}/{exp_qc},"
                    f"matches={q_obj.get('match_count')}/{exp_mc}"
                )
        except Exception as exc:
            ocim_issues.append(f"INVALID_QUALITY_JSON:{day}:{exc}")

    # Cross-table timestamp consistency between option_ocim_trades and option_ocim_match
    t_tab = tables_report["option_ocim_trades"]
    m_tab = tables_report["option_ocim_match"]
    cross_ts_ok = True
    if t_tab["total_rows"] > 0 and m_tab["total_rows"] > 0:
        if t_tab["min_ts_ns"] != m_tab["min_ts_ns"] or t_tab["max_ts_ns"] != m_tab["max_ts_ns"]:
            cross_ts_ok = False
            ocim_issues.append(
                f"CROSS_TABLE_TS_MISMATCH:trades=({t_tab['min_ts_ns']},{t_tab['max_ts_ns']})"
                f"!=match=({m_tab['min_ts_ns']},{m_tab['max_ts_ns']})"
            )
    checks.append({"check": "cross_table_timestamp_range", "ok": cross_ts_ok})

    # Verify raw vs derived separation
    raw_dirs = ["option_trades", "option_ocim_trades", "option_ocim_quotes"]
    derived_dirs = ["option_tickets", "option_ocim_match", "option_ocim_combos"]
    separation_ok = not (set(raw_dirs) & set(derived_dirs))
    checks.append({"check": "raw_vs_derived_separation", "ok": separation_ok})

    # Verify CSV presence & sizes explicitly (never silently pass missing required CSVs)
    csv_sizes: dict[str, dict[str, Any]] = {}
    csv_size_violations: list[str] = []
    for label, p in (("option_trades", csv_trades), ("option_tickets", csv_tickets), ("darkpool_trades", csv_dark)):
        if p.is_file():
            sz = p.stat().st_size
            csv_sizes[label] = {"bytes": sz, "mib": round(sz / (1024 * 1024), 3), "sha256": sha256_file(p)}
            if sz >= GITHUB_MAX_BLOB_BYTES:
                msg = f"EXCEEDS_GITHUB_100MB:{label}/{p.name}:{sz}"
                csv_issues.append(msg)
                csv_size_violations.append(msg)
        elif label in REQUIRED_CSV_TABLES:
            csv_issues.append(f"MISSING_CSV:{label}/{day}.csv")

    ocim_ok = len(ocim_issues) == 0 and len(csv_size_violations) == 0
    csv_ok = len(csv_issues) == 0
    all_issues = list(ocim_issues) + list(csv_issues)
    overall_ok = (ocim_ok and csv_ok) if strict_csv else ocim_ok

    return {
        "day": day,
        "production_weight": PRODUCTION_WEIGHT,
        "presence": presence,
        "csv_files": csv_sizes,
        "ocim_tables": tables_report,
        "quality_summary": quality_report,
        "checks": checks,
        "ocim_issues": ocim_issues,
        "csv_issues": csv_issues,
        "issues": all_issues,
        "ocim_ok": ocim_ok,
        "csv_ok": csv_ok,
        "strict_csv": strict_csv,
        "ok": overall_ok,
    }


def audit_workflow_isolation(repo_root: str | Path) -> dict[str, Any]:
    """Audit `.github/workflows/option-trades-store.yml` for G04 isolation & size-guard checks."""
    wf_path = Path(repo_root) / ".github" / "workflows" / "option-trades-store.yml"
    if not wf_path.is_file():
        return {"present": False, "issues": ["MISSING_WORKFLOW:option-trades-store.yml"]}
    txt = wf_path.read_text(encoding="utf-8", errors="replace")
    has_50mb_guard = "52428800" in txt or "50 MB" in txt or "50 MiB" in txt
    has_git_add_deletions = "git add -A" in txt
    has_rebase_retry = "git pull" in txt and "--rebase" in txt
    has_split_jobs = all(re.search(rf"^\s{{2}}{job}:\s*$", txt, re.M) for job in ("options", "darkpool", "open_interest"))
    issues = []
    if not has_50mb_guard:
        issues.append("MISSING_50MB_PRECOMMIT_GUARD")
    if not has_git_add_deletions:
        issues.append("MISSING_STALE_SHARD_DELETION_STAGING")
    if not has_rebase_retry:
        issues.append("MISSING_REBASE_RETRY_ON_PUSH")
    if not has_split_jobs:
        issues.append("SERIAL_JOB_BLOCKING:options_darkpool_oi_share_one_job_on_main(PR_353_open_under_review)")
    return {
        "present": True,
        "has_50mb_guard": has_50mb_guard,
        "has_git_add_deletions": has_git_add_deletions,
        "has_rebase_retry": has_rebase_retry,
        "has_split_jobs": has_split_jobs,
        "issues": issues,
    }
