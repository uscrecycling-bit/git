import json
import sqlite3
from datetime import date
from pathlib import Path

import pytest

from research.math_kb import (
    KBRecord,
    connect,
    content_hash,
    ingest,
    main,
    manifest,
    sha256_file,
    write_batch,
)

ROOT = Path(__file__).resolve().parents[1]
COMMIT = "d65cb5e4ea0815f092e504d29b5bf4ba95f0b200"
WHEN = "2026-12-25T16:00:00Z"
TODAY = date(2026, 12, 25)


def _formula(expression, key="hawkes-branching-ratio"):
    return KBRecord(
        "formula", key,
        {"expression": expression, "production_weight": 0.0, "mathematically_verified": False},
        "未标明", COMMIT, "absent", "absent", "公式转录，不是数值验证",
    )


def test_duplicate_is_skipped_and_old_text_stays():
    db = connect(Path(":memory:"))
    first = write_batch(db, [_formula("rho = a")], recorded_at=WHEN, today=TODAY)
    second = write_batch(db, [_formula("rho = a")], recorded_at=WHEN, today=TODAY)
    changed = write_batch(db, [_formula("rho = b")], recorded_at=WHEN, today=TODAY)
    rows = db.execute("SELECT payload FROM math_kb_records ORDER BY id").fetchall()
    assert len(first["inserted"]) == 1
    assert second["inserted"] == [] and second["skipped"] == first["inserted"]
    assert len(changed["inserted"]) == 1
    assert json.loads(rows[0]["payload"])["expression"] == "rho = a"
    assert json.loads(rows[1]["payload"])["expression"] == "rho = b"


def test_invalid_row_rolls_back_the_whole_batch():
    db = connect(Path(":memory:"))
    write_batch(db, [_formula("rho = a", "keep")], recorded_at=WHEN, today=TODAY)
    bad = KBRecord("not-a-kind", "new", {"production_weight": 0}, "未标明", COMMIT, "absent", "absent", "x")
    with pytest.raises(ValueError):
        write_batch(db, [_formula("rho = c", "new"), bad], recorded_at=WHEN, today=TODAY)
    keys = [row["natural_key"] for row in db.execute("SELECT natural_key FROM math_kb_records")]
    assert keys == ["keep"]


def test_history_cannot_be_updated_or_deleted():
    db = connect(Path(":memory:"))
    write_batch(db, [_formula("rho = a")], recorded_at=WHEN, today=TODAY)
    with pytest.raises(sqlite3.IntegrityError):
        db.execute("UPDATE math_kb_records SET test_evidence='改写' WHERE id=1")
    with pytest.raises(sqlite3.IntegrityError):
        db.execute("DELETE FROM math_kb_records WHERE id=1")
    assert db.execute("SELECT COUNT(*) FROM math_kb_records").fetchone()[0] == 1


def test_rejects_fake_version_future_stamp_nonzero_weight_and_bad_sha():
    db = connect(Path(":memory:"))
    with pytest.raises(ValueError):
        write_batch(db, [_formula("x")], recorded_at="2026-12-26", today=TODAY)
    fake = KBRecord("formula", "k", {"production_weight": 0}, "research", COMMIT, "absent", "absent", "e")
    with pytest.raises(ValueError):
        write_batch(db, [fake], recorded_at=WHEN, today=TODAY)
    heavy = KBRecord("formula", "k", {"production_weight": 1}, "未标明", COMMIT, "absent", "absent", "e")
    with pytest.raises(ValueError):
        write_batch(db, [heavy], recorded_at=WHEN, today=TODAY)
    short = KBRecord("formula", "k", {"production_weight": 0}, "未标明", "abc", "absent", "absent", "e")
    with pytest.raises(ValueError):
        write_batch(db, [short], recorded_at=WHEN, today=TODAY)
    assert db.execute("SELECT COUNT(*) FROM math_kb_records").fetchone()[0] == 0


def test_archive_ingest_is_incremental_and_does_not_invent_doi_or_rerun():
    archive = json.loads((ROOT / "shared/skb/math_verified_archive.json").read_text(encoding="utf-8"))
    db = connect(Path(":memory:"))
    first = ingest(db, ROOT, archive, commit_sha=COMMIT, recorded_at=WHEN, today=TODAY)
    second = ingest(db, ROOT, archive, commit_sha=COMMIT, recorded_at=WHEN, today=TODAY)
    assert first["inserted"]
    assert second["inserted"] == []
    assert len(second["skipped"]) == len(first["inserted"])
    dois = []
    for row in db.execute("SELECT kind, payload, module_version, code_hash, test_evidence FROM math_kb_records"):
        payload = json.loads(row["payload"])
        assert payload["production_weight"] == 0
        assert payload["mathematically_verified"] is False
        assert row["module_version"] != "research"
        if row["kind"] == "reference" and payload["doi"]:
            dois.append(payload["doi"])
        if row["kind"] == "experiment":
            assert payload["independent_rerun"] is False
            assert payload["counts_are_proof"] is False
            assert "不是本命令重跑" in row["test_evidence"]
    assert "10.1093/biomet/58.1.83" in dois
    assert all(doi.startswith("10.") for doi in dois)
    absent = db.execute(
        "SELECT code_hash, test_hash FROM math_kb_records WHERE natural_key='G-MATH02:not-merged'"
    ).fetchone()
    assert absent["code_hash"] == "absent" and absent["test_hash"] == "absent"
    code = db.execute(
        "SELECT code_hash FROM math_kb_records WHERE kind='algorithm' AND natural_key='G-MATH01'"
    ).fetchone()["code_hash"]
    assert code == sha256_file(ROOT / "research/g_math01_institutional_flow.py")
    limits = json.loads(db.execute(
        "SELECT payload FROM math_kb_records WHERE natural_key='ksg-cmi'"
    ).fetchone()["payload"])["code_limits"]
    assert "严格小于" in limits


def test_cli_writes_sqlite_and_manifest(tmp_path):
    code = main([
        "--root", str(ROOT),
        "--db", str(tmp_path / "math.sqlite"),
        "--archive", "shared/skb/math_verified_archive.json",
        "--commit", COMMIT,
        "--recorded-at", WHEN,
        "--today", "2026-12-25",
        "--manifest", str(tmp_path / "manifest.json"),
    ])
    assert code == 0
    saved = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert saved["mathematically_verified"] is False
    assert saved["production_weight"] == 0
    assert {row["kind"] for row in saved["rows"]} >= {"reference", "formula", "algorithm", "experiment", "failure"}
    again = main([
        "--root", str(ROOT),
        "--db", str(tmp_path / "math.sqlite"),
        "--archive", "shared/skb/math_verified_archive.json",
        "--commit", COMMIT,
        "--recorded-at", WHEN,
        "--today", "2026-12-25",
    ])
    assert again == 0
    db = connect(tmp_path / "math.sqlite")
    assert len(manifest(db)["rows"]) == len(saved["rows"])


def test_content_hash_ignores_nothing_but_is_stable():
    one = _formula("rho = a")
    assert content_hash(one) == content_hash(_formula("rho = a"))
    assert content_hash(one) != content_hash(_formula("rho = b"))
