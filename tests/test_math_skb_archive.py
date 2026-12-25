import json
import sqlite3
from pathlib import Path

from research.math_skb_archive import FORMULAS, archive_document, load_modules, run_math_tests, write_sqlite

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "shared" / "skb" / "math_verified_archive.json"


def test_retest_writes_formulas_citations_and_failures_without_inventing_dois():
    modules = load_modules(ROOT)
    observed = run_math_tests(ROOT)
    assert observed["G-MATH01"]["passed"] == 12 and observed["G-MATH01"]["failed"] == 0
    assert observed["G-MATH03"]["passed"] == 12 and observed["G-MATH03"]["failed"] == 0
    assert observed["G-MATH04"]["passed"] == 11 and observed["G-MATH04"]["failed"] == 0
    saved = json.loads(ARCHIVE.read_text(encoding="utf-8"))
    by_id = {item["module_id"]: item for item in saved["modules"]}
    for module_id, run in observed.items():
        assert by_id[module_id]["retest"]["passed"] == run["passed"]
        assert by_id[module_id]["retest"]["failed"] == run["failed"]
        assert by_id[module_id]["retest"]["returncode"] == 0
    assert saved["formulas"] == archive_document(modules, observed)["formulas"]
    assert saved["historical_backtest"] is False and saved["production_weight"] == 0.0
    assert [item["module_id"] for item in saved["not_merged"]] == ["G-MATH02", "G-MATH05"]
    db = sqlite3.connect(":memory:")
    write_sqlite(db, modules, observed)
    assert db.execute("SELECT COUNT(*) FROM math_formulas").fetchone()[0] == len(FORMULAS)
    assert db.execute("SELECT COUNT(*) FROM math_algorithms WHERE formal_weight=0").fetchone()[0] == 5
    assert db.execute("SELECT COUNT(*) FROM math_references").fetchone()[0] == 6
    stored = db.execute("SELECT doi FROM math_references").fetchall()
    assert all(doi[0].startswith("10.") for doi in stored)
    reason = db.execute("SELECT reason FROM math_failures WHERE id='G-MATH02-not-merged'").fetchone()[0]
    assert "不复制" in reason
    modes = db.execute("SELECT reason FROM math_failures WHERE id LIKE 'G-MATH04-condition-%'").fetchall()
    assert any("curse_of_dimensionality_high_dim_z" in row[0] for row in modes)
    assert "64" in saved["knowledge_index"]
