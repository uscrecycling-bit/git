import json
import sqlite3
from pathlib import Path

from research.math_registry import build_registry, write_sqlite

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "shared" / "skb" / "math_algorithm_registry.json"


def test_registry_lists_five_modules_without_copying_unmerged_code():
    registry = build_registry(ROOT)
    assert [item["module_id"] for item in registry["modules"]] == [
        "G-MATH01", "G-MATH02", "G-MATH03", "G-MATH04", "G-MATH05"]
    by_id = {item["module_id"]: item for item in registry["modules"]}
    assert by_id["G-MATH01"]["status"] == "merged"
    assert by_id["G-MATH01"]["tests_passed"] == 12
    assert by_id["G-MATH01"]["tests_run_on_this_branch"] is True
    assert (ROOT / by_id["G-MATH02"]["code_path"]).is_file() is False
    assert by_id["G-MATH02"]["status"] == "not_merged"
    assert by_id["G-MATH02"]["tests_run_on_this_branch"] is False
    assert by_id["G-MATH05"]["status"] == "not_merged"
    assert any("curse_of_dimensionality_high_dim_z" == item for item in by_id["G-MATH04"]["failure_conditions"])
    assert any(source.get("doi") for source in by_id["G-MATH01"]["sources"])
    assert all(item["production_weight"] == 0.0 for item in registry["modules"])
    assert registry["historical_backtest"] is False
    assert json.loads(REGISTRY.read_text(encoding="utf-8")) == registry
    db = sqlite3.connect(":memory:")
    write_sqlite(registry, db)
    assert db.execute("SELECT COUNT(*) FROM math_algorithms WHERE formal_weight=0").fetchone()[0] == 5
    assert db.execute("SELECT reason FROM math_failures WHERE id='G-MATH02-not-merged'").fetchone()[0]
