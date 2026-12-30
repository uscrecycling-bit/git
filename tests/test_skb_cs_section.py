import json
from pathlib import Path

import pytest

from knowledge_learning.skb_cs import (
    KNOWLEDGE_INDEX,
    LEGACY_CURRICULUM,
    REQUIRED_ENTRY_IDS,
    REQUIRED_HEADINGS,
    CsSectionError,
    load_cs_section,
)

ROOT = Path(__file__).resolve().parents[1]
SECTION = ROOT / "shared" / "skb" / "计算机科学"
INDEX = ROOT / "shared" / "skb" / "knowledge_index.json"


def test_cs_section_loads_six_entries_and_legacy_curriculum():
    loaded = load_cs_section(ROOT)
    ids = [item["id"] for item in loaded["entries"]]
    assert ids == list(REQUIRED_ENTRY_IDS)
    assert loaded["manifest"]["production_weight"] == 0.0
    assert loaded["manifest"]["formal_votes"] == 0
    assert loaded["manifest"]["knowledge_index_written"] is False
    assert loaded["manifest"]["scorecard"]["workflow_enabled"] is False
    assert (ROOT / LEGACY_CURRICULUM).is_file()
    exam_rel = loaded["manifest"]["exam_board_path"]
    assert (ROOT / exam_rel).is_file()
    assert "cs01" in (ROOT / exam_rel).read_text(encoding="utf-8")
    curriculum = (ROOT / LEGACY_CURRICULUM).read_text(encoding="utf-8")
    assert "DEV01" in curriculum and "DEV28" in curriculum
    link = (SECTION / "软件工程课程.md").read_text(encoding="utf-8")
    assert "bot_financial_software_engineering_curriculum_2026-12-27.md" in link
    assert "计算机科学" in loaded["readme"]
    for heading in ("first_pass_rate", "tests_added", "regressions", "L0", "L2"):
        assert heading in loaded["scorecard_text"]


def test_each_entry_has_goals_checklist_pass_criteria_and_exercise():
    loaded = load_cs_section(ROOT)
    for item in loaded["entries"]:
        for heading in REQUIRED_HEADINGS:
            assert f"## {heading}" in item["text"], item["file"]
        assert "通过" in item["text"]
        assert "动手练习" in item["text"]


def test_citation_index_stays_citation_only_and_unmodified_schema():
    payload = json.loads(INDEX.read_text(encoding="utf-8"))
    assert payload["schema_version"] == 1
    assert payload["scope"] == "citation_metadata_and_reviewed_research_status_only"
    assert payload["source_text_included"] is False
    assert payload["sources"] == []
    assert "计算机科学" not in json.dumps(payload, ensure_ascii=False)
    assert KNOWLEDGE_INDEX == INDEX


def test_loader_fails_when_an_entry_file_is_missing(tmp_path):
    section = tmp_path / "shared" / "skb" / "计算机科学"
    section.mkdir(parents=True)
    manifest = json.loads((SECTION / "manifest.json").read_text(encoding="utf-8"))
    (section / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    (section / "README.md").write_text("# stub\n", encoding="utf-8")
    (section / "成绩单.md").write_text("first_pass_rate\n", encoding="utf-8")
    curriculum = tmp_path / LEGACY_CURRICULUM
    curriculum.parent.mkdir(parents=True, exist_ok=True)
    curriculum.write_text("DEV01\n", encoding="utf-8")
    exam = tmp_path / manifest["exam_board_path"]
    exam.parent.mkdir(parents=True, exist_ok=True)
    exam.write_text("cs01\n", encoding="utf-8")
    with pytest.raises(CsSectionError, match="未读到课文"):
        load_cs_section(tmp_path)
