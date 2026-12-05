from __future__ import annotations

import json
from pathlib import Path
import sys
import types
import zipfile

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from knowledge_learning.engine import DEFAULT_LIBRARY, DEFAULT_OUTBOX, DEFAULT_STORE, generate_tasks, learning_report, scan_library, shared_index
from knowledge_learning.ingest import AuthorizationError, SourceUnit, extract_units, load_metadata
from knowledge_learning.store import KnowledgeStore


RIGHTS = {
    "title": "Synthetic Research Notes",
    "authors": ["Test Author"],
    "version": "1",
    "rights_basis": "open_access_license",
    "rights_reference": "https://example.org/license",
    "authorized_for_private_research": True,
}


def test_default_material_and_database_paths_are_inside_ignored_namespace():
    private = Path(__file__).resolve().parents[1] / "knowledge_learning"
    assert DEFAULT_LIBRARY.is_relative_to(private)
    assert DEFAULT_STORE.is_relative_to(private)
    assert DEFAULT_OUTBOX.is_relative_to(private)


def write_sidecar(path: Path, metadata=None):
    path.with_suffix(path.suffix + ".meta.json").write_text(json.dumps(metadata or RIGHTS), encoding="utf-8")


def epub(path: Path):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("META-INF/container.xml", '<container><rootfiles><rootfile full-path="OEBPS/content.opf"/></rootfiles></container>')
        z.writestr("OEBPS/content.opf", '<package xmlns="http://www.idpf.org/2007/opf"><manifest><item id="c1" href="chapter1.xhtml"/></manifest><spine><itemref idref="c1"/></spine></package>')
        z.writestr("OEBPS/chapter1.xhtml", '<html><body><h1>Chapter 1 Trend</h1><p>Momentum = return over a fixed period.</p></body></html>')


def test_text_ingest_requires_explicit_rights_and_keeps_chapter_locations(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("Preface\n\nChapter 1 Trend\nMomentum is a candidate factor.\n\nChapter 2 Risk\nVolatility is measured with sigma = std.", encoding="utf-8")
    with pytest.raises(AuthorizationError):
        load_metadata(path)
    write_sidecar(path)
    units = extract_units(path)
    assert [u.chapter for u in units] == ["Preface", "Chapter 1 Trend", "Chapter 2 Risk"]
    assert all(u.page is None for u in units)


def test_epub_spine_is_parsed_in_reading_order(tmp_path):
    path = tmp_path / "notes.epub"
    epub(path)
    units = extract_units(path)
    assert len(units) == 1
    assert units[0].unit_ref == "spine-0001"
    assert "Momentum = return" in units[0].text


def test_pdf_reader_retains_one_based_page_citations(monkeypatch, tmp_path):
    class Page:
        def __init__(self, text): self.text = text
        def extract_text(self): return self.text
    class Reader:
        def __init__(self, path, strict=False): self.pages = [Page("Chapter 1 Trend\nRSI = 30"), Page("Volatility and risk")]
    monkeypatch.setitem(sys.modules, "pypdf", types.SimpleNamespace(PdfReader=Reader))
    path = tmp_path / "paper.pdf"
    path.write_bytes(b"synthetic fixture")
    units = extract_units(path)
    assert [(u.page, u.chapter) for u in units] == [(1, "Chapter 1 Trend"), (2, "Chapter 1 Trend")]


def test_scan_deduplicates_and_never_indexes_unauthorized_files(tmp_path):
    library, db = tmp_path / "library", tmp_path / "db" / "skle.sqlite"
    library.mkdir()
    notes = library / "quant.txt"
    notes.write_text("Chapter 1 Factors\nMomentum predicts returns. IC = rank(signal, return).", encoding="utf-8")
    result = scan_library(library, db)
    assert result["unauthorized"] == 1 and result["ingested"] == 0
    write_sidecar(notes)
    first = scan_library(library, db)
    second = scan_library(library, db)
    assert first["ingested"] == 1
    assert second["duplicates"] == 1
    assert first["progress"]["documents"] == 1
    with KnowledgeStore(db) as store:
        results = store.search("Momentum")
        assert results[0]["title"] == RIGHTS["title"]
        assert results[0]["chapter"] == "Chapter 1 Factors"
        assert results[0]["page"] is None
        assert "body" not in results[0]


def test_candidates_need_human_completion_before_a_see_task_is_emitted(tmp_path):
    db = tmp_path / "skle.sqlite"
    with KnowledgeStore(db) as store:
        result = store.ingest(sha256="a" * 64, metadata=RIGHTS, source_name="book.txt", media_type="txt",
                              units=[SourceUnit("page-1", "Chapter 1", 12, "Momentum = price return. Buy when above moving average.")])
        rows = store.db.execute("SELECT candidate_id FROM candidates ORDER BY candidate_id").fetchall()
        assert result["new_units"] == 1 and len(rows) >= 1
        candidate_id = rows[0]["candidate_id"]
        outbox = tmp_path / "outbox"
        assert generate_tasks(db, outbox)["created"] == []
        h = {"signal_definition": "20-day price momentum", "entry": "signal at close, buy next open",
             "exit": "sell after 20 sessions at open", "stop": "none", "universe": "SPY daily bars",
             "horizon": "20 sessions", "baseline": "historical up-rate", "primary_metric": "Brier score"}
        store.mark_candidate(candidate_id, review_status="approved_for_research", hypothesis=h)
        made = generate_tasks(db, outbox)
        assert len(made["created"]) == 1
        task = json.loads(next(outbox.glob("*.json")).read_text(encoding="utf-8"))
        assert task["status"] == "proposed" and task["formal_weight"] == 0
        assert task["source"]["page"] == 12


def test_failed_learning_experiment_is_retained_with_reason_and_no_raw_excerpt_in_report(tmp_path):
    db = tmp_path / "skle.sqlite"
    with KnowledgeStore(db) as store:
        store.ingest(sha256="b" * 64, metadata=RIGHTS, source_name="book.txt", media_type="txt",
                     units=[SourceUnit("p1", "Chapter 1", 9, "The proprietary sentence should remain private. Momentum factor.")])
        cid = store.db.execute("SELECT candidate_id FROM candidates LIMIT 1").fetchone()[0]
        store.create_experiment_record(cid, experiment_id="exp-001", status="failed", failure_reason="not enough point-in-time data")
        text = learning_report(db)
        assert "not enough point-in-time data" in text
        assert "The proprietary sentence should remain private" not in text


def test_shared_index_excludes_document_text_and_free_form_experiment_payload(tmp_path):
    db = tmp_path / "skle.sqlite"
    private = "Unique licensed passage that must never be exported."
    with KnowledgeStore(db) as store:
        store.ingest(sha256="c" * 64, metadata=RIGHTS, source_name="book.txt", media_type="txt",
                     units=[SourceUnit("p1", "Chapter 1", 2, f"{private} Momentum = return ratio.")])
        cid = store.db.execute("SELECT candidate_id FROM candidates LIMIT 1").fetchone()[0]
        store.create_experiment_record(cid, experiment_id="exp-safe", status="complete",
                                       result={"verdict": "inconclusive", "brier": 0.22,
                                               "private_notes": private})
    payload = shared_index(db)
    serialized = json.dumps(payload, ensure_ascii=False)
    assert payload["source_text_included"] is False
    assert "Unique licensed passage" not in serialized
    assert "private_notes" not in serialized
    assert "Momentum = return ratio" not in serialized
    assert "0.22" in serialized
    assert "Chapter 1" in serialized

