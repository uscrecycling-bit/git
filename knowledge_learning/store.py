"""Append-only local knowledge store. Source text is never exported to the repository."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sqlite3
from typing import Iterable

from .ingest import SourceUnit, identify_candidates


class KnowledgeStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path)
        self.db.row_factory = sqlite3.Row
        self._initialize()
        from .math_store import initialize_math
        initialize_math(self.db)

    def close(self):
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def _initialize(self):
        self.db.executescript("""
            PRAGMA foreign_keys=ON;
            CREATE TABLE IF NOT EXISTS documents (
                sha256 TEXT PRIMARY KEY, work_key TEXT NOT NULL, version TEXT NOT NULL,
                title TEXT NOT NULL, authors_json TEXT NOT NULL, source_name TEXT NOT NULL,
                media_type TEXT NOT NULL, rights_basis TEXT NOT NULL, metadata_json TEXT NOT NULL,
                imported_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(work_key, version)
            );
            CREATE TABLE IF NOT EXISTS units (
                unit_id TEXT PRIMARY KEY, doc_sha256 TEXT NOT NULL REFERENCES documents(sha256),
                unit_ref TEXT NOT NULL, chapter TEXT NOT NULL, page INTEGER, body TEXT NOT NULL,
                progress TEXT NOT NULL DEFAULT 'unread', UNIQUE(doc_sha256, unit_ref)
            );
            CREATE TABLE IF NOT EXISTS learning_events (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT, unit_id TEXT NOT NULL REFERENCES units(unit_id),
                status TEXT NOT NULL, reviewer TEXT NOT NULL, note TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS candidates (
                candidate_id TEXT PRIMARY KEY, kind TEXT NOT NULL, candidate TEXT NOT NULL,
                statement TEXT NOT NULL, review_status TEXT NOT NULL,
                hypothesis_json TEXT NOT NULL, verdict TEXT NOT NULL DEFAULT 'untested',
                failure_reason TEXT, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS candidate_sources (
                candidate_id TEXT NOT NULL REFERENCES candidates(candidate_id),
                unit_id TEXT NOT NULL REFERENCES units(unit_id), evidence_excerpt TEXT NOT NULL,
                PRIMARY KEY(candidate_id, unit_id)
            );
            CREATE TABLE IF NOT EXISTS experiments (
                experiment_id TEXT PRIMARY KEY, candidate_id TEXT NOT NULL REFERENCES candidates(candidate_id),
                status TEXT NOT NULL, result_json TEXT, failure_reason TEXT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE VIRTUAL TABLE IF NOT EXISTS unit_search USING fts5(unit_id UNINDEXED, title, chapter, body);
        """)
        self.db.commit()

    @staticmethod
    def work_key(metadata: dict) -> str:
        explicit = str(metadata.get("doi") or metadata.get("isbn") or "").strip().casefold()
        if explicit:
            return explicit
        title = " ".join(str(metadata["title"]).casefold().split())
        authors = " ".join(str(x).casefold() for x in metadata.get("authors", []))
        return hashlib.sha256(f"{title}|{authors}".encode()).hexdigest()

    def ingest(self, *, sha256: str, metadata: dict, source_name: str, media_type: str,
               units: Iterable[SourceUnit]) -> dict:
        work_key = self.work_key(metadata)
        version = str(metadata.get("version") or metadata.get("edition") or "unspecified")
        existing = self.db.execute("SELECT sha256 FROM documents WHERE sha256=? OR (work_key=? AND version=?)",
                                   (sha256, work_key, version)).fetchone()
        if existing:
            return {"status": "duplicate", "document_id": existing["sha256"], "new_units": 0, "new_candidates": 0}
        clean_metadata = {k: v for k, v in metadata.items() if k not in {"authorized_for_private_research", "rights_basis"}}
        self.db.execute("INSERT INTO documents(sha256,work_key,version,title,authors_json,source_name,media_type,rights_basis,metadata_json) VALUES(?,?,?,?,?,?,?,?,?)",
                        (sha256, work_key, version, metadata["title"], json.dumps(metadata["authors"], ensure_ascii=False),
                         Path(source_name).name, media_type, metadata["rights_basis"], json.dumps(clean_metadata, ensure_ascii=False)))
        unit_count = candidate_count = 0
        for unit in units:
            unit_id = hashlib.sha256(f"{sha256}:{unit.unit_ref}".encode()).hexdigest()
            self.db.execute("INSERT OR IGNORE INTO units(unit_id,doc_sha256,unit_ref,chapter,page,body) VALUES(?,?,?,?,?,?)",
                            (unit_id, sha256, unit.unit_ref, unit.chapter, unit.page, unit.text))
            self.db.execute("INSERT INTO unit_search(unit_id,title,chapter,body) VALUES(?,?,?,?)",
                            (unit_id, metadata["title"], unit.chapter, unit.text))
            unit_count += 1
            for candidate in identify_candidates(unit):
                cid = hashlib.sha256(f"{candidate['kind']}:{candidate['candidate'].casefold()}".encode()).hexdigest()
                self.db.execute("INSERT OR IGNORE INTO candidates(candidate_id,kind,candidate,statement,review_status,hypothesis_json) VALUES(?,?,?,?,?,?)",
                                (cid, candidate["kind"], candidate["candidate"], candidate["statement"],
                                 candidate["review_status"], json.dumps(candidate["hypothesis"], ensure_ascii=False)))
                self.db.execute("INSERT OR IGNORE INTO candidate_sources(candidate_id,unit_id,evidence_excerpt) VALUES(?,?,?)",
                                (cid, unit_id, candidate["evidence_excerpt"]))
                candidate_count += 1
            self.db.execute("UPDATE units SET progress='extracted' WHERE unit_id=?", (unit_id,))
        self.db.commit()
        return {"status": "ingested", "document_id": sha256, "new_units": unit_count,
                "candidate_occurrences": candidate_count}

    def search(self, query: str, limit: int = 20) -> list[dict]:
        tokens = [x for x in query.split() if x]
        if not tokens:
            return []
        fts_query = " OR ".join('"' + token.replace('"', '""') + '"' for token in tokens)
        rows = self.db.execute("""
            SELECT d.title,d.authors_json,u.chapter,u.page,u.unit_ref,u.unit_id,bm25(unit_search) AS rank
            FROM unit_search JOIN units u USING(unit_id) JOIN documents d ON d.sha256=u.doc_sha256
            WHERE unit_search MATCH ? ORDER BY rank LIMIT ?
        """, (fts_query, limit)).fetchall()
        return [{"title": x["title"], "authors": json.loads(x["authors_json"]),
                 "chapter": x["chapter"], "page": x["page"], "unit_ref": x["unit_ref"],
                 "unit_id": x["unit_id"]} for x in rows]

    def progress(self) -> dict:
        docs = self.db.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
        units = self.db.execute("SELECT progress,COUNT(*) n FROM units GROUP BY progress").fetchall()
        candidates = self.db.execute("SELECT review_status,verdict,COUNT(*) n FROM candidates GROUP BY review_status,verdict").fetchall()
        return {"documents": docs, "units": {r["progress"]: r["n"] for r in units},
                "candidates": [{"review_status": r["review_status"], "verdict": r["verdict"], "count": r["n"]} for r in candidates]}

    def mark_candidate(self, candidate_id: str, *, review_status: str, verdict: str = "untested",
                       failure_reason: str | None = None, hypothesis: dict | None = None) -> None:
        if review_status not in {"needs_human_review", "approved_for_research", "rejected"}:
            raise ValueError("invalid review_status")
        if verdict not in {"untested", "supported", "not_supported", "inconclusive"}:
            raise ValueError("invalid research verdict")
        current = self.db.execute("SELECT hypothesis_json FROM candidates WHERE candidate_id=?", (candidate_id,)).fetchone()
        if current is None:
            raise KeyError(candidate_id)
        hypothesis_json = json.dumps(hypothesis, ensure_ascii=False) if hypothesis is not None else current["hypothesis_json"]
        self.db.execute("UPDATE candidates SET review_status=?,verdict=?,failure_reason=?,hypothesis_json=? WHERE candidate_id=?",
                        (review_status, verdict, failure_reason, hypothesis_json, candidate_id))
        self.db.commit()

    def mark_unit_learned(self, unit_id: str, *, reviewer: str, note: str = "") -> None:
        if not reviewer.strip():
            raise ValueError("reviewer is required to mark learning progress")
        row = self.db.execute("SELECT 1 FROM units WHERE unit_id=?", (unit_id,)).fetchone()
        if row is None:
            raise KeyError(unit_id)
        self.db.execute("UPDATE units SET progress='reviewed' WHERE unit_id=?", (unit_id,))
        self.db.execute("INSERT INTO learning_events(unit_id,status,reviewer,note) VALUES(?,?,?,?)",
                        (unit_id, "reviewed", reviewer.strip(), note))
        self.db.commit()

    def create_experiment_record(self, candidate_id: str, *, experiment_id: str, status: str,
                                 result: dict | None = None, failure_reason: str | None = None) -> None:
        if status not in {"complete", "failed", "blocked", "inconclusive"}:
            raise ValueError("invalid terminal experiment status")
        if status in {"failed", "blocked"} and not failure_reason:
            raise ValueError("failed/blocked experiments require a failure_reason")
        self.db.execute("INSERT INTO experiments(experiment_id,candidate_id,status,result_json,failure_reason) VALUES(?,?,?,?,?)",
                        (experiment_id, candidate_id, status, json.dumps(result, ensure_ascii=False) if result else None,
                         failure_reason))
        verdict = (result or {}).get("verdict")
        if verdict in {"supported", "not_supported", "inconclusive"}:
            self.db.execute("UPDATE candidates SET verdict=?,failure_reason=? WHERE candidate_id=?",
                            (verdict, failure_reason, candidate_id))
        self.db.commit()

    def approved_candidates(self) -> list[dict]:
        rows = self.db.execute("""
          SELECT c.candidate_id,c.kind,c.candidate,c.hypothesis_json,
                 d.title,d.authors_json,d.sha256 AS document_sha256,u.unit_ref,u.chapter,u.page
          FROM candidates c JOIN candidate_sources cs USING(candidate_id)
          JOIN units u USING(unit_id) JOIN documents d ON d.sha256=u.doc_sha256
          WHERE c.review_status='approved_for_research' AND c.verdict='untested'
          ORDER BY c.candidate_id,d.sha256,u.unit_ref
        """).fetchall()
        return [{"candidate_id": r["candidate_id"], "kind": r["kind"], "candidate": r["candidate"],
                 "hypothesis": json.loads(r["hypothesis_json"]), "source":
                 {"title": r["title"], "authors": json.loads(r["authors_json"]),
                  "document_sha256": r["document_sha256"], "unit_ref": r["unit_ref"],
                  "chapter": r["chapter"], "page": r["page"]}} for r in rows]

