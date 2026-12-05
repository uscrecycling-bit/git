"""SKLE orchestration for authorized local sources, citations, hypotheses and reports."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

from .ingest import AuthorizationError, SUPPORTED, extract_units, load_metadata, sha256_file
from .store import KnowledgeStore

ROOT = Path(__file__).resolve().parents[1]
PRIVATE_ROOT = ROOT / "knowledge_learning"
DEFAULT_LIBRARY = PRIVATE_ROOT / "library"
DEFAULT_STORE = PRIVATE_ROOT / "store" / "knowledge.sqlite3"
DEFAULT_OUTBOX = PRIVATE_ROOT / "outbox" / "tasks"
REQUIRED_HYPOTHESIS_FIELDS = ("signal_definition", "entry", "exit", "stop", "universe", "horizon", "baseline", "primary_metric")


def scan_library(library: Path = DEFAULT_LIBRARY, store_path: Path = DEFAULT_STORE) -> dict:
    """Ingest only files with a positive rights declaration; absent/unknown rights are skipped."""
    library, store_path = Path(library), Path(store_path)
    counts = {"discovered": 0, "ingested": 0, "duplicates": 0, "unauthorized": 0, "failed": 0}
    failures = []
    library.mkdir(parents=True, exist_ok=True)
    with KnowledgeStore(store_path) as store:
        for path in sorted(p for p in library.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED):
            counts["discovered"] += 1
            try:
                metadata = load_metadata(path)
                doc_sha = sha256_file(path)
                units = extract_units(path)
                result = store.ingest(sha256=doc_sha, metadata=metadata, source_name=path.name,
                                      media_type=path.suffix.lower().lstrip("."), units=units)
                counts["ingested" if result["status"] == "ingested" else "duplicates"] += 1
            except AuthorizationError as exc:
                counts["unauthorized"] += 1
                failures.append({"file": path.name, "status": "not_ingested", "reason": str(exc)})
            except Exception as exc:  # record per-file failure so one corrupt source doesn't stop the library scan
                counts["failed"] += 1
                failures.append({"file": path.name, "status": "failed", "reason": f"{type(exc).__name__}: {exc}"})
        counts["progress"] = store.progress()
    return {"run_at": datetime.now(timezone.utc).isoformat(), **counts, "files": failures}


def _task_from_candidate(candidate: dict) -> dict:
    h = candidate["hypothesis"]
    missing = [field for field in REQUIRED_HYPOTHESIS_FIELDS if not h.get(field)]
    if missing:
        raise ValueError("research hypothesis is incomplete: " + ", ".join(missing))
    task_id = "skle-" + hashlib.sha256((candidate["candidate_id"] + json.dumps(h, sort_keys=True)).encode()).hexdigest()[:16]
    return {
        "task_id": task_id,
        "title": f"Test knowledge candidate: {candidate['candidate']}",
        "status": "proposed",
        "source": candidate["source"],
        "hypothesis": h,
        "training_cost_per_side": 0.001,
        "pre_registration_required": True,
        "formal_weight": 0,
        "execution_target": "SEE research queue after independent preregistration",
    }


def generate_tasks(store_path: Path = DEFAULT_STORE, outbox: Path = DEFAULT_OUTBOX) -> dict:
    """Materialize complete, human-approved hypotheses for SEE; never dispatch or promote them."""
    outbox.mkdir(parents=True, exist_ok=True)
    created = []
    incomplete = []
    with KnowledgeStore(store_path) as store:
        candidates = store.approved_candidates()
    for candidate in candidates:
        try:
            task = _task_from_candidate(candidate)
        except ValueError as exc:
            incomplete.append({"candidate_id": candidate["candidate_id"], "reason": str(exc)})
            continue
        path = outbox / f"{task['task_id']}.json"
        if not path.exists():
            path.write_text(json.dumps(task, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            created.append(task["task_id"])
    return {"created": created, "incomplete": incomplete, "outbox": str(outbox)}


def learning_report(store_path: Path = DEFAULT_STORE) -> str:
    with KnowledgeStore(store_path) as store:
        progress = store.progress()
        rows = store.db.execute("""
          SELECT d.title,d.authors_json,d.sha256,u.unit_ref,u.chapter,u.page,u.progress
          FROM documents d JOIN units u ON d.sha256=u.doc_sha256
          ORDER BY d.title,u.unit_ref
        """).fetchall()
        candidates = store.db.execute("SELECT kind,review_status,verdict,COUNT(*) n FROM candidates GROUP BY kind,review_status,verdict ORDER BY kind").fetchall()
        failures = store.db.execute("SELECT experiment_id,status,failure_reason FROM experiments WHERE status IN ('failed','blocked') ORDER BY created_at").fetchall()
    lines = ["# SKLE 知识学习进度", "", "> 仅汇总合法授权资料的目录元数据、章节定位和研究状态，不输出书籍或论文原文。", "",
             f"- 文档：{progress['documents']}", f"- 章节/页单元：{sum(progress['units'].values())}",
             f"- 候选提取项：{sum(x['n'] for x in candidates)}", f"- 失败/阻塞实验：{len(failures)}", "",
             "## 资料与学习进度", "", "| 书名/论文 | 作者 | 章节定位 | 页码 | 状态 | SHA-256 前缀 |", "|---|---|---|---:|---|---|"]
    for row in rows:
        authors = ", ".join(json.loads(row["authors_json"]))
        lines.append(f"| {row['title']} | {authors} | {row['chapter']} ({row['unit_ref']}) | {row['page'] or '—'} | {row['progress']} | {row['sha256'][:12]} |")
    lines += ["", "## 候选知识状态", "", "| 类型 | 审核 | 研究结论 | 数量 |", "|---|---|---|---:|"]
    lines.extend(f"| {r['kind']} | {r['review_status']} | {r['verdict']} | {r['n']} |" for r in candidates)
    lines += ["", "## 下一步建议", "", "- 对 `needs_human_review` 项核对章节、页码和来源后，再补齐进场、出场、止损、股票池、周期和公平基准。",
              "- 只有经研究者批准且规则完整的候选才生成 SEE 任务；任务保持预注册、待检验、正式权重为零。",
              "- 解析失败或资料授权不明的文件不会进入知识库；可扫描结果中的失败说明。", ""]
    if failures:
        lines[-1:-1] = ["## 失败实验与原因", "", "| 实验 ID | 状态 | 原因 |", "|---|---|---|"] + [
            f"| {r['experiment_id']} | {r['status']} | {r['failure_reason'] or '未提供'} |" for r in failures
        ] + [""]
    return "\n".join(lines)


def shared_index(store_path: Path = DEFAULT_STORE) -> dict:
    """Export a source-safe SKB index: citations, review states, and numeric results only."""
    with KnowledgeStore(store_path) as store:
        docs = store.db.execute("""
          SELECT sha256,title,authors_json,version,media_type,rights_basis,metadata_json
          FROM documents ORDER BY title,version,sha256
        """).fetchall()
        candidates = store.db.execute("""
          SELECT c.candidate_id,c.kind,c.candidate,c.review_status,c.verdict,
                 d.sha256,d.title,d.authors_json,d.version,u.unit_ref,u.chapter,u.page
          FROM candidates c JOIN candidate_sources cs USING(candidate_id)
          JOIN units u USING(unit_id) JOIN documents d ON d.sha256=u.doc_sha256
          ORDER BY c.candidate_id,d.sha256,u.unit_ref
        """).fetchall()
        experiments = store.db.execute("""
          SELECT experiment_id,status,result_json,candidate_id FROM experiments ORDER BY experiment_id
        """).fetchall()
    sources = [{"source_id": r["sha256"], "title": r["title"], "authors": json.loads(r["authors_json"]),
                "version": r["version"], "media_type": r["media_type"],
                "rights_basis": r["rights_basis"], "doi": json.loads(r["metadata_json"]).get("doi"),
                "isbn": json.loads(r["metadata_json"]).get("isbn")} for r in docs]
    refs = []
    for r in candidates:
        shared_term = "formula_pattern" if r["kind"] == "formula" else r["candidate"]
        refs.append({"candidate_id": r["candidate_id"], "kind": r["kind"], "factor_terms": shared_term,
                     "review_status": r["review_status"], "research_verdict": r["verdict"],
                     "source": {"source_id": r["sha256"], "title": r["title"],
                                "authors": json.loads(r["authors_json"]), "version": r["version"],
                                "unit_ref": r["unit_ref"], "chapter": r["chapter"], "page": r["page"]}})
    results = []
    for r in experiments:
        payload = json.loads(r["result_json"] or "{}")
        metrics = {k: v for k, v in payload.items() if k in {
            "n", "brier", "brier_skill", "accuracy", "mean_excess", "p_value", "t_stat",
            "max_drawdown", "sharpe", "rank_ic", "ic", "log_loss", "verdict"
        } and (isinstance(v, (str, int, float, bool)) and (not isinstance(v, float) or math.isfinite(v)))}
        results.append({"experiment_id": r["experiment_id"], "candidate_id": r["candidate_id"],
                        "status": r["status"], "metrics": metrics})
    return {"schema_version": 1, "scope": "citation_metadata_and_reviewed_research_status_only",
            "source_text_included": False, "generated_at": datetime.now(timezone.utc).isoformat(),
            "sources": sources, "research_candidates": refs, "experiment_results": results}

