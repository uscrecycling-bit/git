"""追加式 SKB 数学库。历史行只增加，不修改、不删除。

这不是数学正确性证明。归档里的测试摘要只当作当时的快照写进来，本模块不重跑测试。
正式权重固定为 0。不读密钥，不做历史回测。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
from dataclasses import dataclass
from datetime import date
from pathlib import Path

PRODUCTION_WEIGHT = 0.0
SCHEMA_VERSION = "sqrc.math.kb.v1"
KINDS = ("reference", "formula", "algorithm", "experiment", "failure")
DOI = re.compile(r"10\.\d{4,9}/[^\s]+")
SHA = re.compile(r"[0-9a-f]{40}")
HEX64 = re.compile(r"[0-9a-f]{64}")
FORBIDDEN_VERSIONS = {"", "research"}

# 路径只指向本仓库已经在 main 上的文件。02、05 不在这里。
CODE_PATHS = {
    "G-MATH01": "research/g_math01_institutional_flow.py",
    "G-MATH03": "research/g_math03_extreme_risk.py",
    "G-MATH04": "research/g_math04_information_theory.py",
}
TEST_PATHS = {
    "G-MATH01": "research/test_g_math01_institutional_flow.py",
    "G-MATH03": "research/test_g_math03_extreme_risk.py",
    "G-MATH04": "research/test_g_math04_information_theory.py",
}
SKB_PATHS = {
    "G-MATH01": "shared/skb/g_math01_institutional_flow.json",
    "G-MATH03": "shared/skb/g_math03_extreme_risk.json",
    "G-MATH04": "shared/skb/g_math04_information_theory.json",
}
# 下面三段是现有实现里的适用边界，不是新公式。
CODE_LIMITS = {
    "evt-var": (
        "超额须为正且 beta>0。xi 的绝对值小于 1e-8 时，代码改用 u - beta*ln((N/N_u)*(1-alpha))。"
        "若 (1-alpha) > N_u/N，VaR 落在阈值 u 下方，实现只记警告，仍返回该数。"
    ),
    "evt-es": "只有 xi<1 时 ES 有限。xi>=1 时实现返回正无穷，es_finite 为假，不能记成有限数。",
    "ksg-cmi": (
        "邻域个数是距离严格小于第 k 近邻（< eps），不是小于等于。"
        "默认先做高斯 copula 秩变换，按连续边际处理。k>=1；完整样本数 <= k+1 时不估计。"
    ),
}


@dataclass(frozen=True)
class KBRecord:
    kind: str
    natural_key: str
    payload: dict
    module_version: str
    commit_sha: str
    code_hash: str
    test_hash: str
    test_evidence: str


def connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    initialize(db)
    return db


def initialize(db: sqlite3.Connection) -> None:
    db.executescript(
        """
        CREATE TABLE IF NOT EXISTS math_kb_meta (
          key TEXT PRIMARY KEY,
          value TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS math_kb_records (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          kind TEXT NOT NULL CHECK(kind IN ('reference','formula','algorithm','experiment','failure')),
          natural_key TEXT NOT NULL,
          content_hash TEXT NOT NULL,
          payload TEXT NOT NULL,
          module_version TEXT NOT NULL,
          commit_sha TEXT NOT NULL,
          code_hash TEXT NOT NULL,
          test_hash TEXT NOT NULL,
          test_evidence TEXT NOT NULL,
          recorded_at TEXT NOT NULL
        );
        CREATE UNIQUE INDEX IF NOT EXISTS math_kb_dedupe
          ON math_kb_records(kind, natural_key, content_hash);
        CREATE TRIGGER IF NOT EXISTS math_kb_no_update
        BEFORE UPDATE ON math_kb_records
        BEGIN
          SELECT RAISE(ABORT, '历史记录不能修改');
        END;
        CREATE TRIGGER IF NOT EXISTS math_kb_no_delete
        BEFORE DELETE ON math_kb_records
        BEGIN
          SELECT RAISE(ABORT, '历史记录不能删除');
        END;
        """
    )
    db.execute(
        "INSERT OR IGNORE INTO math_kb_meta(key, value) VALUES('schema_version', ?)",
        (SCHEMA_VERSION,),
    )
    db.execute(
        "INSERT OR IGNORE INTO math_kb_meta(key, value) VALUES('production_weight', '0')",
    )
    db.commit()


def sha256_file(path: Path) -> str:
    if not path.is_file():
        return "absent"
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def content_hash(record: KBRecord) -> str:
    body = {
        "kind": record.kind,
        "natural_key": record.natural_key,
        "payload": record.payload,
        "module_version": record.module_version,
        "commit_sha": record.commit_sha,
        "code_hash": record.code_hash,
        "test_hash": record.test_hash,
        "test_evidence": record.test_evidence,
    }
    raw = json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def _parse_day(stamp: str) -> date:
    try:
        return date.fromisoformat(stamp[:10])
    except ValueError as exc:
        raise ValueError("记录时间不是日期") from exc


def _hash_field(value: str) -> None:
    if value != "absent" and not HEX64.fullmatch(value):
        raise ValueError("哈希必须是 64 位十六进制，或 absent")


def _walk(value) -> None:
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise ValueError("记录里不能有非有限数")
    elif isinstance(value, dict):
        for item in value.values():
            _walk(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _walk(item)


def _validate(record: KBRecord) -> None:
    if record.kind not in KINDS:
        raise ValueError(f"未知种类：{record.kind}")
    if not str(record.natural_key).strip():
        raise ValueError("缺少自然键")
    if not isinstance(record.payload, dict):
        raise ValueError("载荷必须是对象")
    _walk(record.payload)
    if record.payload.get("production_weight", 0) != 0:
        raise ValueError("权重必须是 0")
    if record.module_version in FORBIDDEN_VERSIONS:
        raise ValueError("版本不能空着，也不能写成 research")
    if not SHA.fullmatch(record.commit_sha):
        raise ValueError("commit 必须是 40 位十六进制")
    _hash_field(record.code_hash)
    _hash_field(record.test_hash)
    if not str(record.test_evidence).strip():
        raise ValueError("缺少测试证据")


def write_batch(db: sqlite3.Connection, records: list[KBRecord], *, recorded_at: str, today: date | None = None) -> dict:
    """一整批同一个事务。重复的跳过。任何一条不合法，整批回滚。"""
    day = _parse_day(recorded_at)
    if today is not None and day > today:
        raise ValueError("记录时间晚于允许日期")
    inserted: list[int] = []
    skipped: list[int] = []
    try:
        db.execute("BEGIN")
        for record in records:
            _validate(record)
            digest = content_hash(record)
            found = db.execute(
                "SELECT id FROM math_kb_records WHERE kind=? AND natural_key=? AND content_hash=?",
                (record.kind, record.natural_key, digest),
            ).fetchone()
            if found:
                skipped.append(int(found["id"]))
                continue
            cursor = db.execute(
                """INSERT INTO math_kb_records
                   (kind, natural_key, content_hash, payload, module_version, commit_sha,
                    code_hash, test_hash, test_evidence, recorded_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?)""",
                (
                    record.kind,
                    record.natural_key,
                    digest,
                    json.dumps(record.payload, ensure_ascii=False, sort_keys=True),
                    record.module_version,
                    record.commit_sha,
                    record.code_hash,
                    record.test_hash,
                    record.test_evidence,
                    recorded_at,
                ),
            )
            inserted.append(int(cursor.lastrowid))
        db.commit()
    except Exception:
        db.rollback()
        raise
    return {"inserted": inserted, "skipped": skipped}


def _version(root: Path, module_id: str) -> str:
    path = root / SKB_PATHS.get(module_id, "")
    if not path.is_file():
        return "未标明"
    data = json.loads(path.read_text(encoding="utf-8"))
    version = data.get("module_version")
    return str(version) if version else "未标明"


def _record(kind, key, payload, version, commit, code_hash, test_hash, evidence) -> KBRecord:
    payload = dict(payload)
    payload["production_weight"] = PRODUCTION_WEIGHT
    payload["mathematically_verified"] = False
    return KBRecord(kind, key, payload, version, commit, code_hash, test_hash, evidence)


def records_from_archive(root: Path, archive: dict, *, commit_sha: str) -> list[KBRecord]:
    if archive.get("production_weight") != 0:
        raise ValueError("归档权重不是 0")
    if archive.get("historical_backtest") is not False:
        raise ValueError("归档不能标记成已经做过历史回测")
    rows: list[KBRecord] = []
    for module in sorted(archive.get("modules") or [], key=lambda item: item["module_id"]):
        module_id = module["module_id"]
        if module.get("production_weight") != 0:
            raise ValueError(f"{module_id} 权重不是 0")
        version = _version(root, module_id)
        code = sha256_file(root / module.get("code", ""))
        test_hash = sha256_file(root / TEST_PATHS.get(module_id, ""))
        for source in module.get("sources") or []:
            doi = source.get("doi")
            if doi:
                doi = str(doi).strip().lower()
                if not DOI.fullmatch(doi):
                    raise ValueError(f"DOI 不合格：{doi}")
                key = doi
            else:
                if not source.get("id"):
                    raise ValueError("没有 DOI 的文献必须有 id")
                key = f"undoi:{source['id']}"
                doi = None
            rows.append(_record(
                "reference", key,
                {"module_id": module_id, "title": source.get("title"), "doi": doi, "source_id": source.get("id")},
                version, commit_sha, "absent", "absent",
                "文献条目。没有 DOI 的不编造。本行不是数值验证。",
            ))
        retest = module.get("retest") or {}
        passed = int(retest.get("passed") or 0)
        failed = int(retest.get("failed") or 0)
        returncode = retest.get("returncode")
        summary = str(retest.get("summary") or "")
        evidence = (
            f"归档快照，不是本命令重跑。passed={passed} failed={failed} "
            f"returncode={returncode} summary={summary}"
        )
        rows.append(_record(
            "algorithm", module_id,
            {
                "code": module.get("code"),
                "independent_rerun": False,
                "evidence_source": "shared/skb/math_verified_archive.json",
            },
            version, commit_sha, code, test_hash, evidence,
        ))
        rows.append(_record(
            "experiment", f"{module_id}:archive-retest",
            {
                "quoted_retest": {"passed": passed, "failed": failed, "returncode": returncode, "summary": summary},
                "independent_rerun": False,
                "counts_are_proof": False,
            },
            version, commit_sha, code, test_hash, evidence,
        ))
        if returncode != 0 or failed > 0 or passed <= 0:
            rows.append(_record(
                "failure", f"{module_id}:archive-retest-not-passed",
                {"reason": "归档快照没有可用的通过记录"},
                version, commit_sha, code, test_hash, evidence,
            ))
        for reason in module.get("failure_conditions") or []:
            rows.append(_record(
                "failure", f"{module_id}:{reason}",
                {"reason": reason},
                version, commit_sha, code, test_hash,
                "失效条件来自原 SKB，不是新的实验结果。",
            ))
    for formula in sorted(archive.get("formulas") or [], key=lambda item: item["id"]):
        module_id = formula["module_id"]
        rows.append(_record(
            "formula", formula["id"],
            {
                "module_id": module_id,
                "expression": formula.get("expression"),
                "assumptions": formula.get("assumptions"),
                "where": formula.get("where"),
                "code_limits": CODE_LIMITS.get(formula["id"]),
            },
            _version(root, module_id), commit_sha,
            sha256_file(root / CODE_PATHS.get(module_id, "")),
            "absent",
            "公式文字转录。写入知识库不等于数值基准已通过。",
        ))
    for missing in sorted(archive.get("not_merged") or [], key=lambda item: item["module_id"]):
        rows.append(_record(
            "failure", f"{missing['module_id']}:not-merged",
            {"reason": missing.get("reason"), "copied": False},
            "未标明", commit_sha, "absent", "absent",
            "模块不在本分支，没有复制代码，也没有测试哈希。",
        ))
    return rows


def manifest(db: sqlite3.Connection) -> dict:
    rows = []
    for row in db.execute("SELECT * FROM math_kb_records ORDER BY id"):
        item = dict(row)
        item["payload"] = json.loads(item["payload"])
        rows.append(item)
    return {
        "schema_version": SCHEMA_VERSION,
        "production_weight": PRODUCTION_WEIGHT,
        "mathematically_verified": False,
        "historical_backtest": False,
        "rows": rows,
    }


def ingest(db: sqlite3.Connection, root: Path, archive: dict, *, commit_sha: str, recorded_at: str, today: date | None) -> dict:
    return write_batch(
        db,
        records_from_archive(root, archive, commit_sha=commit_sha),
        recorded_at=recorded_at,
        today=today,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="把数学归档追加进 SQLite。重复执行不会覆盖旧行。")
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--recorded-at", required=True)
    parser.add_argument("--today", default=None)
    parser.add_argument("--manifest", type=Path, default=None)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    archive = json.loads((root / args.archive).read_text(encoding="utf-8") if not args.archive.is_absolute() else args.archive.read_text(encoding="utf-8"))
    today = date.fromisoformat(args.today) if args.today else None
    db = connect(args.db if args.db.is_absolute() else root / args.db)
    try:
        result = ingest(db, root, archive, commit_sha=args.commit, recorded_at=args.recorded_at, today=today)
        if args.manifest:
            target = args.manifest if args.manifest.is_absolute() else root / args.manifest
            target.write_text(json.dumps(manifest(db), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    finally:
        db.close()
    print(f"inserted {len(result['inserted'])} skipped {len(result['skipped'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
