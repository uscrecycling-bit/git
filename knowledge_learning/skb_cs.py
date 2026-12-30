"""只读加载 SKB 计算机科学板块。

不改权重、不写文件、不跑考试、不采集资料。缺文件或字段就报错，不补造。
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SECTION_DIR = ROOT / "shared" / "skb" / "计算机科学"
MANIFEST_NAME = "manifest.json"
REQUIRED_ENTRY_IDS = (
    "CS-PROG",
    "CS-DEV",
    "CS-WEB",
    "CS-DATA",
    "CS-MATH",
    "CS-AI",
)
REQUIRED_HEADINGS = ("学习目标", "能力清单", "通过标准", "动手练习")
LEGACY_CURRICULUM = "shared/skb/bot_financial_software_engineering_curriculum_2026-12-27.md"
KNOWLEDGE_INDEX = ROOT / "shared" / "skb" / "knowledge_index.json"


class CsSectionError(ValueError):
    """板块清单或课文不符合约定。"""


def _read_json(path: Path) -> dict:
    if not path.is_file():
        raise CsSectionError(f"未读到 {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_cs_section(root: Path | None = None) -> dict:
    """读取计算机科学板块清单、课文和成绩单定义。"""
    base = Path(root) if root is not None else ROOT
    section = base / "shared" / "skb" / "计算机科学"
    manifest_path = section / MANIFEST_NAME
    manifest = _read_json(manifest_path)

    if manifest.get("schema_version") != "sqrc.skb.cs.v1":
        raise CsSectionError("schema_version 必须是 sqrc.skb.cs.v1")
    if manifest.get("production_weight") != 0.0:
        raise CsSectionError("production_weight 必须是 0.0")
    if manifest.get("formal_votes") != 0:
        raise CsSectionError("formal_votes 必须是 0")
    if manifest.get("knowledge_index_written") is not False:
        raise CsSectionError("不得写入 citation-only 的 knowledge_index.json")

    entries_meta = manifest.get("entries")
    if not isinstance(entries_meta, list) or not entries_meta:
        raise CsSectionError("manifest.entries 不能为空")

    loaded = []
    seen = set()
    for item in entries_meta:
        entry_id = item.get("id")
        rel = item.get("file")
        if not entry_id or not rel:
            raise CsSectionError("每条 entries 必须有 id 和 file")
        if entry_id in seen:
            raise CsSectionError(f"重复条目 {entry_id}")
        seen.add(entry_id)
        path = section / rel
        if not path.is_file():
            raise CsSectionError(f"未读到课文 {rel}")
        text = path.read_text(encoding="utf-8")
        missing = [h for h in REQUIRED_HEADINGS if f"## {h}" not in text]
        if missing:
            raise CsSectionError(f"{rel} 缺少标题：{', '.join(missing)}")
        loaded.append({
            "id": entry_id,
            "title": item.get("title"),
            "file": rel,
            "path": str(path.relative_to(base)),
            "text": text,
        })

    missing_ids = [i for i in REQUIRED_ENTRY_IDS if i not in seen]
    if missing_ids:
        raise CsSectionError("缺少条目：" + ", ".join(missing_ids))

    readme_path = section / "README.md"
    scorecard_rel = (manifest.get("scorecard") or {}).get("file")
    if not scorecard_rel:
        raise CsSectionError("manifest.scorecard.file 缺失")
    scorecard_path = section / scorecard_rel
    if not readme_path.is_file():
        raise CsSectionError("未读到 README.md")
    if not scorecard_path.is_file():
        raise CsSectionError(f"未读到成绩单 {scorecard_rel}")

    curriculum_rel = manifest.get("curriculum_legacy_path") or LEGACY_CURRICULUM
    curriculum_path = base / curriculum_rel
    if not curriculum_path.is_file():
        raise CsSectionError(f"未读到原软件工程课程 {curriculum_rel}")

    exam_rel = manifest.get("exam_board_path")
    if exam_rel:
        exam_path = base / exam_rel
        if not exam_path.is_file():
            raise CsSectionError(f"未读到考试板块 {exam_rel}")

    scorecard = manifest.get("scorecard") or {}
    if scorecard.get("workflow_enabled") is not False:
        raise CsSectionError("成绩单只定义，workflow_enabled 必须是 false")

    return {
        "manifest": manifest,
        "readme": readme_path.read_text(encoding="utf-8"),
        "entries": loaded,
        "scorecard_text": scorecard_path.read_text(encoding="utf-8"),
        "curriculum_legacy_path": curriculum_rel,
        "section_dir": str(section.relative_to(base)),
    }
