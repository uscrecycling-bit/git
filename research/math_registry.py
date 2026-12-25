"""五个 G-MATH 模块的注册表。只登记已经存在的代码和 SKB，不复制未合并模块。"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from knowledge_learning.math_store import initialize_math

PRODUCTION_WEIGHT = 0.0
# 2026-12-25 观察。02、05 的测试次数来自各自提交，不是本分支重跑的。
OBSERVED = (
    {"module_id": "G-MATH01", "merged": True, "tests": 12, "passed": 12,
     "code_path": "research/g_math01_institutional_flow.py",
     "skb_path": "shared/skb/g_math01_institutional_flow.json",
     "commit": "a3ff9ad96", "category": "stochastic_processes"},
    {"module_id": "G-MATH02", "merged": False, "tests": 17, "passed": 17,
     "code_path": "research/g_math02_options_math.py",
     "skb_path": "shared/skb/g_math02_options_math.json",
     "commit": "749997e3cf6b210cac44bd55ed70b89dc58c3da2", "category": "financial_math"},
    {"module_id": "G-MATH03", "merged": True, "tests": 12, "passed": 12,
     "code_path": "research/g_math03_extreme_risk.py",
     "skb_path": "shared/skb/g_math03_extreme_risk.json",
     "commit": "a3ff9ad96", "category": "extreme_value"},
    {"module_id": "G-MATH04", "merged": True, "tests": 11, "passed": 11,
     "code_path": "research/g_math04_information_theory.py",
     "skb_path": "shared/skb/g_math04_information_theory.json",
     "commit": "a3ff9ad96", "category": "information_theory"},
    {"module_id": "G-MATH05", "merged": False, "tests": 15, "passed": 15,
     "code_path": "research/g_math05_optimal_transport.py",
     "skb_path": "shared/skb/g_math05_optimal_transport.json",
     "commit": "1d066dca073009f58892890a30778e421c42a3cb", "category": "optimal_transport"},
)


def build_registry(root: Path) -> dict:
    modules = []
    for item in OBSERVED:
        present = (root / item["code_path"]).is_file()
        record = {
            "module_id": item["module_id"],
            "code_path": item["code_path"],
            "commit": item["commit"],
            "category": item["category"],
            "production_weight": PRODUCTION_WEIGHT,
            "calibration_status": "UNCALIBRATED",
            "status": "merged" if item["merged"] and present else "not_merged",
            "tests_observed": item["tests"],
            "tests_passed": item["passed"],
            "tests_run_on_this_branch": item["merged"] and present,
            "failure_conditions": [],
            "sources": [],
        }
        skb = root / item["skb_path"]
        if skb.is_file():
            data = json.loads(skb.read_text(encoding="utf-8"))
            record["failure_conditions"] = _failures(data)
            record["sources"] = [
                {"id": source.get("id"), "title": source.get("title"), "doi": source.get("doi")}
                for source in data.get("sources") or []
                if source.get("title")
            ]
        modules.append(record)
    return {
        "schema_version": "sqrc.math.registry.v1",
        "production_weight": PRODUCTION_WEIGHT,
        "historical_backtest": False,
        "modules": modules,
    }


def _failures(data: dict) -> list[str]:
    found = []
    for candidate in data.get("research_candidates") or []:
        for key in ("failure_conditions", "known_failure_modes"):
            for reason in candidate.get(key) or []:
                text = str(reason)
                if text not in found:
                    found.append(text)
    return found


def write_sqlite(registry: dict, db: sqlite3.Connection) -> None:
    initialize_math(db)
    with db:
        for module in registry["modules"]:
            theory = module["module_id"]
            db.execute(
                "INSERT OR IGNORE INTO math_theories(id, category, title, summary) VALUES(?,?,?,?)",
                (theory, module["category"], theory, "注册表条目，权重 0"),
            )
            version = "absent" if module["status"] != "merged" else module["commit"]
            db.execute(
                """INSERT OR IGNORE INTO math_algorithms(id, version, theory_id, code_path, formal_weight)
                   VALUES(?,?,?,?,0)""",
                (theory, version, theory, module["code_path"] if module["status"] == "merged" else "not-on-main"),
            )
            status = "complete" if module["status"] == "merged" else "blocked"
            db.execute(
                "INSERT OR REPLACE INTO math_experiments(id, algorithm_id, version, status, evidence) VALUES(?,?,?,?,?)",
                (f"{theory}-registry", theory, version, status,
                 f"passed {module['tests_passed']}/{module['tests_observed']}"),
            )
            if module["status"] != "merged":
                db.execute(
                    "INSERT OR REPLACE INTO math_failures(id, experiment_id, reason) VALUES(?,?,?)",
                    (f"{theory}-not-merged", f"{theory}-registry", "模块不在 main，本分支不复制其代码"),
                )
