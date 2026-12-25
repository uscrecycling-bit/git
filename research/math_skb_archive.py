"""把已经合并的数学模块写入 SKB 数学库。

公式只转录现有代码里的表达式。文献只收录现有 JSON 里带 DOI 的条目，不编造 DOI，也不填 knowledge_index（它要求 64 位来源哈希）。
G-MATH02、G-MATH05 不在 main，不把它们的代码或文献抄进来。
"""
from __future__ import annotations

import json
import re
import sqlite3
import subprocess
import sys
from pathlib import Path

from knowledge_learning.math_store import import_citations, initialize_math

PRODUCTION_WEIGHT = 0.0
DOI = re.compile(r"10\.\d{4,9}/[^\s]+")
MODULES = (
    {"module_id": "G-MATH01", "category": "stochastic_processes",
     "skb": "shared/skb/g_math01_institutional_flow.json",
     "code": "research/g_math01_institutional_flow.py",
     "tests": "research/test_g_math01_institutional_flow.py"},
    {"module_id": "G-MATH03", "category": "extreme_value",
     "skb": "shared/skb/g_math03_extreme_risk.json",
     "code": "research/g_math03_extreme_risk.py",
     "tests": "research/test_g_math03_extreme_risk.py"},
    {"module_id": "G-MATH04", "category": "information_theory",
     "skb": "shared/skb/g_math04_information_theory.json",
     "code": "research/g_math04_information_theory.py",
     "tests": "research/test_g_math04_information_theory.py"},
)
ABSENT = ("G-MATH02", "G-MATH05")
# 表达式与代码里的实现一致，不另写一套公式。
FORMULAS = (
    ("G-MATH01", "hawkes-branching-ratio",
     "rho = alpha * E[g(V)] / beta",
     "alpha>=0, beta>0, E[g(V)]>0；rho>=1 时不平稳",
     "UnivariateHawkesParams.branching_ratio"),
    ("G-MATH01", "hawkes-log-mark",
     "g(v) = 1 + kappa * ln(1 + v/scale)",
     "v>0, scale>0；结果截断在 (0, max_mark]",
     "MarkSpec.evaluate mode=log"),
    ("G-MATH03", "evt-var",
     "VaR_alpha = u + (beta/xi) * (((N/N_u)*(1-alpha))**(-xi) - 1)",
     "beta>0, N_u>0, 0<alpha<1；xi 接近 0 时另有极限形式",
     "evt_var_es docstring"),
    ("G-MATH03", "evt-es",
     "ES_alpha = (VaR_alpha + beta - xi*u) / (1-xi)，仅当 xi<1；否则 ES 为无穷",
     "xi>=1 时不把 ES 当成有限数",
     "evt_var_es docstring"),
    ("G-MATH04", "ksg-cmi",
     "I(X;Y|Z) = psi(k) - mean(psi(n_xz+1) + psi(n_yz+1) - psi(n_z+1))",
     "k>=1，只用完整样本；样本数 <= k+1 时不做估计",
     "_ksg_core_from_distances"),
)


def _failures(candidate: dict) -> list[str]:
    found = []
    for key in ("failure_conditions", "known_failure_modes"):
        for item in candidate.get(key) or []:
            text = str(item)
            if text not in found:
                found.append(text)
    return found


def _sources(data: dict) -> list[dict]:
    rows = []
    for source in data.get("sources") or []:
        doi = source.get("doi") or ""
        rows.append({
            "id": source.get("id"),
            "title": source.get("title"),
            "doi": doi if DOI.fullmatch(str(doi)) else None,
        })
    return rows


def load_modules(root: Path) -> list[dict]:
    loaded = []
    for spec in MODULES:
        data = json.loads((root / spec["skb"]).read_text(encoding="utf-8"))
        failures = []
        for candidate in data.get("research_candidates") or []:
            for item in _failures(candidate):
                if item not in failures:
                    failures.append(item)
        loaded.append({
            **spec,
            "failures": failures,
            "sources": _sources(data),
            "claimed_results": data.get("experiment_results") or [],
        })
    return loaded


def run_math_tests(root: Path) -> dict:
    """独立重跑三个已合并模块的测试。不跑历史回测。"""
    observed = {}
    for spec in MODULES:
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "--tb=line", spec["tests"]],
            cwd=root, capture_output=True, text=True, check=False,
        )
        text = (proc.stdout + "\n" + proc.stderr).strip()
        summary = next((line for line in reversed(text.splitlines()) if line.strip()), "")
        passed = int(m.group(1)) if (m := re.search(r"(\d+) passed", summary)) else 0
        failed = int(m.group(1)) if (m := re.search(r"(\d+) failed", summary)) else 0
        observed[spec["module_id"]] = {
            "passed": passed, "failed": failed, "returncode": proc.returncode, "summary": summary,
        }
    return observed


def write_sqlite(db: sqlite3.Connection, modules: list[dict], observed: dict) -> None:
    initialize_math(db)
    citations = []
    for module in modules:
        for source in module["sources"]:
            if source["doi"] and source["title"]:
                citations.append({
                    "doi": source["doi"], "title": source["title"], "category": module["category"],
                })
    import_citations(db, citations)
    with db:
        for module in modules:
            theory = module["module_id"]
            db.execute(
                "INSERT OR IGNORE INTO math_theories(id, category, title, summary) VALUES(?,?,?,?)",
                (theory, module["category"], theory, "既有研究模块，权重 0，未校准"),
            )
            run = observed[theory]
            db.execute(
                """INSERT OR IGNORE INTO math_algorithms(id, version, theory_id, code_path, formal_weight)
                   VALUES(?,?,?,?,0)""",
                (theory, "research", theory, module["code"]),
            )
            status = "complete" if run["failed"] == 0 and run["returncode"] == 0 else "failed"
            db.execute(
                "INSERT OR REPLACE INTO math_experiments(id, algorithm_id, version, status, evidence) VALUES(?,?,?,?,?)",
                (f"{theory}-retest", theory, "research", status,
                 f"passed {run['passed']}, failed {run['failed']}, {run['summary']}"),
            )
            if status != "complete":
                db.execute(
                    "INSERT OR REPLACE INTO math_failures(id, experiment_id, reason) VALUES(?,?,?)",
                    (f"{theory}-retest-failed", f"{theory}-retest", run["summary"] or "数学测试没有通过"),
                )
            for index, reason in enumerate(module["failures"]):
                db.execute(
                    "INSERT OR REPLACE INTO math_failures(id, experiment_id, reason) VALUES(?,?,?)",
                    (f"{theory}-condition-{index}", f"{theory}-retest", reason),
                )
        for theory, formula_id, expression, assumptions, derivation in FORMULAS:
            db.execute(
                "INSERT OR REPLACE INTO math_formulas(id, theory_id, expression, assumptions, derivation) VALUES(?,?,?,?,?)",
                (formula_id, theory, expression, assumptions, derivation),
            )
        for module_id in ABSENT:
            db.execute(
                "INSERT OR IGNORE INTO math_theories(id, category, title, summary) VALUES(?,?,?,?)",
                (module_id, "financial_math", module_id, "不在 main，未复制"),
            )
            db.execute(
                """INSERT OR IGNORE INTO math_algorithms(id, version, theory_id, code_path, formal_weight)
                   VALUES(?,?,?,?,0)""",
                (module_id, "absent", module_id, "not-on-main"),
            )
            db.execute(
                "INSERT OR REPLACE INTO math_experiments(id, algorithm_id, version, status, evidence) VALUES(?,?,?,?,?)",
                (f"{module_id}-absent", module_id, "absent", "blocked", "本分支不复制未合并代码"),
            )
            db.execute(
                "INSERT OR REPLACE INTO math_failures(id, experiment_id, reason) VALUES(?,?,?)",
                (f"{module_id}-not-merged", f"{module_id}-absent", "模块不在 main，本分支不复制其代码"),
            )


def archive_document(modules: list[dict], observed: dict) -> dict:
    return {
        "schema_version": "sqrc.math.skb.v1",
        "production_weight": PRODUCTION_WEIGHT,
        "historical_backtest": False,
        "knowledge_index": "未写入。该文件只收 64 位来源哈希，这里没有原文哈希，不编造。",
        "formulas": [
            {"id": formula_id, "module_id": theory, "expression": expression,
             "assumptions": assumptions, "where": derivation}
            for theory, formula_id, expression, assumptions, derivation in FORMULAS
        ],
        "modules": [
            {
                "module_id": module["module_id"],
                "code": module["code"],
                "production_weight": PRODUCTION_WEIGHT,
                "sources": module["sources"],
                "failure_conditions": module["failures"],
                "retest": observed[module["module_id"]],
            }
            for module in modules
        ],
        "not_merged": [
            {"module_id": module_id, "reason": "不在 main，不复制代码和文献"} for module_id in ABSENT
        ],
    }
