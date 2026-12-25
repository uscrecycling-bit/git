"""Additive SKB math schema; citation candidates are not approved knowledge."""
import re
CATEGORIES = ("probability","statistics","linear_algebra","calculus","time_series",
"stochastic_processes","stochastic_calculus","financial_math","optimization",
"information_theory","random_matrix","extreme_value","signal_processing",
"statistical_learning","numerical_analysis","nonlinear_dynamics","graph_game","optimal_transport")

def initialize_math(db):
    db.executescript("""
    CREATE TABLE IF NOT EXISTS math_categories (id TEXT PRIMARY KEY);
    CREATE TABLE IF NOT EXISTS math_references (
      doi TEXT PRIMARY KEY, title TEXT NOT NULL, category TEXT NOT NULL REFERENCES math_categories(id),
      source TEXT NOT NULL, collected_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
      status TEXT NOT NULL DEFAULT 'needs_review' CHECK(status IN ('needs_review','reviewed','rejected')));
    CREATE TABLE IF NOT EXISTS math_theories (
      id TEXT PRIMARY KEY, category TEXT NOT NULL REFERENCES math_categories(id),
      title TEXT NOT NULL, summary TEXT NOT NULL, doi TEXT REFERENCES math_references(doi));
    CREATE TABLE IF NOT EXISTS math_formulas (
      id TEXT PRIMARY KEY, theory_id TEXT NOT NULL REFERENCES math_theories(id),
      expression TEXT NOT NULL, assumptions TEXT NOT NULL, derivation TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS math_algorithms (
      id TEXT NOT NULL, version TEXT NOT NULL, theory_id TEXT REFERENCES math_theories(id),
      code_path TEXT NOT NULL, formal_weight REAL NOT NULL DEFAULT 0 CHECK(formal_weight=0),
      PRIMARY KEY(id,version));
    CREATE TABLE IF NOT EXISTS math_relations (
      left_id TEXT REFERENCES math_theories(id), right_id TEXT REFERENCES math_theories(id),
      relation TEXT NOT NULL, PRIMARY KEY(left_id,right_id,relation));
    CREATE TABLE IF NOT EXISTS math_experiments (
      id TEXT PRIMARY KEY, algorithm_id TEXT NOT NULL, version TEXT NOT NULL,
      status TEXT NOT NULL, evidence TEXT NOT NULL,
      FOREIGN KEY(algorithm_id,version) REFERENCES math_algorithms(id,version));
    CREATE TABLE IF NOT EXISTS math_failures (
      id TEXT PRIMARY KEY, experiment_id TEXT NOT NULL REFERENCES math_experiments(id), reason TEXT NOT NULL);
    """)
    with db:
        db.executemany("INSERT OR IGNORE INTO math_categories VALUES (?)", [(c,) for c in CATEGORIES])

def import_citations(db, rows):
    count = 0
    with db:
        for row in rows:
            doi = row["doi"].strip().lower()
            title = row["title"].strip()
            if not re.fullmatch(r"10\.\d{4,9}/[^\s]+", doi) or not title or row["category"] not in CATEGORIES:
                raise ValueError("invalid citation")
            cur = db.execute("INSERT OR IGNORE INTO math_references(doi,title,category,source) VALUES(?,?,?,'Crossref')",
                             (doi,title,row["category"]))
            count += cur.rowcount
    return count
