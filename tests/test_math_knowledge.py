import sqlite3
import tempfile
import unittest
from pathlib import Path
from knowledge_learning.math_store import initialize_math, import_citations
from knowledge_learning.math_collect import collect

class MathTests(unittest.TestCase):
    def test_schema(self):
        with sqlite3.connect(":memory:") as db:
            db.execute("PRAGMA foreign_keys=ON")
            initialize_math(db)
            initialize_math(db)
            self.assertEqual(db.execute("SELECT count(*) FROM math_categories").fetchone()[0],18)
            rows=[{"doi":"10.1234/abc","title":"Example","category":"probability"}]
            self.assertEqual(import_citations(db,rows),1)
            self.assertEqual(import_citations(db,rows),0)
    def test_collect(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"index.json"
            f=lambda _: [{"DOI":"10.1234/ABC","title":["Example"],"abstract":"excluded"}]*2
            self.assertEqual(collect(p,"probability",f),1)
            self.assertEqual(collect(p,"probability",f),0)
            self.assertNotIn("abstract",p.read_text())

    def test_batch_resume(self):
        from knowledge_learning.math_collect import batch
        import json
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"index.json"
            s=Path(d)/"state.json"
            def f(category,cursor,recent):
                return [{"DOI":"10.1234/"+category+cursor,"title":["Example"]}], "next" if cursor=="*" else None
            self.assertEqual(batch(p,s,fetcher=f,pause=lambda _:None),18)
            self.assertEqual(batch(p,s,fetcher=f,pause=lambda _:None),18)
            self.assertEqual(batch(p,s,fetcher=f,pause=lambda _:None),0)
            self.assertEqual(len(json.loads(p.read_text())),36)
