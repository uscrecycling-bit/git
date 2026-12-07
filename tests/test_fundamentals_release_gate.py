from pathlib import Path
import tempfile
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

from scripts.validate_fundamentals_release import audit, digest


class GateTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.row = dict(ticker="FUBO", filed="2026-11-18", field="净利润", value=-159053000.0)
        self.new = dict(self.row, period_end="2026-09-30", accession="0001000000-26-000001",
                        accepted_at="2026-11-18T17:15:00-05:00", usable_from_session="2026-11-19")

    def verify(self, candidate, previous=None, sha=None):
        c, p = self.root / "cand.parquet", self.root / "prev.parquet"
        pq.write_table(pa.Table.from_pylist(candidate), c)
        pq.write_table(pa.Table.from_pylist(previous or [self.row]), p)
        return audit(c, p, sha or digest(p))

    def test_legacy_is_not_publishable_even_when_download_matches(self):
        old = [self.row, dict(self.row, value=-156283000.0), dict(self.row, value=-30524000.0)]
        result = self.verify(old, old)
        self.assertEqual(result["status"], "fail")
        self.assertEqual(result["candidate"]["filed_keys_with_multiple_values"], 1)
        self.assertIn("missing_columns", result["errors"])

    def test_preserves_distinct_periods_and_revisions(self):
        result = self.verify([self.new, dict(self.new, period_end="2026-06-30", value=-30524000.0),
                              dict(self.new, accession="0001000000-26-000002", value=-156283000.0)])
        self.assertEqual(result["status"], "pass")
        self.assertEqual(result["candidate"]["filed_keys_with_multiple_values"], 1)

    def test_after_close_cannot_be_used_same_session(self):
        result = self.verify([dict(self.new, usable_from_session="2026-11-18")])
        self.assertEqual(result["errors"]["invalid_rows"], 1)

    def test_timestamp_must_have_explicit_zone(self):
        result = self.verify([dict(self.new, accepted_at="2026-11-18T17:15:00")])
        self.assertEqual(result["errors"]["invalid_rows"], 1)

    def test_multiple_values_with_same_provenance_fail(self):
        result = self.verify([self.new, dict(self.new, value=-156283000.0)])
        self.assertEqual(result["errors"]["conflicting_provenance_rows"], 1)

    def test_coverage_cannot_drop_if_aggregate_ticker_count_is_same(self):
        result = self.verify([dict(self.new, field="资产增长")])
        self.assertEqual(result["errors"]["lower_year_field_coverage"][0]["field"], "净利润")

    def test_previous_release_must_match_manifest(self):
        result = self.verify([self.new], sha="0" * 64)
        self.assertTrue(result["errors"]["previous_hash_mismatch"])


if __name__ == "__main__":
    unittest.main()
