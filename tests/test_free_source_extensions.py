import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

spec = importlib.util.spec_from_file_location(
    "free_source_extensions", Path(__file__).resolve().parents[1] / "scripts/free_source_extensions.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class FreeSourceTests(unittest.TestCase):
    def test_treasury_archive(self):
        rows = m.parse_treasury_archive("Date,2 Yr,10 Yr,30 Yr\n12/31/24,4.25,4.58,\n")
        self.assertEqual(rows[0]["usable_from_date"], "2025-01-01")
        self.assertEqual(rows[0]["10y_minus_2y_pp"], .33)
        self.assertEqual(rows[0]["30 Yr"], "")

    def test_treasury_xml(self):
        rows = m.parse_treasury_xml("""<feed xmlns:d="urn:d" xmlns:m="urn:m">
          <m:properties><d:NEW_DATE>2026-12-18T00:00:00</d:NEW_DATE>
          <d:BC_2YEAR>3.8</d:BC_2YEAR><d:BC_10YEAR>4.1</d:BC_10YEAR>
          </m:properties></feed>""", 2026)
        self.assertEqual(rows[0]["10y_minus_2y_pp"], .3)
        with self.assertRaises(ValueError):
            m.parse_treasury_xml("<feed/>", 2026)

    def test_nasdaq_footer_and_filter(self):
        text = ("Symbol|Security Name|Market Category|Test Issue|ETF\n"
                "ABC|ABC Inc|G|N|N\nTEST|Test|G|Y|N\n"
                "File Creation Time: 1218202618:01||||\n")
        rows = m.parse_nasdaq(text, "nasdaqlisted.txt", "2026-12-19T12:00:00Z")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["file_creation_et"], "2026-12-18T18:01:00")
        with self.assertRaises(ValueError):
            m.parse_nasdaq(text.split("File Creation")[0], "nasdaqlisted.txt", "now")

    def test_alfred_requires_exact_vintage(self):
        rows = m.parse_alfred("observation_date,UNRATE_20200301\n2020-01-01,3.5\n2020-02-01,.\n",
                              "UNRATE", "2020-03-01", "now")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["usable_from_date"], "2020-03-02")
        older = m.parse_alfred("observation_date,UNRATE_20200229\n2020-01-01,3.5\n",
                               "UNRATE", "2020-03-01", "now")
        self.assertEqual(older[0]["vintage_date"], "2020-02-29")
        self.assertEqual(older[0]["requested_vintage_date"], "2020-03-01")
        for text in ("observation_date,UNRATE\n2020-01-01,3.5\n",
                     "observation_date,UNRATE_20200301\n2020-04-01,9\n",
                     "observation_date,UNRATE_20200302\n2020-01-01,3.5\n"):
            with self.assertRaises(ValueError):
                m.parse_alfred(text, "UNRATE", "2020-03-01", "now")

    def test_bls_snapshot_no_fake_pit(self):
        body = {"status": "REQUEST_SUCCEEDED", "Results": {"series": [
            {"seriesID": "X", "data": [{"year": "2026", "period": "M11", "value": "3.9"},
                                      {"year": "2026", "period": "M13", "value": "4"}]}]}}
        result = m.parse_bls(json.dumps(body), "X", "now")
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["pit_status"], "current_vintage_only")
        self.assertEqual(result[0]["observed_at"], "now")

    def test_failure_preserves_existing(self):
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d) / "treasury_curve.csv"
            dest.write_text("old")
            with patch.object(m, "treasury", side_effect=RuntimeError("test error")):
                code = m.main(["--source", "treasury", "--public-dir", d])
            self.assertEqual(code, 1)
            self.assertEqual(dest.read_text(), "old")
            self.assertEqual(json.loads((Path(d) / "status.json").read_text())["sources"]["treasury"]["status"], "failed")

    def test_eia_browser_agent_and_fixture(self):
        captured = {}

        class Response:
            def read(self, _n):
                return b"xls"

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

        def fake_open(req, timeout=0):
            captured["agent"] = req.get_header("User-agent")
            return Response()

        with patch.object(m.urllib.request, "urlopen", fake_open):
            self.assertEqual(m.fetch_bytes(m.EIA_XLS, headers=m.EIA_HEADERS), b"xls")
        self.assertIn("Mozilla", captured["agent"])
        fixture = Path(__file__).resolve().parents[1] / "tests/fixtures/eia_wce_min.xls"
        rows = m.parse_eia(fixture.read_bytes(), "now")
        self.assertEqual(rows[-1]["date"], "2026-12-12")
        self.assertEqual(rows[-1]["source"], "EIA")


if __name__ == "__main__":
    unittest.main()
