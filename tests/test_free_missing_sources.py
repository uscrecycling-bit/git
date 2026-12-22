import importlib.util
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

spec = importlib.util.spec_from_file_location(
    "free_missing_sources", Path(__file__).resolve().parents[1] / "scripts/free_missing_sources.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def _zip_bytes(text: str, inner: str = "cnsfails202611b.txt") -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        archive.writestr(inner, text)
    return buf.getvalue()


FTD_TXT = """SETTLEMENT DATE|CUSIP|SYMBOL|QUANTITY (FAILS)|DESCRIPTION|PRICE
20261116|78462F103|SPY|4239|STATE STREET SPDR S&P 500 ETF|754.37
20261116|88160R101|TSLA|100|TESLA INC COM STK|390.22
20261116|88160R101|TSLA|50|TESLA INC COM STK|390.22
20261116|037833100|AAPL|10|APPLE INC|200.00
20261117|46090E103|QQQ|20|INVESCO QQQ TR|.
Trailer total quantity of shares 4419
"""

TSA_HTML = """
<table class="table"><thead><tr><th>Date</th><th>Numbers</th></tr></thead><tbody>
""" + "\n".join(
    f'<tr><td class="text-align-center">12/{day}/2026</td><td class="text-align-center">{2000000 + day:,}</td></tr>'
    for day in range(1, 32)
) + """
</tbody></table>
"""


class FreeMissingSourceTests(unittest.TestCase):
    def test_ftd_index_uses_official_links_and_start_filter(self):
        html = """
        <a href="/files/data/fails-deliver-data/cnsfails202611b.zip">x</a>
        <a href="/files/data/frequently-requested-foia-document-fails-deliver-data/cnsfails201601a.zip">y</a>
        <a href="/files/data/fails-deliver-data/cnsfails201512b.zip">old</a>
        <a href="/files/data/fails-deliver-data/cnsp_sec_fails_2004q1.zip">q</a>
        """
        rows = m.parse_ftd_index(html, "2016-01")
        names = [r["source_file"] for r in rows]
        self.assertEqual(names, ["cnsfails201601a.zip", "cnsfails202611b.zip"])
        self.assertTrue(rows[0]["url"].startswith("https://www.sec.gov/"))
        self.assertEqual(rows[0]["usable_from_date"], "2016-02-01")
        self.assertEqual(rows[1]["usable_from_date"], "2026-12-16")

    def test_ftd_zip_compacts_focus_and_market(self):
        meta = {"source_file": "cnsfails202611b.zip", "usable_from_date": "2026-12-16"}
        focus, market = m.parse_ftd_zip(_zip_bytes(FTD_TXT), meta, ["TSLA", "SPY", "QQQ"], "now")
        by_sym = {(r["settlement_date"], r["symbol"]): r for r in focus}
        self.assertEqual(by_sym[("2026-11-16", "TSLA")]["fails_qty"], 150)
        self.assertEqual(by_sym[("2026-11-16", "SPY")]["fails_notional"], round(4239 * 754.37, 2))
        self.assertEqual(by_sym[("2026-11-17", "QQQ")]["price"], "")
        self.assertNotIn(("2026-11-16", "AAPL"), by_sym)
        day = next(r for r in market if r["settlement_date"] == "2026-11-16")
        self.assertEqual(day["n_symbols"], 3)
        self.assertEqual(day["spy_fails_qty"], 4239)
        self.assertEqual(day["total_fails_qty"], 4239 + 150 + 10)
        focus2, market2 = m.parse_ftd_zip(
            _zip_bytes(FTD_TXT, "cnsfails202611b"), meta, ["TSLA", "SPY", "QQQ"], "now")
        self.assertEqual(len(market2), len(market))
        self.assertEqual(focus2[0]["symbol"], focus[0]["symbol"])

    def test_tsa_html_parses_passengers_and_usable_from(self):
        rows = m.parse_tsa_html(TSA_HTML, "now")
        self.assertEqual(len(rows), 31)
        self.assertEqual(rows[0]["date"], "2026-12-01")
        self.assertEqual(rows[0]["passengers"], 2000001)
        self.assertEqual(rows[0]["usable_from_date"], "2026-12-02")
        with self.assertRaises(ValueError):
            m.parse_tsa_html("<table></table>", "now")

    def test_failure_preserves_existing_ftd(self):
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d) / "sec_ftd_market.csv"
            dest.write_text("old\n", encoding="utf-8")
            with patch.object(m, "collect_ftd", side_effect=RuntimeError("blocked")):
                code = m.main(["--source", "ftd", "--public-dir", d])
            self.assertEqual(code, 1)
            self.assertEqual(dest.read_text(encoding="utf-8"), "old\n")
            status = json.loads((Path(d) / "missing_status.json").read_text(encoding="utf-8"))
            self.assertEqual(status["sources"]["ftd"]["status"], "failed")
            self.assertTrue(status["sources"]["ftd"]["previous_preserved"])


if __name__ == "__main__":
    unittest.main()
