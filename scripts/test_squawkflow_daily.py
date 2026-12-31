import json
from datetime import datetime, timezone
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import squawkflow_daily as s


class Daily(unittest.TestCase):
    def test_personal_permission(self):
        with self.assertRaises(PermissionError):
            s.fetch("spx_gex")
    def test_non_daily_rejected(self):
        with self.assertRaises(ValueError):
            s.fetch("unusual_options", personal_use=True)
    def test_freshness_and_cache(self):
        p = {"success": True, "data": {"test": 1}, "meta":{
            "next_update": "2099-01-01T00:00:00Z", "source_url":"https://squawkflow.com/",
            "attribution":"Data: SquawkFlow"}}
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            (path / "spx_gex.json").write_text(json.dumps(p))
            with patch.object(s, "urlopen") as url:
                self.assertEqual(s.fetch("spx_gex", path, personal_use=True), p)
                url.assert_not_called()
        self.assertFalse(s.is_fresh(p, datetime(2100, 1, 1, tzinfo=timezone.utc)))
    def test_no_production_weight(self):
        self.assertEqual(s.PRODUCTION_WEIGHT, 0.0)
        self.assertEqual(len(s.ENDPOINTS), 6)


if __name__ == "__main__":
    unittest.main()
