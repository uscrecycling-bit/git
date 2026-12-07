import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import crypto_data as c  # noqa: E402


def test_parse_coinbase_sorted_unique():
    rows = [[1733529600, 1, 3, 2, 2.5, 10], [1733443200, 1, 2, 1.5, 1.8, 5], [1733529600, 1, 3, 2, 2.5, 10]]
    d = c.parse_coinbase(rows)
    assert list(d.index.strftime("%Y-%m-%d")) == ["2024-12-06", "2024-12-07"]
    assert d.loc["2024-12-07", "Close"] == 2.5


def test_parse_cm_renames():
    js = {"data": [{"asset": "btc", "time": "2024-01-01T00:00:00.000000000Z", "CapMVRVCur": "2.1"}]}
    d = c.parse_cm(js)
    assert d.loc["2024-01-01", "MVRV"] == 2.1
