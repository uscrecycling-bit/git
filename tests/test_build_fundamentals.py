import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_fundamentals as bf  # noqa: E402


def _fact(end, filed, val, start=None, form="10-K"):
    d = {"end": end, "filed": filed, "val": val, "form": form}
    if start:
        d["start"] = start
    return d


def test_events_use_filing_dates():
    facts = {"facts": {"us-gaap": {
        "NetIncomeLoss": {"units": {"USD": [_fact("2023-12-31", "2024-02-20", 100.0, "2023-01-01"),
                                            _fact("2024-12-31", "2025-02-18", 120.0, "2024-01-01")]}},
        "Assets": {"units": {"USD": [_fact("2022-12-31", "2023-02-20", 900.0), _fact("2023-12-31", "2024-02-20", 1000.0),
                                     _fact("2024-12-31", "2025-02-18", 1100.0)]}},
    }, "dei": {"EntityCommonStockSharesOutstanding": {"units": {"shares": [_fact("2024-12-31", "2025-02-18", 50.0)]}}}}}
    ev = bf.events_for(facts)
    assert set(ev["field"]) >= {"净利润", "资产增长", "股数"}
    assert ev["filed"].min().year >= 2024  # 不早于申报日
