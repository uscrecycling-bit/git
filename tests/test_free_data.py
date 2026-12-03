import pandas as pd

from quant_lab import free_data as fd


def test_to_billions():
    assert fd._to_billions(pd.Series([7_000_000.0, 7_100_000.0])).iloc[0] == 7000.0
    assert fd._to_billions(pd.Series([800.0, 900.0])).iloc[0] == 800.0


def test_finra_parse(monkeypatch):
    class R:
        text = "x"

        def raise_for_status(self):
            pass

        def json(self):
            return [{"weekStartDate": "2026-11-09", "totalWeeklyShareQuantity": 100, "totalWeeklyTradeCount": 4, "MPID": "A"},
                    {"weekStartDate": "2026-11-09", "totalWeeklyShareQuantity": 300, "totalWeeklyTradeCount": 6, "MPID": "B"},
                    {"weekStartDate": "2026-11-16", "totalWeeklyShareQuantity": 50, "totalWeeklyTradeCount": 5, "MPID": "A"}]

    monkeypatch.setattr(fd.requests, "post", lambda *a, **k: R())
    d = fd.finra_ats_weekly("NVDA")
    assert d["暗池股数"].tolist() == [400, 50] and d["平均每笔股数"].iloc[0] == 40
