import pandas as pd
import pytest

from quant_lab import free_data as fd


def test_to_billions():
    assert fd._to_billions(pd.Series([7_000_000.0, 7_100_000.0])).iloc[0] == 7000.0
    assert fd._to_billions(pd.Series([800.0, 900.0])).iloc[0] == 800.0


def test_net_liquidity_normalizes_tga_millions_before_calculating_changes():
    idx = pd.date_range("2026-09-16", periods=14, freq="W-WED")
    walcl = pd.Series([6_740_000.0] * 14, index=idx)
    tga = pd.Series([900_000.0] * 14, index=idx)
    rrp = pd.Series([5.0] * 14, index=idx)
    walcl.iloc[0], tga.iloc[0], rrp.iloc[0] = 6_746_500.0, 877_028.0, 5.4
    walcl.iloc[9], tga.iloc[9], rrp.iloc[9] = 6_741_500.0, 916_613.0, 0.3
    walcl.iloc[-1], tga.iloc[-1], rrp.iloc[-1] = 6_749_700.0, 849_676.0, 9.9

    out = fd.net_liquidity_panel(walcl, tga, rrp)
    latest = out.iloc[-1]
    assert latest["财政部账户"] == 849.676
    assert latest["净流动性"] == 5890.124
    assert latest["4周变化"] == pytest.approx(65.537)
    assert latest["13周变化"] == pytest.approx(26.052)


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

