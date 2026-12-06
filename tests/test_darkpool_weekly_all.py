import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import darkpool_weekly_all as dw  # noqa: E402


def test_summarize_and_latest():
    raw = pd.DataFrame({
        "weekStartDate": ["2026-11-09"] * 3 + ["2026-11-16"] * 2,
        "issueSymbolIdentifier": ["AAA", "AAA", "BBB", "AAA", "AAA"],
        "marketParticipantName": ["SIGMA X", "UBS ATS", "SIGMA X", "SIGMA X", "UBS ATS"],
        "totalWeeklyShareQuantity": [300, 100, 50, 600, 200],
        "totalWeeklyTradeCount": [3, 1, 1, 4, 4],
    })
    sm = dw.summarize(raw)
    a = sm[(sm.ticker == "AAA") & (sm.week == "2026-11-09")].iloc[0]
    assert a["暗池股数"] == 400 and a["暗池家数"] == 2 and a["最大暗池"] == "SIGMA X"
    assert abs(a["最大暗池占比"] - .75) < 1e-9 and a["平均每笔股数"] == 100
    lt = dw.latest_table(sm)
    assert set(lt.ticker) == {"AAA", "BBB"}
    assert lt.set_index("ticker").loc["AAA", "暗池股数"] == 800
