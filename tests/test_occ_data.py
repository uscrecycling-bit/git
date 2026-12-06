import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import occ_data as o  # noqa: E402

TXT = """Series Search Results for AAPL
ProductSymbol\tyear\tMonth\tDay\tInteger\tDec\tC/P\tCall\tPut\tPosition Limit\t
AAPL  \t\t2026\t12\t11\t250\t000\tC P \t100\t900\t25000000
AAPL  \t\t2026\t12\t11\t260\t500\tC P \t3000\t50\t25000000
2AAPL \t\t2026\t12\t11\t260\t000\t  P \t0\t81\t25000000
AAPL  \t\t2027\t06\t18\t300\t000\tC P \t9999\t1\t25000000
"""


def test_parse_and_walls():
    ch = o.parse_series(TXT, "AAPL")
    assert len(ch) == 3 and ch["strike"].tolist()[1] == 260.5
    s = o.summarize(ch, pd.Timestamp("2026-12-04"))
    assert s["call_wall"] == 260.5 and s["put_wall"] == 250.0      # 60 天内；远月 300 不算墙
    assert s["call_oi"] == 13099 and s["put_oi"] == 951
