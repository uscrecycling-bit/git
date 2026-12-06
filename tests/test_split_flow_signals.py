import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import split_flow_signals as sf  # noqa: E402


def _frame(small, big, close):
    n = len(small)
    idx = pd.date_range("2026-11-02", periods=n, freq="B")
    return pd.DataFrame({"收盘": close, "成交额": [1e8] * n, "大单净买": big,
                         "主动净流入": [s + b for s, b in zip(small, big)]}, index=idx)


def test_hidden_accumulation():
    d = _frame([3e6] * 10, [0.0] * 10, [100.0] * 10)
    x = sf.signals(d)
    assert x["拆单吸筹"].iloc[-1] and not x["拆单派发"].iloc[-1]


def test_not_when_price_runs_or_big_buys():
    up = _frame([3e6] * 10, [0.0] * 10, [100 + 2 * i for i in range(10)])
    assert not sf.signals(up)["拆单吸筹"].iloc[-1]
    big = _frame([3e6] * 10, [5e6] * 10, [100.0] * 10)
    assert not sf.signals(big)["拆单吸筹"].iloc[-1]


def test_distribution():
    d = _frame([-3e6] * 10, [0.0] * 10, [100.0] * 10)
    assert sf.signals(d)["拆单派发"].iloc[-1]
