import pandas as pd
import pytest
from quant_lab.sqm_integration import run_model
from quant_lab.unified_model import unified_calls


def test_preserves_formal_decisions(tmp_path):
    board = pd.DataFrame({"代码": ["A", "B"], "止损%": [-.08, -.08]})
    result = run_model(tmp_path, board, {"A"}, asof="2026-12-04", above200=.6)
    pd.testing.assert_frame_equal(result["calls"], unified_calls(board, {"A"}, result["gate"]))
    assert result["calls"]["选股分"].tolist() == [100., 0.]


def test_requires_asof(tmp_path):
    with pytest.raises(ValueError):
        run_model(tmp_path, pd.DataFrame(), set(), asof=None, above200=.6)
