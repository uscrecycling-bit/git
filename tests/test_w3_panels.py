import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("w3p", ROOT / "scripts" / "w3_panels.py")
w3p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w3p)


def test_draw_handles_missing_data(tmp_path, monkeypatch):
    monkeypatch.setattr(w3p, "ROOT", tmp_path)  # 没有任何 flow / 期权 / FINRA 文件
    idx = pd.bdate_range("2026-01-01", periods=120)
    d = pd.DataFrame({"Close": np.linspace(100, 120, 120), "Volume": 1e6}, index=idx)
    out = tmp_path / "x.png"
    sm = w3p.draw("ZZZ", d, pd.Series(50.0, index=idx), out)
    assert out.is_file()
    assert sm["场外卖空量"] is None and sm["IV"] is None
    lines = w3p.read_lines(sm)
    assert lines[0].startswith("- 恐惧贪婪 50")


def test_vs_avg_reads_above_below(tmp_path, monkeypatch):
    monkeypatch.setattr(w3p, "ROOT", tmp_path)
    (tmp_path / "data/options_hist").mkdir(parents=True)
    idx = pd.bdate_range("2025-01-01", periods=300)
    pd.DataFrame({"日期": idx, "看涨成交": 100, "PC成交": [0.5] * 299 + [1.0], "ATM_IV": 0.4}).to_csv(tmp_path / "data/options_hist/ZZZ.csv", index=False)
    d = pd.DataFrame({"Close": 100.0, "Volume": 1e6}, index=idx)
    sm = w3p.draw("ZZZ", d, None, tmp_path / "y.png")
    assert sm["PutCall"]["高于均值"] is True and abs(sm["IV"]["最新"] - 40) < 1e-9
