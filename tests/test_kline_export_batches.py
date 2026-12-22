"""一个无效代码不能让整批 50 只的日线停更（2026-12-22：COST、MA 等 319 只停在 12-15 至 12-18）。"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]


def test_one_bad_symbol_only_loses_itself(tmp_path, monkeypatch, capsys):
    import flow_backfill as fb
    import kline_patterns as kp

    (tmp_path / "data/kline").mkdir(parents=True)
    monkeypatch.setattr(kp, "ROOT", tmp_path)
    monkeypatch.setattr(fb, "default_tickers", lambda: [f"T{i}" for i in range(60)] + ["BRK-B", "BRK.B", "BAD"])
    monkeypatch.setattr(kp.ad, "assets", lambda: pd.DataFrame({"symbol": []}))
    monkeypatch.setattr(kp.outliers, "load", lambda: pd.DataFrame(columns=kp.outliers.COLS))
    df = pd.DataFrame({"Open": 10.0, "High": 10.1, "Low": 9.9, "Close": 10.0, "Volume": 1e6}, index=pd.bdate_range("2026-11-02", periods=30, tz="UTC"))

    def bars(part, *a, **k):
        if any("-" in t or t == "BAD" for t in part):
            raise OSError("400")
        return {t: df for t in part}

    monkeypatch.setattr(kp.ad, "bars", bars)
    kp.export_flow_universe(pd.Timestamp("2026-12-11", tz="UTC"))
    saved = {p.stem for p in (tmp_path / "data/kline").glob("*.csv")}
    assert saved == {f"T{i}" for i in range(60)} | {"BRK-B"}
    assert "导出 BAD 失败" in capsys.readouterr().out
