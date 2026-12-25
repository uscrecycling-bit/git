"""GB-47: intraday refresh re-projects the SQM block from the latest resonance board."""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from scripts import sixa_v2  # noqa: E402

HEADER = "代码,price_as_of,统一结论,统一仓位,正式状态\n"


def _board(tmp_path, rows):
    d = tmp_path / "data"
    d.mkdir(parents=True, exist_ok=True)
    (d / "resonance_board.csv").write_text(HEADER + "".join(rows), encoding="utf-8")


def _snapshot():
    stale = {"status": "stale", "as_of": "2026-12-23", "conclusion": None, "position_pct": 0.0,
             "source": "data/resonance_board.csv"}
    return {"schema_version": "2.0", "last_allowed_close": "2026-12-24",
            "instruments": {"TSLA": {"sqm": dict(stale), "dimensions": {"MA": {}}},
             "SPY": {"sqm": dict(stale), "dimensions": {"MA": {}}}}}


def test_refresh_sqm_uses_newer_board(tmp_path, monkeypatch):
    _board(tmp_path, ["TSLA,2026-12-24,✅ 买（价值因子），闸门正常,0.05,current\n",
                      "SPY,2026-12-24,— 观察（未验证信号 0 权重）,0.0,current\n"])
    monkeypatch.setattr(sixa_v2, "ROOT", tmp_path)
    snap = _snapshot()
    sixa_v2.refresh_sqm(snap, pd.Timestamp("2026-12-25 12:00", tz="America/New_York"))
    tsla = snap["instruments"]["TSLA"]["sqm"]
    assert tsla["status"] == "current" and tsla["as_of"] == "2026-12-24"
    assert tsla["conclusion"].startswith("✅ 买") and tsla["position_pct"] == 5.0
    assert snap["instruments"]["SPY"]["sqm"]["status"] == "current"


def test_refresh_sqm_keeps_stale_when_board_is_old(tmp_path, monkeypatch):
    _board(tmp_path, ["TSLA,2026-12-23,✅ 买,0.05,current\n", "SPY,2026-12-23,— 观察,0.0,current\n"])
    monkeypatch.setattr(sixa_v2, "ROOT", tmp_path)
    snap = _snapshot()
    sixa_v2.refresh_sqm(snap, pd.Timestamp("2026-12-25 12:00", tz="America/New_York"))
    assert snap["instruments"]["TSLA"]["sqm"]["status"] == "stale"
    assert snap["instruments"]["TSLA"]["sqm"]["conclusion"] is None


def test_refresh_sqm_leaves_snapshot_when_board_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(sixa_v2, "ROOT", tmp_path)
    snap = _snapshot()
    before = json.dumps(snap, ensure_ascii=False, sort_keys=True)
    sixa_v2.refresh_sqm(snap, pd.Timestamp("2026-12-25 12:00", tz="America/New_York"))
    assert json.dumps(snap, ensure_ascii=False, sort_keys=True) == before


def test_intraday_main_refreshes_sqm(tmp_path, monkeypatch):
    _board(tmp_path, ["TSLA,2026-12-24,✅ 买（价值因子），闸门正常,0.05,current\n",
                      "SPY,2026-12-24,— 观察（未验证信号 0 权重）,0.0,current\n"])
    out = tmp_path / "sixa.json"
    out.write_text(json.dumps(_snapshot(), ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(sixa_v2, "ROOT", tmp_path)
    monkeypatch.setattr(sixa_v2, "intraday_flow", lambda *a: {"status": "missing", "rows": {}})
    monkeypatch.setattr(sixa_v2.pd.Timestamp, "now",
                        staticmethod(lambda tz=None: pd.Timestamp("2026-12-25 12:00", tz="America/New_York")))
    monkeypatch.setattr(sys, "argv", ["sixa_v2.py", "--intraday", "--out", str(out)])
    sixa_v2.main()
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["instruments"]["TSLA"]["sqm"]["status"] == "current"
    assert saved["instruments"]["TSLA"]["sqm"]["as_of"] == "2026-12-24"
    assert saved["intraday"]["status"] == "missing"


def test_updater_swap_preserves_data_dir():
    text = (ROOT / "windows/window-update.ps1").read_text(encoding="utf-8-sig")
    swap = text[text.index("function Swap("):text.index("function Open-Quiet")]
    assert '$_.Name -ne "data"' in swap
    assert "Get-ChildItem $app -Force | Remove-Item -Recurse -Force" not in swap
