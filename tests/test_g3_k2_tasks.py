import importlib.util
import json
import sys
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from apps.sqrc_data_mcp.schemas import nyse_session_bounds
from quant_lab.dp_position_study import ROUND_TRIP, _daily_excess, evaluate, forward_return, render


def _load_extensions():
    path = Path(__file__).resolve().parents[1] / "scripts/free_source_extensions.py"
    spec = importlib.util.spec_from_file_location("free_source_extensions_g3", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _ending(end: str, count: int) -> list[date]:
    days, cursor = [], date.fromisoformat(end)
    while len(days) < count:
        if nyse_session_bounds(cursor)[0] is not None:
            days.append(cursor)
        cursor -= timedelta(days=1)
    return list(reversed(days))


def test_eia_request_uses_the_browser_agent_and_parses_offline():
    module = _load_extensions()
    captured = {}

    class Response:
        def read(self, _n):
            return b"xls"

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    def fake_open(req, timeout=0):
        captured["agent"] = req.get_header("User-agent")
        return Response()

    with patch.object(module.urllib.request, "urlopen", fake_open):
        assert module.fetch_bytes(module.EIA_XLS, headers=module.EIA_HEADERS) == b"xls"
    assert "Mozilla" in captured["agent"]
    fixture = Path(__file__).resolve().parents[1] / "tests/fixtures/eia_wce_min.xls"
    rows = module.parse_eia(fixture.read_bytes(), "now")
    assert rows[-1]["series"] == "WCESTUS1"
    assert rows[-1]["pit_status"] == "current_vintage_only"
    assert rows[-1]["date"] == "2026-12-12"


def test_eia_failure_still_preserves_the_old_file(tmp_path: Path):
    module = _load_extensions()
    dest = tmp_path / "eia_crude_stocks_current.csv"
    dest.write_text("old\n", encoding="utf-8")
    with patch.object(module, "fetch_bytes", side_effect=RuntimeError("HTTP 403")):
        code = module.main(["--source", "eia", "--public-dir", str(tmp_path)])
    assert code == 1
    assert dest.read_text(encoding="utf-8") == "old\n"
    status = json.loads((tmp_path / "status.json").read_text(encoding="utf-8"))
    assert status["sources"]["eia"]["status"] == "failed"


def test_forward_return_does_not_skip_a_missing_session():
    days = _ending("2026-06-08", 8)
    panel = pd.DataFrame({"date": [days[0]], "ticker": ["AAA"], "暗池仓位": [1.0]})
    opens = pd.DataFrame({
        "date": days,
        "ticker": ["AAA"] * len(days),
        "open": [10.0 + i for i in range(len(days))],
        "收盘": [10.0] * len(days),
    })
    full = forward_return(panel, opens, 1).iloc[0]
    assert full == opens["open"].iloc[2] / opens["open"].iloc[1] - 1
    gappy = opens.loc[opens["date"] != days[1]]
    assert pd.isna(forward_return(panel, gappy, 1).iloc[0])


def test_darkpool_study_names_the_ratio_and_stays_at_zero_weight():
    days = _ending("2026-12-21", 80)
    finra = pd.DataFrame({
        "date": days * 2,
        "ticker": ["AAA"] * len(days) + ["BBB"] * len(days),
        "short": [60.0] * len(days) + [10.0] * len(days),
        "total": [100.0] * (len(days) * 2),
    })
    opens = pd.DataFrame({
        "date": days * 2,
        "ticker": ["AAA"] * len(days) + ["BBB"] * len(days),
        "open": list(range(100, 100 + len(days))) * 2,
        "收盘": list(range(100, 100 + len(days))) * 2,
    })
    result = evaluate(finra, opens, ["AMZN"])
    assert result["weight"] == 0
    assert result["promoted"] is False
    assert result["missing"] == ["AMZN"]
    assert "FINRA卖空成交占比" in result["latest"][0]
    text = render(result)
    assert "暗池卖空" not in text
    assert "FINRA 卖空成交占比" in text
    assert "不改正式权重" in text or "正式权重 0" in text


def test_cost_is_charged_to_the_signal_and_does_not_cancel():
    frame = pd.DataFrame({
        "date": ["2026-12-01"] * 2,
        "signal": [True, False],
        "forward": [0.03, 0.01],
    })
    assert abs(_daily_excess(frame).iloc[0] - (0.03 - ROUND_TRIP - 0.02)) < 1e-12
    frame["signal"] = True  # 全部持有：和基准一样，只差成本
    assert abs(_daily_excess(frame).iloc[0] + ROUND_TRIP) < 1e-12


def test_validation_alone_is_reported_as_unstable():
    phase = {"status": "observation", "days": 53, "windows": 2, "mean_excess_after_cost": 0.02,
             "newey_west_t": 2.7, "p": 0.007, "passes_0_01": True}
    result = {"hypothesis": "h", "validation_passed": True, "confirmed": False, "latest": [],
              "horizons": {20: {"split": "2026-09-09", "phases": {"validation": phase}}}}
    assert "结果不稳" in render(result)
