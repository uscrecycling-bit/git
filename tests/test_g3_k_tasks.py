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
from quant_lab.dp_position_study import evaluate, forward_return, render
from expiry_large_note import build as build_note
from grok_weekly import build as build_weekly
from grok_weekly import judge, write_signals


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


def test_expiry_note_does_not_invent_a_tape(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("APCA_API_KEY_ID", raising=False)
    monkeypatch.delenv("APCA_API_SECRET_KEY", raising=False)
    flow = tmp_path / "flow"
    flow.mkdir()
    pd.DataFrame({
        "日期": ["2026-12-18"],
        "成交额": [100.0],
        "大单净买": [40.0],
        "收盘竞价额": [10.0],
    }).to_csv(flow / "GOOGL.csv", index=False)
    text = build_note(flow, date(2026, 12, 22))
    assert "没有拉取逐笔" in text
    assert "2026-12-18" in text
    assert "2026-11-20" in text
    assert "2026-10-16" in text
    assert "这一天没有日频汇总" in text
    assert "交易所" in text
    assert "%" not in text.split("## 逐笔")[1].split("##")[0]


def test_weekly_judgement_stays_neutral_when_flow_is_missing(tmp_path: Path):
    assert judge("偏多", None) == ("中性", "技术或去掉到期日后的资金缺失，不补方向")
    assert judge("偏多", "偏多")[0] == "偏多"
    kline = tmp_path / "data/kline"
    kline.mkdir(parents=True)
    days = _ending("2026-12-21", 220)
    for name in ("AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA", "QQQ", "VOO", "SOXX"):
        pd.DataFrame({"日期": days, "Close": list(range(len(days)))}).to_csv(kline / f"{name}.csv", index=False)
    flow = tmp_path / "data/flow"
    flow.mkdir()
    pd.DataFrame({
        "日期": days[-20:],
        "成交额": [10.0] * 20,
        "主动净流入": [1.0] * 20,
        "大单净买": [1000.0 if day == date(2026, 12, 18) else -5.0 for day in days[-20:]],
    }).to_csv(flow / "AAPL.csv", index=False)
    (tmp_path / "data/risk_on_off.csv").write_text("date,score,state\n2026-12-21,1,中性\n", encoding="utf-8")
    (tmp_path / "data/fear_greed").mkdir()
    result = build_weekly(tmp_path)
    aapl = next(row for row in result["names"] if row["代码"] == "AAPL")
    assert aapl["资金"][5]["剔除到期日"] == 1
    assert aapl["情绪"] is None
    signals = tmp_path / "data/signals/ai_grok.csv"
    write_signals(result, signals)
    saved = pd.read_csv(signals)
    assert set(saved["模型"]) == {"Grok判断"}
    assert set(saved["状态"]) == {"观察"}
    assert "AMZN" in set(saved["代码"])
    again = build_weekly(tmp_path)
    write_signals(again, signals)
    assert len(pd.read_csv(signals)) == len(saved)
