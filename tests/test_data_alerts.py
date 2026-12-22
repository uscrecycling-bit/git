import sys
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("pandas_market_calendars")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import data_watchdog as dw  # noqa: E402
import flow_backfill as fb  # noqa: E402


@pytest.mark.parametrize("done,failed,bad", [(507, 3705, True), (39, 7280, True), (5113, 17, False), (4922, 19, False), (6, 0, False), (30, 40, False), (5000, 400, False)])
def test_flow_job_turns_red_only_on_mass_failure(done, failed, bad):
    assert fb.too_many_failures(done, failed) is bad


def test_expected_day_follows_the_exchange_calendar():
    f = lambda d: str(dw.expected_day(pd.Timestamp(d)).date())  # noqa: E731
    assert f("2026-12-22") == "2026-12-21" and f("2026-12-21") == "2026-12-18"
    assert f("2026-12-26") == "2026-12-24" and f("2026-12-28") == "2026-12-24"


def test_stale_key_stock_is_named_even_when_coverage_is_high(tmp_path, monkeypatch):
    monkeypatch.setattr(dw, "ROOT", tmp_path)
    k = tmp_path / "data/kline"
    k.mkdir(parents=True)
    (tmp_path / "focus.txt").write_text("# 注释\nTSLA\n", encoding="utf-8")
    names = [f"T{i}" for i in range(20)] + ["COST", "BRK-B", "NEW"]
    pd.DataFrame({"代码": names}).to_csv(tmp_path / "data/universe_liquid.csv", index=False)
    for t in names[:-1] + ["TSLA"]:
        day = {"COST": "2026-12-15", "TSLA": "2026-12-18"}.get(t, "2026-12-21")
        (k / f"{t.replace('-', '.') if t == 'BRK-B' else t}.csv").write_text(f"日期,Close\n2026-12-14,1\n{day},{'1' * 900}\n", encoding="utf-8")
    want = pd.Timestamp("2026-12-21")
    fresh, n = dw.coverage("data/kline", want)
    assert fresh / n > 0.8
    rows = dw.lagging("data/kline", want)
    assert [r[0] for r in rows] == ["TSLA", "COST", "NEW"]
    s = dw.lag_line("日 K ", rows)
    assert "⭐TSLA（停在 12-18）" in s and "COST（停在 12-15）" in s and "NEW（没有数据）" in s
    assert dw.lag_line("日 K ", []) is None
