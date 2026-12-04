import numpy as np
import pandas as pd
import pytest
from requests import HTTPError, Response

from quant_lab import alpaca_data, direction_forecast as df
from scripts import daily_direction_forecast as daily


@pytest.mark.parametrize(("now", "expected"), [
    ("2026-11-27 13:15", "2026-11-25"),
    ("2026-11-27 13:16", "2026-11-27"),
    ("2026-11-28 16:40", "2026-11-27"),
    ("2026-11-30 16:15", "2026-11-27"),
    ("2026-11-30 16:37", "2026-11-30"),
])
def test_regular_close_early_close_and_nontrading_days(now, expected):
    calendar = [{"date": "2026-11-25", "close": "16:00"},
                {"date": "2026-11-27", "close": "13:00"},
                {"date": "2026-11-30", "close": "16:00"}]
    assert daily.completed_session(calendar, pd.Timestamp(now, tz=alpaca_data.NY)) == pd.Timestamp(expected)


def test_calendar_falls_back_to_live_on_paper_key_rejection(monkeypatch):
    response = Response()
    response.status_code = 401
    day = {"date": "2026-12-04", "close": "16:00"}
    calls = []

    def get(url, params):
        calls.append(url)
        assert params == {"start": "2026-12-01", "end": "2026-12-04"}
        if "paper" in url:
            raise HTTPError(response=response)
        return [day]

    monkeypatch.setattr(alpaca_data, "_get", get)
    assert alpaca_data.market_calendar("2026-12-01", "2026-12-04") == [day]
    assert len(calls) == 2


def test_report_preserves_date_and_displays_missing_symbol():
    sessions = pd.bdate_range("2021-01-01", periods=650)
    rng = np.random.default_rng(2026)
    close = 100 * np.exp(np.cumsum(rng.normal(.0003, .01, len(sessions))))
    prices = pd.DataFrame({s: close for s in df.SYMBOLS}, index=sessions)
    prices.loc[sessions[-2], "TSLA"] = np.nan
    panel = {"Close": prices, "Open": prices}
    report = daily.report(panel, sessions[-2])
    assert f"# 方向预测日报 · {sessions[-2]:%Y-%m-%d} 美东收盘" in report
    assert "| TSLA | 数据不足 | 数据不足 | 数据不足 |" in report
    assert report.count("%") == 8 * 3 * 3
    assert report == daily.report({key: value.iloc[:-1] for key, value in panel.items()}, sessions[-2])
    with pytest.raises(ValueError, match="缺少"):
        daily.report(panel, sessions[-1] + pd.Timedelta(days=1))


def test_same_session_does_not_download_or_rewrite(tmp_path, monkeypatch):
    dest = tmp_path / "daily.md"
    existing = "# 方向预测日报 · 2026-12-03 美东收盘\n旧结果\n"
    dest.write_text(existing, encoding="utf-8")
    monkeypatch.setattr(daily, "DEST", dest)
    monkeypatch.setattr(alpaca_data, "has_keys", lambda: True)
    monkeypatch.setattr(alpaca_data, "market_calendar", lambda *_: [])
    monkeypatch.setattr(daily, "completed_session", lambda *_: pd.Timestamp("2026-12-03"))
    monkeypatch.setattr(daily.pro_model, "download_prices", lambda *a, **k: pytest.fail("重复发布不应下载"))
    monkeypatch.setenv("PRICE_SOURCE", "alpaca")
    daily.main()
    assert dest.read_text(encoding="utf-8") == existing
