import pandas as pd
import pytest

from scripts import intraday_monitor as monitor


def time(value):
    return pd.Timestamp(value, tz="America/New_York")


def test_uses_complete_alpaca_bars_and_previous_session_close():
    dates = pd.DatetimeIndex([time("2026-12-04 08:00"), time("2026-12-04 08:05"), time("2026-12-04 08:10")])
    quotes = pd.DataFrame({"Close": [100, 103, 500], "High": [104, 105, 600], "Low": [97, 98, 90],
                           "Volume": [10, 20, 100], "VWAP": [101, 102, 500]}, index=dates)
    previous = pd.DataFrame({"Close": [99, 800]}, index=[time("2026-12-03"), time("2026-12-04")])
    out = monitor.summarize({"SPY": quotes}, {"SPY": previous}, time("2026-12-04 04:00"), time("2026-12-04 08:14"))
    row = out.loc["SPY"]
    assert row["现价"] == 103 and row["昨收"] == 99
    assert row["日内高"] == 105 and row["日内低"] == 97
    assert row["VWAP"] == pytest.approx((101 * 10 + 102 * 20) / 30)
    assert row["时间"] == time("2026-12-04 08:10")


def test_stale_or_previous_day_bars_do_not_feed_alerts():
    previous = pd.DataFrame({"Close": [99]}, index=[time("2026-12-03")])
    stale = pd.DataFrame({"Close": [98, 103]}, index=[time("2026-12-03 15:50"), time("2026-12-04 07:00")])
    out = monitor.summarize({"SPY": stale}, {"SPY": previous}, time("2026-12-04 04:00"), time("2026-12-04 08:14"))
    assert out.empty
    assert "涨跌" in out


def test_empty_snapshot_reports_gap_without_sending_alert(tmp_path, monkeypatch):
    shared = tmp_path / "shared"
    shared.mkdir()
    (tmp_path / "watchlist.txt").write_text("# comment\nSPY  # watch\n", encoding="utf-8")
    (shared / "监测价位.csv").write_text("代码,价位,方向,说明\nSPY,732,下破,观察\n", encoding="utf-8")
    monkeypatch.setattr(monitor, "ROOT", tmp_path)

    def empty(tickers, now):
        assert "comment" not in tickers and "watch" not in tickers
        return pd.DataFrame(columns=monitor.SNAP_COLUMNS).set_index("代码")

    monkeypatch.setattr(monitor, "snapshot", empty)
    monkeypatch.setattr("quant_lab.notify.send_discord", lambda *a, **k: pytest.fail("stale data must not alert"))
    monitor.main()
    report = (shared / "盘中.md").read_text(encoding="utf-8")
    assert "SPY：暂无新鲜 SIP 行情" in report
    assert "未检查触发" in report


def test_cboe_vix_is_dated_close_and_excludes_future_rows(tmp_path):
    path = tmp_path / "vix.csv"
    path.write_text("DATE,VIX\n2026-12-03,18.46\n2026-12-09,21.19\n", encoding="utf-8")
    text = monitor.vix_close(path, time("2026-12-04").date())
    assert "18.46（Cboe 收盘，2026-12-03）" in text
    assert "21.19" not in text


def test_main_records_key_level_and_deduplicates_existing_alert(tmp_path, monkeypatch):
    shared = tmp_path / "shared"
    shared.mkdir()
    (tmp_path / "watchlist.txt").write_text("SPY\n", encoding="utf-8")
    (shared / "监测价位.csv").write_text("代码,价位,方向,说明\nSPY,732,下破,观察\n", encoding="utf-8")
    pulled = pd.DataFrame([["SPY", 733, 731, 739, 731 / 739 - 1, 734, 730, time("2026-12-04 08:45")]],
                          columns=monitor.SNAP_COLUMNS).set_index("代码")
    monkeypatch.setattr(monitor, "ROOT", tmp_path)
    monkeypatch.setattr(monitor, "snapshot", lambda *_: pulled)
    monkeypatch.delenv("DISCORD_WEBHOOK_URL", raising=False)
    sent = []
    monkeypatch.setattr("quant_lab.notify.send_discord", lambda msg, dry_run: sent.append((msg, dry_run)) or True)
    monitor.main()
    monitor.main()
    assert len(sent) == 1 and sent[0][1]
    assert "SPY 下破 732" in sent[0][0]
    assert "08:45 美东" in (shared / "盘中.md").read_text(encoding="utf-8")
