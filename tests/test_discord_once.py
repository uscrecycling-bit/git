import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import discord_once as d  # noqa: E402
import price_watch as pw  # noqa: E402


def test_sends_only_first_fresh_run():
    assert d.decide("2026-12-29", "2026-12-28", "2026-12-28")[0] is False      # 日线还是昨天的
    assert d.decide("2026-12-29", "2026-12-29", "2026-12-28")[0] is True
    assert d.decide("2026-12-29", "2026-12-29", "2026-12-29")[0] is False      # 当天第二轮
    assert d.decide("2026-12-29", "2026-12-29", None)[0] is True


def test_last_session_handles_midnight_weekend_and_half_day():
    t = lambda x: pd.Timestamp(x, tz="America/New_York").tz_convert("UTC")  # noqa: E731
    assert d.last_session(t("2026-12-29 15:59")) == "2026-12-28"
    assert d.last_session(t("2026-12-29 18:27")) == "2026-12-29"
    assert d.last_session(t("2026-12-30 00:10")) == "2026-12-29"
    assert d.last_session(t("2026-12-24 13:30")) == "2026-12-24"
    assert d.last_session(t("2026-12-27 12:00")) == "2026-12-24"


def test_workflows_gate_every_daily_message():
    yaml = pytest.importorskip("yaml")
    w = yaml.safe_load((ROOT / ".github/workflows/daily-volume.yml").read_text(encoding="utf-8"))
    steps = w["jobs"]["monitor"]["steps"]
    for s in steps:
        hook = (s.get("env") or {}).get("DISCORD_WEBHOOK_URL")
        if hook and "出错提醒" not in s["name"]:
            assert "steps.once.outputs.send == 'true'" in hook + str(s.get("if")), s["name"]
    yaml.safe_load((ROOT / ".github/workflows/kline-patterns.yml").read_text(encoding="utf-8"))


def test_urgent_now_rest_hourly():
    ev = {"TSLA": {"事": ["突破 430.00（关注价位 430）"], "价": 431.0, "涨跌": .01},
          "AMD": {"事": ["跌破 100.00（50日线）"], "价": 99.0, "涨跌": -.01},
          "MU": {"事": ["10 分钟急跌 -1.5%"], "价": 90.0, "涨跌": -.02},
          "MP": {"事": ["当日涨幅超过 3%"], "价": 50.0, "涨跌": .03}}
    now, rest = pw.split_urgent(ev)
    assert set(now) == {"TSLA", "MU", "MP"} and set(rest) == {"AMD"}
    later, t = {}, pd.Timestamp("2026-12-30 10:00", tz=pw.NY)
    for i in range(5):
        pw.add_later(later, {"AMD": {"事": [f"事件{i}"], "价": 99.0, "涨跌": -.01}}, t)
    msg = pw.digest(later, t)
    assert "每小时小结" in msg and "事件4" in msg and "事件0" not in msg and "另有 2 条" in msg
