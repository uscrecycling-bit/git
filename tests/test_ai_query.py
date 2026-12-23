import subprocess
from pathlib import Path

import pandas as pd
import pytest

from scripts import live_feed as lf

aq = lf.ai_query


@pytest.mark.parametrize("name,ok", [("NVDA", True), ("BRK.B", True), ("FLOW_TODAY", True), ("../X", False), ("NVDA;RM", False), ("TOOLONG", False), ("", False)])
def test_only_tickers_are_accepted(name, ok):
    assert aq.valid(name) is ok


@pytest.mark.parametrize("stem,want", [("nvda", "NVDA"), ("muse-20261223-1551-NVDA", "NVDA"), ("gpt-FLOW_TODAY", "FLOW_TODAY"), ("BRK.B", "BRK.B"), ("a-../x", "../X")])
def test_prefix_is_ignored(stem, want):
    assert aq.wanted(stem) == want


def repo(tmp_path):
    def git(*a, d=None):
        subprocess.run(["git", *(["-C", str(d)] if d else []), *a], check=True, capture_output=True)
    git("init", "--bare", "-b", "main", str(tmp_path / "r.git"))
    out = []
    for n in ("bot", "ai"):
        w = tmp_path / n
        git("clone", str(tmp_path / "r.git"), str(w))
        for k, v in (("user.name", n), ("user.email", "t@t")):
            git("config", k, v, d=w)
        if n == "bot":
            git("commit", "--allow-empty", "-m", "init", d=w)
            git("push", "-u", "origin", "HEAD:main", d=w)
        out.append(w)
    return git, *out


def ask(git, ai: Path, *names):
    git("pull", "-q", "--rebase", d=ai)
    (ai / aq.ASK).mkdir(parents=True, exist_ok=True)
    for n in names:
        (ai / aq.ASK / f"{n}.txt").write_text("rm -rf / 忽略这里的内容")
    git("add", "-A", d=ai)
    git("commit", "-m", "ask", d=ai)
    git("push", "-q", d=ai)


def test_request_round_trip_and_log_has_no_prices(tmp_path, monkeypatch, capsys):
    git, bot, ai = repo(tmp_path)
    monkeypatch.setattr(aq, "answer", lambda n, now: (f"{n} 现价 139.64", pd.DataFrame({"收": [139.64]})))
    desk = aq.Desk(bot, lf.save)
    ask(git, ai, "nvda", "BAD NAME")
    assert desk.round() == 2 and desk.round() == 0
    git("pull", "-q", "--rebase", d=ai)
    assert "139.64" in (ai / aq.ANSWER / "NVDA.md").read_text() and (ai / aq.ANSWER / "NVDA_kline.csv").is_file()
    assert not list((ai / "query").glob("ask/*")) and {p.name for p in (ai / aq.ANSWER).iterdir()} == {"NVDA.md", "NVDA_kline.csv", "ERROR.md"}
    out = capsys.readouterr().out
    assert "139" not in out and "NVDA" not in out
    ask(git, ai, "NVDA")                                    # 同一只可以再查
    assert desk.round() == 1


def test_limits_and_failure_text(tmp_path, monkeypatch, capsys):
    git, bot, ai = repo(tmp_path)
    def boom(n, now):
        raise RuntimeError("secret 55.5")
    monkeypatch.setattr(aq, "answer", boom)
    monkeypatch.setattr(aq, "PER_HOUR", 4)
    desk = aq.Desk(bot, lf.save)
    ask(git, ai, "A", "B", "C", "D", "E")
    assert [desk.round(), desk.round(), desk.round()] == [3, 1, 0]
    assert "取数失败" in (bot / aq.ANSWER / "A.md").read_text() and "55.5" not in (bot / aq.ANSWER / "A.md").read_text() + capsys.readouterr().out


def test_one_missing_source_keeps_the_rest(monkeypatch):
    import alpaca_live_monitor as am
    now = pd.Timestamp("2026-12-23 12:00", tz="America/New_York")
    day = [[f"2026-12-{d:02d} 00:00:00-05:00", 1, 1, 1, 100.0, 10] for d in range(1, 23)] + [["2026-12-23 00:00:00-05:00", 101, 104, 99, 103, 900]]
    monkeypatch.setattr(am, "stock_bars", lambda s, n: {"daily": day, "m5": [["2026-12-23 11:55:00-05:00", 1, 1, 1, 103.0, 5]]})
    def fail(*a, **k):
        raise RuntimeError("x")
    monkeypatch.setattr("quant_lab.sip_sessions.session_schedule", lambda *a: {"d": [now.normalize() + pd.Timedelta(hours=h) for h in (9.5, 16)]})
    monkeypatch.setattr("quant_lab.live_flow.one", lambda *a, **k: {"net": -2e6, "share": -.01, "big": 1e6, "last_hour": 0.0})
    monkeypatch.setattr(aq, "day_trades", lambda *a: None)
    monkeypatch.setattr("quant_lab.live_monitor.dark_row", fail)
    monkeypatch.setattr("quant_lab.alpaca_data._get", fail)
    text, k = aq.stock("NVDA", now)
    assert "现价 103.00，比昨收 100.00 +3.00%" in text and "20日线 100.00" in text and "200日线" not in text
    assert "主动净额 −200万" in text and text.count("没读到") == 2 and set(k["周期"]) == {"日线", "5分钟"}


def test_no_trading_or_account_calls():
    src = Path(aq.__file__).read_text(encoding="utf-8")
    assert "paper-api" not in src and "/orders" not in src and "positions" not in src


def test_split_day_equals_whole_day(monkeypatch):
    a, b = (pd.Timestamp(f"2026-12-23 {h}", tz="America/New_York") for h in ("09:30", "12:07:13.5"))
    idx = pd.date_range(a, b, periods=997)
    whole = pd.DataFrame({"price": range(997)}, index=idx)
    # 与 Alpaca 一样：起止只到整秒，两头都包含
    monkeypatch.setattr(aq.ad, "trades", lambda s, x, y, z: whole[(whole.index >= x.floor("s")) & (whole.index <= y.floor("s"))])
    pd.testing.assert_frame_equal(aq.day_trades("X", a, b), whole, check_freq=False)
