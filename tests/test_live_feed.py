import subprocess

import pandas as pd

from scripts import live_feed as lf

NOW = pd.Timestamp("2026-12-23 11:32", tz="America/New_York")
REF = {"NVDA": {"昨收": 100.0, "20日线": 90.0, "50日线": 110.0, "200日线": None}}


def snap(day="2026-12-23", px=103.0):
    return {"latestTrade": {"p": px, "t": f"{day}T16:31:59Z"}, "dailyBar": {"t": f"{day}T05:00:00Z", "v": 900, "h": 104, "l": 99}}


def test_table_values_and_missing_history():
    usual = {"NVDA": pd.Series({"09:30": 200.0, "11:20": 100.0, "11:25": 0.0, "11:30": 5000.0})}
    r = lf.table({"NVDA": snap(), "BAD": None, "NOREF": snap()}, REF, usual, NOW).set_index("代码")
    assert list(r.index) == ["NVDA"]
    x = r.loc["NVDA"]
    assert x["涨跌%"] == 3.0 and x["量是平时几倍"] == 3.0            # 没走完的时段不算进平时量
    assert x["离20日线%"] == 14.4 and x["离50日线%"] == -6.4 and pd.isna(x["离200日线%"])
    assert x["最后成交"] == "12-23 11:31:59" and x["更新时间"] == "2026-12-23 11:32:00"


def test_yesterdays_bar_is_not_shown_as_today():
    x = lf.table({"NVDA": snap(day="2026-12-22")}, REF, {}, NOW).iloc[0]
    assert pd.isna(x["成交量"]) and pd.isna(x["今日高"]) and x["最后成交"].startswith("12-22")


def test_free_plan_and_holiday_do_nothing(monkeypatch, tmp_path):
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
    monkeypatch.setattr(lf.alpaca_plan, "detect", lambda: "free")
    assert lf.main(["--dir", str(tmp_path)]) == 0
    monkeypatch.setattr(lf.alpaca_plan, "detect", lambda: "plus")
    monkeypatch.setattr(lf.pw, "session", lambda n: None)
    assert lf.main(["--dir", str(tmp_path)]) == 0 and not list(tmp_path.iterdir())


def test_one_failed_source_keeps_the_other(monkeypatch, tmp_path, capsys):
    now = pd.Timestamp.now(tz=lf.ad.NY)
    monkeypatch.setenv("APCA_REALTIME", "")
    monkeypatch.setattr(lf.alpaca_plan, "detect", lambda: "plus")
    monkeypatch.setattr(lf.pw, "session", lambda n: (now - pd.Timedelta(hours=1), now + pd.Timedelta(hours=2)))
    monkeypatch.setattr(lf, "base", lambda s, d: REF)
    monkeypatch.setattr(lf.pw, "usual_volume", lambda *a: {})
    monkeypatch.setattr(lf.ad, "_get", lambda u, p: {"NVDA": snap()})
    monkeypatch.setattr(lf, "orders", lambda n: (_ for _ in ()).throw(RuntimeError("secret 123.45")))
    monkeypatch.setattr(lf, "save", lambda f: True)
    assert lf.main(["--dir", str(tmp_path)]) == 0
    assert (tmp_path / "live/latest.csv").is_file() and not (tmp_path / "live/big_orders.md").exists()
    out = capsys.readouterr().out
    assert "RuntimeError" in out and "123.45" not in out and "103" not in out          # 日志公开：不出现行情


def test_save_pushes_and_skips_when_nothing_changed(tmp_path):
    def git(*a, d=None):
        subprocess.run(["git", *(["-C", str(d)] if d else []), *a], check=True, capture_output=True)

    git("init", "--bare", "-b", "main", str(tmp_path / "r.git"))
    w = tmp_path / "w"
    git("clone", str(tmp_path / "r.git"), str(w))
    for k, v in (("user.name", "t"), ("user.email", "t@t")):
        git("config", k, v, d=w)
    git("commit", "--allow-empty", "-m", "init", d=w)
    git("push", "-u", "origin", "HEAD:main", d=w)
    (w / "live").mkdir()
    (w / "live/latest.csv").write_text("a")
    assert lf.save(w) and lf.save(w)
    n = subprocess.run(["git", "-C", str(tmp_path / "r.git"), "rev-list", "--count", "main"], capture_output=True, text=True).stdout
    assert n.strip() == "2"


def test_after_close_only_answers_queries_until_the_late_session_ends(monkeypatch, tmp_path):
    now = pd.Timestamp.now(tz=lf.ad.NY)
    monkeypatch.setenv("APCA_REALTIME", "")
    monkeypatch.setattr(lf.alpaca_plan, "detect", lambda: "plus")
    monkeypatch.setattr(lf, "base", lambda *a: (_ for _ in ()).throw(AssertionError("收盘后不该再取行情表")))
    waits, relays = [], []
    monkeypatch.setattr(lf.ai_query.Desk, "wait", lambda self, s, every=20: waits.append(s))
    monkeypatch.setattr(lf.pw, "relay", relays.append)
    monkeypatch.setattr(lf.pw, "session", lambda n: (now - pd.Timedelta(hours=8), now - pd.Timedelta(hours=2)))
    assert lf.main(["--dir", str(tmp_path), "--minutes", "335"]) == 0
    assert 7190 < waits[0] <= 7200 and relays == [True] and not (tmp_path / "live/latest.csv").exists()
    monkeypatch.setattr(lf.pw, "session", lambda n: (now - pd.Timedelta(hours=11), now - pd.Timedelta(hours=5)))
    assert lf.main(["--dir", str(tmp_path)]) == 0 and len(waits) == 1 and relays[-1] is False
