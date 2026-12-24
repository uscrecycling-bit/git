import subprocess
from pathlib import Path

import pandas as pd
import pytest

from scripts import live_feed as lf

aq = lf.ai_query


A = "chatgpt-20261224-093512-NVDA"


@pytest.mark.parametrize("rid,want", [(A, "NVDA"), ("muse-20261223-1551-NVDA", "NVDA"), ("grok-20261224-093512-a1-BRK.B", "BRK.B"), ("gpt-20261224-FLOW_TODAY", "FLOW_TODAY"),
                                      ("NVDA", None), ("chatgpt-NVDA", None), ("x-20261224-../../etc", None), ("gpt-20261224-NVDA;rm", None), ("gpt-20261224-TOOLONG", None), ("", None)])
def test_only_well_formed_request_ids(rid, want):
    assert aq.target(rid) == want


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


def test_same_stock_many_requests_each_get_their_own_fresh_answer(tmp_path, monkeypatch, capsys):
    git, bot, ai = repo(tmp_path)
    calls = []

    def fetch(n, now):
        calls.append(n)
        return f"第 {len(calls)} 次取数 139.64\n", pd.DataFrame({"收": [139.64]}), now - pd.Timedelta(seconds=7)
    monkeypatch.setattr(aq, "answer", fetch)
    desk = aq.Desk(bot, lf.save)
    ids = [A, "muse-20261224-093512-NVDA", "grok-20261224-093512-NVDA"]
    ask(git, ai, *ids)                                       # 三个 AI 同一秒查同一只
    assert desk.round() == 3 and calls == ["NVDA"] * 3       # 每个请求都重新取数，不共用
    ask(git, ai, "chatgpt-20261224-094000-NVDA")             # 同一只再查一次，不会撞名
    assert desk.round() == 1 and desk.round() == 0 and len(calls) == 4
    git("pull", "-q", "--rebase", d=ai)
    got = {i: (ai / aq.ANSWER / f"{i}.md").read_text() for i in [*ids, "chatgpt-20261224-094000-NVDA"]}
    for i, text in got.items():
        assert f"请求编号：{i}\n" in text and "状态：完成" in text and (ai / aq.ANSWER / f"{i}_kline.csv").is_file()
        t = {k: pd.Timestamp(text.split(k + "：")[1][:19]) for k in ("请求时间", "开始向 Alpaca 取数", "数据时间", "完成时间")}
        assert t["请求时间"] <= t["开始向 Alpaca 取数"] <= t["完成时间"] and "数据延迟：7 秒" in text and "总用时：" in text
    assert "第 4 次" in got["chatgpt-20261224-094000-NVDA"] and not (ai / "query/ask").exists()
    out = capsys.readouterr().out
    assert "139" not in out and "NVDA" not in out


def test_request_waiting_before_the_shift_keeps_its_own_time(tmp_path, monkeypatch):
    git, bot, ai = repo(tmp_path)
    ask(git, ai, A)
    git("commit", "--allow-empty", "-m", "后来的提交", d=ai)
    git("push", "-q", d=ai)
    want = subprocess.run(["git", "-C", str(ai), "log", "-1", "--format=%cI", "HEAD~1"], capture_output=True, text=True).stdout.strip()
    late = tmp_path / "late"
    git("clone", "--depth", "1", f"file://{tmp_path / 'r.git'}", str(late))
    assert aq.asked_at(late, late / aq.ASK / f"{A}.txt") == pd.Timestamp(want)


def test_used_or_missing_id_never_returns_old_numbers(tmp_path, monkeypatch):
    git, bot, ai = repo(tmp_path)
    monkeypatch.setattr(aq, "answer", lambda n, now: ("旧数字 111.11", pd.DataFrame(), now))
    desk = aq.Desk(bot, lf.save)
    (bot / aq.ANSWER / "NVDA.md").write_text("旧数字 111.11")
    ask(git, ai, "NVDA")
    assert desk.round() == 1
    text = (bot / aq.ANSWER / "NVDA.md").read_text()
    assert "111.11" not in text and "状态：失败" in text and (bot / aq.ANSWER / "ERROR.md").is_file()
    ask(git, ai, A)
    desk.round()
    before = (bot / aq.ANSWER / f"{A}.md").read_text()
    ask(git, ai, A)
    assert desk.round() == 1 and "已经用过" in (bot / aq.ANSWER / "ERROR.md").read_text()
    assert (bot / aq.ANSWER / f"{A}.md").read_text() == before


def test_accepted_is_pushed_before_fetching(tmp_path, monkeypatch):
    git, bot, ai = repo(tmp_path)
    seen = []

    def fetch(n, now):
        git("pull", "-q", "--rebase", d=ai)
        seen.append((ai / aq.ANSWER / f"{A}.md").read_text())
        return "x", pd.DataFrame({"收": [1]}), now
    monkeypatch.setattr(aq, "answer", fetch)
    desk = aq.Desk(bot, lf.save)
    ask(git, ai, A)
    desk.round()
    assert "状态：处理中" in seen[0] and "完成时间" not in seen[0]


def test_limits_failure_and_cleanup(tmp_path, monkeypatch, capsys):
    git, bot, ai = repo(tmp_path)

    def boom(n, now):
        raise RuntimeError("secret 55.5")
    monkeypatch.setattr(aq, "answer", boom)
    monkeypatch.setattr(aq, "PER_HOUR", 4)
    desk = aq.Desk(bot, lf.save)
    ids = [f"gpt-20261224-{i}-NVDA" for i in "ABCDE"]
    ask(git, ai, *ids)
    assert [desk.round(), desk.round(), desk.round()] == [3, 1, 0]
    text = (bot / aq.ANSWER / f"{ids[0]}.md").read_text()
    assert "状态：失败" in text and "55.5" not in text + capsys.readouterr().out
    (bot / aq.ANSWER / "TSLA.md").write_text("没有编号的旧结果")
    desk.clean(pd.Timestamp.now(tz=aq.ad.NY))
    assert not (bot / aq.ANSWER / "TSLA.md").exists() and (bot / aq.ANSWER / f"{ids[0]}.md").exists()
    desk.clean(pd.Timestamp.now(tz=aq.ad.NY) + pd.Timedelta(days=4))
    assert not list((bot / aq.ANSWER).glob("*.md"))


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
    text, k, at = aq.stock("NVDA", now)
    assert at is None and "最新成交价 103.00（含盘前盘后），比昨收 100.00 +3.00%" in text and "20日线 100.00" in text and "200日线" not in text
    assert "主动净额 −200万" in text and text.count("没读到") == 2 and set(k["周期"]) == {"日线", "5分钟"}


def test_options_block_uses_fields_that_exist(monkeypatch):
    import alpaca_live_monitor as am
    from quant_lab import live_monitor as lm
    from quant_lab import option_flow as of
    now = pd.Timestamp("2026-12-23 12:00", tz="America/New_York")
    day = [[f"2026-12-{d:02d} 00:00:00-05:00", 1, 1, 1, 100.0, 10] for d in range(1, 24)]
    monkeypatch.setattr(am, "stock_bars", lambda s, n: {"daily": day, "m5": []})
    monkeypatch.setattr("quant_lab.sip_sessions.session_schedule", lambda *a: {"d": [now.normalize() + pd.Timedelta(hours=h) for h in (9.5, 16)]})
    monkeypatch.setattr("quant_lab.live_flow.one", lambda *a, **k: {"net": 1.0, "share": .01, "big": 1e6, "last_hour": 0.0})
    monkeypatch.setattr(aq, "day_trades", lambda *a: None)
    monkeypatch.setattr("quant_lab.live_monitor.dark_row", lambda *a: (_ for _ in ()).throw(RuntimeError("x")))
    monkeypatch.setattr("quant_lab.alpaca_data._get", lambda *a, **k: {})
    c = "NVDA270115C00140000"
    t = {"symbol": c, "premium": 2e6, "size": 4000, "multi": False, "side": "unk", "right": "C", "strike": 140.0, "expiration": "2027-01-15", "time": "10:00", "clock": "10:00:00"}
    real = {**of.summarize("NVDA", "2026-12-23", {c: {"volume": 1, "premium": 2e6}}, [t]), "board": lm.option_board("NVDA", [t]), "top_single": [t], "top_multi": [], "delayed": False}
    monkeypatch.setattr("quant_lab.live_monitor.option_row", lambda *a, **k: real)
    text, _, _ = aq.stock("NVDA", now)
    assert "1 笔，共 200万：单腿看涨 200万、单腿看跌 0、组合 0" in text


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
