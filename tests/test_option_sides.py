import pandas as pd
import io
import json
import zipfile

import pytest

from quant_lab import option_sides as sd


def test_direction():
    q = [18.4, 18.6, 1000]
    assert sd.direction("P", 18.6, 1000, q) == "bear" and sd.direction("P", 18.4, 1000, q) == "bull"
    assert sd.direction("C", 18.6, 1000, q) == "bull" and sd.direction("C", 18.4, 1000, q) == "bear"
    assert sd.direction("C", 18.5, 1000, q) == "mid"
    assert sd.direction("C", 18.6, 1000, None) == sd.direction("C", 18.6, 1000, [0, 18.6, 1000]) == "unk"
    assert sd.direction("C", 19.0, 1000, q) == "unk"  # 报价已经变了
    assert sd.direction("C", 18.6, 1000, [18.4, 18.6, 1000 + sd.MAX_AFTER_NS + 1]) == "unk"
    assert sd.direction("C", 18.6, 1000, [18.4, 18.6, 1001]) == "unk"  # 成交后报价不当实时方向
    assert sd.direction("C", 18.6, 10**12, q) == "unk"  # 过期的成交前报价硬门控
    assert sd.direction("C", 18.6, 1000, q, quote_received_at=2000, trade_received_at=1500) == "unk"


def test_seal_and_load(monkeypatch):
    import requests
    monkeypatch.setenv("APCA_API_SECRET_KEY", "s")
    monkeypatch.setenv("GITHUB_TOKEN", "t")
    monkeypatch.setenv("GITHUB_REPOSITORY", "a/b")
    k = sd.key("QQQ270319P00650000", 5, 18.60, 30000.0)
    blob = sd.seal({"quotes": {k: [1, 2, 3]}, "spans": [["09:30:00", "10:00:00"]]})
    assert b"QQQ" not in blob
    z = io.BytesIO()
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("sides.enc", blob)

    class R:
        def __init__(self, body=None, content=b""):
            self.body, self.content = body, content

        def raise_for_status(self):
            pass

        def json(self):
            return self.body

    def get(url, params=None, **kw):
        if url == "zip":
            return R(content=z.getvalue())
        mine = params["name"].endswith("1012")
        return R({"artifacts": [{"expired": False, "archive_download_url": "zip", "workflow_run": {"head_branch": b}} for b in ("main", "x")] if mine else []})
    monkeypatch.setattr(requests, "get", get)
    got = sd.load("2026-12-24")
    assert got["quotes"] == {k: [1, 2, 3]} and len(got["spans"]) == 1
    monkeypatch.delenv("GITHUB_TOKEN")
    assert sd.load("2026-12-24")["quotes"] == {}


def test_recorder_key_matches_rest_trade(monkeypatch, tmp_path):
    msgpack = pytest.importorskip("msgpack")
    from scripts import option_side_recorder as rec
    monkeypatch.setenv("APCA_API_SECRET_KEY", "s")
    monkeypatch.setenv("APCA_API_KEY_ID", "k")

    class S:
        def get(self, *a, **k):
            return self

        def raise_for_status(self):
            pass

        def json(self):
            return {"quotes": {"QQQ270319P00650000": {"bp": 18.4, "ap": 18.6, "t": "2026-12-23T14:42:40.078433900Z"}}}
    monkeypatch.setattr(rec.lm, "session", lambda: S())
    ns = sd.trade_ns("2026-12-23T14:42:40.078433953Z")
    row = {"T": "t", "S": "QQQ270319P00650000", "p": 18.6, "s": 30000, "t": msgpack.Timestamp.from_unix_nano(ns)}
    r = rec.Recorder(tmp_path / "sides.enc")
    r.handle(msgpack.unpackb(msgpack.packb([row, {**row, "s": 1}, {**row, "S": "ZZZ270319P00650000"}, {"T": "q"}])))
    r.pool.shutdown(wait=True)
    r.save()
    got = sd.unseal((tmp_path / "sides.enc").read_bytes())
    q = got["quotes"][sd.key("QQQ270319P00650000", ns, 18.6, 30000)]
    assert len(got["quotes"]) == 1 and sd.direction("P", 18.6, ns, q) == "bear" and json.dumps(got)


def test_recorder_resumes_after_restart(monkeypatch, tmp_path):
    from scripts import option_side_recorder as rec
    monkeypatch.setenv("APCA_API_SECRET_KEY", "s")
    a = rec.Recorder(tmp_path / "sides.enc")
    a.quotes["x"], a.spans = [1, 2, 3], [["09:30:00", "10:00:00"]]
    a.save()
    b = rec.Recorder(tmp_path / "sides.enc")
    assert b.quotes == {"x": [1, 2, 3]} and b.spans == [["09:30:00", "10:00:00"]]


def test_handoff_early_when_morning_shift_died(monkeypatch):
    import requests

    from scripts import option_side_recorder as rec
    for k in ("GITHUB_REPOSITORY", "GITHUB_RUN_ID", "GITHUB_TOKEN"):
        monkeypatch.setenv(k, "x")
    state = {"status": "completed"}
    monkeypatch.setattr(requests, "get", lambda *a, **k: type("R", (), {"json": lambda self: {"jobs": [{"name": "am", **state}]}})())
    now = pd.Timestamp.now(tz=rec.ad.NY)
    assert rec.handoff(now + pd.Timedelta(hours=1)) is True
    assert rec.handoff(now - pd.Timedelta(seconds=1)) is False


def test_prior_quote_used_only_when_after_quote_moved(monkeypatch, tmp_path):
    from scripts import option_side_recorder as rec
    monkeypatch.setenv("APCA_API_SECRET_KEY", "s")
    monkeypatch.setenv("APCA_API_KEY_ID", "k")
    ns = sd.trade_ns("2026-12-24T14:42:40Z")
    late = {"t": "2026-12-24T14:42:40.5Z"}

    class S:
        def get(self, *a, **k):
            return self

        def raise_for_status(self):
            pass

        def json(self):
            return {"quotes": {"C": {"bp": 2.0, "ap": 2.2, **late}}}
    monkeypatch.setattr(rec.lm, "session", lambda: S())
    r = rec.Recorder(tmp_path / "s.enc")
    s = 1_000_000_000
    r.seen["C"].append(([1.0, 1.2, ns - 400_000_000], ns - s))
    r.seen["C"].append(([1.5, 1.7, ns + 1], ns + s))
    r.quote("C", ns, 1.2, 10000)
    assert r.quotes[sd.key("C", ns, 1.2, 10000)][:2] == [1.0, 1.2] and r.how["成交前"] == 1
    late["t"] = "2026-12-24T14:42:39Z"
    r.quote("C", ns, 1.2, 20000)
    assert r.quotes[sd.key("C", ns, 1.2, 20000)][:2] == [2.0, 2.2] and r.how["成交时"] == 1
    r.seen["D"].append(([1.0, 1.2, ns - 5 * s], ns - 3 * s))  # quote_ts 早于成交，但超过 1.5 秒
    assert r.before("D", ns) == [1.0, 1.2, ns - 5 * s]
    assert sd.causal_quote_reason(ns, r.before("D", ns)) == "STALE_QUOTE"


def test_offline_warns_once_then_recovers(monkeypatch, tmp_path):
    from scripts import option_side_recorder as rec
    sent, clock = [], [1000.0]
    monkeypatch.setattr(rec, "notify", sent.append)
    monkeypatch.setattr(rec.time, "time", lambda: clock[0])
    r = rec.Recorder(tmp_path / "s.enc")
    r.started = True
    r.offline()
    assert not sent
    clock[0] += 61
    r.offline()
    r.offline()
    r.online()
    assert len(sent) == 2 and "断线" in sent[0] and "恢复" in sent[1]


def test_sweep_fills_trades_missed_while_offline(tmp_path, monkeypatch):
    from scripts import option_side_recorder as rec
    import time as clock

    r = rec.Recorder(tmp_path / "s.enc")
    sym, ns = "NVDA270115C00200000", clock.time_ns() - 40_000_000_000
    r.top = [sym]
    r.seen[sym].append(([9.0, 10.0, ns - 5], ns - 500_000_000))
    r.seen[sym].append(([12.0, 13.0, ns + 5], ns + 500_000_000))
    t = {"symbol": sym, "time": pd.Timestamp(ns, tz="UTC").isoformat(), "price": 10.0, "size": 300}
    fresh = {**t, "time": pd.Timestamp(clock.time_ns(), tz="UTC").isoformat()}
    monkeypatch.setattr(rec.of, "big_trades", lambda *a: [t, fresh])
    r.sweep()
    r.sweep()
    assert list(r.quotes.values()) == [[9.0, 10.0, ns - 5]] and r.how["补回"] == 1  # 只用成交之前的报价；刚成交的留到下一轮


def test_smaller_trade_uses_polled_quote_without_request(tmp_path, monkeypatch):
    from scripts import option_side_recorder as rec
    r = rec.Recorder(tmp_path / "s.enc")
    monkeypatch.setattr(rec.lm, "session", lambda: (_ for _ in ()).throw(AssertionError("不该请求")))
    r.seen["NVDA270115C00200000"].append(([9.0, 10.0, 5], 6))
    r.quote("NVDA270115C00200000", 10, 10.0, 300)
    assert r.how["成交前"] == 1


def test_whole_market_one_million_is_recorded(tmp_path, monkeypatch):
    from scripts import option_side_recorder as rec
    monkeypatch.setenv("APCA_API_SECRET_KEY", "s")
    r = rec.Recorder(tmp_path / "s.enc")
    asked = []
    monkeypatch.setattr(r.pool, "submit", lambda fn, sym, *a: asked.append(sym))
    t = type("T", (), {"to_unix_nano": lambda self: 10**9})()
    r.handle([{"T": "t", "S": s, "p": 10.0, "s": n, "t": t} for s, n in (
        ("JPM270115C00300000", 1000),  # 个股 $1M
        ("INTX270115C00300000", 250),  # 个股 $250k，名单外也录
        ("INTX270115C00310000", 249),  # 个股 $249k，不录
        ("NVDA270115C00200000", 200),  # 名单内 $200k
    )])
    assert asked == ["JPM270115C00300000", "INTX270115C00300000", "NVDA270115C00200000"]
    assert r.market == {"JPM270115C00300000", "INTX270115C00300000"} and "JPM270115C00300000" in r.watched()
    r.save()
    assert rec.Recorder(tmp_path / "s.enc").market == r.market  # 重启后接着录


def test_gate_stays_open_until_spx_stops(monkeypatch, capsys):
    from scripts import option_side_recorder as rec
    now = pd.Timestamp.now(tz=rec.ad.NY)
    monkeypatch.setattr(rec.sys, "argv", ["x", "--gate"])
    for ago, word in ((59, "true"), (61, "false")):
        monkeypatch.setattr(rec.ss, "session_schedule", lambda *a, ago=ago: {1: (now, now - pd.Timedelta(minutes=ago))})
        rec.main()
        assert f"open={word}" in capsys.readouterr().out


def test_snapshot_times_match_the_workflow():
    import re
    from pathlib import Path
    text = (Path(sd.__file__).parents[1] / ".github/workflows/option-sides.yml").read_text(encoding="utf-8")
    assert tuple(x.replace(":", "") for x in re.findall(r'at: "(\d\d:\d\d)"', text)) == sd.SNAPS
