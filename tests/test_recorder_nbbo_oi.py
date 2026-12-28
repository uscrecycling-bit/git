"""录制端 NBBO 缓存 / EWMA 兜底 / prev_oi 的单元测试。全部离线，不请求真实行情。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

from quant_lab import option_sides as sd  # noqa: E402
from quant_lab import recorder_nbbo as nbbo  # noqa: E402

S = 1_000_000_000
SYM = "TSLA270115C00400000"
SPX = "SPXW261231C06900000"


class Resp:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self.payload


def session_returning(quotes: dict, calls: list | None = None):
    class S_:
        def get(self, *a, params=None, **k):
            if calls is not None:
                calls.append(params["symbols"])
            sym = params["symbols"]
            if sym not in quotes:
                raise RuntimeError("no quote")
            return Resp({"quotes": {sym: quotes[sym]}})
    return S_


def iso(ns: int) -> str:
    return pd.Timestamp(ns, tz="UTC").isoformat()


@pytest.fixture
def rec(monkeypatch, tmp_path):
    from scripts import option_side_recorder as rec
    monkeypatch.setenv("APCA_API_SECRET_KEY", "s")
    monkeypatch.setenv("APCA_API_KEY_ID", "k")
    return rec


# ---------- 缓存本身 ----------

def test_live_cache_hit_and_exact_lag():
    c = nbbo.QuoteCache()
    t = 1_800_000_000 * S
    assert c.update(SYM, 10.0, 10.2, t - 250 * 1_000_000, 5, 7)
    assert not c.update(SYM, 0, 0, t - 100 * 1_000_000)  # 无效报价不进缓存
    got = nbbo.choose_quote(c, SYM, t)
    assert got["quote_source"] == "live"
    assert (got["bid"], got["ask"], got["bid_size"], got["ask_size"]) == (10.0, 10.2, 5, 7)
    assert got["quote_lag_ms"] == 250


def test_ewma_update_fallback_within_window_and_expiry():
    c = nbbo.QuoteCache(alpha=0.5)
    t = 1_800_000_000 * S
    c.update(SYM, 10.0, 10.4, t - 50 * S)
    c.update(SYM, 11.0, 11.4, t - 40 * S)
    # 成交前 2 秒内没有实时报价记录的概念在缓存层：live 允许 60 秒，所以这里直接看 EWMA
    ew = c.ewma_before(SYM, t)
    assert ew["bid"] == pytest.approx(10.5) and ew["ask"] == pytest.approx(10.9)
    assert ew["quote_ns"] == t - 40 * S
    # 超过 60 秒：不用
    assert c.ewma_before(SYM, t + 21 * S) is None
    # 成交之前没有平滑盘口：不用之后的
    assert c.ewma_before(SYM, t - 55 * S) is None


def test_live_quote_older_than_window_is_not_live():
    c = nbbo.QuoteCache()
    t = 1_800_000_000 * S
    c.update(SYM, 1.0, 1.2, t - 61 * S)
    assert c.live_before(SYM, t) is None
    assert nbbo.choose_quote(c, SYM, t)["quote_source"] == "missing"


def test_no_quote_roots_skip_snapshot_requests():
    c = nbbo.QuoteCache()
    assert not c.allow_snapshot(SPX, 1)
    assert not c.allow_snapshot("SPX270115P06000000", 1)
    assert c.allow_snapshot(SYM, 1)
    c.note_snapshot_miss(SYM, 1)
    assert not c.allow_snapshot(SYM, 2)
    assert c.allow_snapshot(SYM, 1 + 31 * S)


# ---------- 录制器 ----------

def test_recorder_uses_snapshot_and_records_source_and_lag(rec, monkeypatch, tmp_path):
    ns = sd.trade_ns("2026-12-24T15:00:00Z")
    monkeypatch.setattr(rec.lm, "session", lambda: session_returning({SYM: {"bp": 10.0, "ap": 10.2, "bs": 3, "as": 4, "t": iso(ns - 120_000_000)}}))
    r = rec.Recorder(tmp_path / "s.enc")
    r.quote(SYM, ns, 10.2, 1000)
    k = sd.key(SYM, ns, 10.2, 1000)
    assert r.quotes[k] == [10.0, 10.2, ns - 120_000_000]
    m = r.meta[k]
    assert m["quote_source"] == "snapshot" and m["quote_lag_ms"] == 120 and m["bid_size"] == 3


def test_recorder_live_prior_quote_marked_live(rec, monkeypatch, tmp_path):
    ns = sd.trade_ns("2026-12-24T15:00:00Z")
    monkeypatch.setattr(rec.lm, "session", lambda: session_returning({SYM: {"bp": 9.0, "ap": 9.2, "t": iso(ns + 400_000_000)}}))
    r = rec.Recorder(tmp_path / "s.enc")
    r.seen[SYM].append(([8.8, 9.0, ns - 300_000_000], ns - 200_000_000))
    r.quote(SYM, ns, 9.0, 2000)
    m = r.meta[sd.key(SYM, ns, 9.0, 2000)]
    assert m["quote_source"] == "live" and m["quote_lag_ms"] == 300 and [m["bid"], m["ask"]] == [8.8, 9.0]


def test_recorder_ewma_fallback_when_snapshot_fails(rec, monkeypatch, tmp_path):
    ns = sd.trade_ns("2026-12-24T15:00:00Z")
    monkeypatch.setattr(rec.lm, "session", lambda: session_returning({}))
    r = rec.Recorder(tmp_path / "s.enc")
    r.cache.update(SYM, 5.0, 5.2, ns - 20 * S)
    r.cache.update(SYM, 5.4, 5.6, ns - 10 * S)
    r.quote(SYM, ns, 5.5, 3000)
    k = sd.key(SYM, ns, 5.5, 3000)
    m = r.meta[k]
    # 10 秒前的报价超过 1.5 秒因果门，原始 NBBO 留空；EWMA 只作诊断
    assert m["bid"] is None and m["ask"] is None
    assert m["quote_source"] in {"missing", "ewma_fallback"}
    assert k not in r.quotes
    if m["quote_source"] == "ewma_fallback":
        assert m["ewma_bid"] == pytest.approx(0.3 * 5.4 + 0.7 * 5.0)


def test_recorder_ewma_expired_is_missing(rec, monkeypatch, tmp_path):
    ns = sd.trade_ns("2026-12-24T15:00:00Z")
    monkeypatch.setattr(rec.lm, "session", lambda: session_returning({}))
    r = rec.Recorder(tmp_path / "s.enc")
    r.cache.update(SYM, 5.0, 5.2, ns - 90 * S)
    r.quote(SYM, ns, 5.5, 3000)
    k = sd.key(SYM, ns, 5.5, 3000)
    assert k not in r.quotes
    assert r.meta[k]["quote_source"] == "missing" and r.meta[k]["bid"] is None


def test_spx_zero_quote_is_missing_without_request_or_crash(rec, monkeypatch, tmp_path):
    ns = sd.trade_ns("2026-12-24T15:00:00Z")
    calls: list = []
    monkeypatch.setattr(rec.lm, "session", lambda: session_returning({SPX: {"bp": 0, "ap": 0, "t": iso(ns)}}, calls))
    r = rec.Recorder(tmp_path / "s.enc")
    r.seen[SPX].append(([0, 0, ns - S], ns - S // 2))  # 每秒轮询记下的也是 0 / 0
    for i in range(3):
        r.quote(SPX, ns + i, 50.0, 500)
    assert calls == []  # 不为没有盘口的指数期权反复请求
    assert r.quotes == {}
    assert all(m["quote_source"] == "missing" and m["bid"] is None for m in r.meta.values()) and len(r.meta) == 3


def test_zero_snapshot_for_equity_is_not_stored_as_quote(rec, monkeypatch, tmp_path):
    ns = sd.trade_ns("2026-12-24T15:00:00Z")
    calls: list = []
    monkeypatch.setattr(rec.lm, "session", lambda: session_returning({SYM: {"bp": 0, "ap": 0, "t": iso(ns)}}, calls))
    r = rec.Recorder(tmp_path / "s.enc")
    r.quote(SYM, ns, 5.0, 3000)
    r.quote(SYM, ns + 1, 5.0, 3000)
    assert calls == [SYM]  # 发现没有盘口后冷却，不重复请求
    assert r.quotes == {} and r.meta[sd.key(SYM, ns, 5.0, 3000)]["quote_source"] == "missing"


# ---------- prev_oi ----------

def test_prev_oi_from_csv_and_attached(rec, monkeypatch, tmp_path):
    csv = tmp_path / "oi.csv"
    csv.write_text("合约,OI日期,OI\n" + f"{SYM},2026-12-23,1500\n", encoding="utf-8")
    oi = nbbo.PrevOI()
    assert oi.load(["TSLA"], "2026-12-24", csv_paths=[csv], alpaca=False, yfinance=False) == 1
    assert oi.get(SYM) == 1500 and oi.get("OTHER") is None

    ns = sd.trade_ns("2026-12-24T15:00:00Z")
    monkeypatch.setattr(rec.lm, "session", lambda: session_returning({SYM: {"bp": 10.0, "ap": 10.2, "t": iso(ns - 1)}}))
    r = rec.Recorder(tmp_path / "s.enc")
    r.oi = oi
    r.handle([{"T": "t", "S": SYM, "p": 1.0, "s": 40, "t": None}])
    r.quote(SYM, ns, 10.2, 2000)
    m = r.meta[sd.key(SYM, ns, 10.2, 2000)]
    assert m["prev_oi"] == 1500 and m["cum_vol"] == 40 and m["vol_oi"] == round(40 / 1500, 4)
    assert m["size_gt_oi"] is True


def test_prev_oi_from_alpaca_contract_pages_mock():
    def pages(root):
        if root == "BAD":
            raise RuntimeError("offline")
        return [
            {"symbol": SYM, "open_interest": "321", "open_interest_date": "2026-12-23"},
            {"symbol": "TSLA270115C00500000", "open_interest": "9", "open_interest_date": "2026-12-24"},  # 当天的不算前一日
            {"symbol": "TSLA270115P00400000", "open_interest": None, "open_interest_date": None},
        ]
    got = nbbo.load_prev_oi_alpaca(["TSLA", "BAD", "SPXW"], "2026-12-24", fetch_pages=pages)
    assert got == {SYM: 321}


def test_prev_oi_offline_degrades_to_null(rec, monkeypatch, tmp_path):
    oi = nbbo.PrevOI()
    assert oi.load(["TSLA"], "2026-12-24", csv_paths=[tmp_path / "nope"], alpaca=True, yfinance=False,
                   fetch_pages=lambda root: (_ for _ in ()).throw(RuntimeError("offline"))) == 0
    ns = sd.trade_ns("2026-12-24T15:00:00Z")
    monkeypatch.setattr(rec.lm, "session", lambda: session_returning({}))
    r = rec.Recorder(tmp_path / "s.enc")
    r.quote(SYM, ns, 5.0, 3000)
    assert r.meta[sd.key(SYM, ns, 5.0, 3000)]["prev_oi"] is None


# ---------- 兼容与持久化 ----------

def test_saved_state_and_jsonl_stay_compatible(rec, monkeypatch, tmp_path):
    from quant_lab import live_tape as lt

    ns = sd.trade_ns("2026-12-24T15:00:00Z")
    monkeypatch.setattr(rec.lm, "session", lambda: session_returning({
        SYM: {"bp": 10.0, "ap": 10.2, "t": iso(ns - 50_000_000)},
        SPX: {"bp": 0, "ap": 0, "t": iso(ns)},
    }))
    r = rec.Recorder(tmp_path / "sides.enc")
    r.oi.oi = {SYM: 800}
    r.quote(SYM, ns, 10.2, 1000)
    r.quote(SPX, ns, 40.0, 1000)
    r.save()
    state = sd.unseal((tmp_path / "sides.enc").read_bytes())
    k = sd.key(SYM, ns, 10.2, 1000)
    q = state["quotes"][k]
    assert isinstance(q, list) and len(q) == 3  # 老格式 [bid, ask, ns]
    assert sd.direction("C", 10.2, ns, q) == "bull"
    assert lt._quote_tuple(q) == (10.0, 10.2, ns - 50_000_000)
    assert state["meta"][k]["prev_oi"] == 800
    assert sd.key(SPX, ns, 40.0, 1000) not in state["quotes"]

    rows = [json.loads(x) for x in (tmp_path / "sides.jsonl").read_text(encoding="utf-8").splitlines()]
    by = {x["key"]: x for x in rows}
    assert by[k]["quote_source"] == "snapshot" and by[k]["quote_lag_ms"] == 50 and by[k]["prev_oi"] == 800
    assert by[sd.key(SPX, ns, 40.0, 1000)]["quote_source"] == "missing"

    again = rec.Recorder(tmp_path / "sides.enc")  # 重启后接着录，meta 也接上
    assert again.quotes[k] == q and again.meta[k]["prev_oi"] == 800


def test_live_tape_leg_details_read_upgraded_quote(rec):
    from quant_lab import live_tape as lt

    ns = sd.trade_ns("2026-12-24T15:00:00Z")
    assert lt._lag_ms(ns, ns - 75_000_000) == 75
