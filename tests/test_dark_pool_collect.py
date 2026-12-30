"""暗池收数：增量 prev、轮询游标、回补进度、ConnectionError 重试、3000 行账本性能。"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd
import pytest
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from quant_lab import alpaca_data as ad  # noqa: E402
from quant_lab import live_tape as lt  # noqa: E402
from quant_lab import sip_sessions as sip  # noqa: E402

DAY = "2026-12-29"
BOUNDS = (pd.Timestamp(f"{DAY} 09:30", tz=ad.NY), pd.Timestamp(f"{DAY} 16:00", tz=ad.NY))
NY = ad.NY


def _tape(symbols=None):
    tape = lt.Tape(symbols or ["SPY", "QQQ"])
    tape.reset_stock(DAY, BOUNDS)
    tape.reset_option(DAY, BOUNDS)
    return tape


def _dark_row(ticker, ns, price, trade_id, size=20000.0):
    return {
        "ns": ns, "time": "10:00:00", "ticker": ticker, "price": price, "size": size,
        "money": price * size, "when": "", "side": "unk", "prev": None, "ultra": False,
        "exchange": "D", "trade_id": str(trade_id),
    }


def test_incremental_prev_updates_new_and_late_same_symbol_rows():
    tape = _tape(["SPY", "QQQ"])
    spy_ns, qqq_ns = 1_000_000_050, 1_000_000_080
    tape.dark.add([
        (lt.dark_print_key("SPY", spy_ns, 100.0, 20000.0, "D", "1"), _dark_row("SPY", spy_ns, 100.0, "1")),
        (lt.dark_print_key("QQQ", qqq_ns, 400.0, 20000.0, "D", "2"), _dark_row("QQQ", qqq_ns, 400.0, "2")),
    ])
    tape._note_print("SPY", spy_ns - 20, 99.5)
    tape._note_print("QQQ", qqq_ns - 20, 399.0)
    tape.refresh_dark_prev()
    spy = next(r for r in tape.dark.all() if r["ticker"] == "SPY")
    qqq = next(r for r in tape.dark.all() if r["ticker"] == "QQQ")
    assert spy["prev"] == 99.5 and qqq["prev"] == 399.0

    tape._note_print("SPY", spy_ns - 5, 99.8)  # 晚到、更近的上一笔
    tape._refresh_dark_prev_after("SPY", [], spy_ns - 5)
    spy = next(r for r in tape.dark.all() if r["ticker"] == "SPY")
    qqq = next(r for r in tape.dark.all() if r["ticker"] == "QQQ")
    assert spy["prev"] == 99.8 and spy["prev_ns"] == spy_ns - 5
    assert qqq["prev"] == 399.0  # 其他股票不被这次增量刷新改掉

    fresh = tape.dark.add([
        (lt.dark_print_key("SPY", spy_ns + 30, 100.2, 20000.0, "D", "3"), _dark_row("SPY", spy_ns + 30, 100.2, "3")),
    ])
    tape._note_print("SPY", spy_ns + 10, 100.0)
    tape._refresh_dark_prev_after("SPY", fresh, spy_ns + 10)
    newest = next(r for r in tape.dark.all() if r.get("trade_id") == "3")
    assert newest["prev"] == 100.0


def test_prev_scan_does_not_copy_trade_list():
    tape = _tape(["SPY"])
    for i in range(50):
        tape._note_print("SPY", 1000 + i, 100.0 + (i % 3) * 0.1)
    src = Path(lt.__file__).read_text(encoding="utf-8")
    assert "seq = list(self.dark_prints.get(symbol) or [])" not in src
    got = tape.prev_different_trade("SPY", 1040, 100.1)
    assert got is not None


def test_poll_cursor_fills_gap_after_failed_cycle(monkeypatch):
    tape = _tape(["SPY", "QQQ"])
    clock = {"now": pd.Timestamp(f"{DAY} 10:00:00", tz=NY)}
    monkeypatch.setattr(pd.Timestamp, "now", classmethod(lambda cls, tz=None: clock["now"]))

    windows = []
    fail_once = {"SPY": True}

    def fake_trades(symbols, start, end, track_backfill=False):
        symbol = symbols[0]
        windows.append((symbol, start, end, clock["now"]))
        if symbol == "SPY" and fail_once["SPY"]:
            fail_once["SPY"] = False
            raise requests.exceptions.ConnectionError("temporary drop")
        ns = int(clock["now"].tz_convert("UTC").value)
        trade_id = f"{symbol}-{ns}"
        tape.dark.add([(lt.dark_print_key(symbol, ns, 100.0, 20000.0, "D", trade_id),
                        _dark_row(symbol, ns, 100.0, trade_id))])

    monkeypatch.setattr(tape, "dark_trades", fake_trades)
    tape.poll_dark(lt.OVERLAP)  # SPY 失败，QQQ 成功
    assert "SPY" not in tape._dark_poll_cursor
    assert "QQQ" in tape._dark_poll_cursor
    first_spy = next(w for w in windows if w[0] == "SPY")

    clock["now"] = pd.Timestamp(f"{DAY} 10:00:45", tz=NY)  # 失败后过了 45 秒，旧逻辑只回看 10 秒会留缺口
    tape.poll_dark(lt.OVERLAP)
    spy_windows = [w for w in windows if w[0] == "SPY"]
    assert len(spy_windows) == 2
    # 第二次仍从第一次失败前的起点取，盖住 10:00:00–10:00:45
    assert spy_windows[1][1] <= first_spy[1]
    assert spy_windows[1][1] <= pd.Timestamp(f"{DAY} 10:00:00", tz=NY)
    assert {r["ticker"] for r in tape.dark.all()} == {"SPY", "QQQ"}


def test_one_failing_symbol_does_not_fail_poll_cycle(monkeypatch):
    tape = _tape(["SPY", "QQQ"])
    clock = {"now": pd.Timestamp(f"{DAY} 11:00:00", tz=NY)}
    monkeypatch.setattr(pd.Timestamp, "now", classmethod(lambda cls, tz=None: clock["now"]))

    def fake_trades(symbols, start, end, track_backfill=False):
        if symbols[0] == "SPY":
            raise RuntimeError("spy down")
        ns = int(clock["now"].tz_convert("UTC").value)
        tape.dark.add([(lt.dark_print_key("QQQ", ns, 400.0, 20000.0, "D", "q1"),
                        _dark_row("QQQ", ns, 400.0, "q1"))])

    monkeypatch.setattr(tape, "dark_trades", fake_trades)
    tape.poll_dark(lt.OVERLAP)  # 不得抛错
    assert [r["ticker"] for r in tape.dark.all()] == ["QQQ"]
    assert "QQQ" in tape._dark_poll_cursor
    assert "SPY" not in tape._dark_poll_cursor


def test_backfill_keeps_page_progress(monkeypatch):
    tape = _tape(["AMD"])
    starts = []
    pages = {"n": 0}

    def fake_paged(url, params, key, session=None):
        starts.append(params.get("start"))
        pages["n"] += 1
        if pages["n"] == 1:
            yield {"AMD": [
                {"t": f"{DAY}T15:00:00Z", "x": "D", "p": 100.0, "s": 20000, "i": 1, "c": []},
                {"t": f"{DAY}T15:00:01Z", "x": "Q", "p": 100.1, "s": 100, "i": 2, "c": []},
            ]}
            raise requests.exceptions.ConnectionError("page 2 failed")
        yield {"AMD": [
            {"t": f"{DAY}T15:00:02Z", "x": "D", "p": 100.2, "s": 20000, "i": 3, "c": []},
        ]}

    monkeypatch.setattr(lt.ad, "_paged", fake_paged)
    tape.backfill_dark("AMD")
    assert "AMD" not in tape.dark_done
    assert "AMD" in tape._dark_backfill_from
    assert len(tape.dark.all()) == 1  # 第一页已经入账
    first_resume = tape._dark_backfill_from["AMD"]

    tape.backfill_dark("AMD")
    assert "AMD" in tape.dark_done
    assert len(tape.dark.all()) == 2
    assert starts[1] != starts[0]  # 第二次从进度继续，不是从开盘重来
    resume_start = pd.Timestamp(starts[1])
    if resume_start.tzinfo is None:
        resume_start = resume_start.tz_localize("UTC")
    assert resume_start.tz_convert(NY) >= first_resume - pd.Timedelta(seconds=1)


def test_get_retries_connection_error(monkeypatch):
    monkeypatch.setenv("APCA_API_KEY_ID", "x")
    monkeypatch.setenv("APCA_API_SECRET_KEY", "y")
    sleeps = []
    monkeypatch.setattr(ad.time, "sleep", lambda s: sleeps.append(s))

    class BoomThenOk:
        def __init__(self):
            self.n = 0

        def get(self, url, params=None, headers=None, timeout=None):
            self.n += 1
            if self.n < 3:
                raise requests.exceptions.ConnectionError("Connection aborted")
            class Resp:
                status_code = 200
                def json(self):
                    return {"ok": True}
                def raise_for_status(self):
                    return None
            return Resp()

    session = BoomThenOk()
    assert ad._get("https://data.alpaca.markets/v2/stocks/trades", {"symbols": "SPY"}, session) == {"ok": True}
    assert session.n == 3
    assert sleeps  # 退避


def test_fetch_error_sanitizes_connection_detail(monkeypatch):
    monkeypatch.setenv("APCA_API_KEY_ID", "KEYID123")
    monkeypatch.setenv("APCA_API_SECRET_KEY", "SECRET999")
    exc = requests.exceptions.ConnectionError(
        "HTTPSConnectionPool(host='data.alpaca.markets', port=443): "
        "Max retries exceeded with url: https://data.alpaca.markets/v2/stocks/trades?api_key=KEYID123 "
        "APCA-API-SECRET-KEY=SECRET999"
    )
    text = sip.fetch_error(exc)
    assert text.startswith("ConnectionError")
    assert "KEYID123" not in text
    assert "SECRET999" not in text
    assert "https://data.alpaca.markets" not in text
    aborted = sip.fetch_error(requests.exceptions.ConnectionError("Connection aborted"))
    assert "ConnectionError" in aborted and "Connection aborted" in aborted


def test_adding_100_rows_to_3000_row_book_stays_fast():
    tape = _tape(["SPY", "QQQ", "IWM", "TSLA"])
    symbols = ["SPY", "QQQ", "IWM", "TSLA"]
    base = 1_700_000_000_000_000_000
    found = []
    for i in range(3000):
        symbol = symbols[i % 4]
        ns = base + i * 1_000_000
        price = 100.0 + (i % 17) * 0.01
        found.append((lt.dark_print_key(symbol, ns, price, 20000.0, "D", str(i)),
                      _dark_row(symbol, ns, price, str(i))))
        tape._note_print(symbol, ns - 500_000, price - 0.05)
        tape._note_print(symbol, ns, price)
    tape.dark.add(found)
    tape.refresh_dark_prev()

    t0 = time.perf_counter()
    for i in range(100):
        symbol = symbols[i % 4]
        ns = base + (3000 + i) * 1_000_000
        price = 101.0
        tape._note_print(symbol, ns - 1000, 100.5)
        fresh = tape.dark.add([(lt.dark_print_key(symbol, ns, price, 20000.0, "D", f"n{i}"),
                                _dark_row(symbol, ns, price, f"n{i}"))])
        tape._refresh_dark_prev_after(symbol, fresh, ns - 1000)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    assert len(tape.dark.all()) == 3100
    assert elapsed_ms < 200, f"adding 100 rows took {elapsed_ms:.1f} ms"


def test_sidecar_merge_indexes_instead_of_rescanning_book(tmp_path):
    tape = _tape(["SPY"])
    tape.dark_dir = tmp_path
    rows = []
    found = []
    base = 1_700_000_000_000_000_000
    for i in range(800):
        ns = base + i * 1000
        row = _dark_row("SPY", ns, 100.0, str(i))
        found.append((lt.dark_print_key("SPY", ns, 100.0, 20000.0, "D", str(i)), row))
        rows.append({**row, "q": [99.9, 100.1], "side": "bull"})
    tape.dark.add(found)
    path = tape.dark_sidecar_path(DAY)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(__import__("json").dumps(r) + "\n" for r in rows), encoding="utf-8")
    t0 = time.perf_counter()
    n = tape.merge_dark_sidecar_evidence(DAY)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    assert n == 800
    assert elapsed_ms < 200, f"sidecar merge took {elapsed_ms:.1f} ms"
    assert tape.dark.all()[0].get("q") == [99.9, 100.1]


def test_dark_fetch_pool_is_reused():
    a = lt.dark_fetch_pool()
    b = lt.dark_fetch_pool()
    assert a is b


def _session_plan():
    days = ("2026-12-29", "2026-12-30")
    return {
        pd.Timestamp(d): (pd.Timestamp(f"{d} 09:30", tz=NY), pd.Timestamp(f"{d} 16:00", tz=NY))
        for d in days
    }


def _ns(stamp: str) -> int:
    return int(pd.Timestamp(stamp, tz=NY).tz_convert("UTC").value)


def test_day_rollover_keeps_previous_session_until_next_open(tmp_path, monkeypatch):
    symbols = ["SPY", "QQQ", "MU", "AVGO"]
    tape = lt.Tape(symbols)
    tape.dark_dir = tmp_path / "dark"
    tape.multi = {"I"}
    clock = {"now": pd.Timestamp("2026-12-29 19:50", tz=NY)}
    monkeypatch.setattr(pd.Timestamp, "now", classmethod(lambda cls, tz=None: clock["now"]))
    monkeypatch.setattr(lt.ss, "session_schedule", lambda a, b: _session_plan())

    tape.reset_stock("2026-12-29", _session_plan()[pd.Timestamp("2026-12-29")])
    tape.reset_option("2026-12-29", _session_plan()[pd.Timestamp("2026-12-29")])
    found = []
    prints = [
        ("SPY", "2026-12-29 10:00:00", 100.0, "盘中", ""),
        ("QQQ", "2026-12-29 15:50:00", 400.0, "盘中", ""),
        ("MU", "2026-12-29 18:06:00", 120.0, "盘后", "盘后"),
        ("AVGO", "2026-12-29 17:13:00", 300.0, "盘后", "盘后"),
    ]
    for i, (ticker, stamp, price, _kind, when) in enumerate(prints):
        ns = _ns(stamp)
        row = _dark_row(ticker, ns, price, f"d29-{i}")
        row["when"] = when
        row["side"] = "bull"
        row["q"] = (price - 0.1, price + 0.1)
        found.append((lt.dark_print_key(ticker, ns, price, 20000.0, "D", f"d29-{i}"), row))
    tape.dark.add(found)
    tape.dark_done.update(symbols)
    assert tape.persist_dark_sidecar(force=True) == 4

    clock["now"] = pd.Timestamp("2026-12-29 20:07", tz=NY)
    tape.prepare()
    assert tape.day == "2026-12-30"
    tickers = {r["ticker"] for r in tape.dark.all()}
    assert tickers == set(symbols)
    by_ticker = {r["ticker"]: r for r in tape.dark.all()}
    assert by_ticker["AVGO"]["when"] == "盘后"
    assert by_ticker["MU"]["when"] == "盘后"
    assert by_ticker["AVGO"].get("carry_from") == "2026-12-29"
    assert "上一交易日 2026-12-29" in str(tape.dark_sync or "")

    night_ns = _ns("2026-12-29 20:05:00")
    tape.dark.add([(lt.dark_print_key("SPY", night_ns, 101.0, 20000.0, "D", "night-1"),
                    {**_dark_row("SPY", night_ns, 101.0, "night-1"), "when": "夜盘", "side": "bull",
                     "q": (100.9, 101.1)})])
    assert any(r.get("when") == "夜盘" and r["ticker"] == "SPY" for r in tape.dark.all())
    assert {r["ticker"] for r in tape.dark.all()} == set(symbols)

    tape.dark_done = {"SPY", "QQQ"}
    tape._dark_backfill_error = {"MU": "PermissionError", "AVGO": "回补中"}
    ready = tape.dark_ready_text()
    assert ready.startswith("2/4 缺 ")
    assert "MU(PermissionError)" in ready and "AVGO(回补中)" in ready

    clock["now"] = pd.Timestamp("2026-12-30 09:30", tz=NY)
    tape.prepare()
    left = tape.dark.all()
    assert all(r.get("carry_from") != "2026-12-29" for r in left)
    assert any(r.get("when") == "夜盘" for r in left)
    assert not any(r["ticker"] in {"QQQ", "MU", "AVGO"} and r.get("when") != "夜盘" for r in left)


def test_shared_read_and_replace_retry_on_permission_error(tmp_path, monkeypatch):
    from quant_lab import live_record_io as rio

    path = tmp_path / "cache.json"
    path.write_text('{"ok": true}', encoding="utf-8")
    reads = {"n": 0}
    real_open = Path.open

    def flaky_open(self, *args, **kwargs):
        if self == path and args and args[0] == "r":
            reads["n"] += 1
            if reads["n"] < 3:
                raise PermissionError("locked")
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", flaky_open)
    monkeypatch.setattr(rio.time, "sleep", lambda s: None)
    assert rio.shared_read_text(path) == '{"ok": true}'
    assert reads["n"] == 3

    dest = tmp_path / "out.json"
    dest.write_text("old", encoding="utf-8")
    tmp = tmp_path / "out.json.tmp"
    tmp.write_text("new", encoding="utf-8")
    replaces = {"n": 0}
    real_replace = rio.os.replace

    def flaky_replace(src, dst):
        replaces["n"] += 1
        if replaces["n"] < 3:
            raise PermissionError("busy")
        return real_replace(src, dst)

    monkeypatch.setattr(rio.os, "replace", flaky_replace)
    rio.replace_with_retry(tmp, dest)
    assert dest.read_text(encoding="utf-8") == "new"
    assert replaces["n"] == 3


def test_dir_cache_save_retries_and_resolve_keeps_print(tmp_path, monkeypatch):
    cache = lt.dsr.DirCache(tmp_path / "dark_dir")
    cache._data["quote|MU|1"] = {"bp": 1.0}
    cache._dirty = True
    calls = {"n": 0}
    real = lt.dsr.os.replace

    def flaky(src, dst):
        calls["n"] += 1
        if calls["n"] < 2:
            raise PermissionError("cache locked")
        return real(src, dst)

    monkeypatch.setattr(lt.dsr.os, "replace", flaky)
    # DirCache.save uses live_record_io.replace_with_retry, which calls os.replace there.
    from quant_lab import live_record_io as rio
    monkeypatch.setattr(rio.os, "replace", flaky)
    monkeypatch.setattr(rio.time, "sleep", lambda s: None)
    cache.save()
    assert (tmp_path / "dark_dir" / "cache.json").is_file()

    tape = _tape(["MU"])
    ns = 1_000_000_050
    row = _dark_row("MU", ns, 120.0, "mu-1")
    tape.dark.add([(lt.dark_print_key("MU", ns, 120.0, 20000.0, "D", "mu-1"), row)])

    def boom(*a, **k):
        raise PermissionError("sidecar locked")

    monkeypatch.setattr(lt.dsr, "resolve_row", boom)

    class Pool:
        def map(self, fn, rows):
            return [fn(r) for r in rows]

    tape.resolve_dark_dirs(Pool())
    kept = tape.dark.all()
    assert len(kept) == 1 and kept[0]["ticker"] == "MU"
    assert kept[0].get("_resolve_next_at")


def test_carry_reads_previous_file_only_once():
    from quant_lab import live_tape as lt
    t = lt.Tape(["SPY"])
    calls = []
    t.load_dark_sidecar = lambda day=None: calls.append(day) or 1
    now = pd.Timestamp.now(tz="America/New_York")
    t.day, t.bounds = str(now.date()), (now + pd.Timedelta(hours=1), now + pd.Timedelta(hours=8))
    t._dark_carry_day = t.previous_stock_day(t.day)
    assert t._carry_previous_dark_if_before_open() == 0
    assert calls == []
