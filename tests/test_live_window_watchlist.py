"""SQRC看盘：监控名单增删、校验、原子落盘，以及 8765 JSON 接口。"""
from __future__ import annotations

import http.client
import json
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import live_window as lw  # noqa: E402
from quant_lab import live_tape as lt  # noqa: E402

HTML = (ROOT / "scripts" / "live_window.html").read_text(encoding="utf-8")


def isolate(tmp_path, monkeypatch):
    monkeypatch.setenv("LIVE_WINDOW_WATCHLIST_PATH", str(tmp_path / "watchlist.json"))
    lw.reset_watchlist_cache()
    lw.bind_watchlist_source(None)


def post(port: int, path: str, payload: dict, host: str = "localhost"):
    body = json.dumps(payload).encode()
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.putrequest("POST", path, skip_host=True, skip_accept_encoding=True)
    c.putheader("Host", host)
    c.putheader("Content-Type", "application/json")
    c.putheader("Content-Length", str(len(body)))
    c.endheaders()
    c.send(body)
    r = c.getresponse()
    raw = r.read()
    c.close()
    return r.status, json.loads(raw.decode() or "{}")


def get(port: int, path: str, host: str = "localhost"):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.putrequest("GET", path, skip_host=True, skip_accept_encoding=True)
    c.putheader("Host", host)
    c.endheaders()
    r = c.getresponse()
    raw = r.read()
    c.close()
    return r.status, raw


class Server:
    def __enter__(self):
        self.src = lw.Demo()
        self.s = lw.server(self.src, 0)
        threading.Thread(target=self.s.serve_forever, daemon=True).start()
        return self.s.server_port

    def __exit__(self, *a):
        self.s.shutdown()
        self.s.server_close()


def test_normalize_and_validate_tickers():
    assert lw.normalize_ticker("  amd ") == "AMD"
    assert lw.normalize_ticker("brk.b") == "BRK.B"
    assert lw.normalize_ticker("bf-b") == "BF-B"
    assert lw.normalize_ticker("META") == "META"
    for bad in ("", "  ", "TOO_LONG_TICKER", "AA$", "BTC/USD", "spy q", "../x", "A" * 11):
        assert lw.normalize_ticker(bad) == ""


def test_default_watchlist_when_no_file(tmp_path, monkeypatch):
    isolate(tmp_path, monkeypatch)
    assert lw.current_watchlist() == lw.DEFAULT_WATCHLIST
    assert not (tmp_path / "watchlist.json").exists()
    assert "SPY" in lw.dark_names() and "NVDA" in lw.dark_names()
    assert "SPX" not in lw.dark_names()  # 指数没有股票成交


def test_add_remove_dedupe_and_last_symbol(tmp_path, monkeypatch):
    isolate(tmp_path, monkeypatch)
    code, got = lw.add_watch_symbol("  pltr ")
    assert code == 200 and got["ok"] and "PLTR" in got["symbols"]
    code, got = lw.add_watch_symbol("PLTR")
    assert code == 200 and got.get("duplicate") and got["symbols"].count("PLTR") == 1
    code, got = lw.add_watch_symbol("???")
    assert code == 400 and got["error"] == "invalid"
    code, got = lw.remove_watch_symbol("PLTR")
    assert code == 200 and "PLTR" not in got["symbols"]
    # 删到只剩一只后不能再删
    keep = lw.current_watchlist()[:1]
    lw._commit_watchlist(keep)
    code, got = lw.remove_watch_symbol(keep[0])
    assert code == 400 and got["error"] == "last" and got["symbols"] == keep


def test_atomic_persistence_reload(tmp_path, monkeypatch):
    isolate(tmp_path, monkeypatch)
    lw.add_watch_symbol("AMD")
    path = tmp_path / "watchlist.json"
    assert path.is_file()
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert "AMD" in saved["symbols"]
    assert not (tmp_path / "watchlist.json.tmp").exists()
    lw.reset_watchlist_cache()
    assert "AMD" in lw.current_watchlist()
    lw.reset_watchlist()
    assert lw.current_watchlist() == lw.DEFAULT_WATCHLIST
    assert not path.exists()


def test_add_remove_updates_tape_names_without_restart(tmp_path, monkeypatch):
    isolate(tmp_path, monkeypatch)
    tape = lt.Tape(lw.dark_names())
    tape.set_watchlist(lw.current_watchlist())
    lw.bind_watchlist_source(tape)
    assert "AMD" not in tape.option_names and "AMD" not in tape.dark_names
    lw.add_watch_symbol("AMD")
    assert "AMD" in tape.option_names and "AMD" in tape.dark_names
    assert "AMD" in tape.root_of
    lw.remove_watch_symbol("AMD")
    assert "AMD" not in tape.option_names and "AMD" not in tape.dark_names
    lw.add_watch_symbol("SPX")  # already default; still options-only
    assert "SPX" in tape.option_names and "SPX" not in tape.dark_names


def test_http_watchlist_endpoints(tmp_path, monkeypatch):
    isolate(tmp_path, monkeypatch)
    with Server() as port:
        st, raw = get(port, "/api/watchlist")
        assert st == 200
        got = json.loads(raw)
        assert got["symbols"] == lw.DEFAULT_WATCHLIST
        st, got = post(port, "/api/watchlist/add", {"symbol": " meta "})
        assert st == 200 and "META" in got["symbols"]
        st, got = post(port, "/api/watchlist/add", {"symbol": "META"})
        assert st == 200 and got.get("duplicate")
        st, got = post(port, "/api/watchlist/add", {"symbol": "bad ticker"})
        assert st == 400 and got["error"] == "invalid"
        st, raw = get(port, "/data")
        data = json.loads(raw)
        assert "META" in data["watchlist"]
        assert all(r["ticker"] in data["watchlist"] for r in data["options"] + data["dark"])
        st, got = post(port, "/api/watchlist/remove", {"symbol": "META"})
        assert st == 200 and "META" not in got["symbols"]
        st, got = post(port, "/api/watchlist/reset", {})
        assert st == 200 and got["symbols"] == lw.DEFAULT_WATCHLIST
        st, _ = get(port, "/api/watchlist", host="evil.example")
        assert st == 403


def test_html_watchlist_controls_and_renamed_title():
    assert "<title>SQRC看盘</title>" in HTML
    assert 'apple-mobile-web-app-title" content="SQRC看盘"' in HTML
    assert "<h1>SQRC看盘</h1>" in HTML
    assert "实时大单" not in HTML
    assert 'id="watch"' in HTML and 'id="watchin"' in HTML and 'id="watchform"' in HTML
    assert 'id="watchbtn"' in HTML and 'id="watchpop"' in HTML and 'hidden' in HTML
    assert "自选股" in HTML
    assert "/api/watchlist/add" in HTML and "/api/watchlist/remove" in HTML
    assert "data-rm" in HTML and "添加" in HTML
    assert HTML.index('id="watchbtn"') < HTML.index("</header>")
    assert 'id="watch"' not in HTML.split("<header>")[1].split("</header>")[0]
    for keep in ('id="tabs"', 'id="top"', "SMA", "1e6", "SWEEP"):
        assert keep in HTML
    py = (ROOT / "scripts" / "live_window.py").read_text(encoding="utf-8")
    assert "/api/watchlist" in py and "SQRC看盘" in py
