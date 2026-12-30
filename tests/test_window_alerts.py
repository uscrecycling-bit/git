"""SQRC看盘自定义报警：同方向连续大单、? 不计、去重、独立进程不拖慢 /data。"""
from __future__ import annotations

import json
import os
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import live_window as lw  # noqa: E402
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT  # noqa: E402
from quant_lab import window_alerts as wa  # noqa: E402
from quant_lab.window_alerts import (  # noqa: E402
    DISCORD_CHANNEL_ID,
    clean_config,
    deliver,
    evaluate_rule,
    load_config,
    save_config,
    scan_alerts,
)

HTML = (ROOT / "scripts" / "live_window.html").read_text(encoding="utf-8")
PY = (ROOT / "scripts" / "live_window.py").read_text(encoding="utf-8")
ALERT_PY = (ROOT / "scripts" / "window_alerts.py").read_text(encoding="utf-8")
RULE_PY = (ROOT / "quant_lab" / "window_alerts.py").read_text(encoding="utf-8")


def isolate(tmp_path, monkeypatch):
    monkeypatch.setenv("LIVE_WINDOW_ALERTS_DIR", str(tmp_path))
    monkeypatch.setenv("LIVE_WINDOW_WATCHLIST_PATH", str(tmp_path / "watchlist.json"))
    monkeypatch.setenv("WINDOW_ALERTS", "0")
    wa._channel_ok.update(url="", ok=False, checked=0.0)
    lw.reset_watchlist_cache()


def opt(ticker, ns, money, badge, oid):
    return {
        "id": oid,
        "ticker": ticker,
        "ns": ns,
        "money": money,
        "side": "bull" if badge == "BULL" else ("bear" if badge == "BEAR" else "unk"),
        "flow": {"badge": badge, "tier": badge.lower() if badge in {"BULL", "BEAR"} else "unk"},
    }


def dark(ticker, ns, money, direction, oid):
    return {
        "id": oid,
        "ticker": ticker,
        "ns": ns,
        "money": money,
        "side": "bull" if direction == "BUY" else ("bear" if direction == "SELL" else "unk"),
        "dark": {"dir": "buy" if direction == "BUY" else ("sell" if direction == "SELL" else "unk")},
    }


def rule(**kw):
    base = {
        "id": "r1",
        "symbol": "NVDA",
        "market": "option",
        "direction": "BULL",
        "min_premium": 1_000_000,
        "count": 3,
        "minutes": 10,
    }
    base.update(kw)
    return clean_config({"rules": [base]})["rules"][0]


NS = 1_000_000_000


def test_production_weight_stays_zero():
    assert PRODUCTION_WEIGHT == 0.0
    assert "PRODUCTION_WEIGHT = 0.0" in RULE_PY
    assert "PRODUCTION_WEIGHT" in ALERT_PY


def test_question_mark_never_counts_and_does_not_break_streak():
    now = 100 * NS
    rows = [
        opt("NVDA", now - 4 * NS, 2_000_000, "BULL", 1),
        opt("NVDA", now - 3 * NS, 2_000_000, "?", 2),
        opt("NVDA", now - 2 * NS, 2_000_000, "BULL", 3),
        opt("NVDA", now - 1 * NS, 2_000_000, "BULL", 4),
    ]
    hits = evaluate_rule(rule(), {"options": rows}, now_ns=now)
    assert len(hits) == 1
    assert hits[0]["n"] == 3


def test_opposite_direction_breaks_and_premium_filter():
    now = 50 * NS
    rows = [
        opt("NVDA", now - 3 * NS, 2_000_000, "BULL", 1),
        opt("NVDA", now - 2 * NS, 2_000_000, "BEAR", 2),
        opt("NVDA", now - 1 * NS, 2_000_000, "BULL", 3),
        opt("NVDA", now, 2_000_000, "BULL", 4),
    ]
    assert evaluate_rule(rule(), {"options": rows}, now_ns=now) == []
    cheap = [
        opt("NVDA", now - 2 * NS, 100_000, "BULL", 1),
        opt("NVDA", now - 1 * NS, 100_000, "BULL", 2),
        opt("NVDA", now, 100_000, "BULL", 3),
    ]
    assert evaluate_rule(rule(), {"options": cheap}, now_ns=now) == []


def test_dark_pool_buy_streak_and_window():
    now = 80 * NS
    rows = [
        dark("SPY", now - 3 * NS, 2_000_000, "BUY", 1),
        dark("SPY", now - 2 * NS, 2_000_000, "BUY", 2),
        dark("SPY", now - 1 * NS, 2_000_000, "?", 3),
        dark("SPY", now, 2_000_000, "BUY", 4),
    ]
    r = rule(symbol="SPY", market="dark", direction="BUY")
    hits = evaluate_rule(r, {"dark": rows}, now_ns=now)
    assert len(hits) == 1
    assert hits[0]["n"] == 3
    rows = [
        dark("SPY", now - 20 * 60 * NS, 2_000_000, "BUY", 1),
        dark("SPY", now - 2 * NS, 2_000_000, "BUY", 2),
        dark("SPY", now - 1 * NS, 2_000_000, "BUY", 3),
        dark("SPY", now, 2_000_000, "BUY", 4),
    ]
    hits = evaluate_rule(r, {"dark": rows}, now_ns=now)
    assert len(hits) == 1
    assert hits[0]["direction"] == "BUY"


def test_dedupe_does_not_spam_same_streak():
    now = 40 * NS
    payload = {
        "options": [
            opt("NVDA", now - 2 * NS, 2_000_000, "BULL", 1),
            opt("NVDA", now - 1 * NS, 2_000_000, "BULL", 2),
            opt("NVDA", now, 2_000_000, "BULL", 3),
        ]
    }
    cfg = clean_config({"rules": [rule()]})
    events, state = scan_alerts(payload, cfg, {"fired": {}}, now_ns=now)
    assert len(events) == 1
    again, state2 = scan_alerts(payload, cfg, state, now_ns=now)
    assert again == []
    payload["options"].append(opt("NVDA", now + NS, 2_000_000, "BULL", 4))
    grown, _ = scan_alerts(payload, cfg, state2, now_ns=now + NS)
    assert grown == []


def test_config_roundtrip_and_rejects_bad_direction(tmp_path, monkeypatch):
    isolate(tmp_path, monkeypatch)
    saved = save_config(
        {
            "rules": [
                {"symbol": "nvda", "market": "option", "direction": "BULL", "min_premium": 5e5, "count": 3, "minutes": 8},
                {"symbol": "SPY", "market": "dark", "direction": "?", "count": 3, "minutes": 5},
            ]
        },
        ROOT,
    )
    assert len(saved["rules"]) == 1
    assert saved["rules"][0]["symbol"] == "NVDA"
    assert saved["discord"] is False
    assert load_config(ROOT)["production_weight"] == 0.0
    assert (tmp_path / "alerts.json").is_file()
    kept = save_config({"discord": True, "rules": saved["rules"]}, ROOT)
    assert kept["discord"] is True
    again = save_config({"discord": False, "rules": saved["rules"]}, ROOT)
    assert again["discord"] is False


def test_discord_only_allowed_channel_and_never_needs_printed_secret(tmp_path, monkeypatch):
    isolate(tmp_path, monkeypatch)
    monkeypatch.setenv("DISCORD_WEBHOOK_URL", "https://example.invalid/hook")
    seen = {"posts": 0}

    class Resp:
        def __init__(self, payload):
            self._payload = payload

        def read(self):
            return json.dumps(self._payload).encode()

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def opener(req, timeout=10):
        if req.get_method() == "GET":
            return Resp({"channel_id": DISCORD_CHANNEL_ID})
        seen["posts"] += 1
        return Resp({})

    event = {
        "rule_id": "r1",
        "symbol": "NVDA",
        "market": "option",
        "direction": "BULL",
        "count": 3,
        "minutes": 10,
        "premium": 2_000_000,
    }
    got = deliver(event, clean_config({"discord": True, "page_notice": True}), root=ROOT, opener=opener)
    assert got["discord"] is True and got["notice"] is True
    assert seen["posts"] == 1
    text = (tmp_path / "alert_notices.json").read_text(encoding="utf-8")
    assert "NVDA" in text
    assert "https://example.invalid/hook" not in text
    assert "https://discord.com/api/webhooks" not in RULE_PY
    assert "https://discord.com/api/webhooks" not in ALERT_PY
    assert "print(url" not in RULE_PY and "print(url" not in ALERT_PY


def test_wrong_discord_channel_is_rejected(tmp_path, monkeypatch):
    isolate(tmp_path, monkeypatch)
    monkeypatch.setenv("DISCORD_WEBHOOK_URL", "https://example.invalid/hook")

    class Resp:
        def read(self):
            return json.dumps({"channel_id": "1586234932664074263"}).encode()

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def opener(req, timeout=10):
        if req.get_method() == "POST":
            raise AssertionError("must not post to news channel")
        return Resp()

    got = deliver(
        {"symbol": "NVDA", "market": "option", "direction": "BULL", "count": 3, "minutes": 10, "premium": 1},
        clean_config({"discord": True}),
        root=ROOT,
        opener=opener,
    )
    assert got["discord"] is False
    assert got["discord_skip"] == "channel"


def _get(port, path):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        headers={"Host": f"127.0.0.1:{port}"},
    )
    t0 = time.perf_counter()
    with opener.open(req, timeout=3) as resp:
        body = resp.read()
        code = resp.status
    return code, body, (time.perf_counter() - t0) * 1000


def test_settings_live_in_options_tab_and_keep_five_pages():
    assert 'id="alertbox"' in HTML
    assert HTML.index('id="so"') < HTML.index('id="alertbox"') < HTML.index("<b>Options</b>")
    assert HTML.count('data-t="o"') >= 2
    assert HTML.count('data-t="r"') >= 2
    assert HTML.count('data-t="d"') >= 2
    assert HTML.count('data-t="c"') >= 2
    assert HTML.count('data-t="a"') >= 2
    assert 'data-t="t"' not in HTML
    assert "/api/alerts" in HTML and "/api/alert_notices" in HTML
    tick = HTML.split("async function tick(){")[1].split("const redraw")[0]
    assert "/api/alerts" not in tick
    assert "tickAlerts" not in tick
    assert "/api/alerts" in PY and "/api/alert_notices" in PY
    assert "ensure_window_alerts" in PY
    files = (ROOT / "windows" / "window-files.txt").read_text(encoding="utf-8")
    assert "scripts/window_alerts.py" in files
    assert "quant_lab/window_alerts.py" in files


def test_http_config_and_alert_process_does_not_slow_data(tmp_path, monkeypatch):
    isolate(tmp_path, monkeypatch)
    src = lw.Demo()
    srv = lw.server(src, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    proc = None
    try:
        port = srv.server_port
        code, body, _ = _get(port, "/api/alerts")
        assert code == 200
        cfg = json.loads(body)
        assert cfg["rules"] == []
        payload = json.dumps(
            {
                "enabled": True,
                "page_notice": True,
                "discord": False,
                "rules": [
                    {
                        "symbol": "NVDA",
                        "market": "option",
                        "direction": "BULL",
                        "min_premium": 1,
                        "count": 3,
                        "minutes": 10,
                    }
                ],
            }
        ).encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/alerts",
            data=payload,
            method="POST",
            headers={"Host": f"127.0.0.1:{port}", "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=3) as resp:
            saved = json.loads(resp.read())
        assert saved["ok"] is True and saved["rules"][0]["symbol"] == "NVDA"
        page = urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
            urllib.request.Request(f"http://127.0.0.1:{port}/", headers={"Host": f"127.0.0.1:{port}"}),
            timeout=3,
        ).read().decode("utf-8")
        assert "自定义报警" in page
        for mark in ("期权", "排行", "暗池", "加密", "AI"):
            assert mark in page

        def sample(n=12):
            times = []
            for _ in range(n):
                code, _, ms = _get(port, "/data")
                assert code == 200
                times.append(ms)
            return times

        before = sample()
        env = os.environ.copy()
        env["LIVE_WINDOW_ALERTS_DIR"] = str(tmp_path)
        env["WINDOW_ALERTS"] = "0"
        proc = subprocess.Popen(
            [
                sys.executable,
                str(ROOT / "scripts" / "window_alerts.py"),
                "--base", f"http://127.0.0.1:{port}",
                "--interval", "0.5",
                "--root", str(ROOT),
            ],
            cwd=str(ROOT),
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        time.sleep(0.8)
        after = sample()
        # #415 的 15 分钟压力测试还不在仓库里；这里只核对报警进程没有明显拖慢 /data。
        assert statistics.median(after) < max(250.0, statistics.median(before) * 3 + 40)
        assert proc.poll() is None
        code, notices, ms = _get(port, "/api/alert_notices")
        assert code == 200 and ms < 200
        json.loads(notices)
    finally:
        if proc is not None:
            proc.kill()
            proc.wait(timeout=5)
        srv.shutdown()
        srv.server_close()
        lw.stop_data_publisher()


def test_windows_launcher_starts_and_stops_alerts_without_printing_webhook():
    start = (ROOT / "windows" / "window.ps1").read_text(encoding="utf-8-sig")
    update = (ROOT / "windows" / "window-update.ps1").read_text(encoding="utf-8-sig")
    winsw = (ROOT / "windows" / "winsw-window.ps1").read_text(encoding="utf-8-sig")
    setup = (ROOT / "windows" / "window-setup.ps1").read_text(encoding="utf-8-sig")
    run = (ROOT / "windows" / "run.ps1").read_text(encoding="utf-8-sig")
    assert "Start-WindowAlerts" not in start
    assert "keys.xml" in start and "DISCORD_WEBHOOK_URL" in start
    assert "Import-Clixml" in run and "keys.xml" in run
    assert "Start-WindowAlerts" not in update
    assert "window_alerts.py" in update  # stop leftover process on update only
    assert update.index("Stop-WindowAlerts") < update.index('Copy-Item $app "$app.old"')
    assert "Start-Process" not in winsw or "window_alerts.py" not in winsw
    assert "keys.xml" in winsw
    assert "Start-WindowAlerts" not in setup
    assert "ensure_window_alerts" in PY
    for text in (start, update, winsw):
        assert "Write-Host $env:DISCORD_WEBHOOK_URL" not in text
        assert "Write-Output $env:DISCORD_WEBHOOK_URL" not in text
        assert "https://discord.com/api/webhooks" not in text


def test_alert_process_does_not_touch_ingest_or_recording():
    text = (ROOT / "scripts" / "window_alerts.py").read_text(encoding="utf-8")
    assert "live_tape" not in text
    tape = (ROOT / "quant_lab" / "live_tape.py").read_text(encoding="utf-8")
    assert "window_alerts" not in tape
    assert "scan_alerts" not in tape
    assert "nbbo_quotes" not in text


MIN = 60 * NS


def test_review_1_sliding_window_without_new_order_does_not_realert():
    """Original bug: 4 BULL at 0/2/4/6 min; alert at minute 4; at 10.5 the first drops and it alerts again."""
    t0 = 1_000 * NS
    cfg = clean_config({"rules": [rule()]})
    rows = [
        opt("NVDA", t0 + 0 * MIN, 2_000_000, "BULL", 1),
        opt("NVDA", t0 + 2 * MIN, 2_000_000, "BULL", 2),
        opt("NVDA", t0 + 4 * MIN, 2_000_000, "BULL", 3),
    ]
    first, state = scan_alerts({"options": list(rows)}, cfg, {"fired": {}}, now_ns=t0 + 4 * MIN)
    assert len(first) == 1
    rows.append(opt("NVDA", t0 + 6 * MIN, 2_000_000, "BULL", 4))
    grown, state = scan_alerts({"options": list(rows)}, cfg, state, now_ns=t0 + 6 * MIN)
    assert grown == []
    # 第 10.5 分钟没有新单，第一笔掉出窗口。
    dropped = rows[1:]
    later, _ = scan_alerts({"options": dropped}, cfg, state, now_ns=t0 + int(10.5 * MIN))
    assert later == []
    same, _ = scan_alerts({"options": list(rows)}, cfg, state, now_ns=t0 + int(10.5 * MIN))
    assert same == []


def test_review_2_same_streak_alerts_once_then_after_n_new_orders():
    """Original bug: 8 BULL orders every 3 minutes, count=3, fired 6 times."""
    t0 = 2_000 * NS
    cfg = clean_config({"rules": [rule()]})
    state = {"fired": {}}
    fires = 0
    rows = []
    for i in range(8):
        rows.append(opt("NVDA", t0 + i * 3 * MIN, 2_000_000, "BULL", i + 1))
        events, state = scan_alerts({"options": list(rows)}, cfg, state, now_ns=t0 + i * 3 * MIN)
        fires += len(events)
        idle, state = scan_alerts({"options": list(rows)}, cfg, state, now_ns=t0 + i * 3 * MIN + MIN)
        assert idle == []
    assert fires == 2


def test_review_3_only_displayed_direction_never_falls_back_to_side():
    now = 90 * NS
    neut = []
    for i, oid in enumerate((1, 2, 3), start=1):
        row = opt("NVDA", now - (4 - i) * NS, 2_000_000, "NEUT", oid)
        row["side"] = "bull"
        row["flow"] = {"badge": "NEUT", "tier": "bull"}
        neut.append(row)
    assert evaluate_rule(rule(), {"options": neut}, now_ns=now) == []
    tied = []
    for i, oid in enumerate((1, 2, 3), start=1):
        row = dark("SPY", now - (4 - i) * NS, 2_000_000, "?", oid)
        row["side"] = "bull"
        row["dark"] = {"dir": "绑定"}
        tied.append(row)
    r = rule(symbol="SPY", market="dark", direction="BUY")
    assert evaluate_rule(r, {"dark": tied}, now_ns=now) == []
    unk = []
    for i, oid in enumerate((1, 2, 3), start=1):
        row = dark("SPY", now - (4 - i) * NS, 2_000_000, "?", oid)
        row["side"] = "bull"
        row["dark"] = {"dir": "unk"}
        unk.append(row)
    assert evaluate_rule(r, {"dark": unk}, now_ns=now) == []


def test_review_4_small_order_does_not_break_streak():
    now = 70 * NS
    rows = [
        opt("NVDA", now - 3 * NS, 2_000_000, "BULL", 1),
        opt("NVDA", now - 2 * NS, 300_000, "BULL", 2),
        opt("NVDA", now - 1 * NS, 2_000_000, "BULL", 3),
        opt("NVDA", now, 2_000_000, "BULL", 4),
    ]
    hits = evaluate_rule(rule(), {"options": rows}, now_ns=now)
    assert len(hits) == 1
    assert hits[0]["n"] == 3


def test_review_5_question_and_neut_do_not_break_only_opposite_does():
    now = 60 * NS
    rows = [
        opt("NVDA", now - 4 * NS, 2_000_000, "BULL", 1),
        opt("NVDA", now - 3 * NS, 2_000_000, "?", 2),
        opt("NVDA", now - 2 * NS, 2_000_000, "NEUT", 3),
        opt("NVDA", now - 1 * NS, 2_000_000, "BULL", 4),
        opt("NVDA", now, 2_000_000, "BULL", 5),
    ]
    hits = evaluate_rule(rule(), {"options": rows}, now_ns=now)
    assert len(hits) == 1
    rows.append(opt("NVDA", now + NS, 2_000_000, "BEAR", 6))
    rows.append(opt("NVDA", now + 2 * NS, 2_000_000, "BULL", 7))
    rows.append(opt("NVDA", now + 3 * NS, 2_000_000, "BULL", 8))
    assert evaluate_rule(rule(), {"options": rows}, now_ns=now + 3 * NS) == []
    rows.append(opt("NVDA", now + 4 * NS, 2_000_000, "BULL", 9))
    hits = evaluate_rule(rule(), {"options": rows}, now_ns=now + 4 * NS)
    assert len(hits) == 1


def test_review_6_windows_pid_check_does_not_use_os_kill_zero():
    assert "OpenProcess" in RULE_PY
    assert "GetExitCodeProcess" in RULE_PY
    assert "pid_alive" in PY
    assert "os.kill(old, 0)" not in PY
    assert "os.kill(pid, 0)" not in ALERT_PY
    assert "pid_alive" in ALERT_PY
    assert wa.pid_alive(os.getpid()) is True
    dead = subprocess.Popen([sys.executable, "-c", "raise SystemExit(0)"])
    dead.wait(timeout=5)
    assert wa.pid_alive(dead.pid) is False


def test_review_7_single_launch_entry_and_lock():
    assert "ensure_window_alerts" in PY
    assert "alerts.lock" in ALERT_PY
    start = (ROOT / "windows" / "window.ps1").read_text(encoding="utf-8-sig")
    winsw = (ROOT / "windows" / "winsw-window.ps1").read_text(encoding="utf-8-sig")
    update = (ROOT / "windows" / "window-update.ps1").read_text(encoding="utf-8-sig")
    assert "Start-WindowAlerts" not in start + winsw + update
    assert "window_alerts.py" not in start
    assert "window_alerts.py" not in winsw


def test_review_7_second_alert_process_exits_because_of_lock(tmp_path, monkeypatch):
    isolate(tmp_path, monkeypatch)
    env = os.environ.copy()
    env["LIVE_WINDOW_ALERTS_DIR"] = str(tmp_path)
    env["WINDOW_ALERTS"] = "0"
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "window_alerts.py"),
        "--base", "http://127.0.0.1:9",
        "--interval", "0.5",
        "--root", str(ROOT),
    ]
    first = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    second = None
    try:
        time.sleep(0.4)
        assert first.poll() is None
        second = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        assert second.wait(timeout=5) == 0
        assert first.poll() is None
    finally:
        first.kill()
        first.wait(timeout=5)
        if second is not None and second.poll() is None:
            second.kill()
            second.wait(timeout=5)


def test_review_8_no_rules_does_not_read_data(tmp_path, monkeypatch):
    isolate(tmp_path, monkeypatch)
    import importlib.util

    spec = importlib.util.spec_from_file_location("window_alerts_proc", ROOT / "scripts" / "window_alerts.py")
    proc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(proc)
    called = {"n": 0}

    def boom(*_a, **_k):
        called["n"] += 1
        raise AssertionError("must not fetch /data when there are no rules")

    monkeypatch.setattr(proc, "fetch_json", boom)
    save_config({"rules": []}, ROOT)
    assert proc.poll_once("http://127.0.0.1:9", ROOT) == []
    assert called["n"] == 0
    assert "POLL_S = 4.0" in ALERT_PY


def test_review_9_discord_switch_default_off_and_visible():
    assert 'id="alertdiscord"' in HTML
    assert "Discord：关" in HTML
    assert "discord:true" not in HTML.replace(" ", "")
    assert "discord: true" not in HTML
    cfg = clean_config({})
    assert cfg["discord"] is False
    assert wa.default_config()["discord"] is False
    assert wa.default_config()["page_notice"] is True


def test_review_9_save_keeps_discord_choice(tmp_path, monkeypatch):
    isolate(tmp_path, monkeypatch)
    off = save_config({"discord": False, "page_notice": True, "rules": [rule()]}, ROOT)
    assert off["discord"] is False
    assert load_config(ROOT)["discord"] is False
    on = save_config({"discord": True, "page_notice": True, "rules": off["rules"]}, ROOT)
    assert on["discord"] is True
    kept = save_config({"discord": True, "page_notice": True, "rules": on["rules"]}, ROOT)
    assert kept["discord"] is True
    assert load_config(ROOT)["discord"] is True
