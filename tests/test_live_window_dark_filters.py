"""暗池页按大单页布局：五个按钮，MID 和 ? 留在全部里，430px 不横向溢出。"""
from __future__ import annotations

import json
import shutil
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HTML = (ROOT / "scripts" / "live_window_new.html").read_bytes()

DARK = [
    {"id": "b1", "ns": 4, "time": "10:00:04", "ticker": "QQQ", "price": 400.1, "money": 1_500_000,
     "dpim": {"front": "BUY", "reason_zh": "卖价成交", "session": "regular"}, "dark": {"dir": "buy"}},
    {"id": "s1", "ns": 3, "time": "10:00:03", "ticker": "QQQ", "price": 399.8, "money": 2_000_000,
     "dpim": {"front": "SELL", "reason_zh": "买价成交", "session": "regular"}, "dark": {"dir": "sell"}},
    {"id": "m1", "ns": 2, "time": "10:00:02", "ticker": "SPY", "price": 500.0, "money": 3_000_000,
     "dpim": {"front": "MID", "reason_zh": "中间价成交", "session": "regular"}, "dark": {"dir": ""}},
    {"id": "u1", "ns": 1, "time": "10:00:01", "ticker": "SPY", "price": 500.2, "money": 4_000_000,
     "dpim": {"front": "?", "reason_zh": "没有有效报价", "session": "regular"}, "dark": {"dir": ""},
     "when": "盘中"},
]
OPTIONS = []
for i, badge in enumerate(("BULL", "BEAR", "NEUT", "?", "?", "?", "?")):
    OPTIONS.append({
        "id": i + 1, "ns": 10 - i, "time": "10:00:0" + str(i), "ticker": "QQQ", "money": 2_000_000,
        "flow": {"badge": badge},
        "legs": [{"symbol": "QQQ", "exp": "2027-01-15", "strike": 400, "right": "C",
                  "size": 10, "price": 1.0, "bid": 0.9, "ask": 1.1}],
    })

PAYLOAD = {
    "now": "10:00:04", "day": "2027-01-02", "option_day": "2027-01-02",
    "feed_status": "免费档", "watchlist": ["SPY", "QQQ"], "market_bar": [],
    "options": OPTIONS, "option_total": [], "dark_total": [], "errors": [], "dark": DARK,
    "option_ready": True,
}


def _many_dark(n=3500):
    fronts = ("BUY", "SELL", "MID", "?")
    rows = []
    for i in range(n):
        front = fronts[i % 4]
        rows.append({
            "id": f"r{i}", "ns": n - i, "time": "10:00:00",
            "ticker": "QQQ" if i % 2 == 0 else "SPY", "price": 400.0,
            "money": 1_500_000 + (i % 9) * 100_000,
            "dpim": {"front": front, "reason_zh": "没有有效报价" if front == "?" else "ok", "session": "regular"},
            "dark": {"dir": ""},
        })
    out = dict(PAYLOAD)
    out["dark"] = rows
    return out


class Handler(BaseHTTPRequestHandler):
    payload = PAYLOAD

    def log_message(self, *_args):
        return

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in ("/", "/new"):
            body, ctype = HTML, "text/html; charset=utf-8"
        elif path in ("/data", "/api/state"):
            body, ctype = json.dumps(self.payload).encode(), "application/json"
        elif path == "/api/dark/daily_net":
            body, ctype = b'{"days":5,"rows":[]}', "application/json"
        else:
            body, ctype = b"{}", "application/json"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


NODE = r"""
const fs = require('fs');
const url = process.argv[2], width = process.argv[3];
const sleep = (ms) => new Promise(r => setTimeout(r, ms));
(async () => {
  const chrome = process.env.CHROME;
  const dir = fs.mkdtempSync('/tmp/kp-filter-');
  const {spawn} = require('child_process');
  const proc = spawn(chrome, ['--headless=new','--disable-gpu','--no-sandbox','--disable-dev-shm-usage',
    '--remote-debugging-port=0', '--user-data-dir=' + dir, 'about:blank'], {stdio: ['ignore','ignore','pipe']});
  let wsUrl = '', debugPort = '';
  for (let i = 0; i < 120 && !wsUrl; i++) {
    await sleep(150);
    try {
      if (!debugPort && fs.existsSync(dir + '/DevToolsActivePort')) debugPort = fs.readFileSync(dir + '/DevToolsActivePort', 'utf8').split('\n')[0].trim();
      if (!debugPort) continue;
      const list = await (await fetch('http://127.0.0.1:' + debugPort + '/json/list')).json();
      const page = list.find(x => x.type === 'page' && x.webSocketDebuggerUrl);
      if (page) wsUrl = page.webSocketDebuggerUrl;
    } catch (e) {}
  }
  if (!wsUrl) { proc.kill(); throw new Error('chrome debug port missing'); }
  const ws = new WebSocket(wsUrl);
  await new Promise((res, rej) => { ws.onopen = res; ws.onerror = rej; });
  let id = 0;
  const pending = new Map();
  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.id && pending.has(msg.id)) { pending.get(msg.id)(msg); pending.delete(msg.id); }
  };
  const send = (method, params={}) => new Promise((res) => {
    const n = ++id; pending.set(n, res); ws.send(JSON.stringify({id: n, method, params}));
  });
  await send('Page.enable');
  await send('Emulation.setDeviceMetricsOverride', {width: Number(width), height: 932, deviceScaleFactor: 1, mobile: true});
  await send('Page.navigate', {url});
  await sleep(1800);
  const ev = async (expr) => {
    const got = await send('Runtime.evaluate', {expression: expr, returnByValue: true, awaitPromise: true});
    if (got.result && got.result.exceptionDetails) throw new Error(JSON.stringify(got.result.exceptionDetails));
    return got.result.result.value;
  };
  const snap = async () => ev(`(() => {
    const main = document.querySelector('main');
    const rows = [...document.querySelectorAll('main .o')];
    const pressed = [...document.querySelectorAll('button[data-dir]')].filter(b => b.getAttribute('aria-pressed')==='true').map(b => b.dataset.dir);
    const title = document.querySelector('main h1');
    const tide = document.querySelector('main .td2');
    const res = document.querySelector('main .dres');
    const first = rows[0];
    return {
      text: main ? main.innerText : '',
      title: title ? title.innerText.trim() : '',
      unk: rows.filter(r => r.querySelector('.tg.unkq')).length,
      mid: rows.filter(r => r.querySelector('.tg.MID')).length,
      rows: rows.length,
      pressed,
      overflow: document.documentElement.scrollWidth - document.documentElement.clientWidth,
      buttons: [...document.querySelectorAll('button[data-dir]')].map(b => b.innerText.trim()),
      filterTop: (() => { const b = document.querySelector('button[data-dir=all]'); return b ? b.getBoundingClientRect().top : 9999; })(),
      tideTop: tide ? tide.getBoundingClientRect().top : 9999,
      resTop: res ? res.getBoundingClientRect().top : 9999,
      listTop: first ? first.getBoundingClientRect().top : 9999,
      tideText: tide ? tide.innerText : '',
      hasSum: !!document.querySelector('table.dsum'),
      cols: [...document.querySelectorAll('table.dsum tbody tr')].map(tr => {
        const count = tr.children[1], total = tr.children[2];
        if (!count || !total) return null;
        const a = (count.querySelector('.two') || count).getBoundingClientRect();
        const ink = total.getBoundingClientRect();
        return {gap: ink.left + 6 - a.right, countClip: count.scrollWidth - count.clientWidth, totalClip: total.scrollWidth - total.clientWidth};
      }).filter(Boolean),
    };
  })()`);
  const out = {start: await snap()};
  const click = async (dir) => {
    const ms = await ev(`(() => { const t0 = performance.now(); const b = document.querySelector('button[data-dir="${dir}"]'); b.click(); return performance.now() - t0; })()`);
    await sleep(50);
    return {ms, snap: await snap()};
  };
  out.buy = await click('BUY');
  out.sell = await click('SELL');
  out.res = await click('res');
  out.all = await click('all');
  out.big = await click('big');
  const shot = await send('Page.captureScreenshot', {format: 'png'});
  if (process.env.SHOT) fs.writeFileSync(process.env.SHOT, Buffer.from(shot.result.data, 'base64'));
  await send('Page.navigate', {url: url.replace('view=d', 'view=o')});
  await sleep(1200);
  out.options = await ev(`(() => ({text: document.querySelector('main').innerText, overflow: document.documentElement.scrollWidth - document.documentElement.clientWidth}))()`);
  ws.close(); proc.kill();
  process.stdout.write(JSON.stringify(out));
})().catch((err) => { console.error(err); process.exit(1); });
"""


def _chrome() -> str:
    for name in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser"):
        path = shutil.which(name)
        if path:
            return path
    pytest.fail("headless Chrome is required")


def _run(payload, width, shot=None):
    Handler.payload = payload
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = 19000 + (threading.get_ident() % 1000)
    env = dict(**{k: v for k, v in __import__("os").environ.items()})
    env["CHROME"] = _chrome()
    if shot:
        env["SHOT"] = str(shot)
    proc = None
    try:
        for _attempt in range(2):
            proc = subprocess.run(
                ["node", "-e", NODE, str(port), f"http://127.0.0.1:{srv.server_port}/new?view=d", str(width)],
                capture_output=True, text=True, timeout=70, env=env,
            )
            if proc.returncode == 0 or "chrome debug port missing" not in (proc.stderr or ""):
                break
    finally:
        srv.shutdown()
        srv.server_close()
    assert proc is not None and proc.returncode == 0, (proc.stderr or proc.stdout) if proc else "chrome did not start"
    return json.loads(proc.stdout)


def test_dark_direction_filters_resolution_and_phone_width(tmp_path):
    shot = tmp_path / "dark-430.png"
    got = _run(PAYLOAD, 430, shot)
    start = got["start"]
    assert start["pressed"] == ["all"]
    assert start["title"] == "暗池"
    assert start["unk"] >= 1 and start["mid"] >= 1
    assert start["buttons"] == ["全部", "BULL", "BEAR", "分辨率", "异常"]
    assert "MID" not in start["buttons"]
    assert "异常大单" not in start["text"] and "暗池价位" not in start["text"]
    assert "今天还没有" not in start["text"]
    assert start["text"].count("?") >= 1 and "没有有效报价" in start["text"]
    assert "BULL" in start["tideText"] and "BEAR" in start["tideText"]
    assert "QQQ" in start["tideText"] and "SPY" in start["tideText"]
    assert "分辨率 75%（笔）/ 62%（金额）" in start["text"]
    assert start["hasSum"] is False
    assert start["overflow"] <= 1
    assert start["tideTop"] < start["filterTop"] < start["resTop"] < start["listTop"]
    assert start["filterTop"] < 280
    assert shot.exists() and shot.stat().st_size > 1000

    assert got["buy"]["snap"]["unk"] == 0 and got["buy"]["snap"]["rows"] == 1
    assert got["sell"]["snap"]["unk"] == 0 and got["sell"]["snap"]["rows"] == 1
    assert got["res"]["snap"]["hasSum"] is True
    assert got["res"]["snap"]["unk"] >= 1 and got["res"]["snap"]["mid"] >= 1
    assert "QQQ" in got["res"]["snap"]["text"] and "SPY" in got["res"]["snap"]["text"]
    assert got["res"]["snap"]["cols"] and all(c["gap"] >= 4 and c["countClip"] <= 1 and c["totalClip"] <= 1 for c in got["res"]["snap"]["cols"])
    assert got["all"]["snap"]["unk"] >= 1 and got["all"]["snap"]["mid"] >= 1 and got["all"]["snap"]["pressed"] == ["all"]
    assert got["all"]["snap"]["hasSum"] is False
    assert got["big"]["snap"]["pressed"] == ["big"]
    assert got["big"]["snap"]["rows"] == 0
    assert "异常大单" not in got["big"]["snap"]["text"]
    for key in ("buy", "sell", "res", "all", "big"):
        assert got[key]["ms"] < 200, key

    assert "分辨率 43%（笔）/ 43%（金额）" in got["options"]["text"]
    assert "分辨率 100%" not in got["options"]["text"]
    assert got["options"]["overflow"] <= 1


def test_dark_filter_switch_stays_under_200ms_on_a_full_day():
    got = _run(_many_dark(), 430)
    assert got["buy"]["ms"] < 200
    assert got["buy"]["snap"]["unk"] == 0
    assert got["all"]["snap"]["unk"] >= 1
    assert got["start"]["overflow"] <= 1
    assert "异常大单" not in got["start"]["text"]
    assert got["start"]["buttons"] == ["全部", "BULL", "BEAR", "分辨率", "异常"]
    assert got["start"]["mid"] >= 1 and got["start"]["unk"] >= 1


def test_unusual_prints_are_only_on_the_top_abnormal_button():
    payload = dict(PAYLOAD)
    payload["dark"] = list(DARK) + [{
        "id": "big1", "ns": 5, "time": "10:00:05", "ticker": "QQQ", "price": 401.0,
        "money": 12_000_000,
        "dpim": {"front": "BUY", "reason_zh": "卖价成交", "session": "regular"},
        "dark": {"dir": "buy"},
    }]
    got = _run(payload, 430)
    assert "异常大单" not in got["start"]["text"]
    assert got["start"]["buttons"][-1] == "异常"
    assert got["start"]["rows"] == 5
    assert got["big"]["snap"]["pressed"] == ["big"]
    assert got["big"]["snap"]["rows"] == 1
    assert "1,200 万" in got["big"]["snap"]["text"]
    assert "异常大单" not in got["big"]["snap"]["text"]
