"""第一批窗口升级：免端口 Host、异常大单门槛校准、最热合约 Top 3、仅单腿 / 按金额 / 手机筛选条。"""
import http.client
import json
import re
import sys
import threading
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import live_window as lw  # noqa: E402

from quant_lab import alpaca_data as ad  # noqa: E402
from quant_lab import live_tape as lt  # noqa: E402

DAY = "2026-12-23"
BOUNDS = (pd.Timestamp(f"{DAY} 09:30", tz=ad.NY), pd.Timestamp(f"{DAY} 16:00", tz=ad.NY))


def make_tape() -> lt.Tape:
    t = lt.Tape(["SPY"])
    t.reset_stock(DAY, BOUNDS)
    t.reset_option(DAY, BOUNDS)
    t.paths = {"NVDA": pd.Series([200.0], index=[BOUNDS[0]]), "SPY": pd.Series([700.0], index=[BOUNDS[0]])}
    t.ratio = {"SPX": 10.0}
    return t


def make_leg(sym: str, price: float, size: int, side: str = "unk", multi: bool = False,
             at: str = "2026-12-23T15:00:00.123456789Z"):
    ns = lt.sides.trade_ns(at)
    k = lt.of.parse(sym)
    row = {"ns": ns, "time": pd.Timestamp(at).tz_convert(ad.NY).strftime("%H:%M:%S"), "ticker": lt.ROOT_OF[lt.of.OCC.match(sym)[1]],
           "right": k["right"], "strike": k["strike"], "exp": k["expiration"], "price": price, "size": size,
           "money": price * size * 100, "multi": multi, "symbol": sym, "side": side, "q": [price - 0.5, price, ns - 100_000_000],
           "deep": False, "how": "", "codes": "", "ultra": False}
    return (sym, ns, price, size), row


def get(port: int, path: str, host: str | None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.putrequest("GET", path, skip_host=True, skip_accept_encoding=True)
    if host is not None:
        c.putheader("Host", host)
    c.endheaders()
    r = c.getresponse()
    body = r.read()
    c.close()
    return r.status, body


class Server:
    def __enter__(self):
        self.s = lw.server(lw.Demo(), 0)
        threading.Thread(target=self.s.serve_forever, daemon=True).start()
        return self.s.server_port

    def __exit__(self, *a):
        self.s.shutdown()
        self.s.server_close()


def test_hosts_accept_portless_and_default_ports(monkeypatch):
    monkeypatch.setenv("WINDOW_HOST", "desktop-3oua9ad.tail014027.ts.net")
    h = lw.hosts(8765)
    for n in ("127.0.0.1", "localhost", "desktop-3oua9ad.tail014027.ts.net", "desktop-3oua9ad"):
        for form in (n, f"{n}:443", f"{n}:80", f"{n}:8765"):
            assert form in h, form
    assert "evil.example.com" not in h
    assert "desktop-3oua9ad.tail014027.ts.net:8766" not in h
    assert "desktop-3oua9ad.tail014027.ts.net.evil.com" not in h


def test_portless_tailscale_host_over_http(monkeypatch):
    monkeypatch.setenv("WINDOW_HOST", "desktop-3oua9ad.tail014027.ts.net")
    with Server() as port:
        for host in ("desktop-3oua9ad.tail014027.ts.net", "desktop-3oua9ad.tail014027.ts.net:443",
                     "DESKTOP-3OUA9AD.tail014027.ts.net", "localhost", f"localhost:{port}", "127.0.0.1:80"):
            assert get(port, "/", host)[0] == 200, host
            assert get(port, "/data", host)[0] == 200, host
        for host in ("evil.example.com", "evil.example.com:443", "desktop-3oua9ad.tail014027.ts.net.evil.com", None):
            assert get(port, "/data", host)[0] == 403, host


def test_tailscale_host_rejected_when_not_configured(monkeypatch):
    monkeypatch.delenv("WINDOW_HOST", raising=False)
    with Server() as port:
        assert get(port, "/", "localhost")[0] == 200
        assert get(port, "/", "desktop-3oua9ad.tail014027.ts.net")[0] == 403


def test_calibrated_actionable_thresholds():
    assert lt.actionable_min_money("SPX") == 10_000_000
    assert lt.actionable_min_money("RUT") == 10_000_000
    assert lt.actionable_min_money("QQQ") == 10_000_000
    assert lt.actionable_min_money("IBIT") == 10_000_000
    assert lt.actionable_min_money("MU") == 10_000_000


def test_top_contracts_groups_by_contract_and_ranks_by_usd():
    orders = [
        {"ns": 5, "side": "bull", "legs": [{"exp": "2027-01-15", "strike": 200.0, "right": "C", "money": 300_000}]},
        {"ns": 4, "side": "bull", "legs": [{"exp": "2027-01-15", "strike": 200.0, "right": "C", "money": 250_000}]},
        {"ns": 3, "side": "bear", "legs": [{"exp": "2027-01-15", "strike": 190.0, "right": "P", "money": 900_000}]},
        {"ns": 2, "side": "bear", "legs": [{"exp": "2027-02-19", "strike": 210.0, "right": "C", "money": 400_000},
                                          {"exp": "2027-02-19", "strike": 220.0, "right": "C", "money": 100_000}]},
        {"ns": 1, "side": "pin", "legs": [{"exp": "2027-03-19", "strike": 205.0, "right": "P", "money": 50_000}]},
    ]
    top = lt.top_contracts(orders)
    assert [c["label"] for c in top] == ["2027-01-15 190P", "2027-01-15 200C", "2027-02-19 210C"]
    assert top[1]["usd"] == 550_000 and top[1]["count"] == 2 and top[1]["bull_usd"] == 550_000 and top[1]["bias"] == "bull"
    assert top[0]["bear_usd"] == 900_000 and top[0]["bias"] == "bear"
    assert top[2]["usd"] == 400_000  # 组合单按每条腿自己的金额计入
    assert len(lt.top_contracts(orders, limit=10)) == 5


def test_state_option_total_has_top_contracts_and_dark_does_not():
    tape = make_tape()
    tape.options.add([
        make_leg("NVDA270115C00200000", 10.0, 2000, side="bull", at="2026-12-23T15:00:00.100000000Z"),
        make_leg("NVDA270115C00200000", 10.0, 1500, side="bull", at="2026-12-23T15:01:00.100000000Z"),
        make_leg("NVDA270115P00190000", 9.0, 3000, side="bear", at="2026-12-23T15:02:00.100000000Z"),
        make_leg("NVDA270219C00210000", 8.0, 2500, side="bull", at="2026-12-23T15:03:00.100000000Z"),
        make_leg("NVDA270319P00180000", 7.0, 2000, side="bear", at="2026-12-23T15:04:00.100000000Z"),
    ])
    tape.made = (-1, 0.0)
    s = tape.state()
    [nvda] = [b for b in s["option_total"] if b["ticker"] == "NVDA"]
    top = nvda["top_contracts"]
    assert len(top) == 3
    assert top[0]["label"] == "2027-01-15 200C" and top[0]["count"] == 2 and top[0]["usd"] == 3_500_000
    assert [c["usd"] for c in top] == sorted((c["usd"] for c in top), reverse=True)
    assert all({"expiry", "strike", "right", "usd", "count", "bull_usd", "bear_usd", "label", "bias"} <= set(c) for c in top)
    assert all("top_contracts" not in b for b in s["dark_total"])
    json.dumps(s)


def test_demo_state_top_contracts_and_actionable():
    s = lw.Demo().state()
    assert s["option_total"] and all(b["top_contracts"] for b in s["option_total"])
    assert all(len(b["top_contracts"]) <= 3 for b in s["option_total"])


def test_demo_has_actionable_above_10m_and_non_actionable_below_10m():
    """用户 2026-12-25：异常在 1000 万以上。演示里固定样本：1200 万 → 异常大单；480 万（其他条件相同）→ 不是。"""
    for _ in range(3):
        opts = lw.Demo().state()["options"]
        [big] = [o for o in opts if o["ticker"] == "NVDA" and o["legs"][0]["strike"] == 150.0]
        [small] = [o for o in opts if o["ticker"] == "TSLA" and o["legs"][0]["strike"] == 450.0]
        assert big["money"] == 12_000_000 and big["actionable"] is True
        assert small["money"] == 4_800_000 and small["actionable"] is False
        assert all(o["money"] >= 10_000_000 for o in opts if o["actionable"])


def test_html_new_controls_and_encoding():
    raw = (ROOT / "scripts" / "live_window.html").read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    html = raw.decode("utf-8")
    assert "<\\/script>" not in html
    for keep in ('id="top"', 'id="ultra"', 'id="act"', 'id="single"', 'id="detail"', 'id="pick"', 'id="size"', 'id="sound"', 'id="tabs"'):
        assert keep in html
    assert 'id="oneleg"' in html and ">仅单腿</button>" in html and "localStorage.setItem('oneleg'" in html
    assert "r.legs.length===1" in html
    assert 'id="byamt"' in html and ">按金额</button>" in html and "localStorage.setItem('byamt'" in html
    assert 'id="filters"' in html and "筛选" in html and 'id="fbadge"' in html and 'id="fmore"' in html
    assert "@media(max-width:640px)" in html
    assert "top_contracts" in html and "最热合约" in html
    assert len(re.findall(r"<script>(.*?)</script>", html, re.S)) == 1
