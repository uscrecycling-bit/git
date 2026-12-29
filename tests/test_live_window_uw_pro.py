"""SQRC看盘专业版：4 个底栏标签、排行 Top 5、Call/Put Wall 只读已有 OI、AI 对话层。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

HTML = (ROOT / "scripts" / "live_window.html").read_text(encoding="utf-8")


def test_five_tabs_and_rank_keeps_top5_and_totals():
    assert HTML.count("<script") == 1
    for label in (">Options<", ">排行<", ">Dark Pool<", ">Crypto<"):
        assert label in HTML
    assert 'data-t="r"' in HTML and 'data-t="a"' in HTML and ">报警<" not in HTML
    assert 'id="aibtn"' not in HTML and 'id="saichat"' in HTML and "function openAI(" in HTML
    assert 'id="opin"' not in HTML and 'id="qchips"' in HTML
    assert 'data-tab="o"' in HTML
    assert 'id="top5"' in HTML
    assert HTML.index('id="srank"') < HTML.index('id="top5"')
    assert "今日合计" in HTML and "偏多" in HTML and "偏空" in HTML
    assert "期权净流入 Top 5" in HTML and "暗池净流出 Top 5" in HTML
    assert 'data-q="dir"' in HTML and "明确方向" in HTML and ">0DTE<" in HTML
    assert "Opening" not in HTML.split('id="qchips"')[1].split("</div>")[0]
    assert "Leaderboard" not in HTML and "Hot · Unusual" not in HTML
    assert "Largest prints" not in HTML and "Price levels" not in HTML
    assert 'data-p="owall"' not in HTML and 'data-p="ohot"' not in HTML and 'data-p="o0"' not in HTML
    assert "get('chart')==='1'" in HTML
    assert "function paintTape(" in HTML and "vpad" in HTML
    assert "large_trades" in HTML and ".slice(0,10)" not in HTML.split("large_trades")[1][:400]
    assert "共 '+rows.length+' 笔'" in HTML
    assert 'id="cryptotide"' in HTML
    assert "加密净流入/出" not in HTML
    assert 'id="cryptolarge"' not in HTML
    assert 'id="tickchips"' not in HTML
    assert 'id="pickflag"' in HTML
    assert "function setPick(" in HTML
    assert "Notional" in HTML and "Delayed" in HTML
    assert 'id="tideQQQ"' in HTML and 'id="tideSPY"' in HTML and 'id="darkQQQ"' in HTML and 'id="darkSPY"' in HTML
    assert "tidePremium(s.options,'QQQ')" in HTML and "tidePremium(s.options,'SPY')" in HTML
    assert ".t5r.in .amt{color:var(--bull)}" in HTML
    assert "#dlist th,#dlist td{padding:0 3px;height:30px;font-size:12px" in HTML
    assert "#olist th,#olist td{padding:0 3px;height:30px;font-size:12px" in HTML
    assert "function optContract(" in HTML and "function cashSession(" in HTML
    assert "净流入" in HTML and "净流出" in HTML
    assert "const sess=cashSession();" in HTML


def test_oi_walls_use_chain_csv_and_leave_missing_blank():
    import live_window as lw

    got = lw.oi_walls_payload(["SPY", "ZZZZ"])
    assert got["scope"] == "nearest_60d"
    spy = got["walls"]["SPY"]
    assert spy["call_wall"] and spy["put_wall"] and spy["as_of"]
    miss = got["walls"]["ZZZZ"]
    assert miss["call_wall"] is None and miss["put_wall"] is None


def test_demo_data_includes_oi_walls_and_zero_dte():
    import live_window as lw

    src = lw.Demo()
    live = lw.live_state_payload(src)
    assert "oi_walls" in live and live["oi_walls"]["walls"]["QQQ"]["call_wall"]
    today = __import__("time").strftime("%Y-%m-%d")
    assert any(any(str(leg.get("exp") or "")[:10] == today for leg in (r.get("legs") or [])) for r in live["options"])


def test_crypto_live_aggregates_come_from_latest_not_disk(tmp_path, monkeypatch):
    import live_window as lw
    from quant_lab.crypto_live import CryptoRecorder

    monkeypatch.setenv("LIVE_WINDOW_CRYPTO_DIR", str(tmp_path / "crypto"))
    rec = CryptoRecorder(tmp_path, data_dir=tmp_path / "crypto", flush_every=1)
    rec.on_trade(_trade_row("BTC-USDT", "buy", 100.0, 500.0, "1"), 1_800_000_000.0)  # $50k
    rec.on_trade(_trade_row("BTC-USDT", "sell", 100.0, 200.0, "2"), 1_800_000_001.0)  # $20k
    rec.on_trade(_trade_row("BTC-USDT", "buy", 100_000.0, 1.5, "3"), 1_800_000_002.0)  # $150k
    rec.on_trade(_trade_row("ETH-USDT", "sell", 2_000.0, 40.0, "4"), 1_800_000_003.0)  # $80k
    rec.close()
    assert not list((tmp_path / "crypto").rglob("*.jsonl.zst"))
    payload = lw.crypto_payload()
    flow = payload["flow"]
    assert flow["BTCUSDT"]["buy"] == 200_000
    assert flow["BTCUSDT"]["sell"] == 20_000
    assert flow["ETHUSDT"]["sell"] == 80_000
    assert flow["ALL"]["net"] == 100_000
    assert payload["large_count"] == 1
    assert payload["flow_source"] == "binance-live"
    assert "structure" not in payload
    assert "function paintCryptoFlow(" in HTML and "usdSigned(net)" in HTML
    assert "net<0?'净流出':'净流入'" in HTML
    assert "crypto_public" not in HTML


def _trade_row(symbol, side, price, amount, trade_id):
    from types import SimpleNamespace
    return SimpleNamespace(symbol=symbol, side=side, price=price, amount=amount, id=trade_id, timestamp=1_800_000_000.0, exchange="BINANCE", raw={"m": side == "sell"})


def test_bot_proxy_fails_soft_and_data_still_works():
    import json
    import threading
    import urllib.error
    import urllib.request
    import live_window as lw

    code, kind, body = lw.bot_proxy("GET", "/api/health")
    assert code == 502 and "SQRC BOT 未连接" in body.decode()
    src = lw.Demo()
    srv = lw.server(src, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_port}"
    try:
        with urllib.request.urlopen(base + "/data", timeout=20) as r:
            assert r.status == 200
        try:
            urllib.request.urlopen(base + "/bot/api/health", timeout=8)
            raise AssertionError("bot proxy should fail soft")
        except urllib.error.HTTPError as e:
            assert e.code == 502
            doc = json.loads(e.read())
            assert doc["error"] == "SQRC BOT 未连接"
    finally:
        srv.shutdown()
        srv.server_close()
