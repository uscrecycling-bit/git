import importlib.util
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("push_cloudflare_snapshot", ROOT / "scripts" / "push_cloudflare_snapshot.py")
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)

DARK = """日期,时间,代码,时段,价格,股数,成交额,条件码,作废,买价,卖价,推断方向
2026-12-24,09:31:12.118,AAPL,盘中,343.50,2927,1005438,@,,343.46,343.59,偏卖
2026-12-24,20:05:00.000,AAPL,夜盘,344.00,3000,1500000,@,,343.90,344.10,偏买
2026-12-24,10:00:00.000,MSFT,盘中,400.00,3000,1200000,@,,, , 
2026-12-24,10:01:00.000,MSFT,盘中,401.00,3000,1203000,@,,400.00,400.50,
2026-12-24,10:02:00.000,MSFT,盘中,399.00,3000,1197000,@,,399.50,400.50,
2026-12-24,10:03:00.000,MSFT,盘中,399.00,3000,5000000,@,,398.00,400.00,偏买
2026-12-24,10:04:00.000,NVDA,盘中,100.00,20000,2000000,@,,99.00,101.00,偏买
"""

TICKETS_HEADER = "日期,时间,代码,单子,标注,合计金额,现价,腿数,合约,完整单子\n"


def ticket(label, legs, body, order="Call", premium="2000000"):
    body = body.replace('"', '""')
    return f'2026-12-24,10:00:00.000,NVDA,{order},{label},{premium},140.0,{legs},NVDA270116C00150000,"{body}"\n'


def test_darkpool_preserves_recorded_direction_and_fills_empty_from_nbbo():
    payload, stats = mod.build_darkpool_payload(DARK, "2026-12-24")
    sides = {r["time"]: r["side"] for r in payload["rows"]}
    assert sides["09:31:12.118"] == "SELL"
    assert sides["20:05:00.000"] == "BUY"
    assert sides["10:01:00.000"] == "BUY"  # empty direction, price above mid
    assert sides["10:02:00.000"] == "SELL"  # empty direction, price below mid
    assert "10:00:00.000" not in sides  # empty direction and no quote: not invented
    assert sides["10:03:00.000"] == "BUY"  # recorded direction kept even though price < mid
    assert stats["recorded"] == 4 and stats["nbbo"] == 2 and stats["unknown"] == 1
    assert stats["below_min"] == 0
    # newest first, overnight 20:xx ahead of morning prints
    assert payload["rows"][0]["time"] == "10:04:00.000"
    assert payload["rows"][-1]["time"] == "20:05:00.000" and payload["rows"][-1]["delayed"] is True
    assert payload["data_date"] == "2026-12-24"
    board = {b["symbol"]: b for b in payload["board"]["rows"]}
    assert board["AAPL"]["buyTrades"] == 1 and board["AAPL"]["sellTrades"] == 1


def test_options_preserve_labels_and_recover_unclear_from_legs():
    text = TICKETS_HEADER + "".join([
        ticket("BULLISH | MID-TERM", 1, "NVDA CALL\n🟢 BUY 10x 01/16/27 150 Call @2.00\n   ASK | Bid 1.90 / Ask 2.00"),
        ticket("BEARISH | MID-TERM", 1, "NVDA CALL\n🔴 SELL 10x 01/16/27 150 Call @1.90\n   BID | Bid 1.90 / Ask 2.00"),
        ticket("UNCLEAR | MID-TERM", 1, "NVDA PUT\n🟢 SELL 10x 01/16/27 150 Put @2.00\n   BID | Bid 2.00 / Ask 2.10", order="Combo leg (others not seen)"),
        ticket("UNCLEAR | MID-TERM", 1, "NVDA CALL\n⚪ ? 10x 01/16/27 150 Call @1.95\n   MID | Bid 1.90 / Ask 2.00"),
        ticket("UNCLEAR | MID-TERM", 2, "NVDA Call Spread\n🟢 BUY 10x 01/16/27 150 Call @2.00\n   ASK |\n🔴 SELL 10x 01/16/27 155 Call @1.00\n   BID |", order="Call Spread"),
        ticket("UNCLEAR | MID-TERM", 1, "NVDA CALL\n⚪ ? 10x 01/16/27 150 Call @1.95"),
        ticket("NEUTRAL | SHORT-TERM", 2, "NVDA Call Spread", order="Call Spread"),
    ])
    payload, stats = mod.build_options_payload(text, None, "2026-12-24")
    tones = [r["tone"] for r in payload["rows"]]
    assert tones.count("BULL") == 2  # recorded BULLISH + recovered SELL Put leg
    assert tones.count("BEAR") == 1
    assert tones.count("NEUT") == 2  # MID single leg + recorded NEUTRAL
    assert tones.count("?") == 2  # mixed spread legs + no quote
    assert stats["recorded"] == 3 and stats["legs"] == 1 and stats["mid"] == 1 and stats["unknown"] == 2
    assert payload["total"] == 7
    assert payload["board"]["rows"][0]["symbol"] == "NVDA"


def test_missing_key_is_non_fatal(monkeypatch, capsys):
    monkeypatch.delenv("SQRC_CF_INGEST_KEY", raising=False)
    assert mod.main([]) == 0
    assert "not set" in capsys.readouterr().out


def test_network_error_is_non_fatal(monkeypatch, tmp_path):
    base = tmp_path / "private" / "darkpool_trades"
    base.mkdir(parents=True)
    (base / "2026-12-24.csv").write_text(DARK, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SQRC_CF_INGEST_KEY", "dummy")
    monkeypatch.setenv("SQRC_CF_WEB_URL", "http://127.0.0.1:9")
    assert mod.main([]) == 0


def test_posts_batch_with_header(monkeypatch, tmp_path):
    base = tmp_path / "private" / "darkpool_trades"
    base.mkdir(parents=True)
    (base / "2026-12-24.csv").write_text(DARK, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SQRC_CF_INGEST_KEY", "dummy")
    seen = {}

    def fake_post(snapshots, key, base_url):
        seen["targets"] = [s["target"] for s in snapshots]
        seen["key"] = key
        return 200, '{"ok":true}'

    monkeypatch.setattr(mod, "post_snapshots", fake_post)
    assert mod.main([]) == 0
    assert seen == {"targets": ["darkpool"], "key": "dummy"}
