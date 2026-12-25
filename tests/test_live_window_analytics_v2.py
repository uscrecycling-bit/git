"""实时窗口分析 v2：暗池关键价位、盘中净流、连击、排除指数/藏场内展期、期权墙。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from quant_lab import live_tape as lt  # noqa: E402

HTML = (ROOT / "scripts" / "live_window.html").read_text(encoding="utf-8")
MIN = 60 * 1_000_000_000


def order(ticker, exp, strike, right, ns, side="bull", money=2_000_000, multi=False, name="单腿"):
    return {"ticker": ticker, "ns": ns, "side": side, "money": money, "multi": multi, "name": name,
            "legs": [{"exp": exp, "strike": strike, "right": right, "money": money}]}


# ---------- 1. 暗池关键价位 ----------
def test_dark_levels_cluster_and_rank_by_usd():
    rows = [
        {"price": 100.00, "size": 20_000, "money": 2_000_000},
        {"price": 100.04, "size": 30_000, "money": 3_001_200},
        {"price": 101.50, "size": 10_000, "money": 1_015_000},
        {"price": 98.00, "size": 50_000, "money": 4_900_000},
        {"price": 98.02, "size": 10_000, "money": 980_200},
    ]
    lv = lt.dark_top_levels(rows, spot=100.0)
    assert [x["count"] for x in lv] == [2, 2, 1]
    assert lv[0]["usd"] == pytest.approx(5_880_200)
    assert lv[0]["shares"] == 60_000
    assert lv[0]["price"] == pytest.approx(98.0, abs=0.02)
    assert lv[0]["pct_vs_spot"] == pytest.approx(-2.0, abs=0.05)
    assert lv[1]["price"] == pytest.approx(100.024, abs=0.01)
    assert set(lv[0]) == {"price", "usd", "shares", "count", "pct_vs_spot"}


def test_dark_levels_top5_and_small_price_step_and_no_spot():
    rows = [{"price": 10 + i * 0.5, "size": 1000 * (i + 1), "money": (10 + i * 0.5) * 1000 * (i + 1)} for i in range(8)]
    lv = lt.dark_top_levels(rows, spot=None)
    assert len(lv) == 5
    assert lv[0]["usd"] >= lv[-1]["usd"]
    assert all(x["pct_vs_spot"] is None for x in lv)
    assert lt.dark_level_step(15) == 0.05
    assert lt.dark_level_step(50) == 0.10
    assert lt.dark_level_step(400) == pytest.approx(0.4)
    assert lt.dark_top_levels([]) == []


def test_state_dark_total_has_top_levels():
    sys.path.insert(0, str(ROOT / "scripts"))
    import live_window as lw
    d = lw.Demo()
    s = d.state()
    assert s["dark_total"]
    for b in s["dark_total"]:
        assert "top_levels" in b and len(b["top_levels"]) <= 5
    assert any(len(b["top_levels"]) >= 2 for b in s["dark_total"])


# ---------- 3. 连击 ----------
def test_repeat_flow_same_contract_within_15_minutes():
    base = 1_000_000_000_000
    a = order("TSLA", "2027-01-15", 440, "P", base, "bear")
    b = order("TSLA", "2027-01-15", 440, "P", base + 5 * MIN, "bear")
    c = order("TSLA", "2027-01-15", 440, "P", base + 12 * MIN, "bear")
    far = order("TSLA", "2027-01-15", 440, "P", base + 60 * MIN, "bear")
    other = order("TSLA", "2027-01-15", 450, "P", base + 1 * MIN, "bear")
    lt.mark_repeat_flow([a, b, c, far, other])
    assert a["repeat_count"] == 3 and b["repeat_label"] == "连击 x3" and c["repeat_count"] == 3
    assert far["repeat_count"] == 0 and far["repeat_label"] == ""
    assert other["repeat_count"] == 0


def test_repeat_flow_requires_matching_direction_when_directional():
    base = 5_000_000_000_000
    a = order("NVDA", "2027-01-15", 150, "C", base, "bull")
    b = order("NVDA", "2027-01-15", 150, "C", base + MIN, "bear")
    c = order("NVDA", "2027-01-15", 150, "C", base + 2 * MIN, "unk")
    lt.mark_repeat_flow([a, b, c])
    assert a["repeat_count"] == 2  # 与方向不明的 c 算同一合约连击
    assert b["repeat_count"] == 2
    assert c["repeat_count"] == 3


def test_demo_has_repeat_badge_data_and_card():
    import live_window as lw
    d = lw.Demo()
    s = d.state()
    reps = [o for o in s["options"] if o.get("repeat_count", 0) >= 2]
    ok = lambda o: o["repeat_label"] in {f"{w} x{o['repeat_count']}" for w in ("连击", "↑ 追价连击", "↓ 砸盘连击")}  # noqa: E731
    assert reps and all(ok(o) for o in reps)
    flat = [o for o in reps if o["ticker"] == "TSLA" and o["legs"][0]["strike"] == 440.0]
    assert flat and all(o["repeat_label"] == f"连击 x{o['repeat_count']}" for o in flat)  # 成交价不变 → 普通连击
    card = d.card(reps[0]["id"])
    assert card["repeat_count"] >= 2 and card["repeat_label"].endswith(f"连击 x{card['repeat_count']}")
    assert all("repeat_count" in o for o in s["options"])


# ---------- 4. 排除指数 / 藏场内展期 ----------
def test_floor_roll_and_index_flags():
    assert lt.is_floor_or_roll({"how": "FLOOR", "legs": []})
    assert lt.is_floor_or_roll({"how": "", "cond_tags": ["对敲 CROSS"], "legs": []})
    assert lt.is_floor_or_roll({"how": "", "name": "Call Diagonal / Roll", "legs": []})
    assert lt.is_floor_or_roll({"how": "", "name": "看跌对角或移仓", "legs": []})
    assert lt.is_floor_or_roll({"how": "", "tag": "展期", "legs": []})
    assert not lt.is_floor_or_roll({"how": "SWEEP", "name": "单腿", "legs": [{"how": "SWEEP"}]})
    assert {"SPX", "SPXW", "VIX", "NDX", "RUT", "XSP"} <= lt.INDEX_TICKERS
    assert "SPY" not in lt.INDEX_TICKERS


def test_slim_order_exposes_flags():
    import live_window as lw
    d = lw.Demo()
    s = d.state()
    assert all("floor_roll" in o and "is_index" in o for o in s["options"])
    assert any(o["is_index"] for o in s["options"])
    assert any(o["floor_roll"] for o in s["options"])


def test_html_filters_persist_and_mobile_badge():
    assert 'id="noidx"' in HTML and "排除指数" in HTML
    assert 'id="nofr"' in HTML and "藏场内/展期" in HTML
    assert "localStorage.setItem('no_idx'" in HTML and "localStorage.setItem('no_floor_roll'" in HTML
    assert "noIdx,noFR" in HTML  # 计入手机「筛选」徽标
    fmore = HTML[HTML.index('id="fmore"'):HTML.index("</nav>")]
    assert 'id="noidx"' in fmore and 'id="nofr"' in fmore
    assert "noIdx&&IDX.has" in HTML and "noFR&&floorRoll" in HTML


# ---------- 2. 盘中净流 ----------
def test_html_net_premium_strip():
    assert 'id="netprem"' in HTML
    assert "function drawNet" in HTML
    assert "drawNet(s.options.filter(keep))" in HTML  # 跟随当前筛选
    assert "09:30" in HTML and "12:00" in HTML and "16:00" in HTML
    assert "r.side==='bull'||r.side==='bear'" in HTML


# ---------- 5. 期权墙 ----------
def test_load_gex_walls_from_repo_files(tmp_path):
    daily = tmp_path / "data" / "options_daily"
    daily.mkdir(parents=True)
    (daily / "2026-12-24.csv").write_text(
        "日期,代码,收盘,GEX,翻转位,call墙,put墙,ATM_IV,call_OI,put_OI,PC_OI,认购认沽量比,问题\n"
        "2026-12-24,TSLA,393.52,-100,390,400,350,0.2,1,1,1,1,\n"
        "2026-12-24,NVDA,141,,,,,,,,,,未平仓量几乎为 0\n", encoding="utf-8")
    chain = tmp_path / "data" / "options_chain"
    chain.mkdir()
    (chain / "SPX.csv").write_text(
        "日期,现价,看涨未平仓,看跌未平仓,PC未平仓,看涨成交,看跌成交,PC成交,Call墙,Put墙,近月平值IV,GEX,合约数\n"
        "2026-12-25,7430.9,1,1,1,1,1,1,8000,7000,0.1,500,10\n", encoding="utf-8")
    w = lt.load_gex_walls(tmp_path)
    assert w["TSLA"]["call_wall"] == 400 and w["TSLA"]["put_wall"] == 350 and w["TSLA"]["gamma_flip"] == 390
    assert w["TSLA"]["regime"] == "负Gamma 放大" and w["TSLA"]["as_of"] == "2026-12-24"
    assert "NVDA" not in w
    assert w["SPX"]["call_wall"] == 8000 and w["SPX"]["gamma_flip"] is None and w["SPX"]["regime"] == "正Gamma 震荡"


def test_gex_json_overrides_and_missing_files_are_safe(tmp_path):
    assert lt.load_gex_walls(tmp_path) == {}
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "gex_levels.json").write_text(json.dumps({"as_of": "2026-12-25", "walls": {
        "SPY": {"spot": 600, "call_wall": 610, "put_wall": 590, "gamma_flip": 598, "net_gex": 1e9}}}), encoding="utf-8")
    w = lt.load_gex_walls(tmp_path)
    assert w["SPY"]["gamma_flip"] == 598 and w["SPY"]["regime"] == "正Gamma 震荡"
    (tmp_path / "data" / "gex_levels.json").write_text("{broken", encoding="utf-8")
    assert lt.load_gex_walls(tmp_path) == {}


def test_demo_state_has_walls_and_html_strip():
    import live_window as lw
    s = lw.Demo().state()
    walls = s["gex_walls"]
    for t in ("TSLA", "NVDA", "SPY", "SPX"):
        assert walls[t]["call_wall"] and walls[t]["put_wall"] and walls[t]["gamma_flip"]
    assert 'id="walls"' in HTML and "Call Wall" in HTML and "Put Wall" in HTML and "Gamma Flip" in HTML


def test_refresh_script_offline(tmp_path, monkeypatch):
    import refresh_gex_walls as rg
    rows = []
    for k in range(80, 125, 5):
        rows.append({"type": "call", "strike": float(k), "openInterest": 5000 if k == 110 else 1000, "impliedVolatility": 0.4, "dte": 20})
        rows.append({"type": "put", "strike": float(k), "openInterest": 6000 if k == 90 else 1000, "impliedVolatility": 0.4, "dte": 20})
    got = rg.walls_from_chain(rows, 100.0)
    assert got["call_wall"] == 110 and got["put_wall"] == 90
    assert rg.walls_from_chain([], 100.0) is None


# ---------- 页面 ----------
def test_html_dark_levels_and_repeat_badge_and_no_bom():
    raw = (ROOT / "scripts" / "live_window.html").read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    assert ("<" + chr(92) + "/script>") not in HTML
    assert "暗池关键价位" in HTML and "top_levels" in HTML and "距现价" in HTML
    assert "连击 x" in HTML and "pill rep" in HTML
    for keep in ("重点", "超大单", "异常大单", "仅单腿", "按金额", "详细", "最热合约", 'id="filters"'):
        assert keep in HTML


def test_frozen_modules_untouched():
    import subprocess
    out = subprocess.run(["git", "diff", "--name-only", "origin/main"], cwd=ROOT, capture_output=True, text=True).stdout
    for f in ("research/option_combo_v2_3.py", "research/option_combo_v2_1.py", "research/o03_option_flow.py", "research/o04_oi_behavior.py"):
        assert f not in out
