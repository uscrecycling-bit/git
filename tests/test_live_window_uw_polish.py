"""UW 细节与顶栏精简：去掉重复「单腿」、超大单移入筛选、字/声音收进筛选、藏借贷、追价/砸盘连击、暗池延迟上报、Breakeven / OTM%。"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from quant_lab import live_tape as lt  # noqa: E402

HTML = (ROOT / "scripts" / "live_window.html").read_text(encoding="utf-8")
MIN = 60 * 1_000_000_000
NAV = HTML[HTML.index("<nav>"):HTML.index("</nav>")]
PRIMARY = NAV[:NAV.index('id="fmore"')]
DRAWER = NAV[NAV.index('id="fmore"'):]


def order(ticker, exp, strike, right, ns, price, side="bull", money=2_000_000):
    return {"ticker": ticker, "ns": ns, "side": side, "money": money, "multi": False, "name": "Single Call",
            "legs": [{"exp": exp, "strike": strike, "right": right, "money": price * 100 * 10, "size": 10}]}


# ---------- 1. 顶栏精简 ----------
def test_duplicate_single_button_removed_only_oneleg_remains():
    assert 'id="single"' not in HTML and ">单腿</button>" not in HTML
    assert HTML.count(">仅单腿</button>") == 1
    assert "solo" not in HTML


def test_ultra_moved_into_drawer_and_actionable_stays_primary():
    assert 'id="ultra"' not in PRIMARY and 'id="ultra"' in DRAWER
    assert "纯金额≥1000万" in DRAWER
    assert 'id="act"' in PRIMARY and "异常大单" in PRIMARY and 'id="top"' in PRIMARY


def test_font_and_sound_live_in_drawer_on_desktop_and_mobile():
    for bid in ('id="size"', 'id="sound"', 'id="nobox"', 'id="noidx"', 'id="nofr"', 'id="oneleg"', 'id="byamt"', 'id="detail"', 'id="pick"'):
        assert bid in DRAWER and bid not in PRIMARY, bid
    assert 'id="filters"' in PRIMARY
    # 桌面端筛选抽屉默认收起，点「筛选」展开
    assert "#fmore{display:contents}" not in HTML
    assert "nav.fopen #fmore{display:flex" in HTML


# ---------- 2. 藏借贷 ----------
def test_box_spread_detection():
    assert lt.is_box_spread({"name": "箱式，借贷用"})
    assert lt.is_box_spread({"name": "x", "name_en": "Box Spread"})
    assert lt.is_box_spread({"name": "残缺箱式"})
    assert not lt.is_box_spread({"name": "单腿看涨", "name_en": "Single Call"})


def test_demo_box_hidden_by_default_and_toggle_persisted():
    import live_window as lw
    s = lw.Demo().state()
    boxes = [o for o in s["options"] if o["is_box_spread"]]
    assert boxes and all(o["ticker"] == "SPX" and len(o["legs"]) == 4 for o in boxes)
    assert all("is_box_spread" in o for o in s["options"])
    assert "let hideBox=true" in HTML and "localStorage.getItem('hide_box')!=='0'" in HTML
    assert "localStorage.setItem('hide_box'" in HTML
    assert "hideBox&&r.is_box_spread" in HTML and ">藏借贷</button>" in HTML


# ---------- 3. 追价 / 砸盘连击 ----------
def test_repeat_trend_up_down_flat():
    base = 1_000_000_000_000
    up = [order("NVDA", "2027-01-15", 155, "C", base + i * 3 * MIN, p) for i, p in enumerate((8.1, 8.1, 8.9))]
    dn = [order("SPY", "2027-01-15", 590, "P", base + i * 3 * MIN, p) for i, p in enumerate((9.6, 9.2, 8.75))]
    flat = [order("TSLA", "2027-01-15", 440, "P", base + i * 3 * MIN, 22.0, "bear") for i in range(3)]
    zig = [order("QQQ", "2027-01-15", 520, "C", base + i * 3 * MIN, p) for i, p in enumerate((5.0, 6.0, 5.5))]
    lt.mark_repeat_flow(up + dn + flat + zig)
    assert all(o["repeat_trend"] == "up" and o["repeat_label"] == "↑ 追价连击 x3" for o in up)
    assert all(o["repeat_trend"] == "down" and o["repeat_label"] == "↓ 砸盘连击 x3" for o in dn)
    assert all(o["repeat_trend"] == "" and o["repeat_label"] == "连击 x3" for o in flat)
    assert all(o["repeat_trend"] == "" and o["repeat_label"] == "连击 x3" for o in zig)
    assert lt.repeat_trend_of([1.0]) == "" and lt.repeat_trend_of([1.0, None]) == ""


def test_demo_has_ascending_and_descending_repeats_and_card_fields():
    import live_window as lw
    d = lw.Demo()
    s = d.state()
    ups = [o for o in s["options"] if o["repeat_trend"] == "up"]
    downs = [o for o in s["options"] if o["repeat_trend"] == "down"]
    assert ups and all("追价连击 x" in o["repeat_label"] for o in ups)
    assert downs and all("砸盘连击 x" in o["repeat_label"] for o in downs)
    card = d.card(ups[0]["id"])
    assert card["repeat_trend"] == "up" and "追价连击" in card["repeat_label"]
    assert "repeat_trend" in HTML and '.pill.rep.up' in HTML and '.pill.rep.down' in HTML


# ---------- 4. 暗池延迟上报 ----------
def test_dark_delay_fields():
    ns = 1_000_000_000_000
    assert lt.dark_delay_fields({"ns": ns, "report_ns": ns + 45 * MIN})["delay_label"] == "延迟上报 +45m"
    assert lt.dark_delay_fields({"ns": ns, "report_ns": ns + 2 * MIN})["is_delayed"] is False
    late = lt.dark_delay_fields({"ns": ns, "conditions": ["@", "Z"]})
    assert late["is_delayed"] and late["delay_label"] == "延迟上报"
    assert lt.dark_delay_fields({"ns": ns, "conditions": ["@"]})["is_delayed"] is False
    assert lt.dark_delay_fields({"ns": ns})["report_delay_min"] is None


def test_demo_delayed_dark_row_and_ticket():
    import live_window as lw
    d = lw.Demo()
    rows = [r for r in d.state()["dark"] if r["is_delayed"]]
    assert rows and rows[0]["delay_label"] == "延迟上报 +45m" and rows[0]["report_delay_min"] == 45.0
    assert "延迟上报 +45m" in d.dark_ticket(rows[0]["id"])
    assert "延迟上报" in HTML and "r.is_delayed" in HTML


# ---------- 5. Breakeven / OTM% ----------
def test_breakeven_fields_call_and_put():
    c = lt.breakeven_fields("C", 450.0, 20.0, 432.0)
    assert c["breakeven"] == 470.0 and c["moneyness_label"] == "OTM 4.2%" and c["breakeven_move"] == "需涨 +8.8%"
    p = lt.breakeven_fields("P", 400.0, 10.0, 432.0)
    assert p["breakeven"] == 390.0 and p["moneyness_label"] == "OTM 7.4%" and p["breakeven_move"] == "需跌 -9.7%"
    itm = lt.breakeven_fields("C", 400.0, 40.0, 432.0)
    assert itm["moneyness_label"] == "ITM 7.4%"
    assert lt.breakeven_fields("C", 432.5, 5.0, 432.0)["moneyness_label"] == "ATM"
    assert lt.breakeven_fields("C", 450.0, 20.0, None)["breakeven"] == 470.0


def test_demo_cards_and_rows_carry_breakeven():
    import live_window as lw
    d = lw.Demo()
    s = d.state()
    singles = [o for o in s["options"] if len(o["legs"]) == 1]
    assert singles and all("breakeven" in l and "moneyness_label" in l for o in singles for l in o["legs"])
    card = d.card(singles[0]["id"])
    assert card["legs"][0]["breakeven"] is not None
    multi = [o for o in s["options"] if len(o["legs"]) > 1]
    assert multi and all("breakeven" in l for l in d.card(multi[0]["id"])["legs"])
    assert "Breakeven" in HTML and "OTM" in HTML


def test_english_abbreviations_preserved_and_encoding():
    raw = (ROOT / "scripts" / "live_window.html").read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    assert ("<" + chr(92) + "/script>") not in HTML
    for keep in ("Call Wall", "Put Wall", "Gamma Flip", "Breakeven", "Vol>OI", "Call", "Put"):
        assert keep in HTML, keep
    assert len(re.findall(r"<script>(.*?)<\/script>", HTML, re.S)) == 1


def test_frozen_modules_untouched():
    import subprocess
    out = subprocess.run(["git", "diff", "--name-only", "origin/main"], cwd=ROOT, capture_output=True, text=True).stdout
    for f in ("research/option_combo_v2_3.py", "research/option_combo_v2_1.py", "research/o03_option_flow.py", "research/o04_oi_behavior.py"):
        assert f not in out
