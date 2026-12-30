"""Unit tests for live window O02 SQRC-OCIM V2.3.1 integration and detailed option order upgrades."""
from __future__ import annotations

import io
import json
import subprocess
import sys
import threading
import time
import unittest
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import live_window as lw  # noqa: E402
import option_trades_store as os_  # noqa: E402
from quant_lab import alpaca_data as ad  # noqa: E402
from quant_lab import live_tape as lt  # noqa: E402

DAY = "2026-12-23"
BOUNDS = (pd.Timestamp(f"{DAY} 09:30", tz=ad.NY), pd.Timestamp(f"{DAY} 16:00", tz=ad.NY))


def make_tape() -> lt.Tape:
    t = lt.Tape(["SPY"])
    t.reset_stock(DAY, BOUNDS)
    t.reset_option(DAY, BOUNDS)
    t.paths = {
        "NVDA": pd.Series([200.0], index=[BOUNDS[0]]),
        "SPY": pd.Series([700.0], index=[BOUNDS[0]]),
        "TSLA": pd.Series([430.0], index=[BOUNDS[0]]),
    }
    t.ratio = {"SPX": 10.0}
    return t


def make_leg(sym: str, price: float, size: int, side: str = "unk", multi: bool = True,
             at: str = "2026-12-23T15:00:00.123456789Z", **more):
    ns = lt.sides.trade_ns(at)
    k = lt.of.parse(sym)
    money = price * size * 100
    row = {
        "ns": ns, "time": "10:00:00", "ticker": lt.ROOT_OF[lt.of.OCC.match(sym)[1]],
        "right": k["right"], "strike": k["strike"], "exp": k["expiration"],
        "price": price, "size": size, "money": money, "multi": multi, "symbol": sym,
        "side": side, "q": [None, None, None], "deep": False, "how": "", "codes": "", "ultra": False,
    } | more
    return (sym, ns, price, size), row


def run_combine(tape: lt.Tape) -> list[dict]:
    tape.made = (-1, 0.0)
    tape.combine()
    return tape.orders


class TestOcimV231Integration(unittest.TestCase):
    def test_ocim_v231_loaded_readonly(self):
        self.assertTrue(lt.HAS_OCIM_V231)
        self.assertEqual(lt.ocim_v23.VERSION, "V2.3.1")

    def test_single_leg_high_confidence_with_fresh_quote_timestamp(self):
        tape = make_tape()
        sym = "NVDA270115C00200000"
        ns = lt.sides.trade_ns("2026-12-23T15:00:00.500000000Z")
        tape.volume[sym] = 15000
        tape.oi[sym] = 8000
        tape.options.add([make_leg(sym, 10.0, 20000, side="bull", multi=False,
                                   at="2026-12-23T15:00:00.500000000Z",
                                   q=[9.50, 10.00, ns - 120_000_000], how="SWEEP")])
        [o] = run_combine(tape)
        self.assertEqual(o["side"], "bull")
        self.assertEqual(o["confidence"], "HIGH")
        self.assertEqual(o["confidence_label"], "高")
        self.assertEqual(o["ocim_engine"], "O02-V2.3.1")

        s = tape.state()
        opt = s["options"][0]
        self.assertEqual(opt["confidence_label"], "高")
        self.assertTrue(opt["vol_gt_oi"])
        self.assertIn("扫单 SWEEP", opt["cond_tags"])
        leg = opt["legs"][0]
        self.assertEqual(leg["quote_text"], "Bid 9.50 / Ask 10.00")
        self.assertEqual(leg["quote_pos"], "靠近卖价")
        self.assertEqual(leg["quote_lag_ms"], 120)
        self.assertEqual(leg["quote_lag_text"], "+120ms")
        self.assertEqual(leg["day_vol"], 15000)
        self.assertEqual(leg["prev_oi"], 8000)
        self.assertTrue(leg["vol_gt_oi"])
        self.assertEqual(leg["moneyness"], "ATM")
        self.assertEqual(leg["dte"], 23)
        self.assertEqual(leg["spot"], 200.0)

        card = tape.card(o["id"])
        self.assertEqual(card["confidence_label"], "高")
        self.assertIsNotNone(card["payoff"])
        self.assertEqual(card["legs"][0]["quote_lag_ms"], 120)
        self.assertTrue(card["vol_gt_oi"])

    def test_quote_timestamp_missing_caps_confidence_at_medium(self):
        tape = make_tape()
        sym = "NVDA270115C00200000"
        tape.options.add([make_leg(sym, 10.0, 20000, side="bull", multi=False, q=[9.50, 10.00, None])])
        [o] = run_combine(tape)
        self.assertEqual(o["side"], "bull")
        self.assertNotEqual(o["confidence"], "HIGH")
        self.assertEqual(o["confidence"], "MEDIUM")
        self.assertEqual(o["confidence_label"], "中")
        self.assertIn("缺报价时间戳", o["reason"])

    def test_unclear_reasons_mid_no_quote_stale_stock_tied(self):
        # 1. True mid-price
        tape = make_tape()
        sym = "NVDA270115C00200000"
        ns = lt.sides.trade_ns("2026-12-23T15:00:00.500000000Z")
        tape.options.add([make_leg(sym, 10.0, 2000, side="mid", multi=False,
                                   at="2026-12-23T15:00:00.500000000Z",
                                   q=[9.80, 10.20, ns - 80_000_000])])
        [o_mid] = run_combine(tape)
        self.assertEqual(o_mid["side"], "mid")
        self.assertEqual(o_mid["confidence_label"], "无法判定")
        self.assertIn("真中间价 MID", o_mid["reason"])

        # 2. Missing quote
        tape2 = make_tape()
        tape2.options.add([make_leg(sym, 10.0, 2000, side="unk", multi=False, q=[None, None, None])])
        [o_nq] = run_combine(tape2)
        self.assertEqual(o_nq["side"], "unk")
        self.assertEqual(o_nq["confidence_label"], "无法判定")
        self.assertIn("缺盘口报价", o_nq["reason"])

        # 3. Stale quote (> 3000ms)
        tape3 = make_tape()
        tape3.options.add([make_leg(sym, 10.0, 20000, side="bull", multi=False,
                                    at="2026-12-23T15:00:00.500000000Z",
                                    q=[9.50, 10.00, ns - 8_000_000_000])])
        [o_st] = run_combine(tape3)
        self.assertEqual(o_st["side"], "unk")
        self.assertEqual(o_st["confidence_label"], "无法判定")
        self.assertIn("报价超时", o_st["reason"])

        # 4. Stock-tied hedge
        tape4 = make_tape()
        tape4.options.add([make_leg(sym, 10.0, 20000, side="bull", multi=False,
                                    at="2026-12-23T15:00:00.500000000Z",
                                    q=[9.50, 10.00, ns - 50_000_000], how="STOCK-TIED")])
        [o_st2] = run_combine(tape4)
        self.assertEqual(o_st2["side"], "unk")
        self.assertEqual(o_st2["confidence_label"], "无法判定")
        self.assertIn("带股对冲", o_st2["reason"])

    def test_combo_totals_and_payoff_with_ocim(self):
        tape = make_tape()
        ns = lt.sides.trade_ns("2026-12-23T15:00:00.500000000Z")
        a, b = "NVDA270115C00200000", "NVDA270115C00210000"
        # Bull Call Spread with fresh quotes
        tape.options.add([
            make_leg(a, 10.0, 1500, "mid", at="2026-12-23T15:00:00.500000000Z", q=[9.8, 10.05, ns - 100_000_000]),
            make_leg(b, 4.0, 1500, "mid", at="2026-12-23T15:00:00.500000000Z", q=[3.98, 4.2, ns - 100_000_000]),
        ])
        # Butterfly pin bet on SPY
        ns2 = lt.sides.trade_ns("2026-12-23T15:01:00.500000000Z")
        tape.options.add([
            make_leg("SPY270115C00690000", 16.05, 500, "bull", at="2026-12-23T15:01:00.500000000Z", q=[15.8, 16.05, ns2 - 90_000_000]),
            make_leg("SPY270115C00700000", 9.95, 1000, "bear", at="2026-12-23T15:01:00.500000000Z", q=[9.95, 10.20, ns2 - 90_000_000]),
            make_leg("SPY270115C00710000", 6.05, 500, "bull", at="2026-12-23T15:01:00.500000000Z", q=[5.8, 6.05, ns2 - 90_000_000]),
        ])
        orders = run_combine(tape)
        self.assertEqual(len(orders), 2)
        s = tape.state()
        by_ticker = {row["ticker"]: row for row in s["option_total"]}
        self.assertEqual(by_ticker["NVDA"]["bull"], 2.1e6)
        self.assertEqual(by_ticker["NVDA"]["combo"], 0.0)
        self.assertGreater(by_ticker["SPY"]["pin"], 0.0)

        nvda_order = next(o for o in orders if o["ticker"] == "NVDA")
        card = tape.card(nvda_order["id"])
        self.assertIsNotNone(card["payoff"])
        self.assertEqual([l["act"] for l in card["legs"]], ["买", "卖"])
        self.assertIn("跨腿 MLFT", card["cond_tags"])

    def test_reconcile_preserves_quote_time_and_lag_ms(self):
        tape = make_tape()
        sym = "NVDA270115C00200000"
        row_csv = dict(zip(
            os_.COLS,
            [DAY, "10:00:00.500", "NVDA", sym, "2027-01-15", "看涨", 200.0, 10.0, 2000, 2_000_000,
             "", "I", 9.60, 10.00, "看多", 12500, "SWEEP", "10:00:00.350", -150],
            strict=True,
        ))
        buf = io.BytesIO()
        pd.DataFrame([row_csv]).to_csv(buf, index=False)
        tape.archive = lambda box, day: buf.getvalue() if box == "option_trades" else None
        tape.sync()
        [o] = run_combine(tape)
        s = tape.state()
        leg = s["options"][0]["legs"][0]
        self.assertEqual(leg["quote_time"], "10:00:00.350")
        self.assertEqual(leg["quote_lag_ms"], 150)
        self.assertEqual(leg["quote_lag_text"], "+150ms")
        self.assertEqual(leg["day_vol"], 12500)

    def test_demo_http_server_endpoints_and_html_upgrades(self):
        srv = lw.server(lw.Demo(), 0)
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            url = f"http://127.0.0.1:{srv.server_port}"
            op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            html = op.open(url + "/old").read().decode("utf-8")
            self.assertIn("SQRC看盘", html)
            self.assertNotIn('id="detail"', html)
            self.assertIn("NEUT", html)
            self.assertIn("scrollCard", html)

            data = json.loads(op.open(url + "/data").read().decode("utf-8"))
            self.assertTrue(data["options"])
            self.assertTrue(data["option_total"])
            first_opt = data["options"][0]
            for key in ("confidence", "confidence_label", "reason", "legs", "cond_tags", "vol_gt_oi"):
                self.assertIn(key, first_opt)
            first_leg = first_opt["legs"][0]
            for key in ("bid", "ask", "quote_text", "quote_pos", "quote_time", "quote_lag_ms", "day_vol", "prev_oi", "vol_gt_oi", "dte", "moneyness"):
                self.assertIn(key, first_leg)

            card = json.loads(op.open(f"{url}/card/{first_opt['id']}").read().decode("utf-8"))
            self.assertNotIn("error", card)
            self.assertIn("confidence_label", card)
            self.assertTrue(card["legs"])
            self.assertIn("quote_lag_text", card["legs"][0])
        finally:
            srv.shutdown()
            srv.server_close()

    def test_frozen_o02_modules_untouched(self):
        out = subprocess.check_output(
            ["git", "status", "--porcelain", "research/option_combo_v2.py", "research/option_combo_v2_1.py", "research/option_combo_v2_3.py"],
            cwd=str(ROOT),
            text=True,
        )
        self.assertEqual(out.strip(), "")



def assess_leg(price=10.0, bid=9.5, ask=10.0, lag=120, how="", dte=23, moneyness="ATM", vol_gt_oi=False, prev_oi=8000):
    return {"price": price, "bid": bid, "ask": ask, "quote_lag_ms": lag, "how": how,
            "cond_tags": lt.cond_tags_of(how, False), "dte": dte, "moneyness": moneyness,
            "vol_gt_oi": vol_gt_oi, "prev_oi": prev_oi}


def assess_row(ticker="TSLA", side="bull", confidence="HIGH", money=13_000_000.0, multi=False, how="", legs=None, **more):
    legs = legs if legs is not None else [assess_leg(how=how)]
    return {"ticker": ticker, "side": side, "confidence": confidence, "money": money, "multi": multi, "how": how,
            "tag": lt.label(how) if how else "", "cond_tags": lt.cond_tags_of(how, multi),
            "vol_gt_oi": any(l["vol_gt_oi"] for l in legs), "legs": legs} | more


class TestActionableFilter(unittest.TestCase):
    """「异常大单」筛选：方向清晰、中/高置信、非场内/对敲、报价新鲜、金额按标的体量达标。"""

    def test_thresholds_by_underlying_class(self):
        self.assertEqual(lt.actionable_min_money("SPX"), 10_000_000)
        self.assertEqual(lt.actionable_min_money("NDXP"), 10_000_000)
        self.assertEqual(lt.actionable_min_money("SPY"), 10_000_000)
        self.assertEqual(lt.actionable_min_money("QQQ"), 10_000_000)
        self.assertEqual(lt.actionable_min_money("TSLA"), 1_000_000)
        self.assertEqual(lt.actionable_min_money("SPCX"), 10_000_000)

    def test_calibrated_etf_list(self):
        for t in ("SPY", "QQQ", "IWM", "SMH", "TLT", "GLD", "SLV", "XLF", "XLE", "XLK", "ARKK", "HYG"):
            self.assertEqual(lt.actionable_min_money(t), 10_000_000, t)
        for t in ("SPX", "NDX", "RUT", "SPXW", "NDXP"):
            self.assertEqual(lt.actionable_min_money(t), 10_000_000, t)
        for t in ("NVDA", "AAPL", "MU", "tsla", "IBIT", "EEM"):
            self.assertEqual(lt.actionable_min_money(t), 1_000_000, t)

    def test_single_stock_high_or_medium_electronic_passes(self):
        ok, tags = lt._assess_actionable(assess_row(money=13_000_000))
        self.assertTrue(ok)
        self.assertIn("高置信", tags)
        self.assertIn("电子盘", tags)
        self.assertIn("金额达标", tags)
        self.assertIn("单腿主动", tags)
        ok, tags = lt._assess_actionable(assess_row(money=10_000_000, confidence="MEDIUM", side="bear"))
        self.assertTrue(ok)
        self.assertIn("中置信", tags)
        self.assertTrue(lt._assess_actionable(assess_row(money=9_999_999))[0])  # 个股 ≥100 万
        self.assertFalse(lt._assess_actionable(assess_row(money=999_999))[0])
        self.assertTrue(lt._assess_actionable(assess_row(money=3_000_000))[0])
        self.assertFalse(lt._assess_actionable(assess_row(money=15_000_000, how="FLOOR"))[0])  # 金额达标，场内单照样排除

    def test_index_threshold(self):
        self.assertFalse(lt._assess_actionable(assess_row(ticker="SPX", money=800_000))[0])
        self.assertFalse(lt._assess_actionable(assess_row(ticker="SPX", money=9_999_999))[0])
        self.assertTrue(lt._assess_actionable(assess_row(ticker="NDX", money=10_000_000))[0])
        ok, tags = lt._assess_actionable(assess_row(ticker="SPX", money=20_000_000, confidence="MEDIUM"))
        self.assertTrue(ok)
        self.assertIn("中置信", tags)
        self.assertFalse(lt._assess_actionable(assess_row(ticker="SPY", money=9_999_999))[0])
        self.assertTrue(lt._assess_actionable(assess_row(ticker="SPY", money=10_000_000))[0])
        self.assertFalse(lt._assess_actionable(assess_row(ticker="SPY", money=4_000_000))[0])

    def test_unified_one_million_for_every_ticker(self):
        """用户 2026-12-29：指数/ETF 异常 ≥1000 万，个股异常 ≥100 万。"""
        for t in ("SPCX", "SPY", "QQQ", "SPX", "NDX", "RUT"):
            self.assertEqual(lt.actionable_min_money(t), 10_000_000, t)
            self.assertFalse(lt._assess_actionable(assess_row(ticker=t, money=9_999_999))[0], t)
            self.assertTrue(lt._assess_actionable(assess_row(ticker=t, money=10_000_000))[0], t)
        for t in ("TSLA", "MU", "NVDA", "IBIT"):
            self.assertEqual(lt.actionable_min_money(t), 1_000_000, t)
            self.assertFalse(lt._assess_actionable(assess_row(ticker=t, money=999_999))[0], t)
            self.assertTrue(lt._assess_actionable(assess_row(ticker=t, money=1_000_000))[0], t)

    def test_floor_and_cross_excluded_even_if_huge(self):
        self.assertFalse(lt._assess_actionable(assess_row(money=20_000_000, how="FLOOR"))[0])
        self.assertFalse(lt._assess_actionable(assess_row(money=20_000_000, how="CROSS"))[0])
        legs = [assess_leg(), assess_leg(how="STOCK-TIED | FLOOR")]
        self.assertFalse(lt._assess_actionable(assess_row(money=20_000_000, multi=True, legs=legs))[0])
        self.assertFalse(lt._assess_actionable(assess_row(money=20_000_000, tag="场内"))[0])

    def test_stale_quote_and_missing_quote_excluded(self):
        self.assertFalse(lt._assess_actionable(assess_row(legs=[assess_leg(lag=3500)]))[0])
        self.assertFalse(lt._assess_actionable(assess_row(legs=[assess_leg(lag=-2500)]))[0])
        self.assertTrue(lt._assess_actionable(assess_row(legs=[assess_leg(lag=2000)]))[0])
        self.assertTrue(lt._assess_actionable(assess_row(legs=[assess_leg(lag=None)]))[0])
        self.assertFalse(lt._assess_actionable(assess_row(legs=[assess_leg(bid=None, ask=None, lag=None)]))[0])

    def test_low_or_none_confidence_and_unclear_side_excluded(self):
        self.assertFalse(lt._assess_actionable(assess_row(confidence="LOW"))[0])
        self.assertFalse(lt._assess_actionable(assess_row(confidence="NONE"))[0])
        for side in ("mid", "unk", "combo"):
            self.assertFalse(lt._assess_actionable(assess_row(side=side))[0])
        self.assertTrue(lt._assess_actionable(assess_row(side="pin", multi=True))[0])

    def test_unusual_whales_style_context_tags(self):
        ok, tags = lt._assess_actionable(assess_row(how="SWEEP", legs=[assess_leg(how="SWEEP", price=10.0, bid=9.5, ask=10.0,
                                                                                  dte=20, moneyness="OTM", vol_gt_oi=True)]))
        self.assertTrue(ok)
        for t in ("扫单 SWEEP", "主动吃单", "Vol>OI 疑似开仓", "短期 OTM"):
            self.assertIn(t, tags)
        # 盘口内成交不算主动吃单；卖在买价也算主动
        _, tags = lt._assess_actionable(assess_row(legs=[assess_leg(price=9.75, bid=9.5, ask=10.0, dte=10, moneyness="ITM")]))
        self.assertNotIn("主动吃单", tags)
        self.assertNotIn("短期 OTM", tags)
        self.assertIn("近月异动", tags)
        _, tags = lt._assess_actionable(assess_row(legs=[assess_leg(price=9.5, bid=9.5, ask=10.0, dte=200, moneyness="OTM")]))
        self.assertIn("主动吃单", tags)
        self.assertNotIn("短期 OTM", tags)
        self.assertNotIn("近月异动", tags)

    def test_prev_oi_missing_still_works(self):
        tape = make_tape()
        sym = "NVDA270115C00200000"
        ns = lt.sides.trade_ns("2026-12-23T15:00:00.500000000Z")
        tape.volume[sym] = 15000  # 没有 tape.oi → prev_oi 为空
        tape.options.add([make_leg(sym, 10.0, 20000, side="bull", multi=False,
                                   at="2026-12-23T15:00:00.500000000Z",
                                   q=[9.50, 10.00, ns - 120_000_000], how="SWEEP")])
        [o] = run_combine(tape)
        row = tape.state()["options"][0]
        self.assertIsNone(row["legs"][0]["prev_oi"])
        self.assertFalse(row["vol_gt_oi"])
        self.assertTrue(row["actionable"])
        self.assertNotIn("Vol>OI 疑似开仓", row["actionable_tags"])
        self.assertIn("扫单 SWEEP", row["actionable_tags"])
        card = tape.card(o["id"])
        self.assertEqual(card["actionable"], row["actionable"])
        self.assertEqual(card["actionable_tags"], row["actionable_tags"])

    def test_state_and_card_carry_actionable_with_vol_gt_oi(self):
        tape = make_tape()
        sym = "NVDA270115C00200000"
        ns = lt.sides.trade_ns("2026-12-23T15:00:00.500000000Z")
        tape.volume[sym] = 15000
        tape.oi[sym] = 8000
        tape.options.add([make_leg(sym, 10.0, 20000, side="bull", multi=False,
                                   at="2026-12-23T15:00:00.500000000Z",
                                   q=[9.50, 10.00, ns - 120_000_000])])
        [o] = run_combine(tape)
        row = tape.state()["options"][0]
        self.assertTrue(row["actionable"])
        self.assertIn("Vol>OI 疑似开仓", row["actionable_tags"])
        self.assertIn("主动吃单", row["actionable_tags"])
        card = tape.card(o["id"])
        self.assertTrue(card["actionable"])
        self.assertIn("Vol>OI 疑似开仓", card["actionable_tags"])

    def test_html_has_actionable_button_and_real_closing_script(self):
        html = (ROOT / "scripts" / "live_window.html").read_text(encoding="utf-8")
        self.assertIn("<script>", html)
        self.assertIn("</script>", html)
        self.assertNotIn("<\\/script>", html)
        self.assertIn('id="act"', html)
        self.assertIn(">异常大单</button>", html)
        self.assertIn("localStorage.getItem('actionable')", html)
        self.assertIn("localStorage.setItem('actionable'", html)
        for keep in ('id="top"', 'id="oneleg"', 'id="pick"', 'id="sound"', 'id="tabs"'):
            self.assertIn(keep, html)
        for gone in ('id="ultra"', 'id="detail"', 'id="size"', 'id="nobox"', 'id="noidx"'):
            self.assertNotIn(gone, html)
        for keep in ():
            self.assertIn(keep, html)
        import re
        import shutil
        blocks = re.findall(r"<script>(.*?)</script>", html, re.S)
        self.assertEqual(len(blocks), 1)
        if shutil.which("node"):
            import tempfile
            with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8", delete=False) as f:
                f.write(blocks[0])
            out = subprocess.run(["node", "--check", f.name], capture_output=True, text=True)
            self.assertEqual(out.returncode, 0, out.stderr)


if __name__ == "__main__":
    unittest.main()
