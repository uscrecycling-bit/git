"""统一框架第 4 层和全程风控：止损同步、两个闸门、数据过期、止损缺口。"""
import pandas as pd
import pytest

from tests.test_paper_trading import pt

BUY = {"线": "中线", "代码": "NEW", "股数": 10, "类型": "market", "限价": None, "止损": 92.0}


class Api:
    """有状态的假账户：撤单、挂单、部分持仓。"""

    def __init__(self, pos=None, stops=None, fail_buy=False):
        self.pos, self.fail_buy, self.sent, self.n = dict(pos or {}), fail_buy, [], 0
        self.orders = [self._o(t, q, p) for t, q, p in stops or []]

    def _o(self, t, q, p):
        self.n += 1
        return {"id": self.n, "symbol": t, "side": "sell", "type": "stop", "qty": str(q), "stop_price": str(p), "submitted_at": "2026-01-01"}

    def get(self, path, **kw):
        return {"/v2/clock": {"is_open": True, "timestamp": "2026-12-28T09:36:00-05:00"}, "/v2/account": {"equity": "100000"}, "/v2/calendar": []}[path]

    def positions(self):
        return {t: {"qty": str(q), "market_value": str(q * 100), "avg_entry_price": "100"} for t, q in self.pos.items()}

    def open_orders(self, sym=None):
        return [o for o in self.orders if sym in (None, o["symbol"])]

    def cancel(self, oid):
        self.orders = [o for o in self.orders if o["id"] != oid]

    def last_price(self, sym):
        return 100.0

    def order(self, sym, qty, side, typ="market", tif="day", **k):
        if side == "buy" and self.fail_buy:
            raise RuntimeError("422")
        self.sent.append((side, typ, sym, qty, k.get("stop") or k.get("attached_stop")))
        if side == "sell" and typ == "stop":
            self.orders.append(self._o(sym, qty, k["stop"]))


@pytest.fixture
def run(monkeypatch, tmp_path):
    def go(api, rows=(), sells=(), stale=""):
        monkeypatch.setattr(pt, "D", tmp_path)
        monkeypatch.setattr(pt.time, "sleep", lambda s: None)
        monkeypatch.setattr(pt, "stale_data", lambda a: stale)
        monkeypatch.setattr(pt, "plan", lambda *a: (list(sells), [dict(BUY)]))
        pt.save_state(pd.DataFrame([dict(zip(pt.COLS, r, strict=True)) for r in rows], columns=pt.COLS))
        return "\n".join(pt.run_open(api))
    return go


OLD = ["短线", "OLD", "2026-12-18", "100", "10", "95", "5", "1", "", "持有", ""]


def test_oto_body(monkeypatch):
    api, got = object.__new__(pt.Paper), {}
    monkeypatch.setattr(api, "_req", lambda m, p, **k: got.update(k["json"]), raising=False)
    api.order("AAA", 5, "buy", "limit", "day", limit=10, attached_stop=9.5)
    assert got["order_class"] == "oto" and got["stop_loss"] == {"stop_price": "9.50"} and got["time_in_force"] == "day"


def test_buy_carries_stop_and_failure_means_no_buy(run):
    api = Api()
    run(api)
    assert api.sent == [("buy", "market", "NEW", 10, 92.0)]


def test_buy_rejected_keeps_running(run):
    text = run(Api(fail_buy=True))
    assert "没能一起提交" in text and pt.load_state().empty


def test_stale_data_blocks_buys(run):
    api = Api()
    assert "停在 2026-12-17" in run(api, stale="应为 2026-12-24，行情停在 2026-12-17") and api.sent == []


def test_missing_stop_is_repaired_then_buy_allowed(run):
    api = Api({"OLD": 10})
    run(api, [OLD])
    assert api.sent[0] == ("sell", "stop", "OLD", 10, 95.0) and api.sent[-1][0] == "buy"


def test_unknown_unprotected_position_blocks_buys(run):
    api = Api({"MYST": 7})
    assert "没有完整止损：MYST" in run(api) and not [x for x in api.sent if x[0] == "buy"]


def test_half_exit_rehangs_stop_at_entry_immediately(run):
    api = Api({"OLD": 10}, [("OLD", 10, 95)])
    run(api, [OLD], [{"i": 0, "代码": "OLD", "动作": "half", "原因": "+2R 先卖一半"}])
    assert api.sent[:2] == [("sell", "market", "OLD", 5, None), ("sell", "stop", "OLD", 5, 100.0)]
    assert [(o["qty"], float(o["stop_price"])) for o in api.orders] == [("5", 100.0)]


def test_day_stop_becomes_gtc_after_close(monkeypatch):
    monkeypatch.setattr(pt.time, "sleep", lambda s: None)
    api = Api({"OLD": 10}, [("OLD", 10, 95)])
    api.orders[0]["time_in_force"] = "day"
    s = pd.DataFrame([dict(zip(pt.COLS, OLD, strict=True))])
    pt.ensure_stops(api, s)
    assert api.sent == []
    pt.ensure_stops(api, s, overnight=True)
    assert api.sent == [("sell", "stop", "OLD", 10, 95.0)] and len(api.orders) == 1


def test_two_gates_take_the_stricter():
    up, press = pt.market_gate("确认上升", True), pt.market_gate("上升承压", True)
    assert pt.stricter(up, 1.0) == up
    half = pt.stricter(up, 0.5)
    assert (half["上限"], half["系数"], half["额度"]["中线"]) == (0.5, 0.5, 0.30)
    assert pt.stricter(press, 0.36)["上限"] == 0.36 and pt.stricter(press, 1.0)["上限"] == 0.5
    assert pt.stricter(up, 0.0)["系数"] == 0


def test_stale_check_reads_dates(monkeypatch):
    monkeypatch.setattr(pt, "previous_session", lambda a: "2026-12-24")
    monkeypatch.setattr(pt, "kline", lambda t: pd.DataFrame({"Close": [1.0]}, index=pd.to_datetime(["2026-12-23"])))
    assert "行情停在 2026-12-23" in pt.stale_data(None)
    monkeypatch.setattr(pt, "previous_session", lambda a: "")
    assert pt.stale_data(None) == "交易日历没读到"
