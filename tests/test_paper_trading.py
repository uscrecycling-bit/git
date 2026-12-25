import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("pt", ROOT / "scripts" / "paper_trading.py")
pt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pt)


def board():
    return pd.DataFrame([
        {"代码": "AAA", "阶段": "②上升", "技术": 5, "ADX值": 25, "相对20": .05, "相对60": .1, "资金": .01, "情绪档": "中性", "统一结论": "✅ 买", "趋势分": 70, "收盘": 100.0, "止损价": 95.0},
        {"代码": "BBB", "阶段": "②上升", "技术": 5, "ADX值": 25, "相对20": .08, "相对60": .1, "资金": -.01, "情绪档": "中性", "统一结论": "— 观察", "趋势分": 60, "收盘": 50.0, "止损价": 47.0},
        {"代码": "CCC", "阶段": "④下跌", "技术": -3, "ADX值": 30, "相对20": -.05, "相对60": -.1, "资金": .0, "情绪档": "恐慌", "统一结论": "✅ 买", "趋势分": 20, "收盘": 30.0, "止损价": 28.0},
        {"代码": "DDD", "阶段": "②上升", "技术": 4, "ADX值": 22, "相对20": .03, "相对60": .02, "资金": .02, "情绪档": "贪婪", "统一结论": "🟠 减仓", "趋势分": 65, "收盘": 20.0, "止损价": 19.0},
    ])


def test_paper_url_is_hardcoded():
    assert pt.PAPER_URL == "https://paper-api.alpaca.markets"
    assert "api.alpaca.markets\"" not in (ROOT / "scripts" / "paper_trading.py").read_text(encoding="utf-8").replace(pt.PAPER_URL, "")


def test_pickers():
    r = board()
    assert list(pt.pick_short(r, set(), 3)["代码"]) == ["AAA"]           # BBB 资金流出、DDD 贪婪且 SQM 卖出（短线要技术 + 资金 + 情绪同向）
    assert list(pt.pick_mid(r, set(), 3)["代码"]) == ["AAA"]             # CCC 不在上升阶段
    assert list(pt.pick_mid(r, {"AAA"}, 3)["代码"]) == []                  # 已持有不重复
    assert list(pt.pick_long(r, set(), 3, {"AAA", "CCC"}, {"AAA", "CCC"})["代码"]) == ["AAA"]  # 排除④下跌


def test_shares_respects_risk_position_room_and_gate():
    # 1% × 10 万 = 1000 风险；每股风险 5 → 200 股；10% 上限 → 100 股
    assert pt.shares(100_000, "中线", 100, 95, 30_000, 1.0) == 100
    assert pt.shares(100_000, "中线", 100, 80, 30_000, 1.0) == 50      # 每股风险 20 → 50 股
    assert pt.shares(100_000, "中线", 100, 80, 30_000, 0.5) == 25      # 闸门减半
    assert pt.shares(100_000, "中线", 100, 95, 3_000, 1.0) == 30       # 该线额度只剩 3000
    assert pt.shares(100_000, "中线", 100, 101, 30_000, 1.0) == 0      # 止损在价上方


def test_exit_rules():
    idx = pd.bdate_range("2026-10-01", periods=60)
    b = pd.DataFrame({"Close": [100.0] * 59 + [112.0]}, index=idx)
    p = pd.Series({"线": "短线", "代码": "AAA", "入场日": str(idx[50].date()), "入场价": "100", "初始风险": "5", "已减半": "", "状态": "持有"})
    assert pt.exit_reason(p, None, b, set(), set(), False)[0] == "half"          # +2R
    p2 = p.copy(); p2["入场日"] = str(idx[40].date())
    b2 = b.copy(); b2.iloc[-1] = 101.0
    assert pt.exit_reason(p2, None, b2, set(), set(), False) == ("all", "10 天没到 +1R（时间止损）")
    pl = pd.Series({"线": "长线", "代码": "AAA", "入场日": "2026-10-01", "入场价": "100", "初始风险": "15", "已减半": "", "状态": "持有"})
    assert pt.exit_reason(pl, None, b, set(), set(), True)[0] == "all"           # 月度复核掉出价值
    assert pt.exit_reason(pl, None, b, set(), set(), False)[0] == ""             # 非月初不复核


def test_pick_mid_and_short_skip_upcoming_earnings():
    import pandas as pd
    base = dict(统一结论="✅ 买（价值因子）", 阶段="②上升", 技术=5, 趋势分=60.0, ADX值=25.0, 相对20=0.05,
                资金=1.0, 情绪档="中性")
    r = pd.DataFrame([{**base, "代码": "AAA", "财报": ""}, {**base, "代码": "BBB", "财报": "⚠️12-18"},
                      {**base, "代码": "CCC", "财报": None}])
    assert set(pt.pick_mid(r, set(), 5)["代码"]) == {"AAA", "CCC"}
    assert set(pt.pick_short(r, set(), 5)["代码"]) == {"AAA", "CCC"}


def test_gap_below_stop_is_not_bought():
    assert pt.gap_block(123.28, 128.56)            # 2026-12-18 KOD
    assert pt.gap_block(128.56, 128.56) and pt.gap_block(None, 10) and pt.gap_block(float("nan"), 10)
    assert pt.gap_block(130.0, 128.56) == ""


class FakeApi:
    def __init__(self, prices):
        self.prices, self.sent = prices, []

    def get(self, path, **kw):
        return {"/v2/clock": {"is_open": True, "timestamp": "2026-12-18T09:36:00-05:00"}, "/v2/account": {"equity": "100000"},
                "/v2/calendar": []}[path]

    def open_orders(self, sym=None):
        return []

    def positions(self):
        return {}

    def last_price(self, sym):
        return self.prices.get(sym)

    def order(self, sym, *a, **k):
        self.sent.append(sym)
        assert k.get("attached_stop"), "买单必须自带止损"


def test_run_open_skips_gapped_order_and_writes_no_position(monkeypatch, tmp_path):
    monkeypatch.setattr(pt, "D", tmp_path)
    monkeypatch.setattr(pt, "stale_data", lambda api: "")
    buy = lambda t: {"线": "短线", "代码": t, "股数": 10, "类型": "limit", "限价": 136.0, "止损": 128.56}  # noqa: E731
    monkeypatch.setattr(pt, "plan", lambda *a: ([], [buy("KOD"), buy("OK"), buy("NOPX")]))
    api = FakeApi({"KOD": 123.28, "OK": 135.0})
    log = pt.run_open(api)
    assert api.sent == ["OK"] and list(pt.load_state()["代码"]) == ["OK"]
    assert sum(x.startswith("⛔") for x in log) == 2
    assert pt.run_open(api) == [] and api.sent == ["OK"]        # 同一天再启动一次：不重复下单
    (tmp_path / "开盘日.txt").write_text("2026-01-02\n", encoding="utf-8")
    monkeypatch.setattr(pt, "plan", lambda *a: ([], [buy("NEXT")]))
    api.prices["NEXT"] = 140.0
    pt.run_open(api)
    assert api.sent == ["OK", "NEXT"]                            # 换一天照常运行


def test_spy_benchmark_aligned_by_date():
    close = pd.Series([719.14, 727.39, 731.48], index=pd.to_datetime(["2026-12-17", "2026-12-18", "2026-12-21"]))
    nv = pd.DataFrame({"日期": ["2026-12-18", "2026-12-20", "2026-12-21", "2026-12-22"], "SPY": [719.14, 1.0, 727.39, float("nan")]})
    out = pt.fix_spy(nv, close, "2026-12-22", 735.0)
    assert list(out["SPY"]) == [727.39, 727.39, 731.48, 735.0]
    assert pd.isna(pt.fix_spy(nv, close, "2026-12-22", None)["SPY"].iloc[-1])
    assert pt.spy_text(pt.fix_spy(nv, close, "2026-12-22", None)) == "待更新"


def test_quote_must_be_from_today(monkeypatch):
    api = object.__new__(pt.Paper)
    today = pd.Timestamp(pt.date.today()).tz_localize("America/New_York") + pd.Timedelta(hours=10)
    q = {"latestTrade": {"p": 10.0, "t": today.isoformat()}, "dailyBar": {"c": 11.0, "t": (today - pd.Timedelta(days=1)).isoformat()}}
    monkeypatch.setattr(api, "snapshot", lambda s: q, raising=False)
    assert api.last_price("X") == 10.0 and api.day_close("X") is None
