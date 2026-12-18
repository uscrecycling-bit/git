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
