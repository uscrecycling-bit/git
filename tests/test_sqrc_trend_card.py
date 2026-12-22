from pathlib import Path

from apps.sqrc_quant_bot import conversation as conv
from apps.sqrc_quant_bot.trend_card import build_trend_card, format_trend_card

ROOT = Path(__file__).resolve().parents[1]


def test_trend_card_real_repo():
    c = build_trend_card(ROOT, "SPY")
    assert c and c["代码"] == "SPY" and c["趋势"] in {"Bullish Trend", "Bearish Trend"}
    text = format_trend_card(c, "SPY")
    for part in ("SPY PRICE", "Trend", "EWT", "20DMA", "60DMA", "200DMA", "非实时"):
        assert part in text


def test_trend_card_missing_symbol():
    assert build_trend_card(ROOT, "ZZZZQ") is None
    assert "无法生成趋势卡" in format_trend_card(None, "ZZZZQ")


def test_chinese_routes_to_trend():
    intent = conv.parse_intent("美光的趋势卡") if hasattr(conv, "parse_intent") else None
    if intent is None:
        import inspect
        fn = next(f for n, f in inspect.getmembers(conv, inspect.isfunction) if "intent" in n.lower() and "parse" in n.lower())
        intent = fn("美光的趋势卡")
    assert intent.tool == "trend"


def test_public_replies_flag_default_private():
    from apps.sqrc_quant_bot.discord_adapter import public_replies_enabled
    assert public_replies_enabled({}) is False
    assert public_replies_enabled({"SQRC_DISCORD_PUBLIC_REPLIES": "true"}) is True
    assert public_replies_enabled({"SQRC_DISCORD_PUBLIC_REPLIES": "no"}) is False
