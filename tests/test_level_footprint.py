import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from discord_daily_brief import footprint_text  # noqa: E402
from quant_lab.level_footprint import labels, load_levels, split_level, tick_size  # noqa: E402


def _prints(prices, sizes, sides):
    index = pd.date_range("2026-12-23 10:00", periods=len(prices), freq="min", tz="America/New_York")
    return pd.DataFrame({
        "price": prices,
        "size": sizes,
        "side": sides,
        "dollars": [price * size for price, size in zip(prices, sizes)],
        "direction_eligible": True,
        "off_exchange": False,
    }, index=index)


def test_absorption_breakout_and_exhaustion_use_the_written_thresholds():
    absorbed = _prints([99, 100, 100, 100.02, 100], [10, 70, 30, 2, 1], [-1, 1, -1, 1, 1])
    part = split_level(absorbed, 100)
    assert part["首次触价"] == "10:01:00" and part["末次触价"] == "10:04:00"
    assert part["收盘位置"] == "价位上"
    assert labels(part["价上主动买占比"], part["上方占比"], part["上方主动买占比"], part["收盘位置"], []) == "疑似吸收"
    broken = _prints([99, 100, 101, 101], [10, 10, 40, 10], [-1, 1, 1, -1])
    up = split_level(broken, 100)
    assert labels(up["价上主动买占比"], up["上方占比"], up["上方主动买占比"], up["收盘位置"], []) == "突破有承接"
    assert labels(0.30, 0.50, 0.20, "下方", [0.80, 0.50]) == "衰竭"
    assert labels(0.70, 0.50, 0.20, "下方", [0.20, 0.40]) == ""
    assert labels(0.20, 0.50, 0.10, "下方", [0.90, None]) == ""
    assert split_level(_prints([90, 91], [10, 10], [1, 1]), 100) is None
    assert tick_size(100) == 0.01 and tick_size(0.4) == 0.0001


def test_missing_side_stays_blank_and_sources_are_not_invented():
    tape = _prints([100], [10], [0])
    part = split_level(tape, 100)
    assert part["价上主动买占比"] is None
    assert labels(part["价上主动买占比"], part["上方占比"], part["上方主动买占比"], part["收盘位置"], []) == ""
    levels = load_levels(ROOT)
    assert ((levels["代码"] == "NVDA") & (levels["价位"] == 161) & levels["来源"].str.contains("交易计划突破价")).any()
    assert ((levels["代码"] == "A") & (levels["价位"] == 178.75) & (levels["角色"] == "支撑")).any()
    assert "data/darkpool/levels.csv" in " ".join(levels["来源"])
    text = footprint_text(pd.DataFrame([{
        "日期": "2026-12-23", "代码": "NVDA", "价位": 161, "角色": "阻力", "标签": "疑似吸收"}]))
    assert "NVDA" in text and "观察" in text
    assert footprint_text(pd.DataFrame(columns=["日期", "标签"])) == ""
