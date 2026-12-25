import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from apps.sqrc_data_mcp.schemas import nyse_session_bounds
from quant_lab.option_expiry import is_monthly_option_expiry, monthly_option_expiry
from sector_flow import build, render


def _sessions(start: str, count: int) -> list[date]:
    days = []
    cursor = date.fromisoformat(start)
    while len(days) < count:
        if nyse_session_bounds(cursor)[0] is not None:
            days.append(cursor)
        cursor += timedelta(days=1)
    return days


def _ending(end: date, count: int) -> list[date]:
    days, cursor = [], end
    while len(days) < count:
        if nyse_session_bounds(cursor)[0] is not None:
            days.append(cursor)
        cursor -= timedelta(days=1)
    return list(reversed(days))


def test_monthly_expiry_moves_off_juneteenth_and_keeps_december():
    assert monthly_option_expiry(2026, 6) == date(2026, 6, 18)
    assert is_monthly_option_expiry(date(2026, 6, 18))
    assert monthly_option_expiry(2026, 12) == date(2026, 12, 18)
    assert not is_monthly_option_expiry(date(2026, 12, 17))


def test_sector_window_drops_expiration_from_both_sides(tmp_path: Path):
    days = _sessions("2026-11-23", 20)
    assert [day for day in days if is_monthly_option_expiry(day)] == [date(2026, 12, 18)]
    flow = tmp_path / "flow"
    kline = tmp_path / "kline"
    flow.mkdir()
    kline.mkdir()
    mapping = tmp_path / "sector_map.csv"
    pd.DataFrame({"代码": ["AAA", "BBB"], "行业ETF": ["XLK", "XLK"]}).to_csv(mapping, index=False)
    for name, net in (("AAA", 100.0), ("BBB", 100.0)):
        pd.DataFrame({
            "日期": days,
            "成交额": [10.0] * len(days),
            "主动净流入": [1.0] * len(days),
            "大单净买": [1000.0 if day == date(2026, 12, 18) else net for day in days],
        }).to_csv(flow / f"{name}.csv", index=False)
    closes = pd.DataFrame({
        "日期": _ending(days[-1], 220),
        "Close": list(range(100, 320)),
    })
    closes.to_csv(kline / "SPY.csv", index=False)
    closes.to_csv(kline / "XLK.csv", index=False)
    result = build(flow, mapping, kline)
    sector = result["sectors"].iloc[0]
    assert sector["代码"] == "XLK"
    assert sector["覆盖股票数"] == 2
    assert result["covered"] == 2
    # Last 5 sessions include 2026-12-18. Two names × 100 on the other four days.
    assert sector["5日剔除到期日"] == 1
    assert sector["5日大单净买"] == 800
    assert sector["5日成交额"] == 80
    assert sector["20日大单净买"] == 2 * (19 * 100 + 0)
    written = render(result)
    assert "\r" not in written
    assert "截至" in written
    assert result["etfs"].set_index("代码").loc["SMH", "5日相对SPY"] is None or pd.isna(
        result["etfs"].set_index("代码").loc["SMH", "5日相对SPY"])
    assert result["etfs"].set_index("代码").loc["XLK", "50日线"] == "之上"


def test_stock_rank_uses_the_same_expiration_filter(tmp_path: Path):
    days = _sessions("2026-11-20", 20)
    flow = tmp_path / "flow"
    kline = tmp_path / "kline"
    flow.mkdir()
    kline.mkdir()
    names = [f"S{i:02d}" for i in range(12)]
    pd.DataFrame({"代码": names, "行业ETF": ["XLF"] * 12}).to_csv(tmp_path / "map.csv", index=False)
    for pos, name in enumerate(names):
        pd.DataFrame({
            "日期": days,
            "成交额": [100.0] * len(days),
            "主动净流入": [0.0] * len(days),
            "大单净买": [float(pos - 6)] * len(days),
        }).to_csv(flow / f"{name}.csv", index=False)
    pd.DataFrame({"日期": days, "Close": [1.0] * len(days)}).to_csv(kline / "SPY.csv", index=False)
    result = build(flow, tmp_path / "map.csv", kline)
    buyers = list(result["buyers"]["代码"])
    sellers = list(result["sellers"]["代码"])
    assert buyers[0] == "S11"
    assert sellers[0] == "S00"
    assert len(buyers) == 10
    assert "S11" not in sellers


def _write_flows(tmp_path: Path, missing: dict[str, set]) -> tuple[Path, list[date]]:
    days = _sessions("2026-11-20", 22)
    flow = tmp_path / "flow"
    flow.mkdir()
    (tmp_path / "kline").mkdir()
    names = [f"S{i:02d}" for i in range(40)]
    pd.DataFrame({"代码": names, "行业ETF": ["XLF"] * 40}).to_csv(tmp_path / "map.csv", index=False)
    for name in names:
        use = [day for day in days if day not in missing.get(name, set())]
        pd.DataFrame({"日期": use, "成交额": 100.0, "主动净流入": 1.0, "大单净买": 1.0}).to_csv(
            flow / f"{name}.csv", index=False)
    pd.DataFrame({"日期": days, "Close": 1.0}).to_csv(tmp_path / "kline" / "SPY.csv", index=False)
    return flow, days


def test_half_filled_latest_days_are_not_used(tmp_path: Path):
    """12-18 和 12-21 曾经只有 156/491 只有数据，榜单却写截至 12-21。"""
    last_two = set(_sessions("2026-11-20", 22)[-2:])
    flow, days = _write_flows(tmp_path, {f"S{i:02d}": last_two for i in range(27)})
    result = build(flow, tmp_path / "map.csv", tmp_path / "kline")
    assert result["as_of"] == days[-3].isoformat()
    assert result["covered"] == 40
    assert result["skipped_days"] == [(day.isoformat(), 13) for day in days[-2:]]
    assert days[-1].isoformat() in render(result)


def test_name_with_a_gap_is_left_out_everywhere(tmp_path: Path):
    gap = {_sessions("2026-11-20", 22)[-4]}
    flow, days = _write_flows(tmp_path, {"S05": gap})
    result = build(flow, tmp_path / "map.csv", tmp_path / "kline")
    assert result["as_of"] == days[-1].isoformat()
    assert result["dropped_names"] == ["S05"]
    assert result["sectors"].iloc[0]["覆盖股票数"] == 39
    assert "S05" not in set(result["buyers"]["代码"]) | set(result["sellers"]["代码"])
