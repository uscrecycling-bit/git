import importlib.util
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("audit", ROOT / "scripts" / "sqm_contract_audit.py")
au = importlib.util.module_from_spec(spec)
spec.loader.exec_module(au)


def test_overlap_uses_shorter_long_list_only():
    rows = [("A", t, "多") for t in "abcd"] + [("B", t, "多") for t in "abcxyz"] + [("B", "d", "空")]
    r = au.overlap(pd.DataFrame(rows, columns=["模型", "代码", "方向"]), min_names=2).iloc[0]
    assert (r["较短名单"], r["共同看多"]) == ("A", 3) and r["重合率"] == pytest.approx(.75)


def test_price_check_flags_date_and_price():
    base = {"date": "2026-12-21", "close": 100.0}
    assert au.price_check({"kline": base, "x": {"date": "2026-12-21", "close": 100.1}}) == []
    bad = au.price_check({"kline": base, "x": {"date": "2026-12-18", "close": 100}, "y": {"date": None, "close": 103}})
    assert len(bad) == 2 and "日期" in bad[0] and "收盘" in bad[1]
    assert au.price_check({"x": base}) == ["没有 kline 基准"]


def test_isolation_catches_non_value_pick():
    b = pd.DataFrame({"代码": ["A", "B", "C"], "选股分": [1.0, 0.0, 0.0], "统一结论": ["✅ 买", "✅ 买", "— 观察"]})
    assert au.isolation(b, {"A", "B"}) == []
    assert "B" in au.isolation(b, {"A"})[0]


def test_report_age_reads_title_date(tmp_path):
    (tmp_path / "TSLA.md").write_text("# TSLA 完整分析报告 · 2026-12-04 收盘 410.65\n2026-12-21", encoding="utf-8")
    (tmp_path / "X.md").write_text("# 没有日期\n", encoding="utf-8")
    r = au.report_age("2026-12-21", tmp_path)
    assert r.to_dict("records") == [{"代码": "TSLA", "日期": "2026-12-04", "天数": 17}]
