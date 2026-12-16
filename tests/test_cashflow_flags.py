import pandas as pd

from quant_lab import cashflow_flags as cf


def _facts(rows):
    return pd.DataFrame(rows, columns=["ticker", "filed", "field", "value"]).assign(filed=lambda d: pd.to_datetime(d["filed"]))


def _status(rows, asof="2026-12-16", sectors=None, t="AAA"):
    return cf.build(_facts(rows), [t], sectors or {}, asof).iloc[0]


def test_negative_and_positive_cash_flow():
    assert _status([("AAA", "2026-08-31", "经营现金流", -5.0)])["状态"] == cf.WARN
    assert _status([("AAA", "2026-08-31", "经营现金流", 5.0)])["状态"] == cf.OK


def test_future_filing_is_not_used():
    rows = [("AAA", "2026-02-01", "经营现金流", 5.0), ("AAA", "2026-12-17", "经营现金流", -5.0)]
    assert _status(rows)["状态"] == cf.OK
    assert _status(rows, asof="2026-12-17")["状态"] == cf.WARN


def test_missing_stale_and_ambiguous_stay_missing():
    assert _status([("BBB", "2026-08-31", "经营现金流", 5.0)])["状态"] == cf.MISSING
    assert _status([("AAA", "2025-01-01", "经营现金流", -5.0)])["状态"] == cf.MISSING
    assert _status([("AAA", "2026-08-31", "经营现金流", -5.0), ("AAA", "2026-08-31", "经营现金流", 5.0)])["状态"] == cf.MISSING


def test_financials_not_applicable():
    assert _status([("AAA", "2026-08-31", "经营现金流", -5.0)], sectors={"AAA": "XLF"})["状态"] == cf.NA


def test_net_income_from_another_filing_is_blank():
    r = _status([("AAA", "2026-02-01", "经营现金流", -5.0), ("AAA", "2026-10-30", "净利润", 9.0)])
    assert r["状态"] == cf.WARN and pd.isna(r["净利润"])


def test_board_note():
    flags = cf.build(_facts([("AAA", "2026-08-31", "经营现金流", -68e8), ("BBB", "2026-08-31", "经营现金流", 1e8)]),
                     ["AAA", "BBB"], {}, "2026-12-16")
    note = cf.board_note(flags, ["AAA", "BBB", "CCC"])
    assert "AAA（近一年 -68.0 亿美元" in note and "BBB" not in note and "缺数据 1 只：CCC" in note
    assert "没有检查" in cf.board_note(None, ["AAA"])
    assert cf.board_note(flags, []) == ""
