import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quant_lab.valuation import history as H
from quant_lab.valuation import sec_facts as sf
from quant_lab.valuation.snapshot import to_snapshot

ROOT = Path(__file__).resolve().parents[1]
Q = pd.date_range("2018-03-31", "2024-03-31", freq="QE")


def rows(split_at=None):
    """每季一行；split_at 之后申报的股数变成 4 倍。"""
    out = []
    for i, e in enumerate(Q):
        f = e + pd.Timedelta(days=35)
        n = 1e9 * (4 if split_at and f >= pd.Timestamp(split_at) else 1)
        out.append({"代码": "T", "公司": "测试", "业务": "corp", "period_end": e, "filed": f, "usable_from": f + pd.Timedelta(days=1), "form": "10-K" if e.month == 12 else "10-Q", "accession": str(i),
                    "营收": (40 + i) * 1e9, "营收_季": 1e10, "营收_去年季": 9e9, "营收_去年TTM": (36 + i) * 1e9, "毛利": 2e10, "营业利润": 8e9, "净利润": (5 + .2 * i) * 1e9, "折旧摊销": 1e9, "利息支出": 1e8,
                    "股东权益": 3e10, "现金等价物": 2e9, "短期投资": 1e9, "长期负债": 5e9, "自由现金流": 4e9, "稀释股数": n, "封面股数": n * .98})
    return pd.DataFrame(out)


CLOSE = pd.Series(50.0, index=pd.bdate_range("2019-01-01", "2024-06-28"))
SPLIT = [(pd.Timestamp("2021-06-01"), 4.0)]


def test_never_uses_a_filing_before_it_is_usable():
    r = rows()
    u = r["usable_from"].iloc[-1]
    assert sf.build(r, u - pd.Timedelta(days=1), 50, .04).period_end == str(Q[-2].date())
    assert sf.build(r, u, 50, .04).period_end == str(Q[-1].date())
    assert sf.build(r, r["usable_from"].iloc[0] - pd.Timedelta(days=1), 50, .04) is None
    assert sf.build(r, "2025-06-30", 50, .04) is None                                   # 太旧


def test_market_cap_does_not_jump_at_a_split():
    r = rows("2021-06-01")
    before, after = (sf.build(r, d, 50, .04, events=SPLIT) for d in ("2021-05-20", "2021-09-20"))
    assert before.shares == pytest.approx(4) and after.shares == pytest.approx(4)
    assert before.eps_yoy == pytest.approx(after.eps_yoy, abs=.02)                      # 每股增长也在同一口径
    o = H.multiples(CLOSE, r, SPLIT)
    assert o["市值_十亿"].dropna().round(6).nunique() == 1


def test_missing_debt_is_none_when_interest_is_paid():
    r = rows().iloc[-1].copy()
    r["长期负债"] = np.nan
    assert sf.debt(r) is None
    r["利息支出"] = 0
    assert sf.debt(r) == 0


def test_history_is_point_in_time():
    r = rows()
    a, b = H.multiples(CLOSE, r), H.multiples(CLOSE[:"2022-12-30"], r[r["usable_from"] <= "2022-12-30"])
    pd.testing.assert_frame_equal(a.loc[b.index], b)
    t = {x["指标"]: x for x in H.table(a)}
    assert t["PE"]["3年"]["低20%"] <= t["PE"]["3年"]["中位"] <= t["PE"]["3年"]["高80%"]
    assert H.svg(a, pd.DataFrame(), "T").startswith("<svg")


def test_investment_gains_do_not_inflate_pe_value():
    r = rows()
    r["净利润"] = 2e10                                    # 远高于营业利润
    f = sf.build(r, "2024-06-01", 50, .04)
    assert f.ni == 20 and f.ni_used == pytest.approx((8 - .1) * .79) and any("非经营" in x for x in f.notes)


def test_patch_only_fills_blanks(tmp_path):
    d = rows().tail(4)
    d.iloc[-1, d.columns.get_loc("毛利")] = np.nan
    d.to_csv(tmp_path / "x.csv", index=False)
    g = sf.read(tmp_path / "x.csv", {"T": {"rows": [{"period_end": str(Q[-1].date()), "values": {"毛利": 7.0, "营收": 1.0}}]}})["T"].iloc[-1]
    assert g["毛利"] == 7 and g["营收"] != 1


def test_snapshot_hash_ignores_generation_time_and_matches_contract():
    f = sf.build(rows(), "2024-06-01", 50, .04)
    a, b = to_snapshot(f, "2024-06-01T21:00:00Z"), to_snapshot(f, "2025-01-01T00:00:00Z")
    assert a["snapshot_id"] == b["snapshot_id"]
    json.dumps(a, allow_nan=False)
    c = pytest.importorskip("quant_lab.v3.contracts")
    kw = {k: v for k, v in a.items() if k not in ("content_hash", "snapshot_id", "schema_version")}
    s = c.DataSnapshot(**{**kw, "quality": c.DataQuality(**{**a["quality"], "missing_fields": tuple(a["quality"]["missing_fields"])})})
    assert s.content_hash == a["content_hash"] and s.snapshot_id == a["snapshot_id"]


def test_low_coverage_never_overwrites_the_old_version():
    s = importlib.util.spec_from_file_location("bvf", ROOT / "scripts" / "build_valuation_fundamentals.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    old = {str(i) for i in range(100)}
    assert m.guard(old, old, 100, False) is None
    assert m.guard(old - {"1", "2", "3"}, old, 100, False) and m.guard({"A"}, {"A", "B"}, 2, True) and m.guard({str(i) for i in range(70)}, set(), 100, False)
    pytest.importorskip("pandas_market_calendars")
    d = m.nyse_sessions()
    assert pd.Timestamp("2025-12-25") not in d and pd.Timestamp("2025-07-04") not in d and pd.Timestamp("2025-07-07") in d and d[-1] > pd.Timestamp.today()


def test_workflow_keeps_secrets_and_write_access_apart():
    yaml = pytest.importorskip("yaml")
    w = yaml.safe_load((ROOT / ".github/workflows/valuation-fundamentals.yml").read_text(encoding="utf-8"))
    assert "pull_request" not in w[True] and w["permissions"] == {"contents": "read"}
    assert "permissions" not in w["jobs"]["collect"] and "secrets." not in json.dumps(w["jobs"]["publish"], ensure_ascii=False)
