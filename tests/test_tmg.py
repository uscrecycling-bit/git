"""TMG 模型测试，用虚构的 SEC companyfacts 数据，不需要联网。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant_lab import sec_edgar, tmg  # noqa: E402


def fake_facts(rev0, rev_growth, gm, gm_noise=0.0, ni_margin=0.1, equity=1e9, seed=0):
    """造一份结构和 SEC companyfacts 一样的数据：2015–2023 财年年报，每年 2 月申报。"""
    rng = np.random.default_rng(seed)
    rev, gp, ni, eq = [], [], [], []
    for i, y in enumerate(range(2015, 2024)):
        r = rev0 * (1 + rev_growth) ** i
        g = r * (gm + rng.normal(0, gm_noise))
        start, end, filed = f"{y}-01-01", f"{y}-12-31", f"{y + 1}-02-15"
        base = {"start": start, "end": end, "fy": y, "fp": "FY", "form": "10-K", "filed": filed}
        rev.append({**base, "val": r})
        gp.append({**base, "val": g})
        ni.append({**base, "val": r * ni_margin})
        eq.append({"end": end, "fy": y, "fp": "FY", "form": "10-K", "filed": filed, "val": equity})
        # 季度数据（应被过滤掉）
        rev.append({**base, "start": f"{y}-10-01", "form": "10-Q", "fp": "Q3", "val": r / 4})
    # 一次"重述"：2024 年的 10-K 把 2022 年营收改大了，回测时不应该用这个后来的数字
    rev.append({"start": "2022-01-01", "end": "2022-12-31", "form": "10-K", "fp": "FY",
                "filed": "2024-02-15", "val": rev[-4]["val"] * 10})
    usd = lambda rows: {"units": {"USD": rows}}  # noqa: E731
    return {"facts": {"us-gaap": {
        "Revenues": usd(rev), "GrossProfit": usd(gp),
        "NetIncomeLoss": usd(ni), "StockholdersEquity": usd(eq),
    }}}


def test_annual_fundamentals_filters_and_keeps_first_report():
    a = sec_edgar.annual_fundamentals(fake_facts(100e6, 0.2, 0.6))
    assert len(a) == 9  # 只有 9 个财年，季度数据被过滤
    row22 = a[a["fiscal_end"] == "2022-12-31"].iloc[0]
    assert row22["revenue"] == pytest.approx(100e6 * 1.2 ** 7)  # 保留首次公布值，而不是重述值
    assert row22["filed"] == pd.Timestamp("2023-02-15")


def test_point_in_time_no_lookahead():
    m = tmg.fundamental_metrics(sec_edgar.annual_fundamentals(fake_facts(100e6, 0.2, 0.6)))
    dates = pd.bdate_range("2020-02-10", "2020-02-21")
    p = tmg.point_in_time(m, dates)
    # 2019 年报 2020-02-15（周六）申报，之前只能看到 2018 年报
    before = p.loc["2020-02-14", "rev_growth_1y"]
    after = p.loc["2020-02-18", "rev_growth_1y"]
    assert before == pytest.approx(0.2) and after == pytest.approx(0.2)
    assert p.loc["2020-02-14"].notna().all()
    m2 = m.copy()
    m2.loc[m2["fiscal_end"] == "2019-12-31", "rev_growth_1y"] = 9.9
    p2 = tmg.point_in_time(m2, dates)
    assert p2.loc["2020-02-14", "rev_growth_1y"] == pytest.approx(0.2)  # 还没公布，不受影响
    assert p2.loc["2020-02-18", "rev_growth_1y"] == pytest.approx(9.9)


def test_tmg_ranks_quality_growth_first():
    companies = {
        "GREAT": fake_facts(100e6, 0.30, 0.75, gm_noise=0.005, ni_margin=0.25, seed=1),
        "OK": fake_facts(100e6, 0.08, 0.45, gm_noise=0.02, ni_margin=0.08, seed=2),
        "WEAK": fake_facts(100e6, -0.02, 0.20, gm_noise=0.05, ni_margin=0.01, seed=3),
    }
    metrics = {tk: tmg.fundamental_metrics(sec_edgar.annual_fundamentals(f)) for tk, f in companies.items()}
    dates = pd.bdate_range("2023-06-01", "2023-06-30")
    s = tmg.tmg_scores(metrics, dates)
    last = s["TMG"].iloc[-1]
    assert list(last.sort_values(ascending=False).index) == ["GREAT", "OK", "WEAK"]

    # 加主题：只给 WEAK 打上选中的主题，T 分数应只有它最高
    s2 = tmg.tmg_scores(metrics, dates, themes={"WEAK": ["AI"]}, chosen_themes=["AI"])
    assert s2["T"].iloc[-1].idxmax() == "WEAK"


def test_six_a_score_combines():
    idx = pd.bdate_range("2023-01-02", periods=3)
    a = pd.DataFrame({"X": [1, 1, 1], "Y": [0, 0, 0], "Z": [-1, -1, -1]}, index=idx, dtype=float)
    b = pd.DataFrame({"X": [-1, -1, -1], "Y": [0, 0, 0], "Z": [1, 1, 1]}, index=idx, dtype=float)
    out = tmg.six_a_score(a, b, w_tmg=0.5)
    assert np.allclose(out.values, 0)  # 两个分数完全相反，等权合成后抵消
