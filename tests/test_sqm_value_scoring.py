import math

import pandas as pd

from quant_lab.unified_model.scoring import (
    SECTOR_CAP,
    apply_sector_cap,
    cashflow_trap_reasons,
    continuous_value_scores,
    load_value_metric,
    rank_value_names,
    score_candidates,
    select_value_book,
    write_value_metrics,
)
from quant_lab import unified_model as um


def test_continuous_ranking_orders_by_metric_then_ticker():
    metric = pd.Series({"CHEAP": 0.20, "MID": 0.10, "TIEA": 0.10, "TIEB": 0.10, "RICH": 0.05})
    ordered = rank_value_names(["RICH", "TIEB", "CHEAP", "MID", "TIEA"], metric)
    assert ordered == ["CHEAP", "MID", "TIEA", "TIEB", "RICH"]
    scores = continuous_value_scores(ordered, metric)
    assert scores["CHEAP"] == 100.0
    assert scores["RICH"] == 20.0
    assert scores["MID"] > scores["TIEA"] > scores["TIEB"] > scores["RICH"]
    book, reasons = select_value_book(
        pd.Index(["CHEAP", "MID", "RICH", "OTHER"]), {"CHEAP", "MID", "RICH"},
        value_metric=metric, sector_cap=None,
    )
    assert reasons == {}
    assert book["CHEAP"] > book["MID"] > book["RICH"] > 0
    assert book["OTHER"] == 0


def test_continuous_ranking_falls_back_when_metric_missing():
    scores = score_candidates(pd.Index(["AAA", "BBB", "CCC"]), {"AAA", "CCC"}, weights={"价值因子": 1.0})
    assert scores.tolist() == [100.0, 0.0, 100.0]
    flat = continuous_value_scores(["AAA", "CCC"], None)
    assert flat.tolist() == [100.0, 100.0]
    constant = continuous_value_scores(["AAA", "CCC"], {"AAA": 60, "CCC": 60})
    assert constant.tolist() == [100.0, 100.0]
    partial = continuous_value_scores(["HAS", "MISS"], {"HAS": 0.2})
    assert partial["HAS"] > partial["MISS"] > 0


def test_lower_is_better_sector_neutral_rank():
    metric = pd.Series({"BEST": 1, "NEXT": 2, "LAST": 3})
    ordered = rank_value_names(["LAST", "BEST", "NEXT"], metric, higher_is_better=False)
    assert ordered == ["BEST", "NEXT", "LAST"]
    scores = continuous_value_scores(["LAST", "BEST", "NEXT"], metric, higher_is_better=False)
    assert scores["BEST"] > scores["NEXT"] > scores["LAST"]


def test_load_value_metric_reads_earnings_yield_and_ignores_flat_strength(tmp_path):
    signals = tmp_path / "data" / "signals"
    signals.mkdir(parents=True)
    (signals / "价值因子.csv").write_text(
        "日期,代码,方向,强度,止损,模型,状态\n2026-12-18,AAA,多,60,,价值因子,有效\n2026-12-18,BBB,多,60,,价值因子,有效\n",
        encoding="utf-8",
    )
    metric, higher = load_value_metric(tmp_path)
    assert metric is None and higher is True
    write_value_metrics({"AAA": 0.12, "BBB": 0.08}, "2026-12-18", tmp_path / "data" / "value_factor_metrics.csv")
    metric, higher = load_value_metric(tmp_path)
    assert higher is True
    assert metric["AAA"] == 0.12 and metric["BBB"] == 0.08


def test_sector_cap_keeps_highest_ranked_and_respects_thirty_percent():
    ranked = [f"F{i}" for i in range(1, 11)] + [f"O{i}" for i in range(1, 21)]
    sectors = {f"F{i}": "XLF" for i in range(1, 11)}
    sectors.update({f"O{i}": f"S{(i - 1) % 5}" for i in range(1, 21)})
    kept, reasons = apply_sector_cap(ranked, sectors, cap=SECTOR_CAP)
    assert kept[0] == "F1"
    assert "F10" in reasons and reasons["F10"].startswith("行业上限")
    xlf = [t for t in kept if sectors[t] == "XLF"]
    assert xlf[0] == "F1" and xlf == [t for t in ranked if t in xlf]
    assert all(t in kept for t in [f"O{i}" for i in range(1, 21)])
    assert len(xlf) / len(kept) <= SECTOR_CAP + 1e-12


def test_sector_cap_small_lists_and_unmapped_tickers():
    kept, reasons = apply_sector_cap(["SOLO"], {"SOLO": "XLF"})
    assert kept == ["SOLO"] and reasons == {}
    kept, reasons = apply_sector_cap(["A", "B", "C"], {"A": "XLF", "B": "XLF", "C": "XLF"})
    assert kept == ["A"] and set(reasons) == {"B", "C"}
    kept, reasons = apply_sector_cap(["U1", "U2", "F1", "F2"], {"F1": "XLF", "F2": "XLF"})
    assert "U1" in kept and "U2" in kept and "F1" in kept
    ranked = ["U1", "F1", "F2", "F3", "F4", "T1"]
    sectors = {"F1": "XLF", "F2": "XLF", "F3": "XLF", "F4": "XLF", "T1": "XLK"}
    kept, reasons = apply_sector_cap(ranked, sectors)
    assert kept[0] == "U1" and "F1" in kept and "T1" in kept
    xlf = [t for t in kept if sectors.get(t) == "XLF"]
    assert xlf == ["F1"]
    assert all(reasons[t].startswith("行业上限") for t in ranked if t not in kept)


def test_cashflow_trap_exclusion_and_reason_reporting():
    flags = pd.DataFrame({
        "代码": ["SMCI", "AAPL", "JPM", "MISS"],
        "状态": ["⚠️ 现金流为负", "正常", "不适用（金融）", "缺数据"],
        "经营现金流": [-6.809886e9, 1.0e9, -1.0e9, None],
        "申报日": ["2026-08-31", "2026-11-03", "2026-02-12", ""],
    })
    reasons = cashflow_trap_reasons(flags, ["SMCI", "AAPL", "JPM", "MISS", "NONE"])
    assert list(reasons) == ["SMCI"]
    assert "现金流陷阱" in reasons["SMCI"] and "-68.1" in reasons["SMCI"]
    scores, why = select_value_book(
        pd.Index(["SMCI", "AAPL", "JPM"]), {"SMCI", "AAPL", "JPM"},
        value_metric={"SMCI": 0.13, "AAPL": 0.04, "JPM": 0.07},
        cashflow_flags=flags, sector_cap=None,
    )
    assert scores["SMCI"] == 0 and scores["JPM"] > scores["AAPL"] > 0
    assert why["SMCI"].startswith("现金流陷阱")
    board = pd.DataFrame({"代码": ["SMCI", "AAPL"], "顶部结论": ["", ""], "止损%": [-0.05, -0.05]})
    out = um.apply_discipline(board.set_index("代码"), scores.reindex(["SMCI", "AAPL"]),
                              {"状态": "开放", "仓位上限": 1.0}, reasons=why).set_index("代码")
    assert out.loc["SMCI", "统一结论"].startswith("— 观察（现金流陷阱")
    assert out.loc["SMCI", "过滤原因"].startswith("现金流陷阱")
    assert out.loc["AAPL", "统一结论"].startswith("✅")


def test_select_value_book_applies_trap_then_rank_then_sector_cap():
    flags = pd.DataFrame({"代码": ["TRAP"], "状态": ["⚠️ 现金流为负"], "经营现金流": [-1e9], "申报日": ["2026-08-31"]})
    metric = {f"F{i}": 0.30 - i * 0.01 for i in range(1, 11)}
    metric.update({f"O{i}": 0.10 - i * 0.001 for i in range(1, 21)})
    metric["TRAP"] = 0.99
    sectors = {f"F{i}": "XLF" for i in range(1, 11)}
    sectors.update({f"O{i}": f"S{(i - 1) % 5}" for i in range(1, 21)})
    sectors["TRAP"] = "XLK"
    tickers = list(metric)
    scores, reasons = select_value_book(
        pd.Index(tickers), set(tickers), value_metric=metric, sectors=sectors,
        cashflow_flags=flags, sector_cap=SECTOR_CAP,
    )
    assert scores["TRAP"] == 0 and reasons["TRAP"].startswith("现金流陷阱")
    kept = [t for t in tickers if scores[t] > 0]
    xlf = [t for t in kept if sectors[t] == "XLF"]
    assert xlf[0] == "F1" and scores["F1"] > 0
    assert len(xlf) / len(kept) <= SECTOR_CAP + 1e-12
    assert math.isclose(scores.max(), 100.0)
