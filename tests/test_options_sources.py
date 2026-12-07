from pathlib import Path
import importlib.util

import numpy as np
import pandas as pd

SPEC = importlib.util.spec_from_file_location("options_sources", Path(__file__).resolve().parents[1] / "scripts" / "options_sources.py")
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def test_unifies_four_sources_without_filling_missing_fields():
    alpaca = pd.DataFrame({"date": ["2026-12-03"], "ticker": ["AAPL"], "看涨成交": [120], "看跌成交": [60],
                           "PC成交": [.5], "ATM_IV": [.25], "偏度": [-.02]})
    theta = pd.DataFrame({"date": ["2026-12-03"], "ticker": ["AAPL"], "close": [200], "PC_量": [.6],
                          "ATM_IV": [.27], "偏斜": [-.01], "IV价差": [.03]})
    occ = pd.DataFrame({"date": ["2026-12-03"], "ticker": ["AAPL"], "call_oi": [1000], "put_oi": [1200], "oi_pc": [1.2], "call_wall": [210], "put_wall": [190]})
    cboe = pd.DataFrame({"日期": ["2026-12-03"], "ticker": ["AAPL"], "现价": [201], "看涨成交": [130], "看跌成交": [65],
                         "PC成交": [.5], "看涨未平仓": [1100], "看跌未平仓": [1320], "PC未平仓": [1.2],
                         "近月平值IV": [.29], "GEX": [100], "合约数": [400]})
    out = mod.build_unified(alpaca, theta, occ, cboe, latest_session="2026-12-04")
    assert set(out.source) == {"alpaca", "thetadata", "occ", "cboe"}
    assert len(out) == 4
    assert out.loc[out.source == "occ", "pc_open_interest"].iloc[0] == 1.2
    assert pd.isna(out.loc[out.source == "occ", "atm_iv"].iloc[0])
    assert out.loc[out.source == "cboe", "stale_vs_latest_session"].iloc[0]


def test_overlap_comparison_uses_exact_ticker_and_date():
    alpaca = pd.DataFrame({"date": ["2026-12-03", "2026-12-03"], "ticker": ["AAPL", "MSFT"], "ATM_IV": [.2, .3], "PC成交": [.5, .8]})
    theta = pd.DataFrame({"date": ["2026-12-03", "2026-12-04"], "ticker": ["AAPL", "AAPL"], "ATM_IV": [.22, .25], "PC_量": [.6, .7]})
    empty = pd.DataFrame()
    cboe = pd.DataFrame()
    u = mod.build_unified(alpaca, theta, empty, cboe, "2026-12-04")
    result = mod.compare_sources(u, "2026-12-04")
    iv = next(x for x in result["overlap_comparisons"] if x["field"] == "atm_iv" and x["left_source"] == "alpaca" and x["right_source"] == "thetadata")
    assert iv["overlap_rows"] == 1
    assert np.isclose(iv["median_left_minus_right"], -.02)
    pc = next(x for x in result["overlap_comparisons"] if x["field"] == "pc_volume" and x["left_source"] == "alpaca" and x["right_source"] == "thetadata")
    assert pc["overlap_rows"] == 1


def test_cboe_chain_loader_uses_file_stem_and_skips_non_chain(tmp_path):
    pd.DataFrame({"日期": ["2026-12-04"], "PC成交": [.8], "近月平值IV": [.3]}).to_csv(tmp_path / "NVDA.csv", index=False)
    pd.DataFrame({"核对日": ["2026-12-04"]}).to_csv(tmp_path / "GEX核对.json.csv", index=False)
    out = mod.load_cboe_chain_folder(tmp_path)
    assert out.ticker.tolist() == ["NVDA"]


def test_report_keeps_volume_and_oi_pc_definitions_separate():
    report = {"latest_market_session": "2026-12-04", "sources": [], "overlap_comparisons": [], "method_note": ""}
    text = mod.render_markdown(report)
    assert "P/C 依成交量与未平仓量分开" in text
    assert "stale_vs_latest_session=true" in text


def test_normalization_replaces_infinite_source_values_with_missing():
    frame = pd.DataFrame({"date": ["2026-12-04"], "ticker": ["SPY"], "ATM_IV": [np.inf]})
    out = mod.build_unified(frame, pd.DataFrame(), pd.DataFrame(), pd.DataFrame())
    assert pd.isna(out.loc[0, "atm_iv"])


def test_repo_table_builder_writes_long_table_and_source_audit(monkeypatch, tmp_path):
    import importlib.util
    script = Path(__file__).resolve().parents[1] / "scripts" / "build_repo_tables.py"
    spec = importlib.util.spec_from_file_location("build_repo_tables_under_test", script)
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    monkeypatch.setattr(builder, "ROOT", tmp_path)
    monkeypatch.chdir(tmp_path)

    for folder in ("data/options_hist", "data/options_feat", "data/options_chain"):
        (tmp_path / folder).mkdir(parents=True)
    pd.DataFrame({"日期": ["2026-12-04"], "看涨成交": [100], "看跌成交": [50], "PC成交": [.5], "ATM_IV": [.2]}).to_csv(
        tmp_path / "data/options_hist/SPY.csv", index=False
    )
    pd.DataFrame({"date": ["2026-12-04"], "ATM_IV": [.21], "PC_量": [.55]}).to_csv(
        tmp_path / "data/options_feat/SPY.csv", index=False
    )
    pd.DataFrame({"日期": ["2026-12-03"], "近月平值IV": [.24], "PC成交": [.6]}).to_csv(
        tmp_path / "data/options_chain/SPY.csv", index=False
    )
    (tmp_path / "data/prices_manifest.json").parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / "data/prices_manifest.json").write_text(
        '{"files":{"alpaca":{"last_session":"2026-12-04"}}}', encoding="utf-8"
    )

    assert builder.main(["out"]) == 0
    table = pd.read_parquet(tmp_path / "out/options_unified.parquet")
    audit = (tmp_path / "reports/options/来源核对.json").read_text(encoding="utf-8")
    assert set(table["source"]) == {"alpaca", "thetadata", "cboe"}
    assert table.loc[table.source == "cboe", "stale_vs_latest_session"].iloc[0]
    assert "options_unified.parquet" in audit and "overlap_comparisons" in audit
