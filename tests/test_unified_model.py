import numpy as np
import pandas as pd
import pytest

from quant_lab import unified_model as um


def _vix(ratios, end="2026-12-04"):
    idx = pd.bdate_range(end=end, periods=len(ratios))
    return pd.DataFrame({"VIX": np.array(ratios) * 20, "VIX3M": 20.0}, index=idx)


def _fc(pred, base=0.16, end="2026-12-04"):
    return pd.DataFrame({"预测波动20": [pred], "基准波动20": [base]}, index=pd.DatetimeIndex([end]))


def test_panic_subsiding_needs_recent_inversion_and_relief():
    assert um.panic_subsiding(_vix([0.9] * 8 + [1.10, 0.93]))["消退"]
    assert not um.panic_subsiding(_vix([0.9] * 10))["消退"]
    assert not um.panic_subsiding(_vix([0.9] * 8 + [1.10, 1.02]))["消退"]  # 还在倒挂
    # 倒挂发生在 10 个交易日之前，不算
    assert not um.panic_subsiding(_vix([1.2] + [0.9] * 10))["消退"]


def test_panic_ignores_future_rows_and_stale_data():
    vf = _vix([0.9] * 12 + [1.2, 0.9, 0.9], end="2026-12-08")
    assert um.panic_subsiding(vf)["消退"]
    # asof 在倒挂那天之前：看不到之后的倒挂
    assert not um.panic_subsiding(vf, asof=vf.index[11])["消退"]
    assert um.panic_subsiding(vf, asof=pd.Timestamp("2026-12-30"))["可用"] is False


def test_vol_factor_targets_baseline():
    assert um.vol_factor(_fc(0.12))["系数"] == 1.0
    assert um.vol_factor(_fc(0.32))["系数"] == 0.5
    assert um.vol_factor(_fc(1.0))["系数"] == um.VOL_FLOOR
    assert um.vol_factor(None)["系数"] == 0.5


def test_oneil_only_halves_never_closes():
    calm = {"可用": True, "消退": False, "倒挂中": False, "比值": .9, "近期最高": .9}
    vol1 = {"可用": True, "系数": 1.0, "预测波动": .12, "基准波动": .16}
    assert um.market_gate(0.62, False, calm, vol1, {"状态": "确认上升"})["仓位上限"] == 1.0
    assert um.market_gate(0.62, False, calm, vol1, {"状态": "上升承压", "派发日": 9})["仓位上限"] == 0.5
    g = um.market_gate(0.62, False, calm, vol1, {"状态": "调整中"})
    assert g["状态"] == "减半" and g["仓位上限"] == 0.5


def test_gate_breadth_levels_and_relief():
    calm, vol1 = {"可用": True, "消退": False, "倒挂中": False, "比值": .9, "近期最高": .9}, {"可用": True, "系数": 1.0, "预测波动": .12, "基准波动": .16}
    up = {"状态": "确认上升"}
    assert um.market_gate(0.62, False, calm, vol1, up)["状态"] == "开放"
    assert um.market_gate(0.45, False, calm, vol1, up)["仓位上限"] == 0.5
    assert um.market_gate(0.30, False, calm, vol1)["状态"] == "关闭"
    relief = dict(calm, 消退=True)
    assert um.market_gate(0.30, False, relief, vol1, up)["仓位上限"] == 0.5
    assert um.market_gate(0.30, True, calm, vol1, up)["仓位上限"] == 0.5
    assert um.market_gate(0.62, False, calm, dict(vol1, 系数=0.5), up)["状态"] == "减半"


def test_calls_only_value_factor_gets_weight_and_tops_sell_first():
    board = pd.DataFrame({"代码": ["A", "B", "C", "D"], "顶部结论": ["", "", "🔴 离场", "🟠 减仓"],
                          "止损%": [-0.05, -0.05, -0.05, -0.05]})
    gate = {"状态": "开放", "仓位上限": 1.0}
    out = um.unified_calls(board, {"A", "C"}, gate).set_index("代码")
    assert out.loc["A", "统一结论"].startswith("✅")
    assert out.loc["B", "统一结论"].startswith("—") and out.loc["B", "选股分"] == 0
    assert out.loc["C", "统一结论"].startswith("🔴")  # 顶部先卖，哪怕入选价值因子
    assert out.loc["D", "统一结论"].startswith("🟠")
    # 1% 风险 / 5% 止损 = 20%，被单只 10% 和 上限÷入选数（1/2）限制 → 10%
    assert out.loc["A", "统一仓位"] == 0.10


def test_calls_respect_closed_gate_and_cap_split():
    board = pd.DataFrame({"代码": list("ABCDEFGHIJ"), "顶部结论": "", "止损%": -0.08})
    out = um.unified_calls(board, set("ABCDEFGHIJ"), {"状态": "减半", "仓位上限": 0.5})
    assert np.isclose(out["统一仓位"].sum(), 0.5)
    closed = um.unified_calls(board, {"A"}, {"状态": "关闭", "仓位上限": 0.0})
    assert closed.set_index("代码").loc["A", "统一结论"].startswith("⏳")


def test_calls_exclude_top_exits_from_cap_denominator():
    board = pd.DataFrame({
        "代码": list("ABCDEFGHIJ"),
        "顶部结论": [""] * 5 + ["🔴 离场"] * 3 + ["🟠 减仓"] * 2,
        "止损%": -0.08,
    })
    out = um.unified_calls(board, set("ABCDEFGHIJ"), {"状态": "减半", "仓位上限": 0.5}).set_index("代码")
    # 仅 5 只实际可买，0.5 / 5 = 0.10（不再被已触发顶部卖出的 5 只稀释到 0.05）
    assert np.allclose(out.loc[list("ABCDE"), "统一仓位"], 0.10)
    assert np.allclose(out.loc[list("FGHIJ"), "统一仓位"], 0.0)


def test_calls_handle_duplicate_tickers_safely():
    board = pd.DataFrame({
        "代码": ["A", "A", "B"],
        "顶部结论": ["", "🔴 离场", ""],
        "止损%": [-0.05, -0.05, -0.05],
    })
    out = um.unified_calls(board, {"A", "B"}, {"状态": "开放", "仓位上限": 1.0})
    assert list(out["统一结论"].str[:1]) == ["✅", "🔴", "✅"]
    assert list(out["统一仓位"]) == [0.10, 0.0, 0.10]

def test_sqm_evaluate_is_single_entry_and_excludes_stale_daily_bars():
    day = "2026-12-04"
    board = pd.DataFrame({
        "代码": ["TSLA", "NVDA", "SPCX", "PG", "OLD"],
        "price_as_of": [day, day, day, day, "2026-12-03"],
        "顶部结论": [""] * 5,
        "止损%": [-0.08] * 5,
    })
    out = um.SQM.evaluate(board, {"TSLA", "NVDA", "SPCX", "PG", "OLD"},
                          {"状态": "开放", "仓位上限": 0.4}, as_of=day)
    assert set(out["代码"]) == {"TSLA", "NVDA", "SPCX", "PG"}
    assert (out["统一结论"].str.startswith("✅")).all()
    assert out["统一仓位"].sum() <= 0.4 + 1e-9


def test_sqm_evaluate_fails_closed_without_daily_date_column():
    board = pd.DataFrame({"代码": ["TSLA"], "止损%": [-0.08]})
    with pytest.raises(ValueError, match="price_as_of"):
        um.SQM.evaluate(board, {"TSLA"}, {"状态": "开放", "仓位上限": 1.0}, as_of="2026-12-04")


def _board(n, fresh, tops=None):
    return pd.DataFrame({"代码": [f"T{i}" for i in range(n)], "止损%": [-0.08] * n, "顶部结论": tops or [""] * n,
                         "price_as_of": ["2026-12-04"] * fresh + ["2026-12-03"] * (n - fresh)})


def test_missing_bars_do_not_concentrate_the_remaining_positions():
    """80 只入选，只有 8 只有当天数据：每只仍是 1/80，不能升到 10%。"""
    gate, picks = {"状态": "开放", "仓位上限": 1.0}, {f"T{i}" for i in range(80)}
    full = um.SQM.evaluate(_board(80, 80), picks, gate, as_of="2026-12-04").set_index("代码")["统一仓位"]
    part = um.SQM.evaluate(_board(80, 8), picks, gate, as_of="2026-12-04").set_index("代码")["统一仓位"]
    assert len(part) == 8 and (part == full[part.index]).all() and part.max() == 0.0125


def test_exit_signal_survives_a_missing_bar_but_is_labelled_and_expires():
    b = _board(5, 1, ["", "🔴 离场", "🟠 减仓", "", "🔴 离场"])
    b.loc[4, "price_as_of"] = "2026-11-02"
    s = um.stale_conclusions(b, "2026-12-04")
    assert s[1].startswith("🔴 离场·数据停在 12-03") and s[2].startswith("🟠 减仓 1/3·数据停在 12-03")
    assert s[3] == um.MISMATCH and s[4] == um.MISMATCH


def test_downstream_keeps_stale_exit_as_a_warning_not_a_formal_call(tmp_path):
    (tmp_path / "data").mkdir()
    pd.DataFrame([{"代码": "PG", "price_as_of": "2026-12-03", "统一结论": "🔴 离场·数据停在 12-03（x）", "统一仓位": 0.0, "正式状态": "stale"},
                  {"代码": "KO", "price_as_of": "2026-12-03", "统一结论": "✅ 买（价值因子）", "统一仓位": 0.1, "正式状态": "current"}]
                 ).to_csv(tmp_path / "data/resonance_board.csv", index=False)
    pg, ko = (um.formal_sqm_result(tmp_path, t, "2026-12-04") for t in ("PG", "KO"))
    assert pg["status"] == "stale" and pg["conclusion"] is None and pg["last_exit"].startswith("🔴")
    assert "last_exit" not in ko and ko["position"] == 0.0
    assert "离场信号仍需留意" in um.format_formal_sqm(tmp_path, "PG", "2026-12-04")
    assert "留意" not in um.format_formal_sqm(tmp_path, "KO", "2026-12-04")
