from quant_lab import full_report_calibration as cal


def test_direction_requires_significant_relative_result_and_consistent_sign():
    assert cal.historical_direction([]) == 0
    assert cal.historical_direction([(5, {"newey_west_t": 2.55})]) == 0
    assert cal.historical_direction([(5, {"newey_west_t": None})]) == 0
    assert cal.historical_direction([(20, {"newey_west_t": -3.1})]) == -1
    assert cal.historical_direction([(5, {"newey_west_t": 2.7}), (20, {"newey_west_t": 3.1})]) == 1
    assert cal.historical_direction([(5, {"newey_west_t": 2.7}), (20, {"newey_west_t": -3.1})]) == 0


def test_report_signals_remove_stale_direction_and_preserve_unrelated(tmp_path, monkeypatch):
    from quant_lab import signals
    from scripts.full_report import save_report_signals

    monkeypatch.setattr(signals, "DIR", tmp_path)
    signals.write("分析报告", [{"代码": "NVDA", "方向": "多"}, {"代码": "GOOGL", "方向": "空"}], "2026-12-03")
    signals.write("分析报告", [{"代码": "NVDA", "方向": "空"}, {"代码": "GOOGL", "方向": "多"}], "2026-12-04")
    save_report_signals({"2026-12-04": {"NVDA"}}, {})
    seen = list(signals.load_all()[["日期", "代码", "方向"]].itertuples(index=False, name=None))
    assert ("2026-12-04", "NVDA", "空") not in seen
    assert ("2026-12-03", "NVDA", "多") in seen
    assert ("2026-12-04", "GOOGL", "多") in seen
