import pandas as pd

from quant_lab import signals as sg


def test_write_and_consensus(tmp_path, monkeypatch):
    monkeypatch.setattr(sg, "DIR", tmp_path)
    sg.write("a", [{"代码": "SPY", "方向": "多", "强度": 70, "止损": 731.9, "状态": "有效"},
                   {"代码": "NVDA", "方向": "多", "强度": 60, "状态": "观察"}], "2026-12-03")
    sg.write("b", [{"代码": "NVDA", "方向": "空", "强度": 60, "状态": "观察"},
                   {"代码": "XYZ", "方向": "多", "状态": "无效"}], "2026-12-03")
    sg.write("a", [{"代码": "SPY", "方向": "多", "强度": 75, "状态": "有效"},
                   {"代码": "NVDA", "方向": "多", "强度": 60, "状态": "观察"}], "2026-12-03")  # 重跑覆盖当天
    allsig = sg.load_all()
    assert len(allsig[allsig["模型"] == "a"]) == 2
    c = sg.consensus(allsig).set_index("代码")
    assert c.at["SPY", "共识"] == "偏多" and c.at["SPY", "净票"] == 2
    assert c.at["NVDA", "共识"].startswith("分歧")
    assert c.at["XYZ", "净票"] == 0


def test_consensus_separates_validated(tmp_path, monkeypatch):
    monkeypatch.setattr(sg, "DIR", tmp_path)
    sg.write("ok", [{"代码": "SPY", "方向": "多", "状态": "有效"}], "2026-12-03")
    sg.write("obs", [{"代码": "SPY", "方向": "空", "状态": "观察"}], "2026-12-03")
    allsig = sg.load_all()
    v = sg.consensus(allsig, statuses=sg.VALIDATED).set_index("代码")
    o = sg.consensus(allsig, statuses=("观察",)).set_index("代码")
    assert v.at["SPY", "看空"] == 0 and v.at["SPY", "看多"] == 2
    assert o.at["SPY", "看多"] == 0 and o.at["SPY", "看空"] == 1


def test_demoted_models_do_not_vote(tmp_path, monkeypatch):
    import json

    import pandas as pd

    from quant_lab import signals as sg
    d = tmp_path / "signals"
    d.mkdir()
    monkeypatch.setattr(sg, "DIR", d)
    (tmp_path / "model_registry.json").write_text(json.dumps({"坏模型": {"live_status": "自动降级"}}), encoding="utf-8")
    sig = pd.DataFrame([{"日期": "2026-12-03", "代码": "SPY", "方向": "多", "强度": 50, "止损": "", "模型": m, "状态": "观察"}
                        for m in ("坏模型", "好模型")])
    out = sg.drop_demoted(sig)
    assert list(out["模型"]) == ["好模型"]


def test_retired_models_stop_writing_and_voting_but_keep_history(tmp_path, monkeypatch):
    import json
    d = tmp_path / "signals"
    monkeypatch.setattr(sg, "DIR", d)
    row = lambda m: {"代码": "SPY", "方向": "多", "状态": "观察", "模型": m}  # noqa: E731
    sg.write("旧", [row("旧")], "2026-12-21")
    sg.write("混合", [row("旧"), row("新")], "2026-12-21")
    before = (d / "旧.csv").read_text(encoding="utf-8")
    (tmp_path / "retired_models.json").write_text(json.dumps({"退役": {"旧": "重复"}}), encoding="utf-8")
    sg.write("旧", [row("旧")], "2026-12-21")          # 同一天重跑也不能抹掉历史
    sg.write("旧", [], "2026-12-22")
    assert (d / "旧.csv").read_text(encoding="utf-8") == before
    sg.write("混合", [row("旧"), row("新")], "2026-12-22")
    m = pd.read_csv(d / "混合.csv")
    assert list(m.loc[m["日期"] == "2026-12-22", "模型"]) == ["新"]
    assert set(sg.drop_demoted(sg.load_all())["模型"]) == {"新"}


def test_formal_model_is_never_retired():
    assert not {"价值因子", "统一模型"} & sg.retired()
