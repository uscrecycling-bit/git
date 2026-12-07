"""AQMRE 自动升级闭环：假设队列、验证线、SEE 闸门、衰减监测、状态页。"""
import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from quant_lab import research_protocol as rp
from quant_lab.mre.decay import decay_status
from simons_evolution.auto_upgrade import evaluate_competition
from simons_evolution.hypothesis_bridge import register_error_hypotheses


def _reg(tmp_path, seal_mean=0.01, seal_t=1.5, seal_n=16):
    reg = tmp_path / "test_registry.csv"
    base = dict(family="族", study="s", horizon="1个月", path=reg)
    rp.register(factor="新因子", phase="发现期", start="2010-01-01", end="2020-12-31", n=120, mean=0.02, nw_t=4.0, **base)
    rp.register(factor="新因子", phase="验证期", start="2021-01-01", end="2025-06-30", n=50, mean=0.02, nw_t=4.0, **base)
    rp.register(factor="新因子", phase="封存段", start=rp.SEAL_START, end="2026-11-30", n=seal_n, mean=seal_mean,
                nw_t=seal_t, **base)
    return reg


def test_cleared_for_promotion_rules(tmp_path):
    for d in "abcd":
        (tmp_path / d).mkdir()
    assert list(rp.cleared_for_promotion(_reg(tmp_path / "a"))["因子"]) == ["新因子"]
    assert rp.cleared_for_promotion(_reg(tmp_path / "b", seal_mean=-0.01, seal_t=-1.5)).empty   # 封存段反向
    assert rp.cleared_for_promotion(_reg(tmp_path / "c", seal_t=0.5)).empty                    # 太弱
    assert rp.cleared_for_promotion(_reg(tmp_path / "d", seal_n=6)).empty                      # 样本太少
    assert "走完验证线" in rp.seal_report(tmp_path / "b" / "test_registry.csv")


def _policy(**kw):
    return {"enabled": True, "单次权重最大变化": 1.0, "当前可晋级因子": ["价值因子", "新因子"],
            "历史已验证因子": ["价值因子"], **kw}


def test_see_gate_blocks_uncleared_new_factor():
    from tests.test_see_auto_upgrade import competition as full, research as res
    research = res({"价值因子": .5, "新因子": .5})
    comp = full()
    comp.update({"champion_weights": {"价值因子": 1.0}, "challenger_weights": {"价值因子": .5, "新因子": .5}})
    blocked = evaluate_competition(_policy(), research, comp, cleared=set())
    assert blocked["status"] == "blocked_registry_gate" and "新因子" in blocked["reasons"][0]
    passed = evaluate_competition(_policy(), research, comp, cleared={"新因子"})
    assert passed["status"] != "blocked_registry_gate"


def test_hypothesis_queue_and_bridge(tmp_path):
    q, b = tmp_path / "hypotheses.csv", tmp_path / "budgets.csv"
    analysis = {"status": "ok", "hypotheses": [
        {"dimension": "forecast_market_state", "group": "stress_forecast", "diagnostic": {"n": 80}}]}
    assert register_error_hypotheses(analysis, path=q, budgets=b) == ["SEE错误学习·forecast_market_state=stress_forecast"]
    assert register_error_hypotheses(analysis, path=q, budgets=b) == []          # 不重复
    assert len(rp.pending_hypotheses(q)) == 1
    st = rp.budget_status("SEE错误学习·forecast_market_state=stress_forecast", tmp_path / "test_registry.csv", b)
    assert st["预算"] == 2 and st["已用"] == 0
    assert register_error_hypotheses({"status": "insufficient_data"}, path=q, budgets=b) == []


def test_decay_status_rules():
    idx = pd.date_range("2020-01-31", periods=48, freq="ME")
    good = pd.Series(0.02 + 0.01 * np.sin(np.arange(48)), idx)
    assert decay_status(good, +1)["状态"] == "正常"
    fading = good.copy(); fading.iloc[-12:] = -0.01
    assert decay_status(fading, +1)["状态"] == "警告"
    reversed_ = pd.Series(-0.02 + 0.005 * np.sin(np.arange(48)), idx)
    assert decay_status(reversed_, +1)["状态"] == "严重"
    assert decay_status(reversed_, -1)["状态"] == "正常"                        # 方向按验证期
    assert decay_status(good.tail(4), +1)["状态"] == "样本不足"


def test_status_page_and_decay_from_ic(tmp_path, monkeypatch):
    sys.path.insert(0, "scripts")
    import aqmre_status as st
    reg = _reg(tmp_path)
    watch = st.watch_list(reg)
    assert list(watch["因子"]) == ["新因子"] and watch["方向"].iloc[0] == 1
    idx = pd.date_range("2022-01-31", periods=30, freq="ME")
    ic = {"股票池": {"族": {"每月IC": {"新因子": {str(d.date()): -0.01 for d in idx}}}}}
    rows = st.decay_from_ic(ic, watch.assign(研究族="每月IC单项·族"))
    assert rows[0]["状态"] == "严重"
    md = st.render({"as_of": "2026-11-30", "rows": rows}, registry=reg, hyp=tmp_path / "none.csv")
    assert "严重" in md and "新因子" in md and "已试变体" in md


def test_see_monthly_script_imports_without_pythonpath(tmp_path):
    out = subprocess.run([sys.executable, "scripts/see_monthly_upgrade.py", "--schedule-check"], capture_output=True,
                         text=True, cwd=".", env={"PATH": "/usr/bin:/bin"})
    assert out.returncode == 0 and out.stdout.startswith("run=")


def test_biased_pool_not_cleared(tmp_path):
    reg = tmp_path / "test_registry.csv"
    base = dict(family="日频·基本面·约3000流动池", study="alpha_batch", horizon="20日", path=reg)
    rp.register(factor="回购", phase="发现期", start="2010-01-01", end="2020-12-31", n=1000, mean=0.01, nw_t=4.0, **base)
    rp.register(factor="回购", phase="验证期", start="2021-01-01", end="2025-06-30", n=1000, mean=0.04, nw_t=5.0, **base)
    rp.register(factor="回购", phase="封存段", start=rp.SEAL_START, end="2026-11-30", n=300, mean=0.03, nw_t=3.0, **base)
    assert rp.cleared_for_promotion(reg).empty
    assert len(rp.cleared_for_promotion(reg, include_biased=True)) == 1
    assert "幸存者偏差" in rp.seal_report(reg)
