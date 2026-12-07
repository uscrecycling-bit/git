"""SEE 错误学习 → AQMRE 待检验假设（自动升级闭环第 1 步）。

error_learning.analyze_errors 找到“两段时间里都持续偏差”的分组后，这里把每个分组变成一条假设：
放进 data/research/hypotheses.csv（状态“待检验”），并为它的研究族登记一个很小的试验预算（默认 2 个变体），
以后检验结果按同一族做多重检验。只登记，不训练、不改权重。
"""
from __future__ import annotations

import json
from pathlib import Path

from quant_lab import research_protocol as rp

DEFAULT_BUDGET = 2


def register_error_hypotheses(analysis: dict, *, budget: int = DEFAULT_BUDGET,
                              path: Path | None = None, budgets: Path | None = None) -> list[str]:
    """返回本次新加入队列的研究族。analysis 不是 ok 状态时什么都不做。"""
    if analysis.get("status") != "ok":
        return []
    path = rp.HYPOTHESES if path is None else path
    added = []
    for h in analysis.get("hypotheses", []):
        family = f"SEE错误学习·{h['dimension']}={h['group']}"
        claim = (f"SPY 20 日上涨概率预测在“{h['dimension']}={h['group']}”时持续偏差（两段 Brier 都高于其余样本）；"
                 "检验：该状态下单独再校准或改用历史概率基准，样本外 Brier 是否显著下降")
        if rp.propose_hypothesis(source="SEE错误学习", family=family, claim=claim, budget=budget,
                                 detail=json.dumps(h.get("diagnostic", {}), ensure_ascii=False),
                                 path=path, budgets=budgets):
            added.append(family)
    return added
