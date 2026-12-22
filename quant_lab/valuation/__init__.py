"""SQRC V3.0 · C01 智能估值引擎（分析域 valuation）。💭 观察，0 票：不改正式价值因子，不进 SQM。

facts → 输入（每个数带来源、财报期、可得日）；classify → 按商业模式选方法；methods → 估值方法库；
engine → 三情景、敏感性、反推市场预期、sqrc.analysis_result.v1 输出；report → 中文报告。
设计与参数依据：shared/设计/SQRC-V3.0-C01-智能估值数学设计.md。不构成投资建议。"""
from .engine import evaluate
from .facts import Facts

__all__ = ["Facts", "evaluate"]
