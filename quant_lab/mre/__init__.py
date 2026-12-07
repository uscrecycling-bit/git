"""AQMRE 自主量化数学研究引擎（原名 MRE；用户 2026-12-07 定名，SQRC 的核心）的数学工具层（任务 42、46）：被多处用到的纯函数，每个都在模块说明里写公式。

- multitest：Bonferroni、Holm、BH-FDR
- timeseries：Newey–West（自动 / 手动滞后）、块自助法置信区间、只用过去的滚动分位
- cross_section：IC（Spearman / Pearson）、IC 汇总与 ICIR、IC 衰减、分组收益与单调性、换手率
- probability：Brier、对数损失、可靠性曲线与 ECE、等渗回归校准
- risk：Ledoit–Wolf 协方差收缩
- baselines：等权合成、历史概率、前推 Logistic / Ridge、同样本对比（复杂模型须胜过它们）
- 防过拟合（DSR、PSR、PBO、净化切分）沿用 `quant_lab.overfit`，市场状态沿用 `quant_lab.regime.label`，
  这里只转出，不重写。
"""
from quant_lab.mre.baselines import beats_baselines, compare, equal_weight_composite, historical_probability, walk_forward
from quant_lab.mre.cross_section import (ic_decay, ic_series, ic_summary, monotonicity, quantile_labels,
                                         quantile_returns, turnover)
from quant_lab.mre.multitest import bh_fdr, bonferroni, holm
from quant_lab.mre.probability import IsotonicCalibrator, brier, brier_skill, log_loss, reliability_curve
from quant_lab.mre.risk import ledoit_wolf
from quant_lab.mre.timeseries import (block_bootstrap_ci, long_run_variance, newey_west, newey_west_t,
                                      nw_auto_lags, rolling_percentile)
from quant_lab.overfit import deflated_sharpe, expected_max_sharpe, pbo_cscv, probabilistic_sharpe, purged_splits
from quant_lab.regime import label as market_regime

__all__ = [
    "bh_fdr", "bonferroni", "holm",
    "newey_west", "newey_west_t", "nw_auto_lags", "long_run_variance", "block_bootstrap_ci", "rolling_percentile",
    "ic_series", "ic_summary", "ic_decay", "quantile_labels", "quantile_returns", "monotonicity", "turnover",
    "brier", "brier_skill", "log_loss", "reliability_curve", "IsotonicCalibrator",
    "ledoit_wolf",
    "equal_weight_composite", "historical_probability", "walk_forward", "compare", "beats_baselines",
    "deflated_sharpe", "expected_max_sharpe", "probabilistic_sharpe", "pbo_cscv", "purged_splits",
    "market_regime",
]
