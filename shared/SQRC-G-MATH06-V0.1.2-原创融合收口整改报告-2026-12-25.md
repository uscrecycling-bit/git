# SQRC V3.1 — G-MATH06 V0.1.2 原创跨领域数学融合收口整改报告

- **模块编号与版本**：`G-MATH06` · `V0.1.2`（基于 V0.1.1 `555ccc32` 增量收口）
- **日期与分支**：`2026-12-25` · `research/g-math06-v0.1.2-original-math-fusion`
- **代码实现**：`research/g_math06_original_fusion.py`
- **测试套件**：`research/test_g_math06_original_fusion.py`（**42 / 42 单元测试与回归测试全部通过**）
- **SKB 归档**：`shared/skb/g_math06_v0_1_2_original_fusion.json`
- **硬性治理**：`PRODUCTION_WEIGHT = 0.0` · `CALIBRATION_STATUS = "UNCALIBRATED"` · `RESEARCH_ONLY = True` · `SYNTHETIC_VALIDATION_ONLY = True`。未修改 `main`、V0.1、V0.1.1、V3.0 框架、冻结模块或 G-MATH01..05 分支。

---

## 一、Issue #283 复审意见 `8071070795` 剩余项逐条关闭矩阵

| 类别 | 复审意见 `8071070795` 提出的问题 | V0.1.2 收口整改 | 对应回归测试 |
|---|---|---|---|
| **1. 严格 PIT 与数值溢出防护** | `STRICT_PIT` 下缺少 `oi/iv/spot_available_at_ns` 静默回退到成交时间戳；极大 `datetime64` 转秒可能溢出；`np.diff(int64)` 有符号溢出；数值/对象数组混入 `bool` | `STRICT_PIT` 下缺失任一可用时间流立即抛出 `ValueError("PIT_MISSING_STREAM_TIMESTAMP...")`（绝不回退）；`_check_datetime64_ns_range` 先校验 `datetime64[Y]` 年份再转秒；单调性改用无溢出直接比较 `ev[1:] < ev[:-1]`，相对时间差改用 Python 任意精度 `int` 减法；新增 `_reject_mixed_booleans` 递归拦截 `[True, 1.0]` 与 `dtype=object` 布尔混入 | `test_33`, `test_34` |
| **2. Exact OT 输入校验与 BL 门控** | `exact_1d_wasserstein_discrete` 缺少权重/形状/`tail_alpha` 校验，丢弃 `<1e-15` 区间时仍无条件标 `EXACT`；BL 缺少看涨价格无套利上下界、远期均值仅打日志未门控、缺少条件密度显式标签 | 补齐有限值/非负权重/正总质量/形状匹配/`0 < tail_alpha <= 0.5` 校验，追踪 `dropped_mass_sum` 并在 `>0` 时标为 `EXACT_UP_TO_MACHINE_EPS`；BL 补齐 $\max(0, Se^{-qT}-Ke^{-rT}) \le C(K) \le Se^{-qT}$ 无套利上下界硬拒算、`forward_mean_gate_passed` 门控（超阈值返回 `FORWARD_MARTINGALE_GATE_FAILED`）及 `TRUNCATED_GRID_CONDITIONAL_DENSITY` 标签 | `test_35`, `test_36` |
| **3. CMI 校准证据、置换分辨率与 OT 溯源** | `ConditionalCalibrationEvidence` 允许任意方法字符串且 500 次试验不足以验证 1% I 类错误；默认置换数不足以达到 Holm 0.01 分辨率；`ot_distribution_pairs` 在 `STRICT_PIT` 下缺少独立时间戳溯源 | `ConditionalCalibrationEvidence` 强制校验白名单方法集合、64 位十六进制 `experiment_sha256` 哈希绑定及 `n_calibration_trials >= 2000`（不足触发 `BLOCKED_INSUFFICIENT_CALIBRATION_TRIALS`）；当 $1/(n_{\text{perm}}+1) > 0.01/(2m)$ 时强制阻断正式准入（`PERMUTATION_RESOLUTION_INSUFFICIENT_FOR_HOLM_001`）；`STRICT_PIT` 下提供 `ot_distribution_pairs` 必须提供逐对 `ot_pair_available_at_ns` | `test_37`..`test_39` |
| **4. EVT 搜索边界/收敛门控与 Copula 稀疏共超额门控** | EVT 粗网格上限 `3.5` 与报告 `xi_search_bounds=(-0.48, 4.0)` 不一致；未收敛仍可能透传下游；Copula 共超额极少时仍可能标 `OK` | 粗网格严格对齐 `np.linspace(xi_lo_bound, xi_hi_bound, 96)`（实测 Pareto $\xi=3.75$ 准确检出 $\hat{\xi} > 3.5$）；未收敛直接返回 `GPD_OPTIMIZER_NOT_CONVERGED` 并阻断下游预警与 VaR；新增 `min_co_exceedances` 门控，共超额不足返回 `COPULA_INSUFFICIENT_COEXCEEDANCES` 与 `REFUSED_COPULA_SPARSE_COEXCEEDANCES`（同时保留无条件自助 CI） | `test_40`..`test_42` |

---

## 二、全量验证结果
- 执行命令：`python3 -m unittest -v research/test_g_math06_original_fusion.py`
- 测试统计：**42 / 42 全部通过（0 失败，0 跳过）**
- 保留全部 V0.1（20 项）与 V0.1.1（12 项）测试，并新增 10 项 V0.1.2 专项反例与门控回归测试（`test_33`..`test_42`）。
