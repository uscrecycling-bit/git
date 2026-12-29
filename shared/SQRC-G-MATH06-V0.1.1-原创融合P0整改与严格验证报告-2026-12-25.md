# SQRC V3.1 — G-MATH06 V0.1.1 原创跨领域数学融合 P0 整改与严格验证报告

- **模块编号与版本**：`G-MATH06` · `V0.1.1`（基于 V0.1 `c1c9256d` 增量整改）
- **日期与分支**：`2026-12-25` · `research/g-math06-v0.1.1-original-math-fusion`
- **代码实现**：`research/g_math06_original_fusion.py`
- **测试套件**：`research/test_g_math06_original_fusion.py`（**32 / 32 单元测试与 P0 回归测试全部通过**）
- **SKB 归档**：`shared/skb/g_math06_v0_1_1_original_fusion.json`
- **硬性治理**：`PRODUCTION_WEIGHT = 0.0` · `CALIBRATION_STATUS = "UNCALIBRATED"` · `RESEARCH_ONLY = True` · `SYNTHETIC_VALIDATION_ONLY = True`。未修改 `main`、V0.1 分支、V3.0 框架、冻结模块及 G-MATH01..05 分支。

---

## 一、Issue #283 复审意见 `8070719206` 逐条 P0 关闭矩阵

| 领域 | 复审意见 `8070719206` 指出的 P0 缺陷 | V0.1.1 数学与代码整改 | 对应回归测试 |
|---|---|---|---|
| **共享 PIT 与溢出防护** | `uint64`/`datetime64[ns]` 静默回绕溢出；标量/数组维度不匹配；未来标签 `as_of` vs `train_cutoff` 过滤契约不明 | `_to_ns_int64` 硬拒 `uint64 > int64_max`、超出 `[1678, 2262]` 的 `datetime64` 及标量/数组维度错配；`validate_pit_streams` 显式报告 `n_labels_after_as_of`、`n_labels_after_train_cutoff` 与 `label_filter_contract` | `test_21`, `test_22` |
| **方向一：Hawkes + Bayesian** | 固定参数 HMM 后验未显式区分；`UNKNOWN` 方向边界暗含 `alpha_self >= alpha_cross`；谱半径 `>= 1.0` 未预警/未拒算平稳强度；OI/IV/Spot 未分流 PIT | 标明 `FIXED_PARAM_HMM_UNCALIBRATED_POSTERIOR`；对 `all_plus` 与 `all_minus` 双顶点取精确 `min/max`，在 `alpha_self < alpha_cross` 下仍严格成立；`rho >= 1.0` 输出 `NON_STATIONARY_EXPLOSIVE_HAWKES_WARNING` 且置 `stationary_intensity=None`；支持独立 `oi/iv/spot_available_at_ns` PIT 校验 | `test_23`, `test_24` |
| **方向二：BL + 曲面 OT** | 缺少看涨价差斜率无套利检验、总密度质量 `<= 1` 检验与远期鞅均值检验；2000 分位数网格存在离散化误差 | 补齐 `dC/dK in [-exp(-rT), 0]`、`int q(K)dK <= 1 + tol`、截断尾质量告警及 `E_q[K] vs F = S exp((r-q)T)` 鞅一致性检验；全面替换为 **精确 CDF 跳跃断点解析积分**（`exact_1d_wasserstein_discrete`，零网格离散误差） | `test_25`, `test_26` |
| **方向三：CMI + OT 正交化** | 未校验当前时点 $t$ 特征可用性；CMI 用残差而 MI 用原始变量导致交互信息非同变量；OT 未真正在函数体内参与；裸布尔 `conditional_exchangeability_calibrated` 旁路且全局/单因子准入混淆 | 计算 `orth_out[t]` 前强制检验 `available_at_x[t] <= t` 且 `available_at_z[t] <= t`（否则 `NaN` + `CURRENT_FEATURE_NOT_YET_AVAILABLE_AT_T`）；统一单变量口径（`cmi_variable_mode`），精确满足 $II = I(X_{\text{eval}}; Y \mid Z) - I(X_{\text{eval}}; Y)$；新增 `ot_distribution_pairs` 在函数体内直接计算因果 1D Exact OT 特征；改用结构化 `ConditionalCalibrationEvidence` 并拆分全局 `formal_gate_eligible` 与逐候选 `candidate_formal_holm_001_passed` | `test_27`..`test_30` |
| **方向四：EVT + Copula + BSM** | 缺少 $\xi$ 搜索边界与收敛状态诊断；`p_u < 0.01` 时盲目外推 `VaR_99`；自助法静默丢弃低共超额样本存在选择偏差；有限分位数 $\hat{\lambda}_L(q)$ 未与渐近 $\lambda_L$ 区分；35% 冲击硬上限及欧式单腿 BSM 边界未标注 | 输出 `xi_search_bounds`、`optimizer_converged`、`hit_xi_bound`；`p_u < 0.01` 置 `var_99_extrapolation_invalid=True` 且 `var_99=None`；输出 `BOOTSTRAP_LOW_COEXCEEDANCE_SELECTION_BIAS_WARNING` 与无条件自助 CI，标明 `FINITE_QUANTILE_EMPIRICAL_TAIL_DEPENDENCE_NOT_ASYMPTOTIC_LAMBDA`；取消 35% 硬上限并新增 `-50% / +50v / 5x` 极端尾崩情景，标明 `EUROPEAN_BSM_SINGLE_LEG_APPROX_NOT_FULL_AMERICAN_WHEEL_PNL` | `test_31`, `test_32` |

---

## 二、V0.1.1 核心实测验证结果

1. **方向一（交叉激发主导 + 爆炸预警）**：
   - 当 $\alpha_{\text{self}} = 0.10 < \alpha_{\text{cross}} = 0.60$ 时，`UNKNOWN` 方向精确极值区间为 `[-0.3998, +0.2969]`（严格满足 `lower < upper`）；
   - 爆炸参数下分支谱半径 $\rho = 3.8816 \ge 1.0$ -> `NON_STATIONARY_EXPLOSIVE_HAWKES_WARNING`，平稳强度置 `None`；
   - 单独注入 `oi_available_at_ns > as_of_ns` 精准触发 `PIT_LEAKAGE_REJECTED` 并定位泄露流名称。
2. **方向二（精确 CDF 断点积分 + 完整无套利检验）**：
   - 两点离散分布闭式解验证误差 $< 10^{-14}$（`W1 = 2.0`, `W2 = sqrt(5)`, `lss_err < 1e-14`）；
   - 均值与 ATM 价格不变的左尾变形反例（`EXACT_CDF_BREAKPOINT_INTEGRATION`）：`W1 = 1.7956`、`W2 = 2.3730`、**`shape_share = 98.23%`**、`lss_err = 1.04e-13`、`left_tail_signed_shift = -3.3417`、远期鞅均值相对误差 `0.0475%`；
   - 看涨价差斜率 $dC/dK = -1.2 < -e^{-rT}$ 准确触发 `ARBITRAGE_VIOLATION`。
3. **方向三（当前时点 PIT + 同变量交互信息 + 函数内真 OT 参与）**：
   - 行 `45` 特征延迟可用（`available_at_x[45] > ev[45]`）输出 `NaN` + `CURRENT_FEATURE_NOT_YET_AVAILABLE_AT_T`；
   - 同变量交互信息恒等式 $|II - (I(X_{\text{eval}}; Y \mid Z) - I(X_{\text{eval}}; Y))| < 10^{-14}$；
   - 通过 `ot_distribution_pairs` 在函数体内实时计算的 1D Exact OT 形状特征检出 **`CMI = 0.7283 nats`**、**`BY-FDR p = 0.0370`**；
   - 结构化 `ConditionalCalibrationEvidence` 校验下，全局 `formal_gate_eligible = True` 时仅显著因子 `sig` 通过 `candidate_formal_holm_001_passed`（`formal_admitted_factors = ("sig",)`），零信号因子 `null` 仍为 `False`。
4. **方向四（EVT `p_u < 0.01` 阻断 + Copula 选择偏差披露 + 极端 `-50%` BSM 压测）**：
   - 2500 样本在 `q = 0.992`（`p_u = 0.008 < 0.01`）下准确标记 `var_99_extrapolation_invalid = True`、`var_99 = None`；
   - 独立收益小尾分位重抽样自动发出 `BOOTSTRAP_LOW_COEXCEEDANCE_SELECTION_BIAS_WARNING` 并同时给出无条件自助 CI；
   - TSLA 卖 10 张 `$225P` 在新增极端尾崩情景（`-50% / +50v / 5x spread`）下：精确 BSM 亏损 **`-$94,331.99`** vs Delta 线性代理 `-$27,659.83`（凸性低估 **`$66,672.15`**），计入滑点 `-$7,481.75` 后净亏损 **`-$101,813.74`**，并附带欧式 BSM 单腿近似边界声明。
