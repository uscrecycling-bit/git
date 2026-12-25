# SQRC V3.1 G-MATH03 V0.2：极端风险数学静态复审整改研究报告

- **任务编号**：G-MATH03 V0.2（响应 Issue #283 ChatGPT 静态复审评论 `8069687808`）
- **基线版本**：V0.1 分支 `research/g-math03-extreme-risk`（提交 `7386834d6e439d7e6aa67b311469bf54b7c08d0c`，保持原样未修改）
- **整改分支**：`research/g-math03-v0.2-extreme-risk`（从 V0.1 分支切出，相对 `main` 自包含）
- **报告日期**：2026-12-25
- **研究纪律声明**：
  - `PRODUCTION_WEIGHT = 0.0`，`CALIBRATION_STATUS = "UNCALIBRATED"`，`RESEARCH_ONLY = True`
  - 不修改 `main`、不修改 SQRC V3.0 统一框架、不触碰已封存 O02/O03/O04、不接入付费数据、不进行未经批准的历史回测或实盘交易、不接入正式风控。

---

## 一、ChatGPT 复审 8 项整改逐条对照表

| 编号 | ChatGPT 复审意见（Issue #283 评论 `8069687808`） | V0.2 代码与报告整改落地 | 对应专项测试 |
|---|---|---|---|
| **1** | MLE $\xi \ge -0.49$ 为受约束估计，标注边界及优化收敛；PWM 校验支持集/有限似然，禁止无效拟合标为 OK | `GPDFitResult` 新增 `constrained_mle`、`xi_lower_bound=-0.49`、`boundary_hit`、`optimizer_converged`、`fit_valid`、`support_valid`；PWM 强制校验 $\beta > 0$ 且 $\forall y_i, 1+\xi y_i/\beta > 0$ 与有限对数似然，违规返回 `INVALID_FIT`（`xi=None, beta=None`），绝不标 `OK` | `test_fix1_constrained_mle_boundary_and_pwm_support_violation` |
| **2** | `empirical_tail_dependence` 无尾部样本返回缺失而非 0，报告实际样本及区间 | 返回 `EmpiricalTailDependenceResult`：缺样时返回 `None` + `INSUFFICIENT_TAIL_SAMPLES`（绝不返回 `0.0`）；报告 `n_tail_x`、`n_tail_joint` 与 95% Wilson 二项置信区间 | `test_fix2_empirical_tail_missing_samples_and_wilson_ci` |
| **3** | IRLS 输出收敛与目标函数诊断，对照可信分位数回归实现 | `quantile_regression_irls` 返回 `QuantileRegressionResult`（`converged`、`iterations`、`pinball_loss`、`max_weight_step`）；新增独立精确 1D 凸分位数回归求解器 `quantile_regression_exact` 做最优性交叉校验 | `test_fix3_irls_diagnostics_and_exact_qr_crosscheck` |
| **4** | 5 个尾部事件不足以可靠估计 95% 条件分位数，增加有效样本门槛及区间 | `MIN_TAIL_EVENTS_HARD` 提升至 **15**（推荐警告线 **30**），$<15$ 硬拒算返回 `INSUFFICIENT_TAIL_EVENTS`；输出 MES、$\Delta\text{CoVaR}$、经验 CoVaR 的循环块自助法 95% 置信区间 | `test_fix4_effective_tail_threshold_and_block_bootstrap_ci` |
| **5** | rolling EVT 保留 `status/tail_flag/es_finite/warnings`，非有限 ES 不得被下游静默丢弃 | `causal_rolling_evt_risk` 返回 `CausalRollingEVTSeries`，逐期保留 `status`、`tail_flag`、`es_finite`、`non_finite_es_alert`、`warnings`、`n_exceedances`，显式保留 `es[t] = +inf` | `test_fix5_rolling_evt_preserves_status_and_non_finite_es_alert` |
| **6** | 明确 Student-$t$ `df` 为情景参数非拟合结果，有限 $q$ 经验依赖不可直接与渐近 $\lambda$ 比较 | 显式输出 `student_t_df_source = "SCENARIO_PARAMETER_NOT_FITTED"`、`is_asymptotic = False` 及 `comparison_note = "FINITE_Q_EMPIRICAL_NOT_DIRECTLY_COMPARABLE_TO_ASYMPTOTIC_LAMBDA"`，API 字段严格区隔 `*_asymptotic` 与 `*_finite_q` | `test_fix6_and_fix7_student_t_scenario_label_and_wheel_disclaimer` |
| **7** | Wheel 需期权重定价、IV 跳升、保证金压力，不能用标的收益替代 | 新增模块及结果字段常量 `WHEEL_UNDERLYING_PROXY_LIMITATION`，在代码与报告中明确股票收益尾部仅为背景读数，不可替代期权级 Wheel 风险建模 | `test_fix6_and_fix7_student_t_scenario_label_and_wheel_disclaimer` |
| **8** | 时间戳/PIT 对齐、波动率聚集、阈值敏感性与依赖稳健区间；修正“行业集中度上限隐含高斯尾独立”措辞 | 滚动估计器支持 `event_times` / `available_at` PIT 强制对齐（`available_at <= as_of`）；新增 `volatility_clustering_diagnostic`、`gpd_threshold_sensitivity` 与 `circular_block_bootstrap_ci`；下述第四节正式修正措辞 | `test_fix8_pit_alignment_volatility_clustering_and_threshold_sensitivity` |

---

## 二、V0.2 关键数学补充与推导

### 2.1 受约束 MLE 边界与 PWM 支持集有效性（整改项 1）
- 在 Smith (1985) 极值正则性理论中，GPD 极大似然估计仅在 $\xi > -0.5$ 时满足标准渐近正态性；当真实分布具有极短有界尾（如均匀分布 $\xi = -1$）时，无约束 MLE 会发散至非正则区。因此我们在 `xi >= -0.49` 上实施**受约束 1D 剖面 MLE**，显式输出 `constrained_mle = True`、`xi_lower_bound = -0.49`、`boundary_hit` 与 `optimizer_converged`。
- 对于 Hosking & Wallis (1987) 概率加权矩（PWM），有限样本（尤其存在双峰或离群极大超额时）可能产生 $\hat{\xi} < 0$ 且使最大超额点满足 $1 + \hat{\xi} y_{\max} / \hat{\beta} \le 0$，导致 GPD 密度在样本点上未定义、对数似然为 $-\infty$。V0.2 废除静默指数回退，直接校验支持集并标记 `INVALID_FIT`（`fit_valid = False`），杜绝无效参数流入 VaR/ES 计算。

### 2.2 独立精确 1D 凸分位数回归交叉校验（整改项 3）
对一元线性分位数回归 $\min_{a, b} \frac{1}{n} \sum_{i=1}^n \rho_\tau(y_i - a - b x_i)$，固定斜率 $b$ 后，最优截距 $a^*(b)$ 必为残差 $z_i(b) = y_i - b x_i$ 的精确 $\tau$ 顺序统计量分位数；浓缩目标函数 $g(b) = \frac{1}{n} \sum_{i=1}^n \rho_\tau(y_i - a^*(b) - b x_i)$ 关于 $b$ 严格凸（Koenker & Bassett 1978）。`quantile_regression_exact` 不依赖 IRLS 平滑项 $\varepsilon$，通过精确 1D 凸极小化直接获得全局最优解，与 `quantile_regression_irls` 交叉验证。

### 2.3 有限 $q$ 经验尾部依赖 vs 渐近尾部相依 $\lambda$（整改项 2、6）
- 渐近尾部相依系数定义为极限 $\lambda_L = \lim_{q \to 0^+} P(U_2 \le q \mid U_1 \le q)$。对二元 Gaussian Copula（$\rho < 1$），虽然极限 $\lambda_L = 0$，但在**有限分位**（如 $q = 0.02, \rho = 0.70$）下仍有显著非零条件概率 $\hat{\lambda}_L(0.02) \approx 0.32$。因此**不能将有限 $q$ 经验频率直接等同于渐近 $\lambda_L$**，必须在 API 字段与报告中严格分离，并附带 95% Wilson Score 置信区间：
  $$\text{CI}_{\text{Wilson}} = \frac{\hat{p} + \frac{z^2}{2n} \pm z\sqrt{\frac{\hat{p}(1-\hat{p})}{n} + \frac{z^2}{4n^2}}}{1 + \frac{z^2}{n}}$$
- Student-$t$ Copula 的自由度 $\nu$（`df`）在当前模块中作为**用户情景压力参数**（`SCENARIO_PARAMETER_NOT_FITTED`），不宣称为数据拟合 MLE 结果。

### 2.4 PIT 对齐、波动率聚集与循环块自助法（整改项 4、8）
- **PIT 严格对齐**：在时刻 $t$（评估时点 `as_of = event_times[t]`），仅允许同时满足 `event_times[k] <= as_of` 且 `available_at[k] <= as_of` 的样本进入计算，彻底防止延迟发布或未来修正数据泄漏。
- **波动率聚集检验**：对 $r_t^2$ 计算滞后 $1 \dots m$ 阶自相关与 Ljung–Box 统计量 $Q = n(n+2)\sum_{k=1}^m \hat{\rho}_k^2 / (n-k)$；若显著拒绝白噪声，说明无条件 POT-GPD 违背 i.i.d. 假设，必须使用 Politis & Romano (1994) **循环块自助法（Circular Block Bootstrap）**构建依赖稳健置信区间，并在未来 V0.3 结合 GARCH-EVT 过滤残差。

---

## 三、Wheel 策略尾部风险建模边界声明（整改项 7）

> **`WHEEL_UNDERLYING_PROXY_LIMITATION`**：本模块计算的标的股票收益 EVT-VaR/ES、Copula 左尾相依与跨资产 MES/$\Delta\text{CoVaR}$ **仅作为标的股票层的极端风险背景诊断**，**绝不能替代 Wheel 卖 Put（Cash-Secured Put / Short Put）组合的真实尾部风险评估**。

真实 Wheel 卖方极端亏损由三类非线性期权机制叠加驱动，远超标的现货线性跌幅：
1. **期权重定价与凸性风险**：标的暴跌击穿行权价时，Gamma 导致空头 Delta 急剧逼近 $-1$，叠加 Vanna 放大下行敏感度；
2. **隐含波动率跳升（IV Spike / Vega Jump）**：崩盘伴随 VIX 与个股 IV 飙升，即便标的尚未跌破行权价，期权盯市亏损（Mark-to-Market）即可触发浮亏飙升；
3. **券商保证金动态压力（Margin Stress）**：极端波动下券商上调维持保证金要求，可能触发强平，无法通过现货收益率序列捕捉。

---

## 四、对 V0.1 报告措辞的正式修正（整改项 8）

> **措辞修正声明**：V0.1 报告第三节曾表述「同行业 $\le 30\%$ 的分散化约束隐含线性相关/高斯分布分散化有效」。经 ChatGPT 复审指正，**行业集中度上限本身属于静态敞口限额规则，并不在数学上隐含高斯尾独立假设**。正确定位为：SQRC V3.0 第四节的静态仓位/行业/回撤限额负责硬性敞口封顶，而 G-MATH03 的 EVT 与 Copula 尾部相依监测作为**互补的尾部结构与跨资产共振诊断工具**（权重 0.0，不介入正式风控）。

---

## 五、V0.2 单元测试与实测基准结果

在 `/tmp/gmath03_work` 执行 `PYTHONPATH=/tmp/gmath03_work python3 -m unittest -v research/test_g_math03_extreme_risk.py`：**19/19 全部通过（0 失败、0 错误，耗时 3.753s）**（保留全部 12 项 V0.1 测试 + 新增 7 组覆盖全部 8 项整改的专项反例测试）。

实测关键数值：
1. **受约束 MLE & PWM 支持集拦截**：Uniform(0,1) 准确触发 `boundary_hit=True`（$\hat{\xi}=-0.49$）；对抗双峰样本下原始 PWM 产出 `raw_xi=-30.2334, raw_beta=30.4135`（违反 $1 + \xi y_{\max}/\beta > 0$），V0.2 准确拦截返回 `status='INVALID_FIT', fit_valid=False, support_valid=False`。
2. **经验尾部缺样与 Wilson 区间**：$N=10, q=0.05$（0 尾部样本）返回 `INSUFFICIENT_TAIL_SAMPLES` 与 `None`；Clayton($\theta=2, N=1000, q=0.05$) 实测 $n_x=50, n_{\text{joint}}=37, \hat{\lambda}_L(0.05)=0.7400$，95% Wilson CI `[0.6045, 0.8413]`。
3. **IRLS vs 独立精确 1D 凸分位数回归（$\tau=0.95, N=500$）**：IRLS 斜率 `1.421315` vs 精确求解器 `1.421313`，`pinball_loss` 均为 `0.00294532`，相对误差仅 **$10^{-7}$**（64 步收敛）。
4. **有效尾部样本门槛与块自助法 CI**：$N=100, q=0.05$（仅 5 个事件 $< 15$）硬拒算返回 `INSUFFICIENT_TAIL_EVENTS`；$N=600, q=0.05$（30 个事件，`OK`）实测 `MES = 0.0190`（95% 块自助法 CI `[0.0115, 0.0241]`）、`Delta-CoVaR = 0.0141`（CI `[0.0113, 0.0167]`）。
5. **滚动 EVT 非有限 ES 传播**：$\xi = 1.35$ 超重尾序列在滚动窗口中严格保留 `es[t] = +inf`、`tail_flag[t] = "INFINITE_MEAN_TAIL"`、`es_finite[t] = False`、`non_finite_es_alert[t] = True`。
6. **PIT 延迟防泄漏与波动率聚集**：索引 130 延迟至 `available_at = 180` 的 $-45\%$ 崩盘在 $t \le 179$ 期间完全不可见（结果比特级一致），$t = 180$ 正常生效；GARCH(1,1) 样本 Ljung–Box $Q = 369.97 > 11.04$ 准确触发 `VOLATILITY_CLUSTERING_DETECTED`，i.i.d. 正态对照 $Q = 4.86 < 11.04$ 为 `NO_STRONG_CLUSTERING`。

---

## 六、SKB 归档与分支交付信息

- **SKB 归档**：`shared/skb/g_math03_v0_2_extreme_risk.json`（`schema_version: 1`，`source_text_included: false`）。
- **分支**：`research/g-math03-v0.2-extreme-risk`（从 V0.1 分支切出，`main` 与 V0.1 分支均未被修改）。
- **说明**：当前 19 项测试为本机合成边界验证，尚未经 ChatGPT 独立复现；保持 `PRODUCTION_WEIGHT = 0.0`，不接入正式风控。
