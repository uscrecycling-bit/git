# SQRC V3.1 G-MATH01 V0.2 机构资金数学静态复审整改研究报告

- **模块编号**：`SQRC-G-MATH01`（`MODULE_VERSION = "0.2.0-research"`）
- **所属框架**：SQRC V3.1 数学升级任务（兼容 SQRC V3.0 统一框架，未修改 `main` 主框架及已封存 O02/O03/O04）
- **治理红线**：`PRODUCTION_WEIGHT = 0.0`，`CALIBRATION_STATUS = "UNCALIBRATED"`，`RESEARCH_ONLY = True`
- **模型定性**：`MODEL_TYPE = "HEURISTIC_STATE_FILTER_PSEUDO_POSTERIOR"`（明确区分精确点过程统计量与启发式状态滤波伪后验）
- **复审响应对象**：GitHub Issue #283 ChatGPT 静态复审意见（comment `8069625662`，针对 V0.1 提交 `3699b387`）
- **日期**：2026-12-25（America/New_York）
- **分支**：`research/g-math01-v0.2-institutional-flow`（自 V0.1 分支 `research/g-math01-institutional-flow` 独立拉出，保留 V0.1 原分支不变）

---

## 一、8 条静态复审意见逐项整改对照表

| 编号 | Issue #283 ChatGPT 复审缺陷 | V0.2 数学与工程整改 | 对应代码位置与专项验证测试 |
|---|---|---|---|
| **#1** | 手工加权 `log_lik` 无规范化观测模型，不能称严格贝叶斯后验 | 全面重构为 **启发式状态分数 / 伪后验**（`heuristic_state_score`、`pseudo_posterior`、`MODEL_TYPE = "HEURISTIC_STATE_FILTER_PSEUDO_POSTERIOR"`、`POSTERIOR_TAG = "UNCALIBRATED_HEURISTIC_PSEUDO_POSTERIOR"`），从理论定性为广义 Gibbs 伪后验而非规范化生成似然 | `HeuristicStateFilterConfig`、`HeuristicFlowPseudoPosterior`、`run_sequential_heuristic_state_filter`；测试 `#10, #21` |
| **#2** | `_beta_normal_ci95` 用人为 `n_eff` 构造 Beta 并正态近似，不能声称 95% 可信区间 | **彻底删除 `_beta_normal_ci95` 与 `credible_intervals_95`**；改为显式标注 `uncertainty_band_warning = "NOT_A_PROBABILITY_CREDIBLE_INTERVAL"` 的 `uncalibrated_heuristic_band` 与香农熵，并附原因码 `NOT_A_PROBABILITY_CREDIBLE_INTERVAL` | `_uncalibrated_heuristic_band`；负例测试 `#21` 断言模块不含 `_beta_normal_ci95`、输出不含 `credible_intervals_95` |
| **#3** | 动态先验回归下相对初始先验的赔率比不是标准 Bayes factor | 删除 `bayes_factor_institutional_vs_noise` 与 `bayes_factor_buy_vs_sell`；重命名为 `pseudo_odds_ratio_vs_baseline_inst_vs_noise`、`pseudo_odds_ratio_vs_baseline_buy_vs_sell`，并新增单步启发式得分比 `step_score_ratio_buy_vs_sell` | `HeuristicFlowPseudoPosterior`；反例测试 `#21, #22` 证明动态回归破坏 Bayes factor 望远镜乘积 |
| **#4** | OI 输入缺 `available_at` 致日终 OI 可能盘中泄漏；`quote_valid=False` 仍以强制 `±1` 驱动 Hawkes | 新增 `event_time`、`available_at`、`oi_available_at` 与 `filter_events_pit(events, as_of)`，强制 `oi_available_at <= event_time`（缺失或超前均 fail-closed 阻断）；`quote_valid=False` 或 `side in (0, None)` 强制降级 `effective_side = 0 (UNKNOWN)`，**绝不注入买卖方向 Hawkes 激励**，统计 `unknown_side_count` 与 `side_uncertainty_ratio` | `OrderFlowEvent.effective_side`、`filter_events_pit`、`evaluate_bivariate_hawkes`；测试 `#15, #16, #17` |
| **#5** | 双变量谱半径 `rho(Gamma)` 不是一般内生事件比例，应使用稳态强度 `(I - Gamma)^(-1) mu` | 删去误导性字段 `endogenous_fraction_spectral`；精确求解 $\bar{\lambda} = (I - \Gamma)^{-1}\mu$、$\bar{\lambda}_{\text{endo}} = \Gamma(I - \Gamma)^{-1}\mu$、分通道内生比例 $\eta_i = \bar{\lambda}_{\text{endo},i}/\bar{\lambda}_i$ 与总内生比例 $\eta_{\text{total}}$；`spectral_radius` 仅用于平稳性判定 | `BivariateHawkesParams.stationary_intensity` / `endogenous_fraction_total`；反例与 Ogata 仿真测试 `#18` |
| **#6** | `expected_mark` 需与实际标记分布一致，默认 `1.0` 与 `log` 标记不一致 | 禁止非 `unit` 的 `MarkSpec` 静默默认 `expected_mark = 1.0`；对 `log` 模式强制 `expected_mark > 1.0`；新增 `MarkSpec.empirical_expected_mark` 与 `MarkSpec.expected_mark_lognormal`（64 点 Gauss-Hermite 积分），并在报告中输出经验均值与失配告警 `MARK_EXPECTATION_MISMATCH_WARNING` | `MarkSpec.validate_expected_mark` / `expected_mark_lognormal`；测试 `#19` |
| **#7** | 同时戳（`dt == 0`）依赖输入顺序，需明确序列或批处理语义 | 新增 `simultaneous_mode: Literal["batch", "ordered"] = "batch"`：默认 `"batch"` 对同时戳批共享批前左极限强度 $\lambda(t^-)$ 并联合推进 $R(t^+)$ 与伪后验，**严格满足同时戳排列置换不变性**；`"ordered"` 要求上游按交易所撮合序号确定性预排序 | `evaluate_univariate_hawkes`、`evaluate_bivariate_hawkes`、`run_sequential_heuristic_state_filter`；排列不变性测试 `#20` |
| **#8** | 增加非有限参数、空窗口似然、事件/报告对齐和负例测试 | 保留全部 12 项 V0.1 测试并新增 10 项专项测试（共 **22/22 全部通过**），覆盖 `NaN/±inf` 与负参数拦截、空窗口精确闭式似然 $-\mu T$、PIT 对齐、未知方向、非对称稳态内生比例、标记期望一致、同时戳置换不变及负例断言 | `research/test_g_math01_institutional_flow.py`（22 项测试全部 OK） |

---

## 二、核心数学公式与严格推导

### 2.1 双变量标记 Hawkes 过程的精确稳态内生比例（整改 #5）

设二维（$0=	ext{Buy}, 1=	ext{Sell}$）指数核标记 Hawkes 过程的强度向量为：
$$\lambda_m(t) = \mu_m + \sum_{n \in \{0,1\}} \sum_{t_k^{(n)} < t} \alpha_{mn} g(v_k^{(n)}) \exp\!\left(-\beta_{mn}(t - t_k^{(n)})\right), \quad m \in \{0, 1\}$$

定义 $2 \times 2$ 有效分支矩阵 $\Gamma$：
$$\Gamma_{mn} = \frac{\alpha_{mn} \mathbb{E}[g(V_n)]}{\beta_{mn}}, \quad m, n \in \{0, 1\}$$

1. **平稳性条件（Hawkes 1971；Bacry et al. 2015）**：过程存在严格平稳解当且仅当非负矩阵 $\Gamma$ 的 Perron-Frobenius 谱半径满足
   $$\rho(\Gamma) = \frac{1}{2}\left((\Gamma_{00}+\Gamma_{11}) + \sqrt{(\Gamma_{00}-\Gamma_{11})^2 + 4\Gamma_{01}\Gamma_{10}}\right) < 1.$$
2. **精确稳态平均强度与内生事件比例**：在平稳态下对强度方程两边取期望得线性方程 $\bar{\lambda} = \mu + \Gamma \bar{\lambda}$，故：
   $$\bar{\lambda} = (I - \Gamma)^{-1} \mu, \qquad \bar{\lambda}_{\text{endo}} = \bar{\lambda} - \mu = \Gamma (I - \Gamma)^{-1} \mu.$$
   由此得到分通道与总体的精确稳态内生事件占比：
   $$\eta_i = \frac{\bar{\lambda}_{\text{endo}, i}}{\bar{\lambda}_i} = 1 - \frac{\mu_i}{\bar{\lambda}_i}, \qquad \eta_{\text{total}} = \frac{\mathbf{1}^\top \bar{\lambda}_{\text{endo}}}{\mathbf{1}^\top \bar{\lambda}} = 1 - \frac{\mu_0 + \mu_1}{\bar{\lambda}_0 + \bar{\lambda}_1}.$$
3. **为何 $\rho(\Gamma) \neq \eta_{\text{total}}$（反例实测）**：仅当 $\mu$ 恰为 $\Gamma$ 对应于主特征值 $\rho(\Gamma)$ 的右特征向量时才有 $\eta_{\text{total}} = \rho(\Gamma)$。取非对称反例 $\mu = (1.0, 0.1)$、$\Gamma = \begin{pmatrix}0.2 & 0.05 \\ 0.05 & 0.8\end{pmatrix}$：
   - 谱半径 $\rho(\Gamma) = 0.804138$；
   - 精确稳态强度 $\bar{\lambda} = (1.301587, 0.825397)$，总到达率 $2.126984$；
   - 分通道内生比例 $\eta = (0.231707, 0.878846)$，**总体内生比例 $\eta_{\text{total}} = 0.482836$**（与 $\rho(\Gamma)$ 相差 $0.3213$！）；
   - Ogata 合成仿真（$T=12000$，$N=25687$ 笔事件）测得经验总到达率 $2.140583$、经验内生占比 $0.486121$，与 $\eta_{\text{total}} = 0.482836$ 偏差仅 $0.0033$，彻底证伪“用 $\rho(\Gamma)$ 代替双变量内生占比”。

### 2.2 标记期望一致性与 Gauss-Hermite 精确积分（整改 #6）

分支矩阵 $\Gamma_{mn} = \alpha_{mn}\mathbb{E}[g(V_n)]/\beta_{mn}$ 依赖标记函数的真实期望 $\mathbb{E}[g(V_n)]$。对数标记 $g(v) = 1 + \kappa \ln(1 + v/s)$ 在 $\kappa > 0, v > 0$ 时恒有 $g(v) > 1$，故 V0.1 中默认 `expected_mark = 1.0` 会系统性低估有效分支比。
V0.2 强制显式提供与标记分布一致的期望，并对 $V \sim \text{LogNormal}(\mu_v, \sigma_v^2)$ 实现 64 点 Gauss-Hermite 数值积分：
$$\mathbb{E}[g(V)] = \frac{1}{\sqrt{\pi}} \int_{-\infty}^{+\infty} g\!\left(\exp(\mu_v + \sqrt{2}\sigma_v x)\right) e^{-x^2}\,dx \approx \frac{1}{\sqrt{\pi}}\sum_{r=1}^{64} w_r\, g\!\left(\exp(\mu_v + \sqrt{2}\sigma_v x_r)\right).$$
在 $(\mu_v=4.6, \sigma_v=0.6, s=100, \kappa=0.5)$ 下，Gauss-Hermite 精确值为 `1.366873`，与 20,000 次蒙特卡洛均值 `1.367126` 仅差 `0.000253`。

### 2.3 空窗口精确闭式对数似然（整改 #8）

对于观测窗口 $[t_0, t_{\max}]$ 上无事件到达（$N=0$）的点过程，Hawkes 补偿器退化为基线强度积分：
$$\ell(\emptyset; [t_0, t_{\max}]) = -\int_{t_0}^{t_{\max}} \sum_m \mu_m\,dt = -\left(\sum_m \mu_m\right)(t_{\max} - t_0).$$
V0.2 在显式给定 $[t_{\text{start}}, t_{\text{end}}]$ 时严格返回该闭式解（单变量 $-\mu T$，双变量 $-(\mu_0 + \mu_1)T$），避免空窗口静默返回 `None` 造成似然比较缺口。

### 2.4 同时戳（`dt == 0`）置换不变批处理策略（整改 #7）

当多个事件具有相同时间戳 $t$（例如微秒/毫秒截断或同一撮合时刻多笔成交），构成同时戳批 $B(t) = \{k : t_k = t\}$。在默认 `simultaneous_mode = "batch"` 下：
1. 批内所有事件观测同一批前左极限强度 $\lambda_m(t^-) = \mu_m + \sum_n \alpha_{mn} R_{mn}(t^-)$；
2. 仅对有效方向（`effective_side != 0`）聚合批内标记跳跃 $G_d(t) = \sum_{k \in B(t),\, d_k=d} g(v_k)$，并联合推进核状态 $R_{md}(t^+) = R_{md}(t^-) + G_d(t)$；
3. 启发式状态滤波器对批内所有事件得分求聚合 $S_B(k) = \sum_{j \in B(t)} s_j(k)$ 后一次性更新伪后验。

由于加法交换律，对 $B(t)$ 内事件做任意排列置换，均得到数值完全一致的对数似然、批后强度、后续爆发聚类与伪后验（测试 `#20` 在全排列下验证误差 $< 10^{-12}$）。

### 2.5 启发式状态分数 / 广义 Gibbs 伪后验与动态先验回归（整改 #1、#2、#3）

在潜在状态空间 $\mathcal{S} = \{\text{ACCUMULATION_BUY}, \text{DISTRIBUTION_SELL}, \text{HEDGE_OR_SPREAD}, \text{NOISE_RETAIL}\}$ 上，V0.2 明确将递推更新定性为**广义损失/得分驱动的 Gibbs 伪后验**（cf. Bissiri, Holmes & Walker 2016）：
$$q_{t|t-1} = e^{-\gamma \Delta t} q_{t-1} + (1 - e^{-\gamma \Delta t}) \pi_0, \qquad q_t(k) = \frac{q_{t|t-1}(k)\exp(s_t(k))}{\sum_{j \in \mathcal{S}} q_{t|t-1}(j)\exp(s_t(j))}.$$

1. **为何不是精确贝叶斯后验**：$s_t(k)$ 是手工加权特征得分，不满足观测空间上的归一化条件 $\int \exp(s_t(k))\,dx = 1$；因此 $q_t(k)$ 属于**未校准伪后验**。
2. **为何删除 `_beta_normal_ci95`**：在缺乏规范化似然与真实有效样本量的情况下，用人为上限 `n_eff` 构造 Beta 分布再取正态近似并不对应任何概率覆概率（coverage probability）。V0.2 删除该函数，仅输出香农熵 $H(q_t) = -\sum_k q_t(k)\log_2 q_t(k)$ 与显式标注 `NOT_A_PROBABILITY_CREDIBLE_INTERVAL` 的敏感性包络。
3. **为何相对基准赔率比不是标准 Bayes factor**：在静态先验与规范化似然下，后验赔率比等于先验赔率比乘以各步似然比之积（望远镜乘积）；但在连续时间先验回归 $q_{t|t-1} = e^{-\gamma \Delta t} q_{t-1} + (1 - e^{-\gamma \Delta t})\pi_0$ 下，静默期不断把历史状态拉回 $\pi_0$，导致 $\frac{q_t(A)/q_t(B)}{\pi_0(A)/\pi_0(B)} \neq \prod_{u=1}^t \exp(s_u(A)-s_u(B))$（测试 `#22` 以反例实证）。故 V0.2 严格改称 `pseudo_odds_ratio_vs_baseline_*`。

### 2.6 PIT `available_at` 门控与 `quote_valid=False` 未知方向处理（整改 #4）

1. **PIT 防泄漏**：任何 OI 区间仅在显式满足 `oi_available_at is not None and oi_available_at <= event_time` 时才允许参与启发式打分；盘后/次日才可得的日终 OI（如 `oi_available_at = 86400 > event_time = 3600`）或缺失 `oi_available_at` 均按 fail-closed 严格阻断，并记录 `OI_PIT_FUTURE_LEAK_BLOCKED` / `OI_MISSING_AVAILABLE_AT_BLOCKED`。整条事件流可通过 `filter_events_pit(events, as_of)` 过滤延迟回报（如延迟暗池成交）。
2. **未知方向隔离**：当 `quote_valid=False` 或 `side in (0, None)` 时，`effective_side = 0 (UNKNOWN)`。双变量 Hawkes 过程推进至当前时刻 $t_i$ 但**不向买/卖方向通道注入任何跳跃**，不污染买卖时间重标度残差与方向失衡度，并记录 `unknown_side_count` 与 `side_uncertainty_ratio`。

---

## 三、单元测试与实测数值结果（22 / 22 全部通过）

运行命令：`python3 -m unittest -v research/test_g_math01_institutional_flow.py`  
运行结果：**`Ran 22 tests in 0.262s — OK`**（0 失败，0 跳过；保留 V0.1 全部 12 项 + 新增 V0.2 专项整改测试 10 项）。

| 验证项 | 实测关键数值 | 结论 |
|---|---|---|
| 非对称双变量稳态内生比例反例（`#18`） | $\rho(\Gamma)=0.804138$；$\eta_{\text{total}}=0.482836$；Ogata 仿真（$N=25687$）经验内生比例 $0.486121$（偏差 $0.0033$） | 精确验证 $(I-\Gamma)^{-1}\mu$，证实 $\rho(\Gamma)$ 不可替代内生占比 |
| `MarkSpec` Gauss-Hermite vs MC（`#19`） | GH 精确值 `1.366873` vs MC(20k) `1.367126`（差 `0.000253`）；默认/非法 `expected_mark <= 1` 硬拦截 | 标记期望与分布严格一致 |
| 单变量 Hawkes vs Poisson KS 检验（`#6`） | $N=372$，LL 增益 `+99.4092 nats`，Hawkes KS $p=0.3523$，误设 Poisson $p=0.0000$ | 拟合优度与内生结构显著区分 |
| 双变量时间重标度 KS 检验（`#6`） | $N=362$，Buy KS $p=0.9667$，Sell KS $p=0.4879$ | 双通道残差均通过 Exp(1) 检验 |
| 115ms 机构拆单反例（`#7`） | 100ms 硬窗口碎成 `6` 簇，Hawkes 在线聚类合并为 `1` 簇 | 消除固定窗口边界分裂 |
| 全流水线因果前缀不变性（`#5`） | 逐点最大误差 `< 1e-15` | 零前视泄漏 |
| 同时戳 `batch` 排列不变性（`#20`） | 3 笔同时戳全排列（6 种）LL、强度、爆发与伪后验差异 `< 1e-12` | 完全消除输入顺序依赖 |
| 空窗口闭式似然（`#14`） | 单变量 $[0,10]$ 精确 `-7.5`，双变量 $[2,12]$ 精确 `-10.0` | 精确匹配 $-(\sum \mu_m)T$ |
| PIT 日终 OI 阻断 & `quote_valid=False`（`#15-#17`） | 未来 OI 阻断后伪后验误差 `< 1e-15`；`quote_valid=False` 下 `+1/-1/0` 方向零激励且输出全等 | 阻断盘中泄漏与虚假方向驱动 |
| 负例与治理红线检查（`#1, #21, #22`） | 无 `_beta_normal_ci95` / `credible_intervals_95` / `bayes_factor_*` / `endogenous_fraction_spectral` | 彻底消除过度统计声称 |

---

## 四、已知局限与失效条件

1. **未校准状态**：启发式权重（`burst_weight` 等）与 Hawkes 参数目前仅在合成数据与边界反例上验证，未做历史实盘标定（遵循“不进行未经批准的历史回测”纪律），保持 `PRODUCTION_WEIGHT = 0.0`。
2. **对手盘身份不可观测**：公开逐笔成交与报价不包含账户/经纪商身份，任何伪后验均不得解读为已确认机构身份。
3. **日内季节性与暗池延迟**：恒定基线 $\mu$ 未显式建模日内 U 型交易量季节性；延迟回报暗池成交若缺乏准确 `available_at` 仍会引入结构误差。
4. **超临界爆炸机制**：当 $\rho(\Gamma) \ge 1$ 时过程非平稳，稳态强度与内生比例无定义，仿真硬拒绝并强制发出 `SUPERCRITICAL_HAWKES_WARNING`。

---

## 五、参考文献

1. Hawkes, A. G. (1971). Spectra of some self-exciting and mutually exciting point processes. *Biometrika*, 58(1), 83–90.
2. Ogata, Y. (1981). On Lewis' simulation method for point processes. *IEEE Transactions on Information Theory*, 27(1), 23–31.
3. Ogata, Y. (1988). Statistical models for earthquake occurrences and residual analysis for point processes. *Journal of the American Statistical Association*, 83(401), 9–27.
4. Filimonov, V., & Sornette, D. (2012). Quantifying reflexivity in financial markets: Toward a prediction of flash crashes. *Physical Review E*, 85(5), 056108.
5. Bacry, E., Mastromatteo, I., & Muzy, J.-F. (2015). Hawkes processes in finance. *Market Microstructure and Liquidity*, 1(1), 1550005.
6. Easley, D., Kiefer, N. M., O'Hara, M., & Paperman, J. B. (1996). Liquidity, information, and infrequently traded stocks. *Journal of Finance*, 51(4), 1405–1436.
7. Bissiri, P. G., Holmes, C. C., & Walker, S. G. (2016). A general framework for updating belief distributions. *Journal of the Royal Statistical Society: Series B*, 78(5), 1103–1130.
