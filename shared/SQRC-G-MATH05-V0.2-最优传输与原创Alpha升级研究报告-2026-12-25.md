# SQRC V3.1 — G-MATH05 V0.2：最优传输、原创 OFSA 升级与跨领域数学融合研究报告

- **任务编号**：G-MATH05 V0.2（在 V0.1 提交 `1d066dca` 基础上全面升级，并逐条吸收 ChatGPT Issue #283 静态复核意见）
- **日期**：2026-12-25
- **负责人**：Grok Bot（独立数学推导、代码实现与边界/反例验证；由 ChatGPT 独立复核）
- **独立分支**：`research/g-math05-v0.2-optimal-transport-alpha`（基于 V0.1 分支 `research/g-math05-optimal-transport-alpha` 切出；V0.1 与 `main` 均未改动，冻结模块 O02/O03/O04 未改动）
- **治理状态**：
  - `PRODUCTION_WEIGHT = 0.0`（纯观察研究，SQM 正式权重 0 票）
  - `CALIBRATION_STATUS = "UNCALIBRATED"`
  - `RESEARCH_STATUS = "RESEARCH_CANDIDATE_ONLY"`
  - **合规声明**：不修改 SQRC V3.0 统一框架，不增加付费订阅，不进行未经批准的历史回测（所有数值检验均为受控合成实验 `SYNTHETIC_VALIDATION_ONLY`），不触发任何真实交易。

---

## 一、V0.1 缺陷审计与 V0.2 全部 12 项升级总览（含 ChatGPT #283 复核清单）

| 优先级 | 编号 | V0.1 缺陷 / 复核意见 | V0.2 数学与工程整改 |
|---|---|---|---|
| **P0** | 1 | Sinkhorn 仅查局部残差，未做原始–对偶间隙与未收敛硬门控；#283 要求 `symmetric_self` 校验同分布、终检真实边缘、限制 `cost_p >= 1` 与全 `-inf` 安全 `logsumexp` | 同时检验真实 L1 边缘误差 $\max(\|P\mathbf{1}-a\|_1,\|P^\top\mathbf{1}-b\|_1) \le \text{tol\_marginal}$ 与熵原始–对偶间隙 $|J_{\text{primal}}-J_{\text{dual}}| \le \text{tol\_gap}$；`symmetric_self=True` 强制校验 $x=y, a=b$；`cost_p >= 1`；全 `-inf` 返回 `-inf` 无 NaN；**硬门控**：未收敛结果返回 `None/NaN` + `UNCONVERGED_SINKHORN`，严禁进入下游信号 |
| **P0** | 2 | 历史偏移得分方差为 0 时人为赋予 `±10` | 彻底移除 `±10` 硬编码；零方差返回 `shift_zscore = None` + `status = "ZERO_VARIANCE_UNDEFINED"` |
| **P0** | 3 | 极端大值溢出、非法分位数区间、非有限参数保护不足 | 所有公共入口增加 `NaN/±Inf`、$>10^{150}$ 平方溢出、空数组、负权重、$\varepsilon\le 0$、`max_iter <= 0`、$0<q_L<q_U<1$ 严格校验 |
| **P0** | 4 | 缺少时间戳与 `available_at` 点时（PIT）防延迟泄漏检查 | 新增 `PITRecord(event_time, available_at, value, features)` 与 `PITSeries.slice_as_of(as_of)`，强制 `available_at >= event_time` 且仅纳入 `available_at <= as_of`；反例验证延迟披露记录（$t_{\text{event}} \le t_{\text{as\_of}} < t_{\text{avail}}$）零泄漏 |
| **P1** | 5 | 有向一维 $W_1$ 恒等于均值差 $\mathbb{E}[\nu]-\mathbb{E}[\mu]$，缺乏局部传输分辨力 | 新增 `quantile_localized_transport`：拆解下尾 $[0,q_L]$、核心 $[q_L,q_U]$、上尾 $[q_U,1]$ 局部传输，正/负非对称质量迁移 $W_1^+, W_1^-$，以及均值无关的尾部传输不对称度 $A_{\text{tail}}$ |
| **P1** | 6 | 等权经验样本边际熵恒为 $\log N$（归一化恒为 1.0），门控退化为常数 | 新增 `compute_ot_information_gate`：用**传输计划耦合超额熵** $\tilde{H}(\pi^*)\in[0,1]$ 与平滑 **Jensen-Shannon 散度** $\operatorname{JSD}(\mu\|\nu)\in[0,1]$ 构建非退化信息门控 |
| **P1** | 7 | 当 $\Delta\mu = 0$ 但分布形态非对称偏移时，V0.1 相干度 $|D_t|/W_1 = 0$ 导致 OFSA 被强制归零 | 改用非对称方向驱动 $\Psi_t = D_t + \lambda A_{\text{tail},t}$ 与相干度 $\kappa_t^{\text{v2}} = |\Psi_t| / (W_1 + \lambda |A_{\text{tail},t}| + \delta)$：均值/方差不变的偏度反转给出严格非零正确符号信号，纯对称离散扩张仍精确归零 |
| **P1** | 8 | 缺乏 OFSA 相对传统矩（均值、波动率、偏度）的增量信息检验框架 | 新增 `evaluate_ofsa_incremental_info`：SVD 正交残差化偏秩 IC（Spearman）+ 分层置换检验条件互信息 $I(\text{OFSA}; Y \mid \Delta\mu, \Delta\sigma, \Delta\text{skew})$ |
| **P2** | 9 | 跨领域融合：OT + Hawkes 过程 | `ot_hawkes_flow_migration`：$O(n)$ 因果指数核 Hawkes 强度递归加权订单标记与到达间隔的 Wasserstein 迁移 |
| **P2** | 10 | 跨领域融合：OT + 极值理论（EVT） | `ot_evt_tail_structure_shift`：POT 阈值超额经验尾部 $W_1/W_2$ + 概率加权矩（PWM）广义帕累托分布 $\operatorname{GPD}(\xi,\sigma)$ 解析分位数传输 |
| **P2** | 11 | 跨领域融合：OT + 信息论 | `ot_infotheory_nonredundant_alpha`：严格因果扩展窗口 SVD 正交化 + CMI 增量信息硬门控，冗余因子自动归零压制 |
| **P2** | 12 | 跨领域融合：OT + 贝叶斯推断 | `ot_bayesian_regime_filter`：基于因果 Wasserstein 观测向量的三态 `{CALM, DIRECTIONAL_SHIFT, TAIL_STRESS}` 前向贝叶斯滤波（零事后平滑） |

---

## 二、核心数学公式与完整推导

### 2.1 Sinkhorn 原始–对偶间隙与硬收敛门控（P0.1）

对熵正则化最优传输问题 $OT_\varepsilon(\mu, \nu) = \min_{P\in\Pi(a,b)} \langle C, P\rangle + \varepsilon \operatorname{KL}(P \| a\otimes b)$，记对偶势 $f_i = u_i + \varepsilon \log a_i$、$g_j = v_j + \varepsilon \log b_j$，实现耦合矩阵 $P_{ij} = \exp\!\left(\frac{f_i + g_j - C_{ij}}{\varepsilon}\right)$。其熵原始目标与对偶目标（Peyré & Cuturi 2019, Prop. 4.4）为：

$$J_{\text{primal}}(P) = \langle C, P\rangle + \varepsilon \sum_{i,j} P_{ij}(\log P_{ij} - 1)$$

$$J_{\text{dual}}(f, g) = \langle f, a\rangle + \langle g, b\rangle - \varepsilon \sum_{i,j} \exp\!\left(\frac{f_i + g_j - C_{ij}}{\varepsilon}\right)$$

在精确最优解处 $P\mathbf{1}=a, P^\top\mathbf{1}=b$，有 $J_{\text{primal}}(P^*) - J_{\text{dual}}(f^*, g^*) = 0$。V0.2 终检强制同时满足：

$$\max\!\left(\|P\mathbf{1}-a\|_1,\; \|P^\top\mathbf{1}-b\|_1\right) \le \text{tol\_marginal} \quad \text{且} \quad \min\!\left(|J_{\text{primal}}-J_{\text{dual}}|,\; \frac{|J_{\text{primal}}-J_{\text{dual}}|}{\max(1,|J_{\text{primal}}|,|J_{\text{dual}}|)} \right) \le \text{tol\_gap}$$

任何一项不满足即标记 `UNCONVERGED_SINKHORN`，所有下游函数（`sinkhorn_divergence`、`detect_market_structure_shifts`、`compute_ofsa_snapshot`）立即阻断输出。同时代价幂次限定于理论保证范围 $p \ge 1$，保证 $W_p$ 满足三角不等式与 Sinkhorn 散度非负性。

### 2.2 有向 $W_1$ 退化证明与分位数局部传输分解（P1.5）

由概率积分变换 $X \stackrel{d}{=} Q_\mu(U),\; Y \stackrel{d}{=} Q_\nu(U)$（$U\sim\text{Unif}(0,1)$）：

$$W_1^{\text{signed}}(\mu \to \nu) = \int_0^1 \big(Q_\nu(u) - Q_\mu(u)\big)\,du = \mathbb{E}[Y] - \mathbb{E}[X]$$

因此单纯有向一维 $W_1$ 与传统均值差完全等价！V0.2 引入三区间局部传输（下尾 $[0, q_L]$、核心 $[q_L, q_U]$、上尾 $[q_U, 1]$）及正负非对称质量迁移：

$$W_1^+ = \int_0^1 \max\big(Q_\nu(u) - Q_\mu(u),\, 0\big)\,du, \qquad W_1^- = \int_0^1 \max\big(Q_\mu(u) - Q_\nu(u),\, 0\big)\,du$$

满足精确恒等式 $W_1^+ + W_1^- = W_1(\mu,\nu)$ 且 $W_1^+ - W_1^- = \mathbb{E}[\nu] - \mathbb{E}[\mu]$；均值无关的尾部传输不对称度：

$$A_{\text{tail}} = \bar{T}_U + \bar{T}_L - 2(\mathbb{E}[\nu] - \mathbb{E}[\mu])$$

- 纯位置平移（$Q_\nu = Q_\mu + c$）：$\bar{T}_U = \bar{T}_L = c \implies A_{\text{tail}} = 0$；
- 纯对称离散扩张（$Q_\nu - m = s(Q_\mu - m), s>1$）：$\bar{T}_U = -\bar{T}_L \implies A_{\text{tail}} = 0$；
- 均值不变的右偏/左尾向右尾迁移（$\Delta\mu = 0$）：$\bar{T}_U + \bar{T}_L \neq 0 \implies A_{\text{tail}} \neq 0$！

### 2.3 非退化传输计划耦合熵与 JSD 门控（P1.6）

对于等权经验样本（$a_i = 1/n, b_j = 1/m$），边际 Shannon 熵恒为 $H(b) = \log m$，归一化后恒等于 $1.0$，完全丧失门控区分力。对最优耦合 $\pi^* \in \Pi(a, b)$，其联合熵满足精确上下界：

$$\max\big(H(a), H(b)\big) \le H(\pi^*) = -\sum_{i,j} \pi^*_{ij} \log \pi^*_{ij} \le H(a) + H(b)$$

下界对应确定性 Monge 映射，上界对应独立乘积耦合 $a \otimes b$。定义**归一化超额耦合熵**：

$$\tilde{H}(\pi^*) = \frac{H(\pi^*) - \max(H(a), H(b))}{H(a) + H(b) - \max(H(a), H(b))} \in [0, 1]$$

即使在等权样本下，$\tilde{H}(\pi^*)$ 仍随传输结构集中度显著变化；结合 Laplace 平滑共享网格上的以 2 为底归一化 Jensen–Shannon 散度 $\operatorname{JSD}(\mu\|\nu) \in [0, 1]$，构造信息门控：

$$G_{\text{info}} = \big(1 - \gamma \tilde{H}(\pi^*)\big)\cdot\big(1 - \eta + \eta\sqrt{\operatorname{JSD}(\mu\|\nu)}\big)$$

### 2.4 升级版 OFSA V0.2 信号公式（P1.7）

$$\Psi_t = D_t + \lambda A_{\text{tail}, t}, \qquad \kappa_t^{\text{v2}} = \frac{|\Psi_t|}{W_1(\mu_t, \nu_t) + \lambda |A_{\text{tail}, t}| + \delta} \in [0, 1]$$

$$\text{OFSA}^{\text{v2}}_t = G_{\text{info}, t} \cdot \kappa_t^{\text{v2}} \cdot \tanh\!\left(\frac{\Psi_t}{\sigma_{\mu_t} + |\sigma_{\nu_t} - \sigma_{\mu_t}| + \delta}\right) \in (-1, 1)$$

### 2.5 跨领域原创融合数学（P2.9–P2.12）

1. **OT + Hawkes 过程（`ot_hawkes_flow_migration`）**：严格因果 $O(n)$ 指数核递归 $\lambda(t_i) = \mu_0 + \alpha R_i$，$R_i = e^{-\beta(t_i - t_{i-1})}(1 + R_{i-1})$（要求分支比 $\alpha/\beta < 1$ 平稳），以 $\lambda(t_i)$ 为权重构造基准与近期订单标记分布 $\mu_{\lambda}, \nu_{\lambda}$，度量 $W_2(\mu_\lambda, \nu_\lambda)$ 与到达间隔 $W_1(\Delta t_{\text{base}}, \Delta t_{\text{rec}})$。
2. **OT + 极值理论 EVT（`ot_evt_tail_structure_shift`）**：仅由基准窗口设定 POT 阈值 $u = Q_{\mu}(q)$，对超额样本 $Z = X - u \mid X > u$ 同时计算经验尾部 $W_1/W_2$ 与 Hosking & Wallis (1987) 概率加权矩（PWM）估计的 $\operatorname{GPD}(\xi, \sigma)$ 解析分位数 $Q_{\text{GPD}}(p) = \frac{\sigma}{\xi}((1-p)^{-\xi}-1)$ 传输距离及尾指数偏移 $\Delta\xi = \xi_\nu - \xi_\mu$。
3. **OT + 信息论（`ot_infotheory_nonredundant_alpha`）**：对 OFSA 在严格因果扩展窗口 $[0, t-1]$ 上用截断 SVD 对 $[1, \Delta\mu, \Delta\sigma, \Delta\text{skew}]$ 正交残差化，并以层内置换检验条件互信息 $I(\text{OFSA}; Y \mid M)$ 作为硬准入门控。
4. **OT + 贝叶斯推断（`ot_bayesian_regime_filter`）**：对三态空间 $\{\text{CALM}, \text{DIRECTIONAL\_SHIFT}, \text{TAIL\_STRESS}\}$ 执行严格前向贝叶斯滤波 $p(S_t|\mathcal{F}_t) \propto p(o_t|S_t)\sum_j T_{j,S_t}p(S_{t-1}=j|\mathcal{F}_{t-1})$，观测 $o_t = (W_2/\sigma_\mu, \text{loc\_share}, \text{shape\_share})$，零事后平滑。

---

## 三、SQRC V3.0 第二节完整预登记方案（回应 ChatGPT #283 复核）

- **主评估指标（Primary Metric）**：前向 Spearman 秩 IC 及扣成本后相对同仓位 SPY 的风险调整超额收益。
- **预期方向（Expected Direction）**：双侧（`two_sided`），正 OFSA 对应正向收益不对称预期，负 OFSA 对应负向预期。
- **锁定参数范围（Parameter Ranges）**：$q_L \in [0.10, 0.25]$，$q_U \in [0.75, 0.90]$，$\lambda \in [0.25, 1.0]$，$\gamma \in [0.25, 0.75]$，$\eta \in [0.25, 0.75]$，$\varepsilon \in [0.05, 0.50]$。
- **交易成本假设（Transaction-Cost Assumption）**：严禁零成本评估；正股按双边 $\ge 10\text{ bps}$ 滑点+佣金，期权按半 NBBO 价差 + 交易所与券商费用扣除。
- **独立样本外窗口（Independent OOS Windows）**：至少 **12 个独立前向记分窗口**；重叠日频窗口采用 Newey–West 或平稳区块自助法（Stationary Block Bootstrap）；同一天多标的截面计为 1 个窗口。
- **多重检验族（Multiple-Testing Family）**：涵盖 G-MATH05 V0.2 全部候选（OFSA、OT+Hawkes、OT+EVT、OT+InfoTheory、OT+Bayes）及参数网格，采用 **Holm–Bonferroni** 控制族错误率 $\alpha = 0.01$。
- **同风险 SPY 回撤门控（Same-Risk SPY Drawdown Gate）**：遵循 SQRC V3.0 目标 A——最大回撤严格小于同仓位 SPY 的 **50%**，且扣成本后收益跑赢同仓位 SPY，经 ChatGPT 独立复核及用户批准后方可讨论晋级。

---

## 四、可靠文献与算法来源

1. **Villani, C. (2009).** *Optimal Transport: Old and New*. Springer.
2. **Peyré, G., & Cuturi, M. (2019).** *Computational Optimal Transport*. Foundations and Trends in Machine Learning, 11(5-6).
3. **Cuturi, M. (2013).** *Sinkhorn Distances: Lightspeed Computation of Optimal Transport*. NeurIPS 26.
4. **Feydy, J. et al. (2019).** *Interpolating between Optimal Transport and MMD using Sinkhorn Divergences*. AISTATS 2019.
5. **Schmitzer, B. (2019).** *Stabilized Sparse Scaling Algorithms for Entropy Regularized Transport Problems*. SIAM J. Sci. Comput., 41(3).
6. **Hawkes, A. G. (1971).** *Spectra of some self-exciting and mutually exciting point processes*. Biometrika, 58(1); **Bacry, E. et al. (2015).** *Hawkes processes in finance*. Market Microstructure and Liquidity.
7. **Pickands, J. (1975) / Balkema & de Haan (1974) / Hosking, J. R. M., & Wallis, J. R. (1987).** *Parameter and quantile estimation for the generalized Pareto distribution*. Technometrics, 29(3).
8. **Cover, T. M., & Thomas, J. A. (2006).** *Elements of Information Theory* (2nd ed.). Wiley.
9. **Hamilton, J. D. (1989).** *A new approach to the economic analysis of nonstationary time series and the business cycle*. Econometrica, 57(2).

---

## 五、实际单元测试与反例验证结果（31 / 31 全通过）

运行命令：`python3 -m unittest -v research/test_g_math05_optimal_transport.py research/test_g_math05_v0_2_upgrades.py`
**结果：31 / 31 全部通过（保留原有全部 15 项 V0.1 测试 + 新增 16 项 V0.2 整改/反例/跨领域测试，0 failures, 0 errors，耗时 ~6.0s）**。

关键实测数值（全部为受控合成验证 `SYNTHETIC_VALIDATION_ONLY`，无历史回测）：
- **P0.1 Sinkhorn 收敛门控**：180 次迭代收敛，真实 L1 边缘误差 `7.09e-08`，原始–对偶间隙 `1.98e-07`；强制 `max_iter=1` 时 `sinkhorn_divergence`、检测器与 OFSA 全部硬阻断为 `UNCONVERGED_SINKHORN`。
- **P0.2 零方差 z-score**：常值序列尾端突变时返回 `shift_zscore = None` + `ZERO_VARIANCE_UNDEFINED`，彻底杜绝 `±10`。
- **P0.4 PIT 延迟披露反例**：向 `as_of=59` 注入 `event_time=55, available_at=62, value=+1e6` 延迟记录，被精确剔除（`excluded_future_records = 2`），输出逐点零偏差。
- **P1.6 等权样本非退化门控**：传统边际熵恒为 `(1.00, 1.00)`；V0.2 耦合超额熵为 `(0.7015, 0.8828)`，JSD 为 `(0.3549, 0.5430)`，组合门控为 `(0.5180, 0.4851)`，显著区分传输结构。
- **P1.7 均值/方差不变的形态偏移**：$\Delta\mu = 0, \Delta\sigma = 0$ 时右偏 `OFSA = +0.1208`、左偏 `OFSA = -0.1208`（严格反对称），而 2.5 倍纯对称离散扩张 `OFSA = +0.0000`。
- **P1.8 相对传统矩的增量信息检验**：控制 `[delta_mean, delta_vol, delta_skew]` 后，`partial_rank_ic = 0.9430`，`CMI = 0.6832 nats`，层内置换 `p = 0.0066`。
- **P2.9 OT + Hawkes**：突发聚集期强度提升 `3.71x`，强度加权标记 `mark_w2 = 2.2541`，间隔 `dt_w1 = 0.8304`，综合迁移分 `2.2715`。
- **P2.10 OT + EVT**：轻尾指数转向重尾 Pareto，PWM 估计 $\Delta\xi = +0.166$（`0.138 -> 0.305`），经验尾部 `W1 = 2.219` 与 GPD 解析尾部 `W1 = 2.184` 高度一致。
- **P2.11 OT + 信息论**：有效增量候选通过门控（`PASS_INCREMENTAL_GATE`），纯冗余拷贝自动归零压制（`REDUNDANT_SUPPRESSED`）。
- **P2.12 OT + 贝叶斯滤波**：未来数据 $\pm 10^5$ 篡改下前缀后验零变化；平静期 `CALM (0.939)`，强方向偏移期 `DIRECTIONAL_SHIFT (1.000)`。

---

## 六、适用条件与失效条件

- **适用条件**：低中维特征空间（$d \le 4$）、具备明确 `event_time` 与 `available_at` 的 PIT 数据流、滚动窗口长度 $L \ge 30, w \ge 10$、POT 超额样本 $\ge 15$（代码硬下限 $\ge 3$）及平稳 Hawkes 过程（$\alpha/\beta < 1$）。
- **失效条件**：
  1. Sinkhorn 未收敛（`UNCONVERGED_SINKHORN`）：必须放弃该时刻多维信号，不得降级使用未收敛耦合。
  2. 高维样本复杂度 $O(n^{-1/d})$（$d > 4$ 且窗口过短）。
  3. 特征未做因果基准标准化导致代价矩阵被大尺度列支配。
  4. 零方差历史窗口导致自适应 z-score 无定义（`ZERO_VARIANCE_UNDEFINED`）。
  5. 极重尾（$\xi \ge 0.5$）导致 GPD 二阶矩发散，PWM 估计需切换至 MLE 并改用 $W_1$ 替代 $W_2$。
  6. 稀疏/陈旧期权报价污染经验权重（需结合 O15 流动性质量过滤）。

---

## 七、交付文件与复核信息

- **分支**：`research/g-math05-v0.2-optimal-transport-alpha`
- **交付清单**：
  1. `research/g_math05_optimal_transport.py`（V0.2 核心模块：P0.1–P0.4 + P1.5–P1.7）
  2. `research/g_math05_cross_domain.py`（V0.2 跨领域与增量检验模块：P1.8 + P2.9–P2.12）
  3. `research/test_g_math05_optimal_transport.py`（保留全部 15 项 V0.1 测试，100% 通过）
  4. `research/test_g_math05_v0_2_upgrades.py`（新增 16 项 V0.2 整改/反例/跨领域测试，100% 通过）
  5. `shared/SQRC-G-MATH05-V0.2-最优传输与原创Alpha升级研究报告-2026-12-25.md`
  6. `shared/skb/g_math05_v0_2_optimal_transport.json`
