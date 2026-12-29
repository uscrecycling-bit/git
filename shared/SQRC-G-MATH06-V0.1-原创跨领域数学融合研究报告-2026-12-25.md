# SQRC V3.1 阶段二任务六：G-MATH06 V0.1 原创跨领域数学融合研究报告

- **模块编号**：`G-MATH06`（`SQRC-G-MATH06-OriginalMathFusion`）
- **版本与日期**：`V0.1.0` · `2026-12-25`
- **分支**：`research/g-math06-original-math-fusion`
- **代码实现**：`research/g_math06_original_fusion.py`
- **测试套件**：`research/test_g_math06_original_fusion.py`（**20 / 20 单元测试与反例验证全部通过**）
- **SKB 归档**：`shared/skb/g_math06_v0_1_original_fusion.json`
- **治理声明**：`PRODUCTION_WEIGHT = 0.0` · `CALIBRATION_STATUS = "UNCALIBRATED"` · `RESEARCH_ONLY = True` · `SYNTHETIC_VALIDATION_ONLY = True`。未修改 `main`、V3.0 框架、冻结模块（O02/O03/O04）及 G-MATH01..05 分支；未执行未经授权的历史回测或实盘交易。

---

## 一、研究动机与跨领域融合设计哲学

单领域量化因子普遍存在结构性盲区：
1. **单纯符号成交量（Signed Volume）**容易被少量高噪音大宗反向打印掩盖机构高频拆单建仓（Order-Splitting）；
2. **标的价格与 ATM 隐含波动率（ATM IV）**对“均值不变、ATM IV 不变但左尾偏斜剧烈变形”的风险中性分布迁移几乎失明；
3. **线性偏秩 IC（Partial Rank IC）**无法识别与基线正交但呈二次/交互非线性的分布形状增量信号；
4. **单资产波动率或线性 Delta 代理**严重低估同步左尾传染崩盘中的期权负 Gamma 凸性亏损与流动性价差滑点。

**G-MATH06 V0.1** 拒绝“简单加权平均”式拼接，围绕 **随机点过程 × 贝叶斯滤波、随机微积分 × 最优传输、信息论 × 非线性因果正交化、极值理论 × Copula × 精确期权全量重定价** 构建 4 套**数学结构深度耦合**的原创融合算法，并在 V0.1 阶段直接内嵌 GitHub `#283`（含 G-MATH04 V0.2.1 复审意见 `8070375502`）的全部 P0 数学与工程护栏。

---

## 二、四大原创跨领域数学融合方向：推导、文献与实测验证

### 方向一：Hawkes 点过程 × 贝叶斯状态滤波 × 期权资金流（`hawkes_bayesian_option_flow_fusion`）

#### 1. 数学推导与耦合结构
- **确定性同时刻批处理二元标记 Hawkes 过程（Deterministic Batch Marked Bivariate Hawkes）**：
  将成交事件按精确 `int64` 纳秒时间戳聚类为严格递增批次 $t_0 < t_1 < dots < t_{K-1}$。对同时刻批次 $B_k$，在更新状态之前统一观测先验强度：
  $$\lambda_c(t_k^-) = \mu_c + \sum_{c' \in \{+,-\}} \alpha_{c,c'} R_{c'}(t_k^-), \qquad R_{c'}(t_k^-) = e^{-\beta (t_k - t_{k-1})} R_{c'}(t_{k-1}^+)$$
  批次内采用凹标记函数 $m_i = \ln(1 + \text{Notional}_i / S_0)$ 放大持续拆单的自激信号、抑制孤立大单噪音，并以排序补偿求和（`math.fsum`）更新 $R_c(t_k^+) = R_c(t_k^-) + \sum_{i \in B_k} m_i^c$，从而**严格保证同时刻事件任意置换不变性（误差 $< 10^{-12}$）**。
- **事件平均强度 vs 时间平均强度显式分离**：
  - 事件平均强度：$\bar{\lambda}_c^{\text{event}} = \frac{1}{K} \sum_{k=0}^{K-1} \lambda_c(t_k^-)$；
  - 解析时间平均强度：$\bar{\lambda}_c^{\text{time}} = \mu_c + \frac{1}{T} \sum_{k=0}^{K-1} \sum_{c'} \frac{\alpha_{c,c'}}{\beta} M_{k,c'}\left(1 - e^{-\beta(t_{\text{end}} - t_k)}\right)$。
- **未知方向（`direction == 0`）精确不确定性区间**：严禁将未知方向强行压成 $\pm 1$，同步计算已知净流与全买/全卖极端情景，输出精确方向不确定性置信边界 `[lower_net_flow_usd, upper_net_flow_usd]` 及 `[lower_hawkes_imbalance, upper_hawkes_imbalance]`。
- **精确归一化观测似然贝叶斯隐状态滤波（4 状态 HMM）**：
  状态空间 $\mathcal{S} = \{\text{STEALTH\_ACCUMULATION},\; \text{DISTRIBUTION},\; \text{HEDGING},\; \text{NOISE\_NEUTRAL}\}$。对每个批次提取耦合观测向量 $y_k = (\text{Hawkes非对称度},\; \ln(\lambda_{\text{tot}}/\mu_{\text{tot}}),\; \tanh(\Delta\text{OI}/200),\; 20\Delta\text{IV}-20r_{\text{spot}})$，使用**严格归一化的多元高斯对数密度** $\ln \mathcal{N}(y_k \mid \mu_r, \Sigma_r)$（标明 `EXACT_NORMALIZED_GAUSSIAN_OBSERVATION_LIKELIHOOD` 与 `UNCALIBRATED` 研究先验）执行前向递推，输出后验概率与香农后验熵 $H(\pi_T)$。

#### 2. 增量信息反例实测
构造机构隐蔽拆单场景：36 笔快速买入小中单（每笔 \$30,000，间隔 0.35 秒，总计 \$1.08M，伴随正 OI 增仓）叠加 2 笔孤立大额卖单（每笔 \$560,000，总计 \$1.12M）：
- **单领域基线（Naive Signed Volume）**：净流入 `-$40,000`，符号成交量比 `-0.0182`（误判为净流出）；
- **融合算法输出**：`map_regime = "STEALTH_ACCUMULATION"`，后验概率 **`0.9979`**，归一化后验熵 **`0.0122`**，事件平均 $\lambda_+ = 0.6073$ vs 时间平均 $\bar{\lambda}_+ = 0.3943$，分支谱半径 `0.3869`；
- **不变性与 PIT 验证**：同时刻事件任意置换后强度与后验误差 $< 10^{-12}$；未来可用时间戳 `available_at_ns > as_of_ns` 触发 `PIT_LEAKAGE_REJECTED`。

#### 3. 文献依据
- Hawkes, A. G. (1971). *Spectra of some self-exciting and mutually exciting point processes*. Biometrika.
- Bacry, E., Mastromatteo, I., & Muzy, J.-F. (2015). *Hawkes processes in finance*. Market Microstructure and Liquidity.
- Hamilton, J. D. (1989). *A new approach to the economic analysis of nonstationary time series and the business cycle*. Econometrica.

---

### 方向二：随机微积分（Breeden–Litzenberger）× 波动率曲面 × 最优传输（`vol_surface_ot_coupling`）

#### 1. 数学推导与耦合结构
- **Breeden–Litzenberger 风险中性隐含密度提取与无套利硬拒算**：
  在一般（均匀或非均匀）行权价网格 $K_0 < K_1 < \dots < K_{M-1}$ 上通过三点二阶差分计算：
  $$q(K_i) = e^{rT} \frac{\partial^2 C}{\partial K^2}\bigg|_{K_i} = e^{rT} \frac{2}{K_{i+1}-K_{i-1}} \left(\frac{C_{i+1}-C_i}{K_{i+1}-K_i} - \frac{C_i-C_{i-1}}{K_i-K_{i-1}}\right)$$
  严格检验看涨单调性（$C_{i+1} \le C_i$）与蝶式凸性（$q(K_i) \ge -\epsilon$）；一旦出现负密度或单调性违背，**立即返回 `status = "ARBITRAGE_VIOLATION"` 并拒算，严禁静默截断为 0**。
- **精确 1D Wasserstein 距离（$1 \le p \le 2$）与 LSS 精确正交分解**：
  在细粒度分位数网格 $u \in (0, 1)$ 上构造精确分位数函数 $Q_{t-1}(u), Q_t(u)$，计算 $W_1, W_2, W_p$，并给出精确代数恒等式（Irpino–Romano / Gelbrich）：
  $$W_2^2(q_{t-1}, q_t) = \underbrace{(\mu_t - \mu_{t-1})^2}_{\text{Location}} + \underbrace{(\sigma_t - \sigma_{t-1})^2}_{\text{Scale}} + \underbrace{2\sigma_{t-1}\sigma_t(1 - \rho_Q)}_{\text{Shape}}$$
- **局部左尾/右尾分位数传输**：在 $u \in (0, \alpha]$ 与 $u \in [1-\alpha, 1)$（默认 $\alpha = 0.15$）上分别计算有符号尾部偏移 $T_{\text{left}}, T_{\text{right}}$ 与尾部 $W_1$ 传输质量，刻画隐含崩盘风险的局部非对称演化。

#### 2. 增量信息反例实测
构造两组严格无套利的混合对数正态看涨期权价格曲线，使标的现货（$S = 100$）、风险中性均值与 ATM 看涨期权价格（`5.6372` vs `5.6372`，误差 $< 0.0001$）均保持不变，仅将概率质量向左侧崩盘尾部与右侧收窄主峰重新分配：
- **单领域基线（Spot + ATM IV）**：现货变化 = `0`，ATM 期权价格变化 `< 0.0001`（完全漏检）；
- **融合算法输出**：`W1 = 1.7955`，`W2 = 2.3736`，**形状占比 `shape_share = 98.22%`**（位置占比 `0.63%`、尺度占比 `1.16%`），LSS 恒等式误差 **`5.24e-14`**，左尾显著左移 **`left_tail_signed_shift = -3.3417`**；
- **蝶式套利反例**：在中间行权价注入 `+0.15` 局部凹陷后，准确触发 `ARBITRAGE_VIOLATION`（`min_density < 0`），拒绝静默截断；$p \notin [1, 2]$ 抛出 `ValueError`。

#### 3. 文献依据
- Breeden, D. T., & Litzenberger, R. H. (1978). *Prices of state-contingent claims implicit in option prices*. Journal of Business.
- Villani, C. (2009). *Optimal Transport: Old and New*. Springer.
- Irpino, A., & Romano, E. (2007). *Optimal histogram representation of large data sets: Fisher vs piecewise linear approximations* (LSS $W_2^2$ decomposition).

---

### 方向三：条件互信息（CMI）× 最优传输 × 零前视非线性因果正交化（`cmi_ot_nonlinear_orthogonalizer`）

#### 1. 数学推导与 `#283`（`8070375502`）全部 5 项 P0 护栏
- **逐时点 100% 零前视因果非线性正交化**：
  在每个评估时点 $t$，仅使用严格满足 `available_at_x <= t`、`available_at_z <= t` 且 `label_available_at <= min(t, train_cutoff)` 的历史子集 $\mathcal{H}_t$ 拟合二阶多项式岭回归残差化 $X_t^\perp = X_t - \hat{f}_t(Z_t)$ 与多维秩 Copula Frenzel–Pompe KSG 条件互信息 $\hat{I}(X^\perp; Y \mid Z)$；预热期（$|\mathcal{H}_t| < \text{min\_warmup}$）输出 `NaN` 与 `WARMUP_INSUFFICIENT_HISTORY`。
- **严格双射循环分块置换（Strict Bijection Block Permutation）**：
  将长度为 $n$ 的序列拆分为 $q = \lfloor n/b \rfloor$ 个等长整块与 1 个独立尾块（当 $r = n \bmod b > 0$ 时不与整块互换长度），并在运行期硬断言 `len(idx) == n` 且 `np.sort(idx) == arange(n)`（已通过 `n=10, b=4` 等多组回归测试）。
- **完整内嵌 `#283` 复审 `8070375502` 全部 5 项 P0 护栏**：
  1. **逐候选 PIT 切片基线计算**：绝不在 PIT 过滤前全局预计算 `z_explains_y_mi`，而是在每个候选因子各自的 PIT 可见切片内独立计算；
  2. **严格分离研究模式与正式准入**：`SYNTHETIC_NO_PIT_RESEARCH` 永远无法通过 `formal_holm_001_passed`（强制 `BLOCKED_NO_STRICT_PIT`）；
  3. **协同检验零假设显式标注与联合多重检验**：交互信息协同检验 $II = I(X^\perp; Y \mid Z) - I(X; Y)$ 显式标注为 `STRONGER_INDEPENDENCE_NULL_SCREENING_TEST`（检验 $Z \perp (X, Y)$，而非复合零假设 $H_0: II \le 0$ 的精确 $p$ 值），且与所有 CMI $p$ 值合并进入同一 BY-FDR 0.05 与 Holm 0.01 多重检验族（`family_size = 2 * len(candidates)`）；
  4. **正式晋升门控硬阻断未校准条件分块置换**：默认 `conditional_exchangeability_calibrated = False` 时直接阻断正式晋升（`formal_promotion_allowed = False`，`BLOCKED_UNCALIBRATED_CONDITIONAL_PERMUTATION`），而非仅输出警告；
  5. **严格区分结论语义**：绝不将 `noise_factors` 设为 `insufficient_evidence_factors` 的别名；不显著仅归类为 `INSUFFICIENT_EVIDENCE`；经验冗余筛选归类为 `EMPIRICAL_REDUNDANCY_SCREEN` 并附带“非形式等价证明”声明。

#### 2. 增量信息与零前视反例实测
- **未来标签 $\pm 10^6$ 扰动反例**：对所有 `label_available_at > t0` 的未来标签施加 $\pm 10^6$ 极端扰动，$t \le t_0$ 的全部正交化序列与逐点 CMI 序列**逐比特完全一致**；
- **纯二次非线性 OT 形状信号 vs 3D 基线 `[delta_mean, delta_vol, delta_skew]`**：
  - 线性偏秩 IC = `-0.0443`（完全失灵）；
  - 因果正交化 KSG CMI = **`0.2730 nats`**，`p = 0.0050`，联合多重检验族（`m = 4`）BY-FDR 校正后 `p = 0.0415 <= 0.05` -> `NONLINEAR_INCREMENTAL`；
  - 同组延迟可用独立因子在较小 PIT 切片（`110` vs `150`）上得到不同的 `z_explains_y_mi`（`-0.0405` vs `-0.0287`），结论为 `INSUFFICIENT_EVIDENCE`（`noise_factors` 为空，无别名污染），正式门控为 `BLOCKED_UNCALIBRATED_CONDITIONAL_PERMUTATION`。

#### 3. 文献依据
- Kraskov, A., Stögbauer, H., & Grassberger, P. (2004). *Estimating mutual information*. Physical Review E.
- Frenzel, S., & Pompe, B. (2007). *Partial mutual information for coupling analysis of multivariate time series*. Physical Review Letters.
- Runge, J. (2018). *Conditional independence testing based on a nearest-neighbor estimator of conditional mutual information*. AISTATS.
- Benjamini, Y., & Yekutieli, D. (2001). *The control of the false discovery rate in multiple testing under dependency*. Annals of Statistics.

---

### 方向四：极值理论（EVT）× 下尾 Copula × 因果 OT 结构突变 × 精确 BSM 期权崩盘压测（`evt_copula_regime_break`）

#### 1. 数学推导与耦合结构
- **严格治理的 POT/GPD 尾部估计**：
  对损失序列 $L_t = -r_t$ 取分位数阈值 $u$，超额样本 $E = \{L_t - u \mid L_t > u\}$。硬拒算门槛 `< 15`（返回 `REFUSED_INSUFFICIENT_EXCEEDANCES`，绝不标 `OK`）；`15..29` 标明 `EXPLORATORY_MIN_TAIL_EVENTS`。通过剖面极大似然（Profile MLE）估计 $(\hat{\xi}, \hat{\sigma})$，**严禁静默截断 $\xi$**：当 $\hat{\xi} \ge 0.5$ 时显式标记 `INFINITE_MOMENT_RISK`（$\hat{\xi} \ge 1.0$ 标记 `INFINITE_MEAN_AND_VARIANCE_RISK` 并将无穷 ES 置 `None`）。
- **下尾 Copula 传染 + 循环分块自助法置信区间（Circular Block-Bootstrap CI）**：
  基于双资产经验伪观测 $(U_t, V_t)$ 计算经验下尾相依系数 $\hat{\lambda}_L(q) = \frac{1}{Tq}\sum_{t=1}^T \mathbb{1}(U_t \le q, V_t \le q)$，使用保留时间序列相依性的循环分块自助法估计 95% 置信区间并报告有效重抽样率（避免孤立使用 i.i.d. Wilson 区间）。
- **因果 1D Wasserstein 分布突变**：在互不重叠的紧邻基线窗与近期窗上计算联合损失分布的 $W_1, W_2$ 与形状占比。
- **非线性乘性耦合预警指标与精确 BSM 期权组合压测**：
  $$\text{EW\_Score} = (1 + \max(0, \hat{\xi}_{\max})) \cdot (0.5 + \hat{\lambda}_L) \cdot \left(0.5 + \frac{W_2}{\sigma_{\text{base}}}\right)$$
  将状态突变直接映射至崩盘情景 $(\Delta S/S, \Delta \sigma_{\text{IV}}, \text{Spread\_Mult})$，对期权组合执行**精确 BSM 全量重定价**并对照一阶 Delta / 二阶 Delta-Gamma 泰勒代理，叠加流动性买卖价差滑点。

#### 2. 增量信息与治理反例实测
- **同步左尾崩盘 + Wheel 卖 Put 压测**（卖 10 张 TSLA \$225P，现货 \$250，30 DTE，初始 IV 55%）：
  - GPD 尾部：$\hat{\xi}_{\text{asset}} = 0.7269$，\hat{\xi}_{\text{market}} = 0.8753$（未静默截断）；
  - 下尾 Copula：$\hat{\lambda}_L = 0.6667$，循环分块自助 95% CI `[0.3667, 0.9000]`（有效率 `100%`）；
  - 因果 $W_2$ 迁移 = `0.03437`，联合预警得分 = `11.7379` -> `INFINITE_MOMENT_CRISIS`；
  - 耦合情景（现货 `-25.01%`，IV `+29.17v`）：**精确 BSM 亏损 `-$37,913.32`**，线性 Delta 代理仅估算 `-$13,836.93`（**凸性低估高达 `$24,076.39`**），计入流动性滑点 `-$2,275.25` 后净压力亏损 **`-$40,188.57`**。
- **治理反例**：
  - 纯 Pareto($\xi=0.75$) 估计 $\hat{\xi} = 0.7439 > 0.5$ -> 准确触发 `INFINITE_MOMENT_RISK`；
  - 超额样本 $< 15$ -> `REFUSED_INSUFFICIENT_EXCEEDANCES`；超额样本 `20` -> `EXPLORATORY_MIN_TAIL_EVENTS`；
  - 仅市场流 `available_at_market_ns > as_of_ns` 违背 -> `PIT_LEAKAGE_REJECTED`。

#### 3. 文献依据
- Balkema, A. A., & de Haan, L. (1974); Pickands, J. (1975). *POT / Generalized Pareto Distribution Theorem*.
- Embrechts, P., Klüppelberg, C., & Mikosch, T. (1997). *Modelling Extremal Events for Insurance and Finance*. Springer.
- Joe, H. (2014). *Dependence Modeling with Copulas*. Chapman & Hall/CRC.
- Politis, D. N., & Romano, J. P. (1994). *The stationary bootstrap*. JASA.

---

## 三、适用边界、失效模式与预登记验证协议（Pre-Registration Protocol）

### 1. 适用边界与失效模式
| 方向 | 适用条件 | 主要失效模式 | 内置护栏 |
|---|---|---|---|
| 方向一（Hawkes+Bayesian） | 毫秒/秒级逐笔期权成交流 + PIT OI | 未知方向比例过高（$>60\%$）导致区间过宽；先验参数未做实盘 MLE 校准 | 输出精确 `[lower, upper]` 边界与后验熵；标记 `UNCALIBRATED` |
| 方向二（BL+OT） | 流动性充足、行权价密集的欧式/近欧式曲面 | 美式提前行权溢价扭曲；稀疏/带噪报价产生蝶式套利负密度 | 严格无套利硬拒算 `ARBITRAGE_VIOLATION`；报告截断尾质量 |
| 方向三（CMI+OT 正交化） | 样本量 $n \ge 100$、低至中维基线 $d_z \le 5$ | 维度灾难导致 KSG 偏差增大；条件置换非精确可交换 | 逐时点 PIT 零前视；正式晋升硬阻断未校准条件置换 |
| 方向四（EVT+Copula+BSM） | 日频/周频收益序列，超额样本 $\ge 30$ | 样本过短（$<15$ 超额）；$\xi \ge 1$ 无穷期望导致 ES 不存在 | 硬拒算 `<15`；显式 `INFINITE_MOMENT_RISK` 与 `es_99=None` |

### 2. 预登记验证协议（Pre-Registration Protocol，未来实盘数据准入前置条件）
在获得授权的历史 PIT 数据前，本模块严格保持 `PRODUCTION_WEIGHT = 0.0`。未来若启动实盘样本外验证，须锁定以下单一主指标与样本外协议：
- **单一主指标（Primary Metric）**：严格样本外（Walk-Forward Purged + Embargoed）增量信息检验——对方向一/二/三锁定 **PIT 样本外秩 Copula CMI 及 Holm 0.01（需配合校准的条件随机化检验）**，对方向四锁定 **左尾 99% 崩盘窗口 BSM 精确亏损覆盖率（Kupiec/Christoffersen 尾部检验）**；
- **禁止事后改指标与多重数据挖掘**：所有候选超参数（Hawkes $(\mu, \alpha, \beta)$、尾部分位数 $\alpha_L$、KSG $k$、GPD 阈值 $q_u$）须在冻结训练窗口内预登记并仅在未接触样本外期评估一次。
