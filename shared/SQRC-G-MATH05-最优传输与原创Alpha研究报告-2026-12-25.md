# SQRC V3.1 — G-MATH05：最优传输、市场结构偏移与原创跨领域 Alpha 研究报告

- **任务编号**：G-MATH05（SQRC V3.1 数学升级任务）
- **日期**：2026-12-25
- **负责人**：Grok Bot（独立数学研究与工程实现；由 ChatGPT 独立复核）
- **分支**：`research/g-math05-optimal-transport-alpha`（基于 `main` 创建，未改动 `main`，未改动冻结模块 O02/O03/O04）
- **治理状态**：
  - `PRODUCTION_WEIGHT = 0.0`（纯观察研究，SQM 正式权重 0 票）
  - `CALIBRATION_STATUS = "UNCALIBRATED"`
  - `RESEARCH_STATUS = "RESEARCH_CANDIDATE_ONLY"`
  - **合规声明**：不改变 SQRC V3.0 统一框架，不新增付费数据源，不进行未经批准的历史回测，不触发任何实盘或模拟交易下单。

---

## 一、数学理论与可靠文献来源

最优传输理论（Optimal Transport, OT）在概率测度空间上赋予了尊重底层欧氏/特征空间几何结构的度量（Wasserstein 度量），能够自然处理**支集不相交（disjoint support）**、**尾部非对称迁移**与**联合多维分布漂移**问题。本研究的核心理论基石来自以下经同行评审的权威文献：

1. **Villani, C. (2009).** *Optimal Transport: Old and New*. Grundlehren der mathematischen Wissenschaften, Vol. 338, Springer.
   - 确立 Kantorovich 对偶定理、一维分位数闭式解与 Wasserstein 空间的度量几何结构。
2. **Peyré, G., & Cuturi, M. (2019).** *Computational Optimal Transport: With Applications to Data Science*. Foundations and Trends in Machine Learning, 11(5-6), 355–607.
   - 系统给出离散最优传输、熵正则化、对数域 Sinkhorn-Knopp 算法与计算复杂度分析。
3. **Cuturi, M. (2013).** *Sinkhorn Distances: Lightspeed Computation of Optimal Transport*. Advances in Neural Information Processing Systems (NeurIPS 2013), 26.
   - 提出熵正则化最优传输 $OT_\varepsilon$，将线性规划的 $O(n^3 \log n)$ 复杂度降至近线性矩阵缩放迭代。
4. **Feydy, J., Séjourné, T., Vialard, F.-X., Amari, S.-i., Trouvé, A., & Peyré, G. (2019).** *Interpolating between Optimal Transport and MMD using Sinkhorn Divergences*. AISTATS 2019 (PMLR 89:2681–2690).
   - 证明原始 $OT_\varepsilon(\mu, \mu) > 0$ 存在熵偏误，提出去偏 Sinkhorn 散度 $S_\varepsilon(\mu, \nu)$ 并证明其非负性、对称性、同一性（$S_\varepsilon(\mu,\mu)=0$）与在 Wasserstein 和 MMD/Energy Distance 之间的插值性质。
5. **Schmitzer, B. (2019).** *Stabilized Sparse Scaling Algorithms for Entropy Regularized Transport Problems*. SIAM Journal on Scientific Computing, 41(3), A1443–A1481.
   - 给出对数域稳定化与 $\varepsilon$-scaling 预热（annealing）策略，解决小正则化参数下浮点下溢与收敛缓慢问题。
6. **Irpino, A., & Romano, E. (2007) / del Barrio, E., Cuesta-Albertos, J. A., Matrán, C., & Rodríguez-Rodríguez, J. M. (1999).**
   - 建立一维 $W_2^2$ 的**位置–尺度–形态（Location–Scale–Shape）精确正交分解**，可将分布偏移严格拆解为均值偏移、波动率偏移与高阶偏度/尾部形态畸变。
7. **Horvath, B., Issa, Z., & Muguruza, A. (2021).** *Clustering Market Regimes using the Wasserstein Distance*. SSRN / Quantitative Finance.
   - 论证将滚动窗口经验收益分布置于 $W_1/W_2$ 空间中进行金融市场结构/体制识别的理论与实证优势。

---

## 二、核心公式与数学推导

### 2.1 一维精确 Wasserstein-$p$ 距离与分位数积分

设 $\mu, \nu \in \mathcal{P}_p(\mathbb{R})$ 为具有有限 $p$ 阶矩的一维概率测度，其广义逆累积分布函数（分位数函数）为 $F_\mu^{-1}(u), F_\nu^{-1}(u)$（$u \in (0,1)$）。由单调重排定理（Villani 2009），一维最优耦合唯一对应于共单调耦合（comonotonic coupling），因此：

$$W_1(\mu, \nu) = \int_0^1 \left| F_\mu^{-1}(u) - F_\nu^{-1}(u) \right| du$$

$$W_2^2(\mu, \nu) = \int_0^1 \left( F_\mu^{-1}(u) - F_\nu^{-1}(u) \right)^2 du, \qquad W_2(\mu, \nu) = \sqrt{W_2^2(\mu, \nu)}$$

对于离散加权分布 $\mu = \sum_{i=1}^n p_i \delta_{x_i}$ 与 $\nu = \sum_{j=1}^m q_j \delta_{y_j}$（排序后），合并两者的累积概率断点得到分割 $0 = u_0 < u_1 < \dots < u_K = 1$。在每个子区间 $[u_{k-1}, u_k]$（宽度 $\Delta u_k = u_k - u_{k-1}$）上，$F_\mu^{-1}(u) \equiv x_{i_k}$、$F_\nu^{-1}(u) \equiv y_{j_k}$ 为精确常数，故上述积分可**零近似误差**精确求和，无需直方图分箱。

同时定义**有向 Wasserstein-1 位移**（质量从 $\mu$ 搬运到 $\nu$ 的净方向）与**尾部偏斜传输不对称度**：

$$W_1^{\text{signed}}(\mu \to \nu) = \int_0^1 \left(F_\nu^{-1}(u) - F_\mu^{-1}(u)\right) du = m_\nu - m_\mu$$

$$\Delta_{\text{tail}}(\alpha) = \underbrace{\frac{1}{\alpha}\int_{1-\alpha}^1 \left(F_\nu^{-1}(u) - F_\mu^{-1}(u)\right) du}_{\text{右尾位移 } R_\alpha} + \underbrace{\frac{1}{\alpha}\int_0^\alpha \left(F_\nu^{-1}(u) - F_\mu^{-1}(u)\right) du}_{\text{左尾位移 } L_\alpha} - 2\,W_1^{\text{signed}}(\mu \to \nu)$$

### 2.2 $W_2^2$ 的位置–尺度–形态精确正交分解

记 $Q_1(u) = F_\mu^{-1}(u)$、$Q_2(u) = F_\nu^{-1}(u)$，其均值与标准差分别为 $(m_1, \sigma_1)$ 与 $(m_2, \sigma_2)$。定义共单调分位数相关系数：

$$\rho_Q = \frac{\int_0^1 (Q_1(u) - m_1)(Q_2(u) - m_2)\,du}{\sigma_1 \sigma_2}$$

展开 $W_2^2(\mu, \nu)$：

$$\begin{aligned}
W_2^2(\mu, \nu) &= \int_0^1 \Big[ (Q_1(u) - m_1) - (Q_2(u) - m_2) + (m_1 - m_2) \Big]^2 du \\
&= (m_1 - m_2)^2 + \sigma_1^2 + \sigma_2^2 - 2\sigma_1\sigma_2\rho_Q \\
&= \underbrace{(m_1 - m_2)^2}_{\text{Location（均值偏移）}} + \underbrace{(\sigma_1 - \sigma_2)^2}_{\text{Scale（波动率偏移）}} + \underbrace{2\sigma_1\sigma_2(1 - \rho_Q)}_{\text{Shape（偏度/峰度/尾部形态畸变）}}
\end{aligned}$$

**非负性与特例证明**：
- 由于 $Q_1, Q_2$ 同为非递减函数，由 Chebyshev 积分不等式得 $\rho_Q \ge 0$；由 Cauchy–Schwarz 不等式得 $\rho_Q \le 1$，故三项严格非负且代数恒等求和等于 $W_2^2(\mu, \nu)$。
- 当且仅当 $\mu, \nu$ 属于同一位置–尺度族（例如两个高斯分布 $\mathcal{N}(m_1, \sigma_1^2)$ 与 $\mathcal{N}(m_2, \sigma_2^2)$）时，$\rho_Q = 1$，Shape 项严格为 $0$，精确退化为经典 Bures–Wasserstein 高斯闭式解 $W_2^2 = (m_1 - m_2)^2 + (\sigma_1 - \sigma_2)^2$。

### 2.3 多维对数域稳定化 Sinkhorn-Knopp 与去偏 Sinkhorn 散度

给定多维点云 $X \in \mathbb{R}^{n \times d}$（权重 $a \in \Delta_n$）与 $Y \in \mathbb{R}^{m \times d}$（权重 $b \in \Delta_m$）以及地面代价矩阵 $C_{ij} = \|x_i - y_j\|_2^p$（默认 $p=2$），熵正则化最优传输问题为：

$$OT_\varepsilon(\mu, \nu) = \min_{P \in \Pi(a, b)} \langle P, C \rangle + \varepsilon \operatorname{KL}(P \| a \otimes b)$$

引入对偶势 $(u, v)$，最优传输方案满足 $P^*_{ij} = a_i b_j \exp\left(\frac{u_i + v_j - C_{ij}}{\varepsilon}\right)$。为避免小 $\varepsilon$ 下 $\exp(-C_{ij}/\varepsilon)$ 发生 IEEE-754 float64 下溢（当 $C_{ij}/\varepsilon > 745$ 时朴素核矩阵归零），在对数域执行 Log-Sum-Exp（LSE）稳定化更新：

$$u^{(k+1)}_i = -\varepsilon \operatorname{LSE}_j\!\left(\log b_j + \frac{v^{(k)}_j - C_{ij}}{\varepsilon}\right), \qquad v^{(k+1)}_j = -\varepsilon \operatorname{LSE}_i\!\left(\log a_i + \frac{u^{(k+1)}_i - C_{ij}}{\varepsilon}\right)$$

当 $\varepsilon < 0.02 \max(C)$ 时，采用几何退火 $\varepsilon$-scaling 预热（Schmitzer 2019），并直接以原始边缘守恒误差 $\max(\|P\mathbf{1}-a\|_\infty, \|P^\top\mathbf{1}-b\|_\infty) < \text{tol}$ 作为收敛判据。

由于对非退化分布恒有 $OT_\varepsilon(\mu, \mu) > 0$（熵模糊偏误），采用 **去偏 Sinkhorn 散度**（Feydy et al., 2019）：

$$S_\varepsilon(\mu, \nu) = OT_\varepsilon(\mu, \nu) - \frac{1}{2} OT_\varepsilon(\mu, \mu) - \frac{1}{2} OT_\varepsilon(\nu, \nu)$$

其中自传输项 $OT_\varepsilon(\mu, \mu)$ 采用阻尼对称迭代 $u^{(k+1)} = \frac{1}{2}\big(u^{(k)} - \varepsilon \operatorname{LSE}(\log a + (u^{(k)} - C)/\varepsilon)\big)$ 以保证精确对称性。该散度满足 $S_\varepsilon(\mu, \nu) \ge 0$ 且 $S_\varepsilon(\mu, \mu) = 0$。

### 2.4 严格因果市场结构偏移检测器

在任意时刻 $t \ge L + w - 1$，仅使用历史切片：
- 基准窗口 $\mu_t$: 索引 $[t - L - w + 1,\; t - w]$（长度 $L$）
- 近期窗口 $\nu_t$: 索引 $[t - w + 1,\; t]$（长度 $w$）
- 多维联合特征云（如 `(return, vol, flow)`）的均值与标准差**严格仅用基准窗口 $\mu_t$ 估计**（杜绝全样本标准化泄漏）。
- 自适应结构偏移 z-score 仅使用 $t$ 之前的历史偏移得分窗口 $[t - H, t - 1]$，绝不触碰任何 $s > t$ 的观测值。

### 2.5 跨领域原创研究候选 Alpha：`OT-Flow-Surface Asymmetry (OFSA)`

融合 **最优传输几何（OT）**、**信息论熵门控（Shannon Entropy）** 与 **期权/微观结构风险敞口**：

设基准分布为 $\mu_t$、当前期权行权价/标准化在值度 $k = \ln(K/S_t)/(\sigma_t\sqrt{\tau})$ 敞口分布（或收益–资金流分布）为 $\nu_t$：

1. **有向质量搬运位移**：$D_t = W_1^{\text{signed}}(\mu_t \to \nu_t)$（左尾 Put 向右尾 Call 迁移为正，反之为负）。
2. **对称离散扩张惩罚**：$B_t = |\sigma_{\nu_t} - \sigma_{\mu_t}|$（剔除纯波动率对称扩张带来的伪方向信号）。
3. **尾部偏斜不对称度**：$A_t = \Delta_{\text{tail}}(\alpha)$。
4. **传输相干度与信息熵门控**：
   $$\kappa_t = \frac{|D_t|}{W_1(\mu_t, \nu_t) + \delta} \in [0, 1], \qquad H_{\text{norm}}(\nu_t) = \frac{-\sum_i p_i \ln p_i}{\ln N} \in [0, 1]$$
   $$G_t = \left(1 - \gamma H_{\text{norm}}(\nu_t)\right) \cdot \kappa_t$$
   当市场仅发生对称波动率扩张时，$D_t \approx 0$ 但 $W_1 > 0$，相干度 $\kappa_t \to 0$，自动压制假方向信号；当敞口高度分散（高熵噪音）时，$(1 - \gamma H_{\text{norm}})$ 自动衰减信号权重。
5. **有界标准化 OFSA 信号**：
   $$\text{OFSA}_t = G_t \cdot \tanh\!\left(\frac{D_t + \lambda A_t}{\sigma_{\mu_t} + B_t + \delta}\right) \in (-1, 1)$$

**预登记假设（遵守 SQRC V3.0 第二节晋级门）**：
- 候选编号：`G-MATH05-OFSA-V0.1`，双侧检验，主指标为前向秩 IC 与扣成本后相对同仓位 SPY 超额收益。
- 最低观察门槛：至少 **12 个独立前向记分窗口**，$p < 0.01$，重叠窗口采用 Newey–West / 区块自助法，多候选检验采用 Holm–Bonferroni 校正，并需 ChatGPT 独立复核及用户批准。

---

## 三、现有算法的缺陷与本研究改进

| 现有方法 / 常见缺陷 | 具体数学问题 | G-MATH05 改进方案 |
|---|---|---|
| **KL / JS 散度测分布偏移** | 当两分布支集不相交时 $\operatorname{KL}(\mu \| \nu) = +\infty$，且对支集平移距离不敏感（JS 饱和为 $\ln 2$） | 采用 $W_1, W_2$ 与 $S_\varepsilon$，在不交支集上有限、精确、随平移距离平滑单调变化 |
| **传统均值/方差 Regime 检测** | 仅看一阶/二阶矩，对「同均值、同波动率、但偏度/左尾陡峭化」的崩盘前兆完全失明 | 精确 $W_2^2$ Location–Scale–Shape 正交分解，可直接捕捉 `shape_share > 90%` 的纯尾部畸变 |
| **原始熵正则化 $OT_\varepsilon$** | 存在 $OT_\varepsilon(\mu, \mu) > 0$ 偏误，导致静止市场仍有虚假非零漂移 | 采用去偏 Sinkhorn 散度 $S_\varepsilon$，严格保证 $S_\varepsilon(\mu, \mu) = 0$ 且非负对称 |
| **朴素矩阵缩放 Sinkhorn** | 当 $\varepsilon \ll \max(C)$ 时 $\exp(-C/\varepsilon)$ 在 float64 中直接下溢为 0 产生 NaN | 全程对数域 LSE 稳定化 + $\varepsilon$-scaling 预热 + 原始边缘误差收敛判据 |
| **期权方向信号易受纯 IV 扩张污染** | 对称买跨/宽跨导致双翼放量时，简单加权指标易误判为方向信号 | OFSA 引入传输相干度 $\kappa_t$ 与离散扩张惩罚 $B_t$，纯对称扩张下 $\text{OFSA} \equiv 0$ |

---

## 四、Python 算法实现与接口说明

实现文件：`research/g_math05_optimal_transport.py`（纯 Python + `numpy`/`math`/`dataclasses`，零脆弱外部依赖）。

主要导出接口：
- `wasserstein_1d_exact(mu_values, nu_values, mu_weights=None, nu_weights=None, tail_alpha=0.15) -> Wasserstein1DResult`
- `sinkhorn_log_domain(x, y, eps=0.1, a=None, b=None, cost_p=2.0, max_iter=1000, tol=1e-9, symmetric_self=False) -> SinkhornOTResult`
- `sinkhorn_divergence(x, y, eps=0.1, a=None, b=None, cost_p=2.0, max_iter=1000, tol=1e-9) -> SinkhornDivergenceResult`
- `detect_market_structure_shifts(primary_series, joint_features=None, baseline_window=40, recent_window=15, z_history=20, z_threshold=2.0, sinkhorn_eps=0.25) -> StructureShiftSeriesResult`
- `compute_ofsa_snapshot(baseline_x, current_x, baseline_w=None, current_w=None, ...) -> OFSASnapshotResult`
- `compute_ofsa_causal_series(series, baseline_window=40, recent_window=15, ...) -> List[Tuple[int, OFSASnapshotResult]]`

---

## 五、边界测试、反例验证与实际测试结果

测试文件：`research/test_g_math05_optimal_transport.py`。
运行命令：`python3 -m unittest -v research/test_g_math05_optimal_transport.py`
**实测结果：15 / 15 项测试全部通过（0 failures, 0 errors，耗时 ~3.2s）**。

| 测试类别 | 验证项目 | 实测结论 |
|---|---|---|
| **治理不变量** | `PRODUCTION_WEIGHT == 0.0`, `UNCALIBRATED`, `RESEARCH_CANDIDATE_ONLY`, 预登记最低 12 窗口 | 通过 |
| **一维度量公理** | 加权/无权非负性、同一性 ($<10^{-12}$)、对称性、三角不等式 $W(\mu,\eta) \le W(\mu,\nu)+W(\nu,\eta)$ | 通过 |
| **高斯闭式解与正交分解** | $\mathcal{N}(-0.35, 1.25^2)$ 与 $\mathcal{N}(0.90, 2.40^2)$ 精确恢复 $(m_1-m_2)^2 + (\sigma_1-\sigma_2)^2$，`shape_sq == 0` | 通过（精度 $10^{-10}$） |
| **纯形态/偏度偏移反例** | 均值=0、标准差=1 严格相等的高斯 vs 标准化指数分布：`location_sq == 0, scale_sq == 0, shape_share > 99%` | 通过 |
| **不交支集优于 KL** | 支集平移 $5, 10, 20$（KL $= +\infty$），$W_1, W_2$ 精确等于 $5, 10, 20$；2D Sinkhorn 精确近 $100.0$ | 通过 |
| **Sinkhorn 去偏与边缘守恒** | 原始 $OT_\varepsilon(\mu,\mu) > 10^{-4}$，去偏 $S_\varepsilon(\mu,\mu) = 0$（$<10^{-8}$）；$\varepsilon=0.01$（朴素下溢区）边缘误差 $<10^{-7}$；$\varepsilon=10^{-3}$ 严格有限无 NaN/Inf | 通过 |
| **严格因果前缀不变性** | 篡改 $t > T_0$ 未来数据 $\pm 10^5$，检测器（含 3D 联合特征 Sinkhorn）与 OFSA 在 $t \le T_0$ 逐点完全不变 | 通过（零前视泄漏） |
| **三类体制轴识别** | 合成纯均值偏移 → `location` ($>85\%$)、纯波动偏移 → `scale` ($>90\%$)、纯偏度偏移 → `shape` ($>90\%$) | 通过 |
| **OFSA 行为与对称扩张压制** | 右向质量搬运 $>+0.15$、左向 $<-0.15$ 且严格反对称；纯对称双翼扩张 $\text{OFSA} = 0.0$；高熵分散信号被门控压低 | 通过 |
| **边界与非法输入拒绝** | 空数组、NaN/Inf、负权重、$\varepsilon \le 0$、维度不匹配、过短序列均抛出 `ValueError`；常数退化分布正确处理 | 通过 |

---

## 六、算法适用条件与失效条件

### 适用条件
- **低中维特征空间（$d \le 4$）**：如一维收益/期权行权价分布，或 2–3 维联合分布 `(return, realized_vol, net_flow)`。
- **存在支集偏移或形态畸变的非高斯金融分布**：期权隐含密度（O13）、行权价敞口迁移（O04/O05）、尾部风险监控（O14）。
- **因果前向记分场景**：滚动窗口长度 $L \ge 30, w \ge 10$ 且有持续完整时间戳数据流。

### 失效条件（必须显式监控）
1. **高维维度灾难**：经验 Wasserstein 估计的样本复杂度为 $O(n^{-1/d})$；当 $d > 4$ 且滚动窗口 $n$ 较小时，估计方差急剧膨胀，此时不可直接将高维原始特征送入多维 Sinkhorn。
2. **特征尺度敏感性**：多维欧氏代价 $C_{ij} = \|x_i - y_j\|_2^2$ 对各维度量纲高度敏感；若未在基准窗口内做严格因果标准化，大尺度维度会完全支配传输方案。
3. **正则化参数 $\varepsilon$ 的双向风险**：$\varepsilon$ 过大时 $S_\varepsilon$ 退化为 Energy Distance/MMD 而丢失局部几何传输细节；$\varepsilon$ 过小时迭代次数按 $O(1/\varepsilon)$ 增长，延迟升高。
4. **滚动窗口滞后**：体制突变检测存在与近期窗口 $w$ 成正比的响应滞后（约 $w/2$ 至 $w$ 期），不适合超短线毫秒级抢跑，需与在线突变检测（如 MATH02 BOCPD）互补。
5. **稀疏/失真期权报价**：若用于期权行权价分布，低流动性合约的陈旧报价或宽价差会扭曲经验权重，必须结合 O15 流动性质量过滤，缺失与中性分开报告。

---

## 七、数学知识库（SKB）归档

已创建独立归档文件 `shared/skb/g_math05_optimal_transport.json`，遵循 `shared/skb/knowledge_index.json` 的 `schema_version: 1` 与 `source_text_included: false` 规范，完整登记：
- 7 篇核心同行评审参考文献元数据；
- 4 项研究算法候选（1D 精确 $W_1/W_2$ 正交分解、对数域 Sinkhorn 散度、因果市场结构偏移检测器、原创 Alpha 候选 OFSA）的状态、假设、适用与失效条件；
- 15/15 合成与边界实验验证记录（无历史回测）。

---

## 八、GitHub 独立分支与复核信息

- **分支**：`research/g-math05-optimal-transport-alpha`（基于 `main` 提交 `0b2377f1` 创建）
- **交付文件（4 项）**：
  1. `research/g_math05_optimal_transport.py`
  2. `research/test_g_math05_optimal_transport.py`
  3. `shared/SQRC-G-MATH05-最优传输与原创Alpha研究报告-2026-12-25.md`
  4. `shared/skb/g_math05_optimal_transport.json`
- **复核流程**：提交至独立分支供 ChatGPT 独立复核数学推导与代码实现；未合并 `main`，未自动创建 PR，正式模型权重保持 `0.0`。
