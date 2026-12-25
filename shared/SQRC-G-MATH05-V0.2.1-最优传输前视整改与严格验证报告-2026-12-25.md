# SQRC V3.1 Stage 2 — G-MATH05 V0.2.1：前视泄漏彻底消除与严格收敛/PIT 整改报告

- **任务编号**：G-MATH05 V0.2.1（SQRC V3.1 第二阶段任务五；逐条关闭 ChatGPT Issue #283 静态复核评论 `8069921293` 全部 P0/P1 项）
- **日期**：2026-12-25
- **负责人**：Grok Bot（数学推导、代码整改与反例验证；交 ChatGPT 独立复审）
- **独立分支**：`research/g-math05-v0.2.1-optimal-transport-alpha`（基于 V0.2 分支 `research/g-math05-v0.2-optimal-transport-alpha` 提交 `865dfb70` 切出；`main`、V0.1、V0.2 与冻结模块 O02/O03/O04 均未改动）
- **治理状态**：
  - `PRODUCTION_WEIGHT = 0.0`、`CALIBRATION_STATUS = "UNCALIBRATED"`、`RESEARCH_STATUS = "RESEARCH_CANDIDATE_ONLY"`
  - **合规声明**：无付费数据、无未经批准的历史回测（全部为 `SYNTHETIC_VALIDATION_ONLY` 受控验证）、无真实交易。

---

## 一、ChatGPT #283（`8069921293`）逐项整改清单

| 编号 | 复核指出的核心缺陷 | V0.2.1 数学与工程彻底整改 | 反例测试验证 |
|---|---|---|---|
| **1 (P0 CRITICAL)** | `ot_infotheory_nonredundant_alpha` 使用全样本 `target_y` 计算 `gate_passed` 并写回整条序列，存在严重前视泄漏 | 改为**逐时点严格因果评估**：在每个时刻 $t$ 仅使用已披露标签集合 $S_t = \{s < t : \text{label\_available\_at}[s] \le t\}$（默认 $s \le t - h$）；预热期内输出 `NaN` + `WARMUP_INSUFFICIENT_HISTORY` | 未来标签 $\pm 10^6$ 扰动测试：所有 $t \le t_0$ 的 `gate_passed_series`、`status_series`、`orth_raw_series` 与 `final_alpha` **逐比特完全一致** |
| **2 (P0/P1)** | CMI 仅按 3 个矩的第一主成分做 1D 粗分箱；门控硬性要求 `partial_rank_ic > 0.1` 误杀纯非线性信号；置换检验未考虑时间序列自相关 | 升级为全三维秩 Copula **Frenzel–Pompe (2007) KSG 条件互信息** $I(X;Y \mid [\Delta\mu,\Delta\sigma,\Delta\text{skew}])$ + **循环块置换（Circular Block-Permutation）** $p$ 值，移除线性 `partial_rank_ic > 0.1` 硬门槛 | 纯二次非线性反例 $Y = X^2 - 1$：线性 `partial_rank_ic = +0.0645`，但 3D KSG `CMI = 0.3075 nats`、块置换 `p = 0.0123`，**成功通过门控** |
| **3 (P1)** | EVT 允许仅 3 个超额样本拟合 GPD、静默截断 $\xi \in [-0.45, 0.49]$ 掩盖无限方差/均值风险，且将有限网格近似标为解析 $W_2$ | 硬拒绝 `< 15` 个超额样本（`INSUFFICIENT_EXCEEDANCES`），`< 30` 给出 `LOW_EXCEEDANCE_SAMPLE_SIZE_LT_30` 警告；取消静默截断，显式输出 `infinite_variance_risk (xi >= 0.5)`、`infinite_mean_risk (xi >= 1.0)` 与 `INVALID_FIT`，无限方差时 `gpd_tail_w2 = NaN`；明确标注 `GPD_TRUNCATED_GRID_APPROX` | Pareto($\xi=0.70$) 反例：未截断估得 $\hat{\xi}_\nu = 0.557 \ge 0.5$，触发 `INFINITE_MOMENT_RISK` 且 `gpd_tail_w2 = NaN` |
| **4 (P0/P1)** | Sinkhorn 使用 `min(abs_gap, rel_gap)` 放宽间隙且未将非可行方案投影至传输多面体；`cost_p > 2` 缺乏 Sinkhorn 散度非负性保证 | 实现 **Altschuler, Weed & Rigollet (2017, Algorithm 2)** 可行多面体 $U(a, b)$ 投影 `round_to_transport_polytope`，在严格可行方案 $P_{\text{feas}}$ 上计算弱对偶认证间隙 $J_{\text{primal}}(P_{\text{feas}}) - J_{\text{dual}}(f,g) \ge 0$；移除 `min(abs, rel)` 漏洞，要求同时满足 L1 边缘误差与严格绝对间隙；将 `cost_p` 严格限定为 $1.0 \le p \le 2.0$ | 多面体投影边缘误差 $<10^{-14}$；收敛实测（120 轮）L1 误差 `8.77e-08`、严格可行绝对间隙 `1.71e-08`；`p=0.8` 与 `p=2.5` 均抛出 `ValueError` |
| **5 (P0)** | `detect_market_structure_shifts_pit` 仅做一次全局 `as_of` 切片，未能保证每个历史时点 $t$ 仅见到 `available_at <= t` 的记录 | 升级为**逐时点 PIT 重建**：沿所有评估时点 $t \le \text{as\_of}$ 逐步推进，在每一步 $t$ 重新过滤 $V_t = \{r : r.\text{available\_at} \le t\}$ | 反例插入 `event_time=20, available_at=55, value=+1e5`：在所有 $t < 55$ 上 100% 不可见，仅在 $t = 55$ 才进入计算并引起偏移 |
| **6 (P1)** | 贝叶斯似然原型与重叠窗口自相关未显式标注；Hawkes 同时刻事件依赖任意排序且未区分事件平均与时间平均强度；预登记主指标不唯一 | 贝叶斯显式标注 `FIXED_UNCALIBRATED_GAUSSIAN_PROTOTYPE` 与 `overlapping_window_autocorrelation_caveat=True`；Hawkes 采用确定性 `DETERMINISTIC_BATCH` 同时刻批处理并分离 `event_avg_intensity` 与解析 `time_avg_intensity`；预登记锁定单一主指标 `forward_spearman_rank_ic_1d_net_of_costs`、离散参数网格与 `multiple_testing_family_count = 20` | 同时刻批次内任意重排标记 `mark_w2` 误差 $<10^{-12}$；全部元数据断言通过 |

---

## 二、核心新增数学推导

### 2.1 Altschuler et al. (2017) 可行多面体投影与严格原始–对偶证书

给定 Sinkhorn 原始输出矩阵 $P \ge 0$ 与目标边际 $(a, b) \in \Delta_n \times \Delta_m$，投影算法为：
$$x_i = \min\!\left(\frac{a_i}{(P\mathbf{1})_i},\,1\right),\; P' = \operatorname{diag}(x)P, \qquad y_j = \min\!\left(\frac{b_j}{(P'^\top\mathbf{1})_j},\,1\right),\; P'' = P'\operatorname{diag}(y)$$
$$\text{err}_a = a - P''\mathbf{1} \ge 0, \quad \text{err}_b = b - P''^\top\mathbf{1} \ge 0, \qquad P_{\text{feas}} = P'' + \frac{\text{err}_a\,\text{err}_b^\top}{\|\text{err}_a\|_1}$$
由于 $P_{\text{feas}} \in U(a, b)$ 严格可行，由弱对偶定理必有 $J_{\text{primal}}(P_{\text{feas}}) - J_{\text{dual}}(f, g) \ge 0$，从而构成真实的熵最优传输次优性上界证书。同时根据 Feydy et al. (2019)，仅当 $1 \le p \le 2$ 时地面代价 $C(x, y) = \|x-y\|_2^p$ 保证去偏 Sinkhorn 散度 $S_\varepsilon(\mu, \nu) \ge 0$。

### 2.2 全三维秩 Copula Frenzel–Pompe KSG CMI 与循环块置换

将 $(X, Y, Z_1, Z_2, Z_3)$ 经经验秩 Copula 映射至 $(0, 1)^5$，在联合 Chebyshev（$L_\infty$）度量下取第 $k$ 近邻距离 $\varepsilon_i$，计算各边缘子空间严格更近邻数 $n_{xz}(i), n_{yz}(i), n_z(i)$：
$$\hat{I}_{\text{KSG}}(X; Y \mid Z) = \psi(k) - \frac{1}{n}\sum_{i=1}^n \Big(\psi(n_{xz}(i)+1) + \psi(n_{yz}(i)+1) - \psi(n_z(i)+1)\Big)$$
对时间序列自相关，采用块长 $b = \max(2, \lfloor n^{1/3}\rceil)$ 的**循环块置换（Circular Block-Permutation）**构造零假设分布，在保留短程自相关结构的同时检验条件独立性 $X \perp Y \mid Z$，并完全保留纯非线性增量信号。

### 2.3 逐时点无泄漏因果门控与逐时点 PIT 重建

- **标签因果门控**：时刻 $t$ 仅允许使用已披露历史集 $S_t = \{s < t : \text{label\_available\_at}[s] \le t\}$，预热期 $|S_t| < \text{warmup\_min}$ 强制输出 `NaN`。
- **逐时点 PIT 重建**：在每个评估时点 $t \le \text{as\_of}$ 重新构造 $V_t = \{r : r.\text{available\_at} \le t\}$，杜绝“全局 `as_of` 切片让历史早于延迟披露时刻的步长提前看到延迟记录”。

---

## 三、全部单元测试与反例验证结果（37 / 37 全通过）

运行命令：`python3 -m unittest -v research/test_g_math05_optimal_transport.py research/test_g_math05_v0_2_upgrades.py research/test_g_math05_v0_2_1_fixes.py`
**实测结果：37 / 37 全部通过（15 V0.1 + 16 V0.2 + 6 V0.2.1 专项反例测试，0 failures, 0 errors）**。

---

## 四、可靠文献来源

1. **Altschuler, J., Weed, J., & Rigollet, P. (2017).** *Near-linear time approximation algorithms for optimal transport via Sinkhorn iteration*. NeurIPS 2017 (Algorithm 2: Transport Polytope Rounding).
2. **Feydy, J. et al. (2019).** *Interpolating between Optimal Transport and MMD using Sinkhorn Divergences*. AISTATS 2019.
3. **Frenzel, S., & Pompe, B. (2007).** *Partial Mutual Information for Coupling Analysis of Multivariate Time Series*. Physical Review Letters, 99(20), 204101.
4. **Politis, D. N., & Romano, J. P. (1994).** *The Stationary Bootstrap / Circular Block Resampling*. JASA, 89(428).
5. **Hosking, J. R. M., & Wallis, J. R. (1987).** *Parameter and Quantile Estimation for the Generalized Pareto Distribution*. Technometrics, 29(3).
6. **Bacry, E., Mastromatteo, I., & Muzy, J.-F. (2015).** *Hawkes Processes in Finance*. Market Microstructure and Liquidity.
