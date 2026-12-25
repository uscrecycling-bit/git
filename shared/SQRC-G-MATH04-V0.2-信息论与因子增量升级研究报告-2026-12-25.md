# SQRC V3.1 第二阶段 — G-MATH04 V0.2：信息论、时序依赖与因子增量有效性评价升级研究报告

- **任务编号**：SQRC V3.1 Stage 2 — 任务四 G-MATH04 V0.2（信息论数学升级）
- **日期**：2026-12-25
- **独立分支**：`research/g-math04-v0.2-information-theory`（基于 V0.1 分支 `research/g-math04-information-theory` 提交 `0d779099` 切出；严禁合并 `main`）
- **治理常数**：`PRODUCTION_WEIGHT = 0.0`，`CALIBRATION_STATUS = "UNCALIBRATED"`，`RESEARCH_ONLY = True`
- **合规声明**：不修改 SQRC V3.0 统一框架、已封存 O02/O03/O04 或 MATH01 PR #275；不新增付费数据、不执行未经批准的历史回测、不自动交易。

---

## 1. 文献来源与理论假设

在 V0.1（Shannon 1948、Miller 1955、Kozachenko & Leonenko 1987、Kraskov et al. 2004、Frenzel & Pompe 2007、Peng et al. 2005、Brown et al. 2012、Williams & Beer 2010、Runge 2018、Benjamini & Yekutieli 2001）基础上，V0.2 针对**有限样本近邻稳定性、时间序列自相关置换失真、FWER/FDR 双重控制与时点因果（PIT）防泄漏**新增以下一手理论依据：

1. **Holm, S. (1979)**, *A simple sequentially rejective multiple test procedure*, Scandinavian Journal of Statistics, 6(2), 65–70. —— 任意相关性下严格控制家族错误率（FWER）的步降 Holm-Bonferroni 校正。
2. **Politis, D. N. & Romano, J. P. (1992, 1994)**, *A circular block-resampling procedure for stationary data* & *The stationary bootstrap*, JASA, 89(428), 1303–1313. —— 保留平稳序列短中程自相关结构的循环分块重抽样与循环移位替代检验。
3. **Politis, D. N. & White, H. (2004)**, *Automatic block-length selection for the dependent bootstrap*, Econometric Reviews, 23(1), 53–70. —— $O(N^{1/3})$ 经验块长与高持续性序列的块长自适应原则。
4. **Phipson, B. & Smyth, G. K. (2010)**, *Permutation P-values should never be zero: calculating exact P-values when permutations are randomly drawn*, Statistical Applications in Genetics and Molecular Biology, 9(1). —— 精确有限样本置换 $p$ 值 $(1 + N_{\ge})/(B+1)$ 及多重检验最小置换次数可行性下界。

---

## 2. V0.2 四大核心数学升级与推导

### 2.1 条件互信息（CMI）精细化估计：多 $k$ 稳定性、负值诊断与 PIT 时点因果门控

1. **多 $k$ 稳定性诊断（`cmi_ksg_multi_k`）**：
   KSG / Frenzel-Pompe 估计器存在经典的偏差-方差权衡（小 $k$ 低偏置高方差，大 $k$ 低方差高平滑偏置）。V0.2 一次构建 $L_\infty$ 距离矩阵并在 $k \in \{3, 5, 7, 10\}$ 网格上同步评估：
   $$\bar{I}_k = \frac{1}{|\mathcal{K}|}\sum_{k \in \mathcal{K}} \hat{I}_k, \qquad \sigma_k = \sqrt{\frac{1}{|\mathcal{K}|-1}\sum_{k \in \mathcal{K}}(\hat{I}_k - \bar{I}_k)^2}, \qquad \text{RelDisp} = \frac{\sigma_k}{\max(|\bar{I}_k|, \tau_{\text{floor}})}$$
   当 $\text{RelDisp} > 0.25$ 时触发 `k_sensitivity_warning = True`（`K_SENSITIVITY_WARNING`），提示该样本下近邻尺度不稳定。
2. **确定性微抖动结值破平与负值不隐匿**：
   保留固定种子 `seed` 下的确定性高斯微抖动（$10^{-10}\sigma$）以防止重度结值导致 $L_\infty$ 半径坍缩，同时在 `CMIResult` 中新增显式布尔诊断 `negative_cmi_flag = (cmi_raw < 0)`，始终并行报告原始带符号 `cmi_raw` 与非负截断 `cmi = max(0, cmi_raw)`，杜绝隐匿有限样本负偏置。
3. **PIT 时点因果门控（`validate_pit_alignment` / `cmi_ksg_pit`）**：
   强制每条观测满足严格时点因果不等式：
   $$t_{\text{event}}(i) \le t_{\text{available}}(i) \le t_{\text{as\_of}}(i), \qquad \forall i = 1, \dots, N$$
   支持数值时间戳与 ISO-8601 字符串，并提供三种策略：`reject`（阻断并返回 `PIT_LEAKAGE_DETECTED`）、`raise`（抛出 `PITLeakageError`）与 `filter`（剔除泄漏行并附带 `PIT_LEAKED_ROWS_FILTERED` 警告）。

### 2.2 四类典型非线性因子增量信息基准（对比 MATH01 偏秩 IC）

`run_nonlinear_regime_suite` 在同一合成框架下将 G-MATH04 CMI 与 MATH01 兼容线性偏秩 IC（SVD 残差投影）逐一对照，覆盖期权微观结构中最常见的四类非线性依赖机制：
1. **二次/凸性机制**（如极端双向 IV Skew 驱动波动率爆发）：$Y = (X^2 - 1) + 0.35 Z + \epsilon$
2. **乘性交互机制**（如方向性期权资金流 $\times$ 波动率机制）：$Y = X \cdot Z + \epsilon$
3. **阈值/尾部激活机制**（如超越行权价墙或极端净流触发）：$Y = \mathbf{1}_{|X| > 1.25} \cdot 2.5(|X| - 1.25) + 0.30 Z + \epsilon$
4. **状态符号翻转机制**（如正负 GEX 状态下同类资金流方向反转）：$Y = \operatorname{sign}(Z) \cdot X + \epsilon$

### 2.3 时间序列自相关依赖处理与双重多重检验控制

1. **循环分块 / 循环移位置换检验（`circular_block_permutation_test`）**：
   对于强自相关金融时间序列（如 AR(1) 过程 $X_t = \phi X_{t-1} + u_t$），常规 i.i.d. 随机打乱会彻底破坏序列自相关，导致零分布方差被严重低估、第一类错误（假阳性率）剧烈膨胀。V0.2 提供两种保相关置换机制：
   - **循环移位（`mode="circular_shift"`）**：在无条件情形下将 $X_t$ 循环平移随机步长 $s \in [b, N-b]$，**100% 完整保留全滞后阶自相关函数**；
   - **循环分块与局部 $Z$-块条件置换（`mode="circular_block"`）**：以块长 $b$（默认 $\lceil N^{1/3} \rceil$）划分连续块；给定控制变量 $Z$ 时，在块均值 $\bar{Z}_m$ 的 $k_{\text{perm}}$ 近邻图上执行块级 Runge 局部置换，同时保留块内自相关与 $P(X \mid Z)$ 条件分布。
2. **BY-FDR + Holm-Bonferroni 双重多重检验与置换分辨率可行性检查**：
   对候选因子家族（规模 $M$）同步计算：
   - **Benjamini-Yekutieli FDR**（任意相关性下控制错误发现率）：$q_{(i)} = \min_{j \ge i}\min\left(1, \frac{M \cdot c(M)}{j} p_{(j)}\right)$
   - **Holm-Bonferroni FWER**（任意相关性下严格控制家族错误率）：$p_{(i)}^{\text{Holm}} = \max_{j \le i}\min\left(1, (M - j + 1) p_{(j)}\right)$
   - **最小置换次数可行性下界（`check_permutation_resolution`）**：由于精确置换最小 $p$ 值为 $p_{\min} = \frac{1}{B+1}$，欲使最显著因子在水平 $\alpha$ 下具备通过可能，必须满足：
     $$B_{\min,\text{Holm}} = \left\lceil \frac{M}{\alpha} \right\rceil - 1, \qquad B_{\min,\text{BY}} = \left\lceil \frac{M \cdot c(M)}{\alpha} \right\rceil - 1$$
     不足时显式告警 `PERMUTATION_RESOLUTION_TOO_LOW_FOR_HOLM / BY_FDR`。

### 2.4 统一因子家族冗余、协同与有效性评价机制

`evaluate_factor_family_validity(candidates, baseline_z, target_y, ...)` 整合 PIT 门控、MATH01 偏秩 IC、多 $k$ CMI、交互信息 $II(X; Y; Z)$、块置换 $p$ 值、BY-FDR $q$ 值及 Holm $p$ 值，将每个候选因子严格归类为六种结构化结论之一：
- `VALID_LINEAR_INCREMENTAL`：通过 BY-FDR 显著性且线性偏秩 IC 显著；
- `VALID_NONLINEAR_INCREMENTAL`：通过 BY-FDR 显著性但线性偏秩 IC 接近零（MATH01 盲区）；
- `VALID_SYNERGISTIC`：通过 BY-FDR 显著性且交互信息 $II > \tau_{\text{syn}}$（协同占比 $> 55\%$ 或线性偏 IC 极弱），由 $Z$ 释放显著增量；
- `REDUNDANT_EXPLAINED_BY_BASELINE`：无条件 MI 显著但条件化后不显著且 $II < -0.02$；
- `NOISE_INSIGNIFICANT`：无显著增量信息；
- `INSUFFICIENT_SAMPLE_OR_HIGH_DIM` / `PIT_LEAKAGE_REJECTED`：样本不足、高维门控或 PIT 泄漏拦截。

---

## 3. 边界测试与反例验证结果（17/17 全通过）

测试文件：`research/test_g_math04_information_theory.py`，执行 `python3 -m unittest discover -s research -p 'test_g_math04*.py' -v`，**全部 17 项测试通过（11 项 V0.1 + 6 项 V0.2，0 失败）**。

### 3.1 四类非线性机制对比实测（$N = 350, B = 150$）

| 非线性机制 | MATH01 线性偏秩 IC | 无条件 MI | G-MATH04 CMI | 交互信息 $II$ | 置换 $p$ 值 | 判定结论 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **二次凸性** ($Y = X^2 - 1 + 0.35Z + \epsilon$) | `-0.0574` | `0.7359` | `0.8206` | `+0.0847` | `0.0066` | `NONLINEAR_INCREMENTAL_DETECTED` |
| **乘性交互** ($Y = X \cdot Z + \epsilon$) | `-0.0471` | `0.2058` | `0.7285` | `+0.5227` | `0.0066` | `NONLINEAR_INCREMENTAL_DETECTED` |
| **阈值尾部激活** ($\mathbf{1}_{|X|>1.25}$) | `+0.0063` | `0.3037` | `0.2932` | `-0.0105` | `0.0066` | `NONLINEAR_INCREMENTAL_DETECTED` |
| **状态符号翻转** ($\operatorname{sign}(Z) \cdot X$) | `-0.0246` | `0.8139` | `1.1615` | `+0.3476` | `0.0066` | `NONLINEAR_INCREMENTAL_DETECTED` |

### 3.2 AR(1) 伪相关反例：i.i.d. 置换 vs 循环分块/移位置换（25 次蒙特卡洛，$\phi = 0.88, N = 180, \alpha = 0.05$）

两条完全独立的持续性 AR(1) 序列（真实因果关联为 0）：
- **常规 i.i.d. 置换假阳性率（FPR）**：**48%**（12/25）—— 严重失真；
- **循环分块置换（$b=12$）**：**28%**（7/25）—— 因为 $0.88^{12} = 0.22$，短块截断长程自相关；
- **循环分块置换（$b=25$）**：**16%**（4/25）—— 长程衰减至 $0.88^{25} = 0.04$；
- **循环移位置换（`circular_shift`）**：**12%**（3/25）—— 100% 保留全阶自相关，显著压制假阳性率。

### 3.3 多 $k$ 稳定性、PIT 泄漏与 6 因子统一评价实测

- **多 $k$ 稳定性**（$N=500, k \in \{3,5,7,10\}$）：CMI 依次为 `0.9176 / 0.8803 / 0.8591 / 0.8290`，均值 `0.8715`，标准差 `0.0372`，相对离散度 `4.27%`（`k_sensitivity_warning = False`）。
- **PIT 因果拦截**：注入 `available_at > as_of` 与 `event_time > available_at` 后，`reject` 返回 `PIT_LEAKAGE_DETECTED`，`raise` 抛出 `PITLeakageError`，`filter` 精准剔除泄漏行。
- **6 因子统一评价家族**（$N=360, B=350$）：准确将 `f_lin` 判为 `VALID_LINEAR_INCREMENTAL`（偏 IC `+0.5228`）、`f_quad` 判为 `VALID_NONLINEAR_INCREMENTAL`（偏 IC `-0.0739`，BY $q=0.0189$）、`f_syn` 判为 `VALID_SYNERGISTIC`（CMI `0.2355`，$II=+0.1577$ 占 67%）、`f_red` 判为 `REDUNDANT_EXPLAINED_BY_BASELINE`（$II=-0.1132$，$q=0.7952$）、`f_noise` 判为 `NOISE_INSIGNIFICANT`、`f_leaked` 判为 `PIT_LEAKAGE_REJECTED`；高维 $\dim(Z)=6, N=60$ 准确判为 `INSUFFICIENT_SAMPLE_OR_HIGH_DIM`。

---

## 4. 适用范围与失效条件

- **适用范围**：样本量满足 $N \ge 15 \cdot 2^{\dim(Z)}$ 且 $\dim(Z) \le 4$、弱平稳或分段平稳金融序列、已通过严格 PIT 时点校验的横截面或时间序列因子增量检验。
- **失效条件与防护**：
  1. **强持续性序列块长过短**：当 AR(1) 系数 $\phi \ge 0.85$ 且 $b$ 过小（如 $\phi^b > 0.10$）时，分块置换仍存在残余假阳性；无条件检验应优先使用 `mode="circular_shift"`，条件检验需确保 $b \ge \lceil \ln(0.05)/\ln|\phi| \rceil$。
  2. **非平稳结构突变（Unit Root / 趋势漂移）**：循环移位假设弱平稳，若序列含非平稳趋势或结构突变，需先差分/去趋势或结合 G-MATH05 最优传输突变检测分段评估。
  3. **高维条件集维数灾难**：$\dim(Z) \ge 5$ 时自动触发 `HIGH_DIM_Z_WARNING` 与 `INSUFFICIENT_SAMPLE_OR_HIGH_DIM`，严禁强行解释高维点估计。
  4. **置换次数不足**：候选族规模 $M$ 增大时，若 $B < B_{\min,\text{BY}}$，自动告警 `PERMUTATION_RESOLUTION_TOO_LOW_FOR_BY_FDR`。

---

## 5. SKB 归档与 GitHub 独立分支

- **SKB 归档文件**：`shared/skb/g_math04_v0_2_information_theory.json`（`schema_version: 1`，`source_text_included: false`）
- **独立分支**：`research/g-math04-v0.2-information-theory`（未修改 `main`，未创建 PR，交 ChatGPT 独立复审）
