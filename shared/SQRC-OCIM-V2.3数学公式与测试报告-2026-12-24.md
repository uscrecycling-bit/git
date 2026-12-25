# SQRC-OCIM V2.3 数学公式说明与独立验证测试报告（2026-12-24）

- **模块归属**：SQRC V3.0 → SQRC-OIE → O02 / O03
- **版本与分支**：`V2.3`（基于 `research/option-combo-v2.1` 增量升级，未修改 V2.1 基线代码与 `main`）
- **治理红线**：`RESEARCH_MODE = True`，`PRODUCTION_WEIGHT = 0.0`，`CALIBRATION_STATUS = "UNCALIBRATED_NO_GROUND_TRUTH"`
- **数据合规**：仅使用 2026-12-24 内部工程基准集（1,579 张组合/单腿订单）做聚合统计与数学验证，**不公开任何私库原始逐笔数据**，**不使用单日数据训练参数**，**不宣称真实概率或预测优势**。

---

## 一、核心数学公式规范

### 1. 任务一：复杂组合代数分解与跨到期情景估值

#### 1.1 单到期切片到期损益函数与斜率/拐点代数
对同一到期日切片的 $m$ 条期权腿 ${(r_i, K_i, s_i)}_{i=1}^m$（$r_i in {	ext{C}, 	ext{P}}$，$s_i = |q_i| > 0$）及任一候选带符号合约数量向量 $mathbf{q} = (q_1,dots,q_m) in mathbb{Z}^m$，其到期损益函数为：

$$P_{mathbf{q}}(S_T) = sum_{i=1}^{m} q_i cdot max!ig(eta_i (S_T - K_i),, 0ig), qquad eta_i = egin{cases} +1 & r_i = 	ext{C} \ -1 & r_i = 	ext{P} end{cases}$$

将去重升序行权价记为 $0 = K_{(0)} < K_{(1)} < dots < K_{(u)} < K_{(u+1)} = +infty$，在每个开区间 $I_j = (K_{(j)}, K_{(j+1)})$ 上，损益曲线的精确一阶斜率向量为：

$$m_j = P'_{mathbf{q}}(S_T)Big|_{S_T in I_j} = sum_{i:, r_i=	ext{C},, K_i le K_{(j)}} q_i ;-; sum_{i:, r_i=	ext{P},, K_i ge K_{(j+1)}} q_i$$

在每个行权价节点 $K_{(j)}$ 处的二阶冲激（凸性拐点权重，由 Put-Call Parity 决定，与 C/P 无关）为：

$$kappa_j = m_j - m_{j-1} = sum_{i:, K_i = K_{(j)}} q_i$$

#### 1.2 基础结构线性分解与恒等验证
算法将 $mathbf{q}$ 逐层分解为基础金融结构向量之和 $mathbf{q} = sum_{b=1}^{B} mathbf{q}^{(b)}$（依次提取：同执行价合成期货 / 跨式 $	o$ 3 执行价对称蝶式 / 破翼蝶式 $	o$ 4 执行价鹰式 $	o$ 垂直价差 $	o$ 宽跨式 / 风险逆转 $	o$ 精确残余裸腿），从而满足严格代数恒等：

$$max_{S_T in mathcal{G}} left| P_{mathbf{q}}(S_T) - sum_{b=1}^{B} P_{mathbf{q}^{(b)}}(S_T) ight| < 10^{-8}$$

对无带符号成交方向的 OPRA 逐笔，按经济可解释假设生成多个合理候选向量（经全局反号等价类 $mathbf{q} sim -mathbf{q}$ 去重，如合成期货对冲 vs 跨式波动率对冲、蝶式 vs 阶梯），**保留全部合理候选，不强制唯一分类**。

#### 1.3 跨到期组合分期限估值与近月到期 $T_1$ 情景分析
对含多个到期日 $T_1 < T_2 < dots < T_E$ 的跨到期组合：
1. 按到期切片独立输出分期限 Greeks（$Delta_e, Gamma_e, mathcal{V}_e, Theta_e$）并标注跨期结构链接（跨期合成对冲 / Jelly Roll / 跨期日历与对角 / 多期限蝶式）。
2. 在近月到期时刻 $T_1$，构造 $3 	imes 3$ 现货-波动率联合情景网格 $(Delta S/S in {-5%, 0%, +5%}) 	imes (Deltasigma in {-5	ext{pt}, 0, +5	ext{pt}})$：近月腿按内生到期损益结算，远月腿以剩余期限 $T_e' = max(0, T_e - T_1)$ 及对应 BSM/CRR 模型与期限利率 $r(T_e')$ 重估，输出组合情景损益矩阵与极值区间。

---

### 2. 任务二：未经校准的贝叶斯对数几率概率方向模型

#### 2.1 六通道联合证据对数几率
以无信息对称研究先验 $ell_0 = 0$（即 $p_0 = sigma(0) = 0.50$，**并非经验基准先验**）为起点，将 6 个正交证据通道的对数似然比（LLR）叠加：

$$ell_{	ext{obs}} = ell_0 + sum_{k in mathcal{O}} Deltaell_k, qquad p_{	ext{point}} = sigma(ell_{	ext{obs}}) = rac{1}{1 + e^{-ell_{	ext{obs}}}}$$

| 通道 $k$ | 变量 | 观测时 LLR 贡献 $Deltaell_k$ | 缺失时认识不确定性半宽 $delta_k$ |
| :--- | :--- | :--- | :--- |
| 1. 净成交价位置 | $AT = rac{P_{	ext{net}} - B_{	ext{net}}}{A_{	ext{net}} - B_{	ext{net}}}$ | $ATin[0,1]$ 时 $2.20	anh(3.5(AT-0.50))cdotalpha_q$（平滑单调，彻底消除 0.40/0.60 阶跃断崖）；盘口外对数阻尼衰减 | $+1.60$（缺失 `net_price_at`） |
| 2. 报价时间戳与质量 | `QUOTE_TS_NA` / 宽点差 / 盘口外 | 衰减因子 $alpha_q in [0.45, 1.0]$，同时附加质量不确定性 $delta_q$ | $+0.65$（`QUOTE_TS_NA` 固定记为缺失） |
| 3. 成交条件码 | OPRA 条件码 / 场内交叉 / 集合竞价 | 常规电子单 $+0.25	anh(ell_{	ext{obs}})$；场内交叉/竞价/延迟不增益且加宽 $delta_{	ext{cond}}in[0.35,0.40]$ | $+0.35$ |
| 4. 组合结构与方向性 | 唯一结构 vs 多候选 vs 残缺/未识别 | 唯一完整结构无额外加宽；多候选加宽 $+0.45$ | $+0.75$（结构朝向未定义） |
| 5. 拆单聚类特征 | 100ms 同合约同比例簇均值 $overline{AT}_{	ext{cl}}$ | $0.55cdotmin!ig(1,rac{n-1}{3}ig)	anh!ig(3.0(overline{AT}_{	ext{cl}}-0.50)ig)$ | $+0.15$（无拆单簇佐证） |
| 6. 局部 IV 变化 | 30 分钟内同合约 $Delta	ext{IV}$ 与参考 Vega 符号 | $0.70	anh!ig(	ext{sign}(mathcal{V}^{(+)})cdotDelta	ext{IV}/0.02ig)$ | $+0.55$（无前期可解 IV 参照） |

#### 2.2 严格数学原则：缺失数据不得视为中性
对任何缺失通道 $k in mathcal{M}$，**绝不**令其表现为紧致在 $0.50$ 的“中性证据”，而是将认识不确定性半宽严格累加至不精确概率（Imprecise Probability）对数几率区间：

$$Delta_{	ext{epistemic}} = sum_{k in mathcal{M}} delta_k + delta_{	ext{quality}} + delta_{	ext{struct}}$$

$$P_{	ext{low}} = sigma(ell_{	ext{obs}} - Delta_{	ext{epistemic}}), qquad P_{	ext{high}} = sigma(ell_{	ext{obs}} + Delta_{	ext{epistemic}}), qquad W = P_{	ext{high}} - P_{	ext{low}}$$

- **单调扩宽性**：任意证据通道缺失都将严格增大 $Delta_{	ext{epistemic}}$，使 $[P_{	ext{low}}, P_{	ext{high}}]$ 严格变宽。
- **零证据极限**：当全部观测证据缺失时，$[P_{	ext{low}}, P_{	ext{high}}] approx [0.02, 0.98]$（$W > 0.95$），诚实表达完全无知，而非伪造中性。
- **校准声明**：因 12/24 缺少真实主动方向及次日 OI 标签，输出严格限定为 `UNCALIBRATED_NO_GROUND_TRUTH` 研究评分与区间。

---

### 3. 任务三：概率风险敞口与动态 Greeks 模型

设组合正向（买方 $+1$）参考 Greeks 为 $(Delta^{(+)}, Gamma^{(+)}, mathcal{V}^{(+)}, Theta^{(+)})$，其中 $Delta^{(+)}$ 已按合约张数与乘数 100 折算为标的股数等价物，反向（卖方 $-1$）为相反数。定义正向与反向 Delta 美元敞口：

$$Delta_{$}^{(+)} = Delta^{(+)} cdot S, qquad Delta_{$}^{(-)} = -Delta_{$}^{(+)}$$

在研究评分 $p in [P_{	ext{low}}, P_{	ext{high}}]$ 下，建立**概率加权 Delta 美元敞口**及方向不确定性度量：

$$mathbb{E}_p[Delta_{$}] = p,Delta_{$}^{(+)} + (1-p),Delta_{$}^{(-)} = (2p - 1),Delta_{$}^{(+)}$$

$$Delta_{$,min} = min_{q in {P_{	ext{low}}, P_{	ext{high}}}} (2q-1)Delta_{$}^{(+)}, qquad Delta_{$,max} = max_{q in {P_{	ext{low}}, P_{	ext{high}}}} (2q-1)Delta_{$}^{(+)}$$

$$H_2(p) = -plog_2 p - (1-p)log_2(1-p) in [0, 1]	ext{ bits}, qquad 	ext{Std}_p(Delta_{$}) = 2sqrt{p(1-p)},ig|Delta_{$}^{(+)}ig|$$

对多候选结构 $c in mathcal{C}$，进一步输出联合结构与方向不确定性的风险包络上下界：

$$Delta_{$,min}^{	ext{env}} = min_{c in mathcal{C}} Delta_{$,min}^{(c)}, qquad Delta_{$,max}^{	ext{env}} = max_{c in mathcal{C}} Delta_{$,max}^{(c)}$$

**动态 Greeks 压力网格**：基于各腿已求解基准 IV $sigma_i$、期限利率 $r(T')$ 与 BSM/CRR 模型，在三维网格 $Delta S/S in {-5%,-2%,0%,+2%,+5%} 	imes Deltasigma in {-5	ext{pt}, 0, +5	ext{pt}} 	imes T' in {T_{	ext{now}}, 0.5T_{	ext{now}}, min(T_{	ext{now}}, 1	ext{h})}$ 上重算组合 Greeks，并输出 Vanna 代理（$Delta(sigma+5	ext{pt})-Delta(sigma-5	ext{pt})$ 折算每 100% 波动率）与 Charm 代理（$Delta(0.5T)-Delta(T)$）。

---

## 二、自动化数学单元测试结果

| 测试套件 | 测试文件 | 用例数 | 通过率 | 运行耗时 | 验证范围 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| V2.1 基线回归 | `research/test_option_combo_v2_1.py` | 14 | **14 / 14 (100%)** | 0.005s | 铁蝶/铁鹰曲率、残缺 Box、0DTE 半日市、AM/PM、美式/欧式、`QUOTE_TS_NA` 封顶 |
| V2.3 新增数学测试 | `research/test_option_combo_v2_3.py` | 16 | **16 / 16 (100%)** | 0.166s | 复杂组合代数分解恒等($<10^{-8}$)、跨期情景、151 多候选补齐与失败码、贝叶斯平滑单调性、缺失数据严格拉宽区间、概率敞口上下界与对称性、多候选包络、0DTE 临近到期 Gamma 钉住风险、美式早行权与极端波动率冲击 |

---

## 三、12/24 全部 1,579 张订单基准集独立验证摘要

### 3.1 四项独立指标严格拆分（绝不混同）

| 指标类别 | 精确数值 | 覆盖 / 命中张数 | 口径说明 |
| :--- | :---: | :---: | :--- |
| **1. 结构覆盖率** | **89.49%** | 1,413 / 1,579 | 唯一结构 763 (48.32%) + 多候选 610 (38.63%) + V2.3 新分解复杂组合 40 (2.53%)；真正未识别降至 166 (10.51%，含 102 孤腿 + 64 残缺 `POTENTIAL_BOX`) |
| **2. 主动性推断率** | **59.47%** | 939 / 1,579 | 具备非退化净成交价 $AT$ 观测证据的订单占比（缺失 $AT$ 为 640 张 / 40.53%） |
| **3. 方向分类率（研究态）** | **28.50%**（严格区间 **11.21%**） | 450 / 1,579（严格区间 177） | 严格区间分离（$P_{	ext{low}}>0.50$ 或 $P_{	ext{high}}<0.50$）177 张（78 买 / 99 卖）；点评分倾向（区间跨 0.50 但 $pge0.60$ 或 $le0.40$）273 张（136 买 / 137 卖）；其余 1,129 张 (71.50%) 为 `AMBIGUOUS_OR_UNOBSERVED` |
| **4. 真实准确率** | **N/A（0% 已验证）** | 0 / 1,579 | **12/24 无真实主动方向标签与次日 OI 验证数据，严禁宣称任何真实准确率或预测优势** |

### 3.2 任务一验证：40 张未识别复杂组合 + 151 张多候选条件 Greeks
- **40 张未识别 3–6 腿复杂组合**：**40 / 40（100%）**完成代数分解（19 张单到期 + 21 张跨到期），全部通过损益恒等验证（$max |P_{	ext{orig}} - P_{	ext{recon}}| = mathbf{0.0} < 10^{-8}$）；全部保留 2–4 个合理候选（2 候选 10 张、3 候选 20 张、4 候选 10 张），0 张强制唯一分类；37 / 40 成功计算条件 Greeks，20 / 21 跨到期完成近月到期 $T_1$ 情景估值（剩余 3 张均因深度实值腿价格低于理论下界/最低 IV 括号，已记录精确失败码）。
- **151 张 V2.1 缺失多候选条件 Greeks**：
  - **61 / 151 成功补齐**（`Multi-Term Volatility (3-Leg)` 30 张、`Multi-Term Volatility (Synthetic-Hedged)` 27 张、`Ratio Box / Financing Combo` 4 张），多候选条件 Greeks 覆盖率从 V2.1 的 **459 / 610 (75.25%)** 提升至 **520 / 610 (85.25%)**。
  - **90 / 151 数学不可反解 IV（100% 记录结构化失败原因，0 静默空白）**：
    - `PRICE_BELOW_LOWER_BOUND_OR_INTRINSIC`：77 张（深度实值腿成交价低于无套利下界/内在价值，源于现货快照微滞后或盘口价差）
    - `IV_ABOVE_MAX_BRACKET_500PCT`：5 张（0DTE 极短期限报价超出 $sigma=500%$ 上限）
    - `IV_BELOW_MIN_BRACKET_0.01PCT`：5 张（报价低于 $sigma=0.01%$ 模型下限）
    - `IV_BELOW_MIN_BRACKET_0.01PCT+PRICE_BELOW_LOWER_BOUND_OR_INTRINSIC`：3 张

### 3.3 任务二验证：缺失通道数与概率区间宽度实证单调性
| 缺失证据通道数 | 订单张数 | 平均区间宽度 $W = P_{	ext{high}} - P_{	ext{low}}$ | 最小宽度 | 最大宽度 |
| :---: | :---: | :---: | :---: | :---: |
| 1 项缺失 | 35 | **0.3014** | 0.0729 | 0.6025 |
| 2 项缺失 | 398 | **0.4088** | 0.0789 | 0.6780 |
| 3 项缺失 | 783 | **0.7030** | 0.2439 | 0.9217 |
| 4 项缺失 | 243 | **0.9382** | 0.8997 | 0.9540 |
| 5 项缺失 | 120 | **0.9565** | 0.9517 | 0.9658 |

全样本中位区间宽度 **0.6840**（均值 **0.6754**），严格证实“缺失数据拉宽不确定性而非伪造中性”。

### 3.4 任务三验证：概率加权风险敞口与动态 Greeks 压力样本
- **概率风险敞口覆盖**：1,256 / 1,579 张（79.54%）完成正反向 Greeks 与概率加权 Delta 美元敞口计算（含 557 张多候选联合包络）；其余 323 张全部记录结构化失败原因码。
- **全样本聚合敞口量级（研究指标，非真实持仓净头寸）**：
  - 总正向绝对美元 Delta $sum |Delta_{$}^{(+)}|$：**$42.16B**（$42,159,552,338.11）
  - 概率加权期望美元 Delta $sum mathbb{E}_p[Delta_{$}]$：**-$626.17M**（-$626,166,281.60）
  - 聚合风险上下界 $[sum Delta_{$,min}, sum Delta_{$,max}]$：**[-$36.23B, +$35.24B]**（总不确定性跨度 **$71.47B**，中位方向熵 **0.9982 bits**）——直观揭示在缺少报价时间戳与大量中间价/场内单的条件下，方向不确定性占主导。
- **代表性结构动态 Greeks 压力摘要（Spot $pm 5%$ × Vol $pm 5	ext{pt}$ × Time 至临近到期 1h）**：

| 代表结构 | 标的 | 定价模型 | 基准 Gamma | 临近到期 Gamma | 最大 $|Delta_{$}|$ | 最大 $|Gamma|$ | Vanna 代理 | Charm 代理 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Iron Condor | IBIT | AMERICAN_CRR | 39,586.89 | -138,170.34 (3.49x 翻号) | $18.75M | 1,709,162.15 | -93,854.15 | +1,890.18 |
| Vertical Call Spread | AAPL | AMERICAN_CRR | -3,025.95 | -224.81 | $52.21M | 33,327.31 | +34,291.96 | -2,290.51 |
| Multi-Term Vol (Syn-Hedged) | SPX | EUROPEAN_BSM | 1.37 | -0.02 | $47.70M | 3.79 | -1,921.71 | +268.71 |
| Iron Butterfly | SPX | EUROPEAN_BSM | -0.09 | 0.00 | $31.17M | 98.92 | -44.43 | +31.65 |
| Call Butterfly | SPX | EUROPEAN_BSM | 0.11 | 0.00 | $7.77M | 146.16 | -18.52 | -1.20 |
| Calendar Spread | AAPL | AMERICAN_CRR | 1,273.80 | 0.00 | $2.43M | 1,494.13 | -38,307.37 | +2,522.52 |
