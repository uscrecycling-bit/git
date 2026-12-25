# SQRC V3.1 第二阶段 G-MATH03 V0.2.1：期权组合压力测试与极端风险数学整改研究报告

- **任务编号**：SQRC V3.1 第二阶段任务三（G-MATH03 V0.2.1）
- **整改依据**：
  1. 第二阶段核心任务：建立完整的**期权组合压力测试数学模型**（精确 BSM 全量重定价 vs 二阶泰勒误差、IV 曲面冲击、风格化保证金压力与流动性买卖价差滑点压力）；
  2. 响应 Issue #283 ChatGPT 对 V0.2 的静态复审评论 `8069974001` 全部 **7 项 P0 整改要求**。
- **分支信息**：`research/g-math03-v0.2.1-extreme-risk`（从 V0.2 分支 `research/g-math03-v0.2-extreme-risk` 提交 `84e7efce` 切出；`main`、V0.1、V0.2 均未修改，未建 PR / 未合并）
- **报告日期**：2026-12-25
- **研究纪律**：`PRODUCTION_WEIGHT = 0.0`、`CALIBRATION_STATUS = "UNCALIBRATED"`、`RESEARCH_ONLY = True`；不修改 V3.0 框架，不触碰已封存 O02/O03/O04，不新增付费数据，不执行未经批准的历史回测，不自动交易。

---

## 一、ChatGPT V0.2 复审（评论 `8069974001`）7 项 P0 整改对照表

| 编号 | ChatGPT P0 复审要求 | V0.2.1 数学与代码落地 | 验证测试 |
|---|---|---|---|
| **P0-1** | `estimate_cross_asset_contagion` 与自助法必须拒绝未收敛 IRLS（或回退至精确 KKT 求解器），绝不在 QR 未收敛时标 `OK` | IRLS 未收敛时默认自动回退至 KKT 验证的精确求解器 `quantile_regression_exact`；禁用回退或仍未收敛时强制返回 `status="QR_NOT_CONVERGED"` 与 `delta_covar=None`；自助法中未收敛抽样直接剔除并计入 `BOOT_QR_NOT_CONVERGED` | `test_p0_1_p0_2_p0_6_unconverged_qr_refusal_and_bootstrap_diagnostics` |
| **P0-2** | 自助法经验 CoVaR 尾部事件门槛须与主门槛对齐（`>= 15` 而非 `5`），并输出 `effective_bootstrap_rate` 与失败原因明细 | `_stat_ecovar` 与 `_stat_mes` 统一校验 `n_tail >= min_tail_events`；新增 `BootstrapCIResult` 输出 `effective_bootstrap_rate` 与 `bootstrap_failure_reasons` 字典 | `test_p0_1_p0_2_p0_6_unconverged_qr_refusal_and_bootstrap_diagnostics` |
| **P0-3** | `empirical_tail_dependence` 显式标注 Wilson 区间仅限 i.i.d. 二项近似，并新增循环块自助法时间序列依赖稳健区间 | 显式标注 `wilson_ci_assumption = "IID_BINOMIAL_ONLY_UNDERESTIMATES_TIME_SERIES_DEPENDENCE"`，同步计算 `lambda_l_block_ci_low/high` 与 `lambda_u_block_ci_low/high` | `test_fix2_and_p0_3_empirical_tail_missing_wilson_and_block_bootstrap` |
| **P0-4** | 废除 `quantile_regression_exact` 黄金分割搜索（分段线性凸函数非严格凸），改用精确 KKT 认证的分段线性/单纯形顶点求解器，校验 $0 \in \partial L$ | 实现 Barrodale–Roberts (1974) 精确 2D 顶点枢轴算法 + `verify_qr_kkt` 充要子梯度检验（输出 `kkt_verified` 与 `kkt_residual`） | `test_fix3_and_p0_4_exact_kkt_qr_simplex_and_irls_crosscheck` |
| **P0-5** | 升级 PIT 校验：时间戳单调排序、重复/修订策略、双资产独立 `available_at_x` / `available_at_y`（均需 `<= as_of`）与显式窗口口径 | 新增 `validate_pit_inputs` 与 `select_pit_indices_validated`：拒绝乱序时间戳，支持 `duplicate_policy = "reject" | "keep_latest_available"`，双资产独立 `available_at_x/y`，输出 `window_definition` | `test_p0_5_upgraded_pit_ordering_duplicates_and_dual_asset_available_at` |
| **P0-6** | 明确标注 15 个尾部事件为探索性下限 `EXPLORATORY_MIN_TAIL_EVENTS`，不宣称 95% 条件分位可靠 | 定义 `EXPLORATORY_MIN_TAIL_EVENTS = 15` 与 `tail_threshold_label = "EXPLORATORY_MIN_TAIL_EVENTS_NOT_PROOF_OF_95PCT_RELIABILITY"` | `test_p0_1_p0_2_p0_6_unconverged_qr_refusal_and_bootstrap_diagnostics` |
| **P0-7** | 期权组合压力测试模型覆盖精确 BSM 重定价、IV 曲面冲击、风格化保证金压力与流动性/买卖价差滑点压力 | 新增配套模块 `research/g_math03_option_stress.py`，完整覆盖四项机制与 EVT/Copula 情景网格 | `TestOptionPortfolioStressTesting`（全部 3 组专项测试） |

---

## 二、核心数学推导与文献来源

### 2.1 精确 1D 分位数回归的 Barrodale–Roberts 顶点算法与 KKT 充要证书（P0-4）
- **文献**：Barrodale & Roberts (1974), *Solution of an overdetermined system of equations in the $\ell_1$ norm*, CACM 17(6)；Koenker & Bassett (1978), *Regression Quantiles*, Econometrica 46(1).
- **KKT 充要条件**：记残差 $r_i = y_i - a - b x_i$，零残差活跃集 $Z = \{i : |r_i| \le \epsilon\}$。对非活跃点 $i \notin Z$，子梯度唯一为 $g_i = \tau \cdot \mathbf{1}_{r_i > 0} + (\tau - 1) \cdot \mathbf{1}_{r_i < 0}$。$(a^*, b^*)$ 为全局最优解**当且仅当**存在 $s_i \in [\tau - 1, \tau]$ ($i \in Z$) 满足：
  $$\sum_{i \in Z} s_i = c_0 = -\sum_{i \notin Z} g_i, \quad \sum_{i \in Z} s_i x_i = c_1 = -\sum_{i \notin Z} g_i x_i$$
  固定 $\sum_{i \in Z} s_i = c_0$ 后，通过将 $x_i$ ($i \in Z$) 排序并按贪心边界分配预算 $c_0 - |Z|(\tau - 1)$，可在 $O(|Z|\log|Z|)$ 时间内精确计算 $\sum s_i x_i$ 的闭区间 $[c_{1,\min}, c_{1,\max}]$，从而给出无误差的全局最优性证书（实测 `kkt_residual = 0.0`，2 次枢轴即收敛）。

### 2.2 期权组合精确 BSM 全量重定价 vs 二阶泰勒近似误差（Stage 2）
- **文献**：Black & Scholes (1973)；Merton (1973)；Haug (2007), *The Complete Guide to Option Pricing Formulas*；Jorion (2007), *Value at Risk*（Delta-Gamma vs Full Valuation）.
- 对任意多腿期权/股票组合 $\Pi = \sum_\ell q_\ell m_\ell V_\ell(S, \sigma_\ell, T_\ell)$，在联合极端冲击 $(\Delta S, \Delta\sigma_\ell, \Delta t)$ 下：
  1. **精确全量重定价损益**：
     $$\Delta \Pi_{\text{exact}} = \sum_\ell q_\ell m_\ell \left[ V_{\text{BSM}}(S + \Delta S, K_\ell, T_\ell - \Delta t, \sigma_\ell + \Delta\sigma_\ell) - V_{\text{BSM}}(S, K_\ell, T_\ell, \sigma_\ell) \right]$$
  2. **一阶 Delta 线性代理与二阶泰勒展开（Delta-Gamma-Vega-Vanna-Theta）**：
     $$\Delta \Pi_{\text{Taylor2}} = \sum_\ell q_\ell m_\ell \left( \Delta_\ell \Delta S + \frac{1}{2}\Gamma_\ell (\Delta S)^2 + \mathcal{V}_\ell \Delta\sigma_\ell + \text{Vanna}_\ell \Delta S \Delta\sigma_\ell + \Theta_\ell \Delta t \right)$$
     其中解析高阶 Greeks 满足 $\text{Vanna} = -e^{-qT}\phi(d_1)\frac{d_2}{\sigma}$、$\text{Volga} = \mathcal{V}\frac{d_1 d_2}{\sigma}$。模块显式输出 `taylor_vs_exact_error = taylor_2nd_order_pnl - exact_pnl` 与相对误差，量化极端崩盘下高阶截断项导致的泰勒失真。
  3. **IV 曲面冲击**：单腿波动率变化 $\Delta\sigma_\ell = \Delta\sigma_{\text{parallel}} + \Delta\sigma_{\text{skew}} \cdot \frac{\max(S - K_\ell, 0)}{0.10 S}$（并对短期限 $T < 30/365$ 乘以期限放大因子）。
  4. **风格化 Reg-T 保证金压力**（显式标注 `STYLIZED_REG_T_MARGIN_NOT_BROKER_EXACT`）：
     - 空头 Put：$|q| m \cdot \left[V_{\text{put}} + \max(0.20 S - \max(S - K, 0),\; 0.10 K)\right]$（可选现金担保上限 $K$）；
     - 追保缺口：$\text{Shortfall} = \max(0,\; M_{\text{stressed}} - (E_0 + \Delta\Pi_{\text{exact}}))$。
  5. **流动性与买卖价差滑点压力**：极端行情下将常态半价差按 `spread_widening_multiplier` 放大（上限 50%），计算强平/对冲平仓成本 `liquidity_exit_cost` 与扣滑点后净损益 `net_pnl_after_liquidity`。

---

## 三、全量测试与核心反例实测结果

在 `/tmp/gmath03_work` 执行 `PYTHONPATH=/tmp/gmath03_work python3 -m unittest -v research/test_g_math03_extreme_risk.py`：**23/23 全部通过（0 失败、0 错误，耗时 3.456s）**。

### 3.1 Wheel 卖 Put 组合极端压力反例实测（卖 10 张 TSLA $225 Put，现货 $250，30 DTE，IV=50%，初始权益 $60,000）

| 指标 | 小幅冲击（$-0.5\%, +0.5\text{v}, \Delta t=0$） | 极端崩盘（$-25\%, +25\text{v}$ 平行 $+5\text{v}$ 偏斜，价差 $4\times$） | 数学结论 |
|---|---:|---:|---|
| 一阶 Delta 线性代理 PnL | — | **-$12,660.46** | **严重低估真实亏损近 3.0 倍**，证伪线性股票收益代理 |
| **精确 BSM 全量重定价 PnL** | -$363.20 | **-$37,850.20** | 真实期权非线性（Gamma/Vega/Vanna）崩盘亏损 |
| 二阶泰勒近似 PnL | -$362.89 | -$41,158.04 | 小冲击误差 **0.085%**；极端冲击误差 **-$3,307.84（8.74%）** |
| 流动性买卖价差平仓成本 | — | **$3,376.98** | 扣滑点净损益恶化至 **-$41,227.18** |
| 风格化 Reg-T 保证金 | $29,362.02 | **$79,712.22**（+171%） | 触发追保缺口 **$57,562.42**（扣滑点 **$60,939.40**），`liquidation_breach=True` |

### 3.2 精确 KKT 分位数回归与 P0 整改实测
- **精确 KKT 单纯形（$\tau=0.95, N=500$）**：`method="exact_kkt_simplex"`，`kkt_verified=True`，**`kkt_residual=0.0`**，仅 **2 次枢轴**精确收敛（`slope=1.421313, pinball_loss=0.00294532`）。
- **未收敛 IRLS 拒标 OK**：强制 `irls_max_iter=1, fallback_to_exact_qr=False` 返回 `status="QR_NOT_CONVERGED", delta_covar=None`；开启回退自动切换至 `exact_kkt_simplex` 并通过 KKT 认证。
- **双资产 PIT 对齐**：资产 y 在索引 310 延迟 30 期至 `available_at_y=340` 发布的 $-50\%$ 崩盘，在 $t \le 339$ 期间对 MES / $\Delta\text{CoVaR}$ 比特级零泄漏，$t=340$ 生效。

---

## 四、适用范围与失效条件

- **适用范围**：欧式美股指数/高流动性个股期权多腿组合（SPY/QQQ/IWM/TSLA 等）的离线极端情景压力测试与尾部相依诊断（研究权重 0.0）。
- **失效条件**：
  1. **美式提前行权与除息风险**：BSM 为欧式闭式定价，对深度实值美式 Put（高利率）或大额除息日前的美式 Call 存在提前行权溢价偏差；
  2. **券商实盘保证金差异**：风格化 Reg-T 公式不可替代特定券商的 Portfolio Margin、集中度附加保证金或盘中临时提保；
  3. **极端流动性枯竭断档**：买一价归零或熔断停牌时，百分比价差模型仍可能低估真实强平滑点；
  4. **小样本探索性门槛**：`EXPLORATORY_MIN_TAIL_EVENTS = 15` 仅用于防止极小样本数值崩溃，不构成 95% 条件分位统计可靠性证明。

---

## 五、SKB 归档与分支交付

- **SKB 归档**：`shared/skb/g_math03_v0_2_1_extreme_risk.json`（`schema_version: 1`，`source_text_included: false`）。
- **交付文件（共 5 个）**：
  1. `research/g_math03_extreme_risk.py`
  2. `research/g_math03_option_stress.py`
  3. `research/test_g_math03_extreme_risk.py`
  4. `shared/SQRC-G-MATH03-V0.2.1-期权组合压力测试与极端风险研究报告-2026-12-25.md`
  5. `shared/skb/g_math03_v0_2_1_extreme_risk.json`
- **复审状态**：23 项单元测试已在本机通过，待 ChatGPT 独立复现与复审；保持 `PRODUCTION_WEIGHT = 0.0`，不接入正式风控。
