# SQRC V3.1 第二阶段 — G-MATH02 V0.2：期权数学升级研究报告

- **任务编号**：SQRC V3.1 Stage 2 / G-MATH02 V0.2（期权数学升级）
- **负责人**：Grok Bot（独立数学研究、代码升级、基准与反例验证）
- **复核方**：ChatGPT（逐条回应 Issue #283 静态复审 comment `8069930478`）
- **研究日期**：2026-12-25（America/New_York）
- **基线分支**：`research/g-math02-options-math@749997e3cf6b210cac44bd55ed70b89dc58c3da2`
- **新独立分支**：`research/g-math02-v0.2-options-math`
- **治理纪律**：
  - `RESEARCH_MODE = True`、`PRODUCTION_WEIGHT = 0.0`、`CALIBRATION_STATUS = "UNCALIBRATED"`
  - 不修改 `main`、SQRC V3.0 统一框架及已封存模块 O02 / O03 / O04；不新增付费数据；不执行未经批准的历史回测；不自动交易；不直接建 PR 合并。

---

## 一、Issue #283（comment `8069930478`）静态复审整改对照表

| # | ChatGPT 复审意见（P0 / P1） | V0.2 数学与代码整改实现 | 测试验证 |
| :--- | :--- | :--- | :--- |
| 1 | 未知做市商净仓在独立 $N_i \in [-\text{OI}_i, +\text{OI}_i]$ 约束下，VEX/Charm 严格边界应为 $\pm\sum_i |c_i|\,\text{OI}_i$，5 情景不是完整包络 | 新增 `StrictExposureBound`，精确计算 GEX/VEX/Charm 严格箱式上下界并输出至 `gex_strict_bounds / vex_strict_bounds / charm_strict_bounds`；显式标注 5 情景仅为示意（`illustrative_scenarios_note`） | 反例测试：跨现价 Call（480 ITM + 520 OTM）VEX 严格界为 $\pm\$8,939,362.80$，为 5 情景最大值的 **14.4 倍**；Charm 为 **3.9 倍** |
| 2 | 已知净仓需校验 $|N_i| \le \text{OI}_i$、来源、PIT `available_at <= as_of`，实测 `expiry_scope`，拒绝非法枚举及非有限参数 | `KNOWN_DEALER_NET` 强制校验 $|N_i| \le \text{OI}_i$、非空 `position_source` 与 ISO-8601 时区时间戳 `available_at <= as_of`；`_validate_expiry_scope_consistency` 实测 DTE 与到期标签；全参数 `_require_finite` 与枚举白名单校验 | 单测覆盖越界净仓、前视时间戳、`0DTE_ONLY` 混入 5DTE、非法枚举、`NaN/Inf`、非正合约乘数 |
| 3 | IV 求解校验目标有限、无套利上下界可达、收敛残差与状态，禁止迭代耗尽静默返回 | 新增 `IVSolveResult(iv, converged, residual, iterations, status)` 与 `solve_implied_volatility_bsm`，严格校验开区间 $(L, U)$ 与容差收敛，耗尽 `max_iter` 时返回 `status="UNCONVERGED", iv=None` | 覆盖 `CONVERGED`、`OUT_OF_ARBITRAGE_BOUNDS`、`UNCONVERGED`（`max_iter=1`）、`INVALID_INPUT` |
| 4 | 零波动 ITM `theta/rho` 不应全置 0；ATM 奇异 Greek 标缺失而非 0 并阻断敞口 | 严格实值（$\sigma\to 0$ 或 $T\to 0$）保留精确解析极限 $\Theta = q S e^{-qT} - r K e^{-rT}$、$\rho = K T e^{-rT}$、$\text{Charm}=q e^{-qT}$（看跌对应反号）；平值奇异点设 `singular_greek=True` 且高阶 Greek 为 `None`，敞口引擎返回 `status="BLOCKED_SINGULAR_GREEK"` | 单测验证 ITM Call/Put 零波动解析极限，以及 ATM 奇异合约触发 `BLOCKED_SINGULAR_GREEK` |
| 5 | SABR 检查正有限输出及极端翼部适用范围；HIR 明确同窗口流动性、阈值未校准、未知不等于可吸收 | `sabr_implied_vol` 强制校验正有限输出；新增 `sabr_butterfly_density_check` 检出极端翼部负密度；HIR 强制声明 `liquidity_window`、标注 `UNCALIBRATED`，缺失流动性时返回 `UNKNOWN_DEPTH` | 极端 SABR（$T=5,\nu=1.8,\beta=0.3$）检出 $\min g = -0.815 < 0$；缺失流动性返回 `OK_UNKNOWN_DEPTH` |
| 6 | 美式股票期权与欧式模型适用性、0DTE 时钟与合约乘数验证 | 新增 `compute_time_to_expiry_years` 区分 `TRADING_HOURS_252` 与 `CALENDAR_DAYS_365`（同剩 60 分钟相差 **5.35 倍** $T$）；`exercise_style="AMERICAN"` 触发美式提前行权/股息告警；校验 `contract_multiplier > 0` | 覆盖 0DTE 时钟对比、TSLA 美式合约告警与乘数校验 |
| 7 | Heston / SVI 独立数值基准与压力测试 | 新增 `heston_dual_quadrature_benchmark`（64 点 $[0,400]$ vs 128 点 $[0,800]$）与独立全截断对偶蒙特卡洛 `heston_antithetic_mc_benchmark`（Lord et al. 2010），覆盖 10 年长期限与 25 倍 Feller 违背压力测试 | 1y 误差 $4.14\times 10^{-12}$、10y $3.62\times 10^{-12}$、25 倍 Feller 违背 $7.95\times 10^{-9}$、MC $z=0.817$ |
| 8 | Stage 2 新增：波动率曲面 × 机构资金流联合研究信号 | 实现严格因果 `compute_vol_surface_flow_joint_signal`（25D RR/BF/期限结构斜率变化 × 机构资金流不平衡与未知方向不确定性折扣），权重 0.0、未校准 | 覆盖多头共振、背离、低可观测度（90% 未知方向）与 PIT 前视拦截 |

---

## 二、核心数学推导（V0.2 升级部分）

### 2.1 未知做市商净头寸下的严格箱式上下界定理

设标的期权链包含 $M$ 份合约，每份合约的公开未平仓量为 $\text{OI}_i \ge 0$。若交易所不披露对手盘归属，仅知独立合约级箱式约束 $N_i \in [-\text{OI}_i, +\text{OI}_i]$。对于任一线性美元敞口泛函 $F(N) = \sum_{i=1}^M c_i N_i$（其中 $c_i \in \{c_i^{\text{GEX}}, c_i^{\text{VEX}}, c_i^{\text{Charm}}\}$），其严格数学极值由 $\ell_1$ 对偶范数精确给出：
$$\sup_{N \in \prod_i [-\text{OI}_i, +\text{OI}_i]} F(N) = \sum_{i=1}^M |c_i|\,\text{OI}_i, \qquad \inf_{N \in \prod_i [-\text{OI}_i, +\text{OI}_i]} F(N) = -\sum_{i=1}^M |c_i|\,\text{OI}_i$$
极值在 $N_i^* = \pm \operatorname{sign}(c_i)\,\text{OI}_i$ 处达到。由于 $\Gamma_i \ge 0$ 恒非负，全多/全空情景恰好触及 GEX 极值；但 **Vanna 与 Charm 在平值两侧变号**，跨现价合约组合在统一方向情景下发生内部正负抵消，导致 5 个启发式情景严重低估真实最坏敞口（实测反例低估达 **14.4 倍**）。

### 2.2 零波动 / 零期限极限与平值奇异点

在 $\sigma \to 0^+$ 或 $T \to 0^+$ 极限下，记 $S_q = S e^{-qT}$、$K_r = K e^{-rT}$：
1. **严格实值（$S_q > K_r$ 看涨 / $S_q < K_r$ 看跌）**：$d_1, d_2 \to \pm\infty$ 且 $\phi(d_1)$ 指数衰减为 0，所有含 $\phi(d_1)$ 的项（$\Gamma, \mathcal{V}, \text{Vanna}, \text{Volga}, \text{Speed}, \text{Zomma}$）精确为 0；但折现内在价值 $V_{\text{Call}} = S_q - K_r$ 仍对 $T, r$ 光滑可微，故精确解析极限为：
   $$\Delta_C = e^{-qT}, \quad \rho_C = K T e^{-rT}, \quad \Theta_C = -\frac{\partial V_C}{\partial T} = q S e^{-qT} - r K e^{-rT}, \quad \text{Charm}_C = -\frac{\partial \Delta_C}{\partial T} = q e^{-qT}$$
   （严格实值看跌期权对应取反号）。
2. **平值奇异点（$|S_q - K_r| \le 10^{-8}\max(S_q, K_r)$）**：$\Delta$ 呈 Heaviside 阶跃，$\Gamma \to \delta(S_q - K_r)$（Dirac 分布），高阶希腊字母发散。V0.2 强制标记 `singular_greek = True`、返回 `None`，并阻断敞口聚合（`BLOCKED_SINGULAR_GREEK`），杜绝以 `0.0` 掩盖奇异风险。

### 2.3 0DTE 交易时钟与 Heston 全截断对偶蒙特卡洛基准

- **0DTE 时钟差异**：剩余 60 分钟时，美股交易时段时钟 $T_{\text{trade}} = 60 / (390 \times 252) = 6.105 \times 10^{-4}$，而日历时钟 $T_{\text{cal}} = 60 / (1440 \times 365) = 1.142 \times 10^{-4}$，两者相差 **5.35 倍**（对应平值 $\Gamma \propto T^{-1/2}$ 相差 **2.31 倍**）。V0.2 强制在报告中显式记录 `expiry_clock_mode`。
- **独立 Heston 蒙特卡洛验证（Lord, Koekkoek & Van Dijk, 2010 Full-Truncation Scheme）**：
  $$\ln S_{t+\Delta t} = \ln S_t + \left(r - q - \frac{1}{2}v_t^+\right)\Delta t + \sqrt{v_t^+\Delta t}\, W_1$$
  $$v_{t+\Delta t} = v_t + \kappa(\theta - v_t^+)\Delta t + \xi\sqrt{v_t^+\Delta t}\, W_2, \qquad v_t^+ = \max(v_t, 0)$$
  配合对偶变量 $(W_1, W_2)$ 与 $(-W_1, -W_2)$ 降低方差，从完全独立的概率路径视角交叉验证半解析 Lewis 积分。

### 2.4 波动率曲面 × 机构资金流联合研究信号（严格因果）

在满足 PIT 约束 `surface_available_at <= as_of` 且 `flow_available_at <= as_of` 的前提下：
- 曲面方向得分：$S_{\text{surf}} = \tanh(\Delta\text{RR}_{25} / \sigma_{\text{RR}}) \in (-1, 1)$
- 尾部与近端压力惩罚：$\eta_{\text{stress}} = \left[1 + \max(0, \Delta\text{BF}_{25}/\sigma_{\text{BF}}) + \max(0, \Delta\text{TS}/\sigma_{\text{TS}})\right]^{-1} \in (0, 1]$
- 资金流观测不平衡与未知方向不确定性折扣（设主动买 $B$、主动卖 $S$、未知方向 $U$，总量 $T = B+S+U$）：
  $$I_{\text{flow}} = \frac{B - S}{T}, \qquad \lambda_{\text{obs}} = \frac{B + S}{T} \in [0, 1], \qquad I_{\text{flow}} \in \left[\frac{B - S - U}{T},\, \frac{B - S + U}{T}\right]$$
- 联合得分：当 $S_{\text{surf}} \cdot I_{\text{flow}} > 0$（方向共振）时，输出 $J = \lambda_{\text{obs}}\,\eta_{\text{stress}}\,\operatorname{sign}(S_{\text{surf}})\sqrt{|S_{\text{surf}} I_{\text{flow}}|}$；若方向背离则置 0 并标记 `REGIME_DIVERGENCE`；若 $\lambda_{\text{obs}} < 0.25$ 则标记 `REGIME_LOW_OBSERVABILITY`。

---

## 三、完整测试与数值基准结果

执行 `python3 -m unittest discover -s research -p 'test_g_math02_options_math.py' -v`：**22 / 22 全部通过（0 失败，耗时 0.050s）**。

| 基准 / 反例测试项 | 实测结果 | 结论 |
| :--- | :--- | :--- |
| Heston 双精度求积（$T=1\text{y}$，64pt $[0,400]$ vs 128pt $[0,800]$） | `coarse=8.8026609629`，`diff=4.14e-12` | 机器级收敛 |
| Heston 长期限 Little-Heston-Trap 压测（$T=10\text{y}$） | `coarse=36.6100938381`，`diff=3.62e-12` | 无分支割线跳变 |
| Heston 25 倍 Feller 违背压测（$\kappa=0.5,\theta=0.04,\xi=1.0$） | `coarse=2.5116583028` vs `fine=2.5116583107`，`diff=7.95e-09` | 将积分上限扩至 400 后稳定收敛 |
| Heston 全截断对偶 MC 交叉验证（12,000 路径） | 解析 `6.221477` vs MC `6.257780 ± 0.044411`（$z=0.817$） | 独立路径法验证一致（$<1\sigma$） |
| 极端 SABR 翼部负密度检测（$T=5,\beta=0.3,\nu=1.8,\rho=-0.85$） | `is_arbitrage_free=False`，$\min g = -0.8150$（$k=-1.25$） | 成功拦截 Hagan 负密度失效域 |
| 混合符号 VEX/Charm 严格箱式界反例（SPY 480/520 Call） | VEX 严格界 $\pm\$8.94\text{M}$ vs 5 情景最大 $\$0.62\text{M}$（**14.4x**）；Charm $\pm\$3.19\text{M}$ vs $\$0.82\text{M}$（**3.9x**） | 证实严格箱式界不可用 5 情景替代 |
| IV 求解器边界与未收敛拦截 | 越界返回 `OUT_OF_ARBITRAGE_BOUNDS`；`max_iter=1` 返回 `UNCONVERGED, iv=None` | 彻底消除静默猜测 |
| ATM 奇异点阻断 + 未知深度状态 | ATM $T\to 0$ 返回 `BLOCKED_SINGULAR_GREEK`；无流动性返回 `OK_UNKNOWN_DEPTH` | 拒绝以 0 替代奇异、拒绝误判可吸收 |

---

## 四、适用范围与失效条件

- **欧式 vs 美式边界**：BSM/Heston 严格适用于欧式无提前行权期权（如 SPX）；对美式个股期权（TSLA/AAPL 等），深度实值看跌与除息日前看涨存在提前行权溢价，引擎已显式输出 `american_applicability_warning`，后续若研究美式定价需引入二叉树/PDE 自由边界法。
- **SABR 失效域**：Hagan (2002) 渐近展开在长到期、高 $\nu$、深虚值处可能产生负风险中性密度，必须联合 `sabr_butterfly_density_check` 校验。
- **联合信号失效域**：财报/宏观事件日 IV Crush 期间 RR/BF 变动包含事件方差衰减；多腿机构组合若未拆解易误判方向；未知方向占比超过 75% 时信号自动降级为 `REGIME_LOW_OBSERVABILITY`。全部阈值与权重均为 `UNCALIBRATED` / `0.0`。

---

## 五、文献增量来源、SKB 归档与分支信息

- **新增引用**：Lord, R., Koekkoek, R. & Van Dijk, D. (2010), *A Comparison of Biased Simulation Schemes for Stochastic Volatility Models*, Quantitative Finance 10(2), 177–194（Full-Truncation Heston 蒙特卡洛基准）；连同 V0.1 全部 10 篇一手文献归档于 `shared/skb/g_math02_v0_2_options_math.json`（`schema_version: 1`，`source_text_included: false`）。
- **独立分支**：`research/g-math02-v0.2-options-math`
- **对比与建 PR 链接**：https://github.com/uscrecycling-bit/git/compare/main...research/g-math02-v0.2-options-math
