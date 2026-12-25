# SQRC-OIE O04 V1.0 与 V1.1 差异与测试报告

- 日期：2026-12-25
- 分支：`research/o04-oi-institutional-behavior`（PR #272）
- 模块版本：`1.1.0-research`
- 纪律：`PRODUCTION_WEIGHT = 0.0`，`CALIBRATION_STATUS = "UNCALIBRATED"`
- 范围：只修正 ChatGPT 审核指出的七项数学缺陷。不修改已封存 OCIM V2.3.1，不改 `main`，不新增历史回测，不购买数据，不上传私有原始成交，不自行合并。

## 1. 结论

V1.1 保留 V1.0 的 OI–成交量守恒核心。在未提供 OI 日期、且未声明非交易调整时，闭式区间与 V1.0 完全一致。七项整改均已落入 `research/o04_oi_behavior.py`，并各有反例测试。

单元测试：`python3 -m unittest -v research/test_o04_oi_behavior.py`

- 合计 25 项：V1.0 原有 18 项 + V1.1 新增 7 项
- 通过 25，失败 0，跳过 0

这些测试是合成反例与小整数穷举，不是真实次日 OI 验真，也不能把未校准评分解释为准确率。

## 2. 七项整改

### 2.1 相邻交易日对齐

新增 `trading_days_between`、`classify_oi_date_alignment`，默认规则为工作日并扣除 2024–2028 年 NYSE 全日休市；可传入 `trading_calendar` 覆盖。

若给出的 `oi_date_prev` 与 `oi_date_next`（或交易日）不是相邻交易日：

- 跨过中间交易日：`OI_GAP_MULTI_DAY`，`delta_oi = None`，不把跨日 OI 差当作单日 ΔOI。原始差额只保留在 `delta_oi_observed`。
- 同日或逆序，或日期本身不是交易日：`INVALID_OI_DATE_ORDER`。
- 可行区间退回保守全区间 `[0, V]`。单腿仅在前值 OI 仍是交易日前一交易日收盘时保留定理 1 容量界，否则连定理 1 也不用。

未提供日期时保持 V1.0 调用兼容，由调用方保证对齐。适配器在 history 能给出前值日期时写入日期并执行该检查。2026-12-24 至 2026-12-28 因 12-25 休市，判定为相邻交易日。

### 2.2 行权、到期与非交易 OI 调整

日度恒等式推广为：

$$
\Delta\mathrm{OI}_t = V_{OO} - V_{CC} + N_t, \qquad N_t = -E_t - X_t + A_t
$$

$E_t \ge 0$ 为提前行权/指派，$X_t \ge 0$ 为到期摘牌，$A_t \in \mathbb{Z}$ 为公司行为或 OCC 非交易调整。$N_t = 0$ 时退化为 V1.0 的 $\Delta\mathrm{OI}_t = V_{OO} - V_{CC}$。

- 已知 $N_t$：用交易性净变化 $d = \Delta\mathrm{OI}_t - N_t$ 代入原闭式区间。
- 未观测 $N_t \in [N_{\min}, N_{\max}]$：对每个可行整数 $N$ 求多面体，再取并集的最小下界与最大上界。
- 原因码：`NON_TRADING_OI_ADJUSTMENT_APPLIED`、`NON_TRADING_OI_ADJUSTMENT_UNOBSERVED`、`EXERCISE_ASSIGNMENT_POSSIBLE`、`EXPIRATION_REMOVAL_APPLIED`。

当 $|\Delta\mathrm{OI}_t| > V_t$ 但存在可行 $N_t$ 使 $|\Delta\mathrm{OI}_t - N_t| \le V_t$ 时，不再直接判非法，也不把非交易下降全部记入 $V_{CC}$。若没有任何声明的调整且 $|\Delta\mathrm{OI}_t| > V_t$，仍按 V1.0 判 `OI_DATA_INVALID`。

单腿定理 2 改为对交易性净变化 $d$ 成立。$N_t$ 未知时，强制开仓/平仓下界取可行 $N$ 上的最小值，避免用某一个 $N$ 过度收紧。

### 2.3 多日追踪的主体假设

`track_multiday_position` 输出：

- `entity_identity_status = "HYPOTHETICAL_UNVERIFIED_SINGLE_ENTITY"`
- `same_entity_assumption_required = True`
- `institutional_identity_confirmed = False`

每日记录未观测成交量 $U_t = \max(0, V_t - \sum_i q_{t,i})$。

默认仍沿用 V1.0 数值路径，但明确标注为合成条件假设 `SYNTHETIC_EXCLUDE_UNOBSERVED_FROM_TRACKED_ENTITY_CONDITIONAL_UNVERIFIED`：假设未观测成交不属于被追踪的假想主体。该假设未经核实，不能据此确认机构身份。

`account_for_unobserved_volume=True` 时，把 $U_t$ 计入松弛，假想主体持仓包络向两侧放宽。

相邻观测日若不是相邻交易日，或该日 OI 日期存在缺口，持仓界重置为 $[0, \mathrm{OI}_t]$，状态 `GAP_RESET`，原因码 `OI_GAP_MULTI_DAY`，不静默跨接。到期日仍清零。

### 2.4 禁止参考候选 Greeks 冒充全候选包络

`adapt_v231_record` 不再在 `AllCand_*` 缺失时回退到 `Dollar_Delta_Min/Max` 或 `Fwd_Gamma` / `Fwd_Vega`，除非同时满足：

- `V23_Structure_Match_Tier` 为 `UNIQUE` 或 `DECOMPOSED_UNIQUE`
- `Reasonable_Candidate_Count == 1`

否则缺失包络保持 `None`，并标记：

- `ALL_CANDIDATE_DELTA_ENVELOPE_MISSING`
- `ALL_CANDIDATE_GAMMA_ENVELOPE_MISSING`
- `ALL_CANDIDATE_VEGA_ENVELOPE_MISSING`

多候选且只有参考 Greeks 时，方向、凸性、波动率意图都不能靠参考值收窄。

### 2.5 移仓只是可行候选

`ROLL` 现在要求：

- 同一标的
- 相同期权类型：Call→Call 或 Put→Put；Call↔Put 记 `ROLL_OPTION_TYPE_MISMATCH`
- 平仓腿可行平仓量 $> 0$，开仓腿可行开仓量 $> 0$
- 方向属于 `ROLL_OUT`、`ROLL_IN`、`ROLL_UP`、`ROLL_DOWN`、`ROLL_UP_AND_OUT`、`ROLL_DOWN_AND_OUT`、`ROLL_UP_AND_IN`、`ROLL_DOWN_AND_IN`
- 数量比例 `roll_ratio = q_open_leg / q_close_leg`，区分 `STANDARD_1_TO_1` 与 `RATIO_ROLL`

即使这些条件都满足，状态也只是 `CANDIDATE_FEASIBLE_ONLY`，并附 `SIMULTANEOUS_CLOSE_OPEN_NOT_CONFIRMED_ROLL` 与 `SAME_ENTITY_UNVERIFIED`。两个不同市场参与者可以同时平掉 A、开立 B，因此同时开平仓不能认定为真实移仓。原 `roll_pairs` 的结构名 `CALENDAR_ROLL` / `DIAGONAL_ROLL` / `VERTICAL_ROLL` 保留，以兼容 V1.0 测试。

### 2.6 报价质量门控覆盖 Delta、Gamma、Vega

`analyze_institutional_intent` 在 `QUOTE_TS_STALE_OR_MISSING` 或报价质量失败时，同时阻断：

- Delta 方向意图
- Vega 多空波动率意图
- Gamma 多空凸性意图

三者状态均为 `UNCERTAIN_QUOTE_GATED`，并保留 `QUOTE_TS_STALE_OR_MISSING`。结构类意图（对冲、移仓维护、平仓减风险）不因此被改写成方向结论。

### 2.7 反例测试

| 测试 | 对应整改 | 结果 |
| --- | --- | --- |
| test_19 周二到周四缺周三 | 1 | 通过：不产生单日 ΔOI 界 |
| test_20 实值行权/到期且 \|ΔOI\| > V | 2 | 通过：由 N_t 解释，V_CC 不被过度收紧 |
| test_21 未观测成交与主体未核实，以及缺口重置 | 3 | 通过 |
| test_22 多候选仅有参考 Greeks | 4 | 通过：不回退参考 Greeks |
| test_23 Call/Put 错配、零平仓可行、1:1 向上向外移仓 | 5 | 通过：仅候选 |
| test_24 报价过期且 Gamma、Vega 有符号 | 6 | 通过：三者均不确定 |
| test_25 非零 N_t 整数多面体穷举 | 7 | 通过 |

V1.0 的 test_01 至 test_18 全部继续通过。

## 3. 数学说明

**命题 1（相邻性）。** 单日守恒只在 OI 前值日期与后值日期相差恰好一个交易日时成立。若中间缺少交易日，观测差 $\mathrm{OI}_{d_2}-\mathrm{OI}_{d_1}$ 是多日累计，不能代入单日方程。因此该情形令单日 $\Delta\mathrm{OI}$ 为空，区间不窄于 $[0,V]$。

**命题 2（非交易调整）。** 由 $\Delta\mathrm{OI}_t = V_{OO}-V_{CC}+N_t$ 得交易性净变化 $d=\Delta\mathrm{OI}_t-N_t$。对固定 $N$，可行集与 V1.0 在参数 $d$ 下相同：

$$
V_{OO}\in[\max(0,d),\lfloor(V_t+d)/2\rfloor],\quad
V_{CC}\in[\max(0,-d),\lfloor(V_t-d)/2\rfloor]
$$

且需 $|d|\le V_t$。$N_t$ 未知时，真实可行集是各可行 $N$ 对应多面体的并集，故区间端点取各片端点的最小与最大。并集不会比任一单独可行 $N$ 更窄。

**命题 3（\|ΔOI\| > V 不必矛盾）。** 若 $N_t=\Delta\mathrm{OI}_t-d$ 且 $|d|\le V_t$，则观测到的 $|\Delta\mathrm{OI}_t|>V_t$ 可以由非交易项解释。反例：$V=100$，$\mathrm{OI}$ 从 1000 到 200，$\Delta\mathrm{OI}=-800$，$N=-700$，则 $d=-100$，交易部分是纯平仓，而不是数据非法。

**命题 4（移仓不可由同时开平确认）。** 设参与者甲平仓腿 A，参与者乙开仓腿 B，且二者不是同一主体。市场同时观察到 A 的平仓可行与 B 的开仓可行。该观测与“同一主体移仓”不可区分，故 ROLL 只能是候选假设。

**命题 5（参考候选不是全候选包络）。** 参考候选只是候选集合中的一个元素。当合理候选多于一个时，参考 Greeks 不必落在全候选包络的代表位置，也不能代替缺失的全候选区间。只有候选集合为已核验的单元素时，该唯一候选的 Greeks 才等于全候选包络。

## 4. V1.0 与 V1.1 差异

| 项目 | V1.0 | V1.1 |
| --- | --- | --- |
| 单日 ΔOI | 直接用 OI_curr − OI_prev | 日期已知时先验证相邻交易日；缺口禁止单日 ΔOI |
| 守恒式 | ΔOI = V_OO − V_CC | ΔOI = V_OO − V_CC + N_t，N_t=0 时相同 |
| \|ΔOI\| > V | 一律非法 | 仅在未声明非交易调整时非法；有 N_t 则可解释 |
| 多日主体 | 未显式声明 | 假想未核实单一主体；不确认机构身份 |
| 未观测成交 | 默认松弛为 0，未标注假设 | 记录 U_t；默认标注为有条件合成假设；可选按 U_t 放宽 |
| 多日缺口 | 可能静默衔接 | 重置为 [0, OI_t] |
| Greeks 包络 | AllCand 缺失时可回退参考 Dollar Delta；Gamma/Vega 由 Fwd_* 构造 | 多候选缺失则保持 None；仅唯一已核验候选可用单候选 Greeks |
| 移仓 | 跨期类型不同也可记对角移仓；同时开平可进入 ROLL | 校验标的、类型、开平可行性、方向与比例；仅候选 |
| 报价门控 | 主要阻断 Delta 方向 | Delta、Gamma、Vega 一并阻断 |
| 正式权重 | 0.0 | 0.0 |

## 5. 纪律确认

- `PRODUCTION_WEIGHT = 0.0`
- `CALIBRATION_STATUS = "UNCALIBRATED"`
- 未修改 OCIM V2.3.1、`research/option-combo-v2.3` 与 `main`
- 未新增历史回测，未购买数据，未上传私有原始成交
- 未自行合并 PR #272
- 未把净 ΔOI 当作单笔开平仓真实标签
- 真实次日 OI 验证仍待数据到齐后进行
