# SQRC V3.0 · M02 趋势识别引擎数学公式与算法说明

> **版本与合规边界**：`sqrc.v3.m02_trend_engine` v1.0.0，纳入 SQRC V3.0 `trend`（趋势识别）专业域。所有输出均保持 **`status="observation"`、`vote_weight=0.0`**，**不修改 SQM 正式权重（`data/simons/weights.json` 冻结为 `{"价值因子": 1.0}`），不自动合并、不自动交易**。融合评分（0–100）未经独立概率校准，**严禁表述为真实上涨概率**。

---

## 一、四大经典趋势算法的复用与数学定义（严格因果，无前视）

| 算法支柱 | 复用模块 | 核心数学公式 |
|---|---|---|
| **1. 温斯坦四阶段（Weinstein 4-Stage）** | 自研因果实现 + Mansfield 相对强度 | 30 周代理均线 $\text{SMA}_{150,t}$，20 日归一化斜率 $s_{150,t} = \frac{\text{SMA}_{150,t}}{\text{SMA}_{150,t-20}} - 1$，偏离度 $e_{150,t} = \frac{C_t}{\text{SMA}_{150,t}} - 1$；相对强度 $\text{RS}_t = \frac{C_t/\text{SPY}_t}{\text{SMA}_{150}(C/\text{SPY})_t} - 1$。第二阶段：$C_t > \text{SMA}_{150,t} \land s_{150,t} > 0.002$（按突破天数与偏离度细分为 `2A_breakout` / `2B_uptrend` / `2C_extended`）；第四阶段：$C_t < \text{SMA}_{150,t} \land s_{150,t} < -0.002$；第三阶段：第二阶段之后 $|s_{150,t}| \le 0.005 \lor C_t \le \text{SMA}_{50,t}$；第一阶段：其余横盘筑底。 |
| **2. 艾略特波浪（Elliott Wave）** | 直接复用 `quant_lab.elliott.label_series` | 基于 $k \times \text{ATR}_{14}$（$k=3.0$）的严格因果 ZigZag（仅使用 $\text{confirm} \le t$ 的已确认拐点与当前运行段），映射为 `early_impulse`（上升 1/2 浪或未破 1 浪高的 3 浪）、`mid_impulse`（确认突破 1 浪的 3 浪或 4 浪）、`late_exhaustion`（第 5 浪或提前反转 `early_rev` / `weak`）、`corrective_down`（下跌浪或 A/B/C 调整浪）。 |
| **3. 海龟交易法则（Turtle Trading）** | 直接复用 `quant_lab.turtle.n_atr`、`replay` | Wilder 平滑波动 $N_t = \frac{19 N_{t-1} + \text{TR}_t}{20}$；因果唐奇安通道（严格 `shift(1)`）：$\text{Hi}_{20,t}, \text{Lo}_{10,t}$（S1），$\text{Hi}_{55,t}, \text{Lo}_{20,t}$（S2）；波动乖离率 $\text{ExtN}_t = \frac{C_t - \text{SMA}_{50,t}}{N_t}$ 与 $2N$ 止损保护。 |
| **4. 墨菲跨市场（Murphy Intermarket）** | 股票/债券/信用/美元/商品四维共振 | $S^{\text{Murphy}}_t = 100 \cdot \frac{\sum_{j \in \text{avail}} w_j s_{j,t}}{\sum_{j \in \text{avail}} w_j} \in [-100, +100]$：权益趋势 `SPY>SMA200`（35%）、信用与长债 `HYG/TLT` 20 日动量 + `TLT` 非利率冲击（30%）、美元 63 日压力（20%，缺数时按可用权重归一不填零）、商品通胀平衡 `USO`/`TLT`（15%）。 |

---

## 二、趋势四阶段核心生命周期状态机（+ 区间震荡 / 未知）

| 阶段 | 数学定义与触发条件 | 确认天数 | 动态失效条件 |
|---|---|---:|---|
| **趋势初期** (`early_trend`) | `Weinstein=2A_breakout` 或 ($C > \text{SMA}_{50} > \text{SMA}_{150} \land C > \text{Hi}_{20}$)，叠加波浪处于 `early_impulse`/`unknown` 且墨菲无极端逆风 ($S^{\text{Murphy}} > -50$) | 2 | $C < \max(\text{SMA}_{150}, C - 2N, \text{Lo}_{20})$ |
| **趋势延续** (`trend_continuation`) | $C > \text{SMA}_{50} > \text{SMA}_{150} \land s_{150} > 0.002 \land (\text{S2\_active} \lor C > \text{Lo}_{20})$ 且衰竭证据 $< 2$ | 2 | 跌破 $\text{SMA}_{50}$ 且跌破 $\text{Lo}_{20}$，或进入衰竭/反转 |
| **趋势衰竭** (`trend_exhaustion`) | 处于上升趋势（或近 20 日曾处上升趋势），且同时命中 **$\ge 2$ 项**衰竭证据：<br>① 均线过度乖离（$\text{ExtN} \ge 3.5$ 或 $e_{150} > 25\%$）<br>② 艾略特第 5 浪或弱势/提前反转信号<br>③ 高位动量背离（近 63 日高位 96% 内但 RSI14 回落 $\ge 8$ 或 ROC20 衰减 $>4\%$）<br>④ 温斯坦第 3 阶段走平或墨菲跨市场逆风（$S^{\text{Murphy}} \le -35$） | 2 | 放量重破 55 日新高且衰竭解除；或跌破支撑转入反转 |
| **趋势反转** (`trend_reversal`) | (`stage_4_declining` $\land C < \text{SMA}_{50}$) 或 ($\text{S2\_exit} \land C < \text{SMA}_{50} \land (\text{Elliott=corrective\_down} \lor s_{150} < 0)$) | 2 | 重回 $\text{SMA}_{50}$ 与 $\text{SMA}_{150}$ 上方并触发海龟 20 日突破 |
| **区间震荡** (`range_consolidation`) | $\text{SMA}_{150}$ 有效但未满足上述四阶段条件 | 2 | 向上突破或向下破位 |
| **未知状态** (`unknown`) | 有效 K 线不足 150 日或核心 OHLC 缺失（拒绝强行分类） | 1 | 补齐历史行情 |

**四维趋势融合分（0–100，未校准诊断分）**：
$$\text{FusionScore}_t = 100 \cdot \left(0.35\,S^{\text{Weinstein}}_t + 0.30\,S^{\text{Turtle}}_t + 0.20\,S^{\text{Elliott}}_t + 0.15\,S^{\text{Murphy}}_t\right)$$
（跨市场数据缺失时按前 3 项可用权重归一化，严禁填零。）

---

## 三、独立样本增量验证协议（零复用已消费区间、零封存段输出、次日真实开盘价执行）

1. **杜绝复用 M01 已消费区间**：M01（PR #169）已消费 `SPY` 单序列 `2017-01-03..2026-12-21`。M02 独立验证**完全排除 `SPY`**，采用仓库内 **12 只独立非 SPY 跨资产与个股面板**（`QQQ, IWM, GLD, TLT, AAPL, MSFT, NVDA, TSLA, AMZN, GOOGL, META, AMD`）：
   - **固定规则对照段（`dev_reference`）**：`2016-01-04` 至 `2021-12-31`（采用预注册经典参数，无网格调参）。
   - **全新独立样本外验证段（`independent_oos`）**：`2022-01-03` 至 `2025-06-30`（M02 V1 评估后记入 `reports/m02/m02_preregistration.json`，未来 M02 V2 严禁复用）。
   - **封存段红线**：默认研究模式 `allow_sealed=False` 严格截断 `< 2025-07-01`，**不输出任何封存段指标**（`sealed_summary.metrics_redacted=True`）。
2. **次日真实开盘价可执行收益（10 bps 单边成本）**：
   $$r^{\text{net}}_{i,t} = w_{i,t-1}\left(\frac{O_{i,t+1}}{O_{i,t}} - 1\right) - c \cdot |w_{i,t-1} - w_{i,t-2}|, \quad c = 10\text{ bps}$$
   与 **简单 `Close > SMA200`**、**纯温斯坦（`Close > SMA150 & slope150 > 0`）**、**纯海龟 S2** 及 **等权买入持有** 公平对照，检验真实增量价值（Newey–West $t$、Sharpe 差值、最大回撤改善）。

*研究观察文档，不构成投资建议。*
