# SQRC V3.0 · M01 市场环境识别引擎（G02）数学公式与算法说明

> **版本与边界**：`sqrc.v3.m01_market_regime` v1.0.0。所有输出均为研究观察层结果（`status=observation`, `vote_weight=0`），**不另建综合评分引擎，不修改 SQM 正式权重（`data/simons/weights.json` 冻结为 `{"价值因子": 1.0}`），不自动交易**。未经独立概率校准，任何广度分、趋势强度或宏观风险分**均不得表述为真实概率**。

---

## 一、复用既有实现（零重复造轮）

| 能力 | 复用模块 | 说明 |
|---|---|---|
| 历史时点成分股（防幸存者偏差） | `quant_lab/sp500_members.py` (`parse_snapshots`, `splice_sources`) | 严格按 $d_{\text{snap}} \le t$ 向前对齐，绝不回填当前成分 |
| McClellan Oscillator | `quant_lab/reversal.py` (`mcclellan_breadth`) | 比率调整涨跌家数差 + 19/39 EMA，覆盖率门槛过滤 |
| 63 日广度背离 | `quant_lab/breadth_divergence.py` | 指数 63 日极值与历史可比极值的广度对照 |
| 行业轮动 | `quant_lab/sector_rotation.py` (`SECTORS`, `mom`, `latest`) | GICS 11 行业 ETF 的 3/6/12 月复合动量 + 10 月均线过滤 |
| 基础市场状态 | `quant_lab/regime.py` (`label`) | SPY 200 日趋势 + VIX 档位 + VIX/VIX3M 期限结构 |
| SQM 大盘闸门对照 | `quant_lab/unified_model/gate.py` (`panic_subsiding`, `vol_factor`, `market_gate`) | 只读对照参考，不反向改动 SQM |
| 统计检验与封存协议 | `quant_lab/mre/timeseries.py` (`newey_west_t`), `quant_lab/research_protocol.py` (`SEAL_START`) | 统一 NW-t 与封存段（$\ge$ `2025-07-01`）防泄漏边界 |
| G01 墨菲跨市场 | `resolve_murphy_intermarket` 动态挂载钩子 | G01 合入后自动委托调用；合入前仅保留最小只读跨市场回退 |

---

## 二、市场广度数学定义（PIT 无幸存者偏差）

令 $M_t \subseteq U$ 为交易日 $t$ 时点可获得的标普 500 成分集合（仅使用 $d_{\text{snap}} \le t$ 的最新成分快照），$V_t \subseteq M_t$ 为当日价格有效集合，覆盖率：

$$C_t = \frac{|V_t|}{|M_t|}$$

当 $C_t < C_{\min}$（默认 $C_{\min}=0.80$）时，广度指标置为缺失（`NaN`），绝不填零。

1. **均线上方比例（20 / 50 / 200 日）**：
   $$B^{(w)}_t = \frac{1}{|V^{(w)}_t|} \sum_{i \in V^{(w)}_t} \mathbb{I}\!\left(P_{i,t} > \frac{1}{w}\sum_{k=0}^{w-1} P_{i,t-k}\right), \quad w \in \{20, 50, 200\}$$

2. **因果 52 周新高 / 新低（252 交易日，严格对比前 251 日避免同日循环）**：
   $$NH_t = \sum_{i \in V^{(252)}_t} \mathbb{I}\!\left(H_{i,t} > \max_{1 \le k \le 251} H_{i,t-k}\right), \quad NL_t = \sum_{i \in V^{(252)}_t} \mathbb{I}\!\left(L_{i,t} < \min_{1 \le k \le 251} L_{i,t-k}\right)$$
   $$nh\%_t = \frac{NH_t}{|V^{(252)}_t|}, \quad nl\%_t = \frac{NL_t}{|V^{(252)}_t|}, \quad \text{NH-NL Spread}_t = nh\%_t - nl\%_t$$

3. **涨跌家数比与腾落线（A/D Ratio & A/D Line）**：
   $$A_t = \sum_{i \in V_t} \mathbb{I}(\Delta P_{i,t} > 0), \quad D_t = \sum_{i \in V_t} \mathbb{I}(\Delta P_{i,t} < 0)$$
   $$\text{ADRatio}_t = \frac{A_t}{\max(D_t, 1)}, \quad \text{ADLine}_t = \sum_{\tau \le t, C_\tau \ge C_{\min}} (A_\tau - D_\tau)$$

4. **比率调整 McClellan Oscillator（复用 `quant_lab.reversal.mcclellan_breadth`）**：
   $$R_t = \frac{A_t - D_t}{A_t + D_t}, \quad \text{McClellan}_t = \text{EMA}_{19}(R_t) - \text{EMA}_{39}(R_t)$$

5. **等权 vs 市值加权相对表现**：
   $$\text{RSPRatio}_t = \frac{\text{RSP}_t}{\text{SPY}_t}, \quad \text{Rel}_{k,t} = \frac{\text{RSPRatio}_t}{\text{RSPRatio}_{t-k}} - 1, \quad k \in \{20, 63\}$$

6. **市场广度诊断评分（0–100，未校准）**：
   $$\text{BreadthScore}_t = 100 \cdot \frac{\sum_j w_j \tilde{x}_{j,t}}{\sum_{j \text{ available}} w_j}$$
   权重分配：$B^{(200)}_t$（35%）、$B^{(50)}_t$（25%）、$B^{(20)}_t$（15%）、截断归一化 $\text{NH-NL Spread}_t \in [-0.15, 0.15]$（15%）、截断归一化 $\text{McClellan}_t \in [-0.10, 0.10]$（10%）；可用权重 $< 0.50$ 时输出缺失。

---

## 三、宏观与跨市场指标（因果发布滞后 + 诚实缺数）

- **宽基与跨市场**：`SPY`、`QQQ`、`IWM`、`DIA`、`RSP`、`GLD`、`USO`、`TLT`、`HYG`，计算 50/200 日均线、20/63 日动量与 `QQQ/IWM`、`HYG/TLT` 比值。
- **波动率**：Cboe `VIX`、`VIX3M` 与期限比 $VIX / VIX3M$；债券波动率指数 `MOVE` 在仓库缺失时显式标记 `move_status="missing"`（不伪造），宏观波动子项以 `TLT` 20 日年化波动率作显式标注代理。
- **利率、美元、信用与流动性（PIT 发布滞后）**：`DGS10`、`DGS2`、`T10Y2Y`、`DTWEXBGS`、`BAMLH0A0HYM2` 均按次日可用对齐；美联储净流动性 $\text{NetLiq}_t = \text{WALCL}_t - \text{TGA}_t - \text{RRP}_t$ 按周三数据、周四发布（+1 日滞后）对齐，避免前视修订。
- **宏观风险诊断评分（0–100，未校准，越高代表宏观压力越大）**：由 VIX 压力（25%）、VIX 期限倒挂（20%）、收益率曲线倒挂（15%）、高收益信用利差（20%）、债券波动（10%）、13 周净流动性收缩（10%）按可用子项加权构成，严禁解释为崩盘概率。

---

## 四、六种候选市场状态（+ 未知状态，不强制分类）

| 状态 | 数学定义 | 确认天数 | 失效条件 |
|---|---|---:|---|
| **强势牛市** (`strong_bull`) | $\text{SPY}>\text{SMA}_{50}>\text{SMA}_{200} \land \Delta_{20}\text{SMA}_{200}>0 \land B^{(200)}\ge 0.60 \land \text{VIX}<20 \land \text{VIX}/\text{VIX3M}<0.98 \land \text{TopWarn}=0$ | 3 | 收盘跌破 $\text{SMA}_{50}$ 或 $B^{(200)}<0.50$ 或 $\text{VIX}\ge 25$ |
| **弱势牛市** (`weak_bull`) | $\text{SPY}>\text{SMA}_{200} \land \neg\text{strong\_bull} \land \neg\text{top\_risk}$ | 3 | 连续 3 日跌破 $\text{SMA}_{200}$ 或广度扩张升级为强势牛市 |
| **顶部风险** (`top_risk`) | $\text{SPY}>\text{SMA}_{200} \land \text{SPY}\ge 0.95\max_{63}\text{SPY} \land (W_1 \lor W_2 \lor (W_3\land W_4) \lor (W_5\land B^{(50)}<0.50))$ | 2 | $B^{(50)}\ge 0.60 \land nl\%<0.03$ 且背离预警全部解除 |
| **熊市** (`bear`) | $\text{SPY}<\text{SMA}_{200} \land \text{SPY}<\text{SMA}_{50} \land (B^{(200)}<0.40 \lor \text{VIX}\ge 25 \lor \text{HY}>\text{MA}_{60}(\text{HY}))$ | 3 | 收复 $\text{SMA}_{50}$ 且广度修复，或触发底部构筑 / 复苏确认 |
| **底部构筑** (`bottom_building`) | $\text{SPY}<\text{SMA}_{200} \land (\min_{20}B^{(200)}\le 0.25 \lor \max_{20}\text{VIX}\ge 28) \land (W_6 \lor \text{PanicSubsiding})$ | 2 | 跌破 20 日低点且 52 周新低重新扩大 |
| **复苏确认** (`recovery_confirmed`) | 过去 60 日内曾处 `bear`/`bottom_building`，且 $\text{SPY}>\text{SMA}_{50} \land B^{(50)}\ge 0.55 \land \text{VIX}/\text{VIX3M}<1.0 \land (\text{McClellan}>0 \lor \Delta_{20}\text{ADLine}>0)$ | 3 | 再次跌破 $\text{SMA}_{50}$ 且 $B^{(50)}<0.40$ |
| **未知状态** (`unknown`) | 核心行情/广度覆盖不足或状态切换未满确认交易日 | 1 | 数据覆盖达标并连续满足候选状态确认天数 |

---

## 五、六类市场风险预警定义与评估口径

- **W1（指数涨、广度降）**：$\text{Ret}_{20}(\text{SPY}) > 2\%$ 且 $\Delta_{20}B^{(50)} < -8\%$（或 $\Delta_{20}\text{ADLine} < 0$；无 PIT 成分广度时降级为 $\text{RSP/SPY}_{63d} < -3\%$ 代理并显式注明）。
- **W2（指数创新高、参与度减少）**：$\text{SPY}_t > \max_{1\le k\le 63}\text{SPY}_{t-k}$ 且 63 日广度背离（或 $\text{RSP/SPY}_{63d} < -3\%$）。
- **W3（科技股与小盘股背离）**：$\text{QQQ}>\text{SMA}_{50} \land \text{IWM}<\text{SMA}_{50} \land (\text{Ret}_{63}(\text{QQQ})-\text{Ret}_{63}(\text{IWM}))>6\%$。
- **W4（VIX 与债券波动率异常）**：$(\text{VIX}/\text{VIX3M}>1 \lor \text{VIX}\ge 25) \land (\text{MOVE}\ge 110 \text{ 或 } \sigma_{20}(\text{TLT})\ge 18\%)$。
- **W5（市场新低持续扩大）**：连续 3 日 $nl\%\ge 5\%$ 或 5 日均值大于 20 日均值的 1.5 倍（且高于 3%）。
- **W6（广度由极弱转向修复）**：过去 20 日 $B^{(200)}\le 25\%$（或 $B^{(50)}\le 15\%$）后，$B^{(20)}$ 较 10 日低点反弹 $\ge 15\%$ 且 $\text{McClellan}>0$（无成分广度时以 VIX 倒挂结束退潮作为显式标注代理）。

每项预警均按 10 日去重冷却期独立统计：20 日前瞻收益均值、Newey–West $t$、命中率（W1–W5 为未来 20 日最大回撤 $\le -5\%$，W6 为未来 20 日最大反弹 $\ge +5\%$）、误报率（$1 - \text{HitRate}$）与中位提前交易日数。

---

## 六、回测与滚动样本外验证纪律

- 固定上述全部规则阈值，**禁止根据 2008 / 2020 / 2022 已知危机结果反向调参后冒充样本外预测**。
- 滚动 OOS 验证采用递增因果前缀 $[0, t)$ 与 63 交易日步进测试块 $[t, t+63)$，并将研究段（$< \text{2025-07-01}$）与 `SEAL_START` 封存段（$\ge \text{2025-07-01}$）严格分离报告。
