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

## 三、宏观与跨市场指标（Vintage PIT、固定单位、禁止填零与过期屏蔽）

- **宽基与跨市场**：`SPY`、`QQQ`、`IWM`、`DIA`、`RSP`、`GLD`、`USO`、`TLT`、`HYG`，计算 50/200 日均线、20/63 日动量与 `QQQ/IWM`、`HYG/TLT` 比值。
- **波动率**：Cboe `VIX`、`VIX3M` 与期限比 $VIX / VIX3M$；债券波动率指数 `MOVE` 在仓库缺失时显式标记 `move_status="missing"`（不伪造），宏观波动子项以 `TLT` 20 日年化波动率作显式标注代理。
- **真实发布日期与历史版本（Vintage）诚实披露**：
  - 引擎提供 `align_vintage_series(obs_date, release_date, value)`，支持按真实历史首次发布与历次修订日期对齐（$t$ 日仅可见 $\text{release\_date} \le t$ 的记录，且同一观测期取截至 $t$ 日的最新修订版）。
  - 当前仓库 `data/macro/fred_long.csv` 为 FRED 修订后快照而非 ALFRED 历史首次发布版本（vintage）。对可修订序列（`WALCL`、`TGA`、`USD_INDEX`），元数据显式标记 `vintage_verified_all=False` 与 `vintage_mode="estimated_lag_current_revised_not_true_vintage"`，**绝不宣称“统一延迟 1 天即可完全消除宏观修订前视泄漏”**。
- **固定单位定义（禁止全样本中位数推断）**：
  - `MACRO_SERIES_METADATA` 对全部宏观序列定义固定官方单位与固定换算倍率：`WALCL` 与 `TGA` 为 FRED 百万美元（`USD_millions`，固定乘 `0.001` 换算为十亿美元），`RRP` 为 FRED 十亿美元（`USD_billions`，固定乘 `1.0`）。彻底取消任何全样本 `.median()` 尺度推断，避免全样本泄漏。
- **净流动性严禁对缺失 RRP 填零**：
  - $\text{NetLiq}_t = \text{WALCL}_t - \text{TGA}_t - \text{RRP}_t$ 要求三项均为非缺失且未过期值；**任一项缺失或过期时净流动性必须输出 `NaN`**，严禁 `RRP.fillna(0.0)` 制造虚假跳变。
- **前向填充严格过期上限（防过期数据参与评分）**：
  - 所有宏观序列使用 `align_bounded_causal_series(..., max_staleness_days)` 强制限制最大有效期：日频序列（`VIX`、`VIX3M`、`DGS10`、`DGS2`、`T10Y2Y`、`HY_SPREAD`）上限 5 个日历日，`USD_INDEX`/`RRP` 上限 7 日，周频美联储 H.4.1 资产负债表（`WALCL`/`TGA`）上限 14 日。
  - 一旦超过上限，值立即置为 `NaN`（记录于 `staleness_audit`），绝不进入 `macro_risk_score`、`credit_widening` 或状态判定。
- **宏观风险诊断评分（0–100，未校准，越高代表宏观压力越大）**：由未过期的 VIX 压力（25%）、VIX 期限倒挂（20%）、收益率曲线倒挂（15%）、高收益信用利差（20%）、债券波动（10%）、13 周净流动性收缩（10%）按可用子项加权构成（可用权重 $< 0.40$ 输出 `NaN`），严禁解释为崩盘概率。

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

## 五、六类市场风险预警定义、确认延迟与严格非重叠评估

| 预警 | 核心条件 | 确认延迟（交易日） | 评估目标 |
|---|---|---:|---|
| **W1（指数涨、广度降）** | $\text{Ret}_{20}(\text{SPY}) > 2\% \land (\Delta_{20}B^{(50)} < -8\% \lor \Delta_{20}\text{ADLine} < 0)$（无 PIT 广度时降级为 $\text{RSP/SPY}_{63d}<-3\%$ 代理） | 2 | 未来 20 日最大回撤 $\le -5\%$ |
| **W2（指数创新高、参与度减少）** | $\text{SPY}_t > \max_{1\le k\le 63}\text{SPY}_{t-k} \land (\text{Div}_{63} \lor \text{RSP/SPY}_{63d}<-3\%)$ | 1 | 未来 20 日最大回撤 $\le -5\%$ |
| **W3（科技股与小盘股背离）** | $\text{QQQ}>\text{SMA}_{50} \land \text{IWM}<\text{SMA}_{50} \land (\text{Ret}_{63}(\text{QQQ})-\text{Ret}_{63}(\text{IWM}))>6\%$ | 2 | 未来 20 日最大回撤 $\le -5\%$ |
| **W4（VIX 与债券波动率异常）** | $(\text{VIX}/\text{VIX3M}>1 \lor \text{VIX}\ge 25) \land (\text{MOVE}\ge 110 \text{ 或 } \sigma_{20}(\text{TLT})\ge 18\%)$ | 1 | 未来 20 日最大回撤 $\le -5\%$ |
| **W5（市场新低持续扩大）** | 连续 3 日 $nl\%\ge 5\%$ 或 5 日均值 $>1.5\times$ 20 日均值（且 $>3\%$） | 3 | 未来 20 日最大回撤 $\le -5\%$ |
| **W6（广度由极弱转向修复）** | 过去 20 日极弱后 $B^{(20)}$ 较 10 日低点反弹 $\ge 15\%$ 且 $\text{McClellan}>0$（无成分广度时以 VIX 倒挂退潮为显式代理） | 2 | 未来 20 日最大反弹 $\ge +5\%$ |

**严格非重叠评估口径（修复前瞻窗口重叠偏差）**：
- 对全部状态前瞻收益（`_summarize_state_returns`）和预警评估（`evaluate_warning_signals`），强制要求相邻采样交易日索引间隔 $\Delta \text{pos} \ge H$（默认 $H=20$ 交易日），确保统计检验（`nw_t`, `p_value`）仅基于互不重叠的独立窗口。
- 每项预警同步输出：独立非重叠事件数 `events_non_overlap`、无条件基准命中率 `baseline_hit_rate`、命中率 `hit_rate`、相对基准增益 `lift_over_baseline`、误报率 `false_alarm_rate`、中位原始提前日数 `median_raw_lead_days`、确认延迟 `confirmation_delay_days` 以及净有效提前日数 `net_effective_lead_days = raw_lead - delay`。

---

## 六、封存段红线、次日开盘价可执行验证与宏观 Vintage 降级纪律

1. **默认研究流程严禁输出封存段结果（`allow_sealed=False`）**：
   - `run_historical_backtest`、`rolling_oos_validation` 与 `compare_m01_vs_simple_trend_baseline` 默认强制截断于 `SEAL_START`（`2025-07-01`）之前，**不生成任何触及封存段的折、不输出封存段任何统计指标**（`sealed_summary.metrics_redacted=True`）。
   - `reports/m01/m01_preregistration.json` 将所有历史已复盘区间（含 `2017-01-03..2025-06-30` 及早期 PR 曾暴露的 `2025-07-01..2026-12-21`）全部登记为 `consumed_oos_windows`，严禁任何后续 V2 参数迭代将其再次作为独立样本外验证集。
2. **下一交易日真实开盘价可执行对比（`execution_model="next_trading_day_open_to_open"`）**：
   - 第 $t-1$ 日收盘后确定的仓位 $w_{t-1}$，于第 $t$ 日真实开盘价 $O_t$ 执行成交，持有至第 $t+1$ 日开盘价 $O_{t+1}$，单日净收益为：
     $$r^{\text{net}}_t = w_{t-1}\left(\frac{O_{t+1}}{O_t} - 1\right) - c\cdot |w_{t-1} - w_{t-2}|, \quad c = 10\text{ bps}$$
   - M01 防御仓位、`SPY > SMA200` 简单趋势模型与 SPY 买入持有在完全一致的次日开盘价与交易成本口径下公平比较。
3. **真实 PIT 宏观历史版本加载与明确降级（`load_vintage_macro_tables`）**：
   - 引擎自动检索 `data/macro/vintage/<FIELD>.csv`（`obs_date,release_date,value`）；当仓库尚无真实 ALFRED/H.4.1 首次发布版本文件时，对可修订宏观序列（`WALCL`、`TGA`、`USD_INDEX`）显式标记 `vintage_degraded=True`，并默认将未获真实 vintage 验证的流动性子项移出 `macro_risk_score`（`exclude_unverified_revisable=True`），绝不以修订后快照冒充无前视宏观数据。
