# SQRC-OCIM V3.0 P0 数据与代码审计

日期：2026-12-28 ET  
框架：`shared/设计/SQRC-V3.0-统一框架.md` @ `a163b6f29fcb0b5db22c04e20a8bc4280fcbe166`  
设计：PR #334 `shared/设计/SQRC-OCIM-V3.0-组合识别研发设计.md` @ `ff99705ac4c123948f379cd076b5b7e198bd5792`  
任务：Issue #335（P0 + M01–M04）  
状态：观察、0 票、`PRODUCTION_WEIGHT = 0.0`。不构成投资建议。

本报告只根据公开库代码与字段定义审计两套录制系统。原始逐笔、原始期权链不在公开库，因此**没有**用真实成交做覆盖率或准确率统计，也没有补造缺失字段。

## 1. 两套录制

| 系统 | 入口 | 作用 |
|---|---|---|
| GitHub 云端录制 | `scripts/option_side_recorder.py`、`scripts/option_trades_store.py`、`scripts/option_tickets_store.py`、`quant_lab/option_sides.py`、`quant_lab/recorder_nbbo.py` | 盘中录 ≥20 万（名单外 ≥100 万）买卖价，收盘写入私库派生 CSV |
| 本地 8765 窗口 | `quant_lab/live_tape.py`、`quant_lab/option_combo_names.py`、`quant_lab/live_flow_view.py` | REST 轮询大单，窗口内合成组合并展示 |

冻结研究文件 `research/option_combo_v2_3.py`、`research/option_combo_v2_1.py`、`research/o03_option_flow.py`、`research/o04_oi_behavior.py` 本次未改。

## 2. 原生多腿 / 复杂单标记与条件码

**实际有的**

- Alpaca OPRA 条件码 `c`。`quant_lab/option_flow.condition_sets()` 用官方说明文字匹配 `multi|stock.?option` 得到多腿集合，匹配 `cancel` 得到作废集合。
- 派生字段 `组合单` = 是/空；`条件码`；`成交方式`（FLOOR / SWEEP / CROSS / AUCTION / STOCK-TIED，由 `option_combo_names.how()` 从说明文字识别）。
- `quant_lab/recorder_nbbo.py` 写明普通多腿码 `f/g/h/i/j/l/m` 与股票挂钩码 `k/n/o/p/q/r/s`。
- 本地窗口把多腿条件显示为「跨腿 MLFT」一类标签，这是展示映射，不是交易所原生 complex order id。

**实际没有的**

- 没有经过语义核验的 `native_complex_id` / 复杂订单簿订单号。
- 没有原生组合 NBBO（complex book bid/ask）。
- 没有交易所字段写入 `option_trades` 19 列（`COLS` 无 exchange）。
- 条件码只能说明「这是多腿或股票挂钩」，不能证明几条腿属于同一张复杂单，也不能证明比例。

结论：V3 配对可以把「多腿条件 + 同标的 + 毫秒窗 + 整数比」当候选证据；**不能**把条件码当成已验证原生组合 ID。缺原生 ID 时，竞争候选必须保持 UNKNOWN。

## 3. 成交时间与 NBBO 报价时间（含 after-fallback 泄漏）

**云端**

- 成交时间：逐笔 `t`，写入 `时间`（美东毫秒）。
- 报价时间：2026-12-24 起有 `报价时间`、`报价延迟ms`（正数 = 报价晚于成交）。
- `recorder_nbbo.live_before()` 只取 `quote_ts <= trade_ts`。
- 泄漏点：`option_side_recorder.quote()` 在快照 `quote_ts > trade_ts` 且没有成交前报价时，仍可能把该快照存成「成交后」。`option_sides.direction()` 允许报价最多晚于成交 1.5 秒。这是录制层既有行为；本次**不改** GitHub Actions 与录制日程。OCIM V3 分类器对 `quote_ts > trade_ts` 一律拒绝。

**本地 8765**

- `Tape.snap()` 保存 `[bid, ask, quote_ns]`。
- 审计时 `live_tape.Tape.quote()` 在没有成交前报价时执行 `return recorded or prior or after`，注释写明「没有成交前的，就用成交后 1.5 秒内最早的」。这是前视泄漏：实时方向会用到成交之后才出现的盘口。
- 本次把 `quote()` 改为 `causal_live_tape_quote()`：只接受 `quote_ns <= trade_ns` 的 recorded / 窗口报价；只有成交后报价时返回 `None`，方向保持不明。窗口启动路径不变。

**仍缺**

- 历史日（报价时间列补上之前）大量行没有报价时间戳。V2.3.1 报告已记录 `QUOTE_TS_NA`。
- SPX / SPXW / VIX 等指数期权，免费 OPRA 快照常见 0/0，`recorder_nbbo.NO_QUOTE_ROOTS` 直接跳过。这些合约无法做因果 NBBO 方向。

## 4. 次日 OI 可得时间与字段缺口

- `scripts/option_oi_track.py`：收盘后记下的 OI 是**前一个交易日收盘**；`--report` 在随后交易日早上计算变化，说明写明「可能晚一两天」。
- `option_tickets_store.last_oi()` 只用 `OI日期 < day` 的最近值，盘中不能把当日尚未公布的收盘 OI 当前视。
- 公开库不存放私库 `option_oi/history.csv` 全量。本次未读取私库，因此**不能**报告真实 OI 覆盖率。
- 缺口：无逐笔开平仓标记；OI 是合约净变化，不能证明某一张组合是开仓。O04 开平仓区间不在本次 M01–M04 交付范围内。

## 5. 金额门槛造成的小腿丢失

- 云端 `option_flow.BIG = 200_000`：单笔 < 20 万美元的腿不进 `option_trades`。
- 名单外 `option_market` 门槛 100 万，README 写明「组合里不到 100 万的腿不在这里」。
- 本地窗口同样先按 ≥20 万取成交，再合并。
- `option_tickets_store` 在 `cn.group()` 之后才按整张 ≥100 万过滤。若小腿根本没入库，合并前已经丢腿，票面会变成 `Combo leg (others not seen)`。

V3 分类器接口要求**先配对全部传入逐笔，再按整张金额过滤**。在录制端仍丢弃 <20 万腿之前，真实磁带无法完整重建小腿。这是数据阻塞，不是分类器可以补造的。

## 6. IV / Greeks / 乘数 / 交割

- 两套录制 CSV **没有** IV、Delta、利率、股息、结算时刻。
- `option_combo_names.delta()` 用成交价反推波动率，且 `max(days, 0.3)/365`，0DTE 剩余时间被抬到约 0.3 天。V3 不用这条代理。
- OCC 标准代码默认乘数 100；调整合约乘数可能不是 100，当前 `option_flow.parse()` 只收标准 OCC。
- 无原生 Greeks 时，V3 仅在同时有成交时点 spot 与 IV 时用 Black-Scholes；否则扩大包络或 UNKNOWN。禁止用权利金加权冒充 Delta，禁止用成交后 Greeks。

## 7. 真实数据阻塞（不补造）

1. 无已验证原生 complex order id 与原生组合 NBBO。  
2. 本地 `quote()` after-fallback 已在本分支堵住；云端录制仍可能保存「成交后」快照，V3 分类时拒绝，但历史已存行需按报价时间重审。  
3. 报价时间戳在旧日缺失；指数期权常无有效 NBBO。  
4. 录制按单笔金额丢小腿，组合重建不完整。  
5. 无私库授权时无法审计真实 IV、逐笔交易所、次日 OI 到达分布。  
6. 无授权真实主动方向标签，准确率必须报 N/A。覆盖率 ≠ 准确率。

在上述阻塞解除并另获批准前，只允许合成测试与数据质量确认，不启动方向调参或新的历史回测。

## 8. 本分支代码对应

- 独立包：`quant_lab/ocim_v3/`（M01 配对、M02 模板、M03 净报价与因果门、M04 Delta 包络、版本化 sidecar）。
- 因果报价：`quant_lab/ocim_v3/quotes.py`，并由 `live_tape.Tape.quote()` 调用。
- 合成反例：`tests/test_ocim_v3.py`、`tests/test_live_tape_causal_quote.py`。
