# SQRC-DPIM V2.0：场外大单方向分级识别（数学研究规范）

日期：2026-12-30 ET · 提案人：ChatGPT（独立研究/复核） · 待 Claude 审核

**状态：影子研究，0 票；PRODUCTION_WEIGHT = 0.0。** 本规范仅补充 #73 和已有《暗池大单看板与双轨判断》，不修改预注册、生产代码、现有看板口径、交易阈值或权重；不启动新的历史收益回测，不下单。分级是证据强弱，不是已校准的正确概率。

## 1. 目的及不能识别的边界

Alpaca SIP 提供逐笔成交和 NBBO；本规范推断的是主动方（aggressor side），不是机构净持仓，也不是买卖双方身份。代码 D 是场外报告口径，可能包含 ATS 和非 ATS（券商内部撮合）；不得声称所有 D 单均为真正暗池。中间价、协商大宗、迟报、特殊条件成交可能不存在可恢复的主动方向。报价匹配错误与真实不可识别须分别统计。没有交易所/经纪商授权方向真值，不得称分级覆盖率为准确率。

## 2. 数据及因果匹配

| 字段 | 要求 |
|---|---|
| symbol, trade_id, exchange, price, size | 原始成交标识、价格及股数；保留源精度 |
| execution_ts, report_ts, receive_ts | 分别保留实际提供的时间语义，禁止把上报/入库时间冒充成交时间；未知标为空 |
| bid, ask, quote_ts, quote_source | 同标的完整 NBBO 和原始报价时间、来源 |
| conditions, correction, cancel, session | 保存原始代码及其版本化解释 |
| match_age_ms, time_basis, data_quality | 报价匹配时间差、时间轴依据和缺陷标签 |
| previous_eligible_trade_price, previous_trade_ts | 同标的、实际成交时间顺序的此前有效普通成交；供 Tick Test 使用 |

去除经确认的重复、撤销、被更正旧记录；保留更正后的有效版本。不得用价格/时间相同直接去重。条件码准入表须依据供应商/SIP 文档逐项审核，不能把所有特殊成交简单等同于无效价格。方向不适用与价格研究不适用是不同标志。

对每笔成交 t，使用同股、时钟口径可比较、成交之前最新的有效报价（不得用未来 quote）。Q_age = execution_ts - quote_ts。影子初始最大允许差 1,000 ms，与 #73 的一秒窗口对齐，非准确率保证；等时戳需序列能证明先后，否则 unknown。缺少真实成交时间或报价时间、无法判定顺序、迟报导致时间语义不明、锁盘/交叉盘、缺价、陈旧报价，均不可进入方向候选。报价容忍度及延迟敏感度另作数据质量报告。若历史文件无 quote_ts，只能统计报价位置，不能认证方向。回补历史报价时也要遵守同一因果约束。

## 3. 报价位置（独立于方向）

令 P=成交价，B=Bid，A=Ask，V=成交股数，S=A-B>0，M=(A+B)/2，R=(P-B)/S。

用原始精度的整数价格单位/Decimal，比较 2P 与 A+B，避免浮点误差；若源精度有已知舍入误差，则预先冻结容差 epsilon 并记录，要求容差不会使 bid/mid/ask 区间重叠，不能为提高覆盖率而调大容差。下表为理想无舍入情形。

| 位置 | 条件 | 标签 |
|---|---|---|
| 卖一外 | R>1 | ABOVE_ASK |
| 卖一 | R=1 | ASK |
| 中间偏卖一 | 0.5<R<1 | NEAR_ASK |
| 中间价 | R=0.5 | MID |
| 中间偏买一 | 0<R<0.5 | NEAR_BID |
| 买一 | R=0 | BID |
| 买一外 | R<0 | BELOW_BID |
| 不可计算 | 报价缺失、A<=B、价格非法 | INVALID/NO_QUOTE |

所有位置标签与质量标志独立保存，即使报价时间未核验也能保留几何位置供 QA；但不可视为有效方向。不得以事后上涨/下跌回填单笔主动方。

## 4. 五级方向证据：Quote / Tick / Unknown

方向 side 取 +1（推断主买）、-1（推断主卖）、0（未知）；另外保存 tick_side 和参考方向 ref_side，不混用。所有 A/B/C 候选先通过第 2 节的因果、普通成交、正式研究常规时段及条件码门控。

| 等级 | 条件 | 含义/用途 |
|---|---|---|
| A | ASK 或 BID，且所有质量与普通成交门控通过 | 严格边界候选 +1/-1；高证据而非真值 |
| B | NEAR_ASK 或 NEAR_BID，门控通过 | 区间内 Lee-Ready 报价位置候选 +1/-1；仅影子参考 |
| C | MID，且门控通过、有效 Tick Test 不为零 | tick_side 可显示倾向；side 仍 0，MID 不被覆盖 |
| U | 中间价无有效 tick、特殊成交、时段不适用、时间不明、报价缺失/无效等 | Unknown；保留原因 |
| X | ABOVE_ASK/BELOW_BID | 超价差异常待核对；不硬分主买/主卖 |

如同时出现 X 和质量缺陷，保留 X 报价位置和全部原因，方向依然 0。A/B/C 的门控是影子候选规则，与 #73 已预注册口径独立；尤其不得把本规范的严格等边界规则替换 #73 既有 >=ask / <=bid 规则，也不覆盖已有 ref_* 字段。

Tick Test：按同股、可靠成交顺序取最近不同价格的此前有效普通成交 P_prev_distinct，tick_side=sign(P-P_prev_distinct)。同价向前寻找不同价（zero-tick 延续）；无此前记录、跨交易时段、特殊成交、顺序不可靠或超过预定允许回溯窗口就标未知。用正常成交序列，而非仅用被筛出的 ≥$5M 暗池大单序列。窗口需冻结与报告，缺参数时不开启 tick 影子分类。Tick 本身只是价格运动代理，不能恢复 MID 协商交易的主动方。

伪代码（规范，不是上线实现）：

```python
position = quote_position(P, B, A)  # Decimal，独立标签
side, tick_side, grade = 0, 0, "U"
if position in ("ABOVE_ASK", "BELOW_BID"):
    grade = "X"
elif direction_quality_ok and eligible_regular_trade:
    if position in ("ASK", "BID"):
        side = 1 if position == "ASK" else -1
        grade = "A"
    elif position in ("NEAR_ASK", "NEAR_BID"):
        side = 1 if position == "NEAR_ASK" else -1
        grade = "B"
    elif position == "MID":
        tick_side = tick_test(prior_eligible_sequence)
        grade = "C" if tick_side != 0 else "U"
# 保存 position、side、tick_side、grade、全部 reason_codes
# strict flow 只统计 A；B/C 单独展示，不计入 strict
```

## 5. 分辨率、资金流与未知

在固定且明确的样本（交易日、时段、金额门槛、范围）中，N 是去重/纠错后全部有效成交笔数，T=Σ(P_i V_i) 是对应金额；未知方向不从分母删除。不同样本的指标不得直接比较。

- 几何可分类率：具有有效 bid/ask 几何信息的笔数/N。
- 边界几何占比：ASK+BID 笔数/N（尚未通过时间与条件审核时不得叫严格覆盖）。
- 严格方向覆盖率：N_A/N；金额覆盖率：T_A/T。
- 区间扩展影子覆盖率：(N_A+N_B)/N；金额覆盖率同理。
- Tick 参考率：N_C/N，单独显示；不计入严格方向。
- 未知/异常率：分别报告 U、X；A+B+C+U+X=N，金额亦守恒。
- 严格买金额 B_A=Σ(PV) over grade A, side=+1；严格卖金额 S_A 同理；严格净额 F_A=B_A-S_A；严格已知占比 T_A/T 同时展示。
- 严格不平衡率 I_A=(B_A-S_A)/(B_A+S_A)，分母为零则 N/A；严禁把 I_A 解释为全样本的净主动买比例。若未知总额 R_T=T-T_A，极端归属范围为 [F_A-R_T,F_A+R_T]，仅是归属敏感性界限，不是统计置信区间或实际资金净流入。

以上所有“率”都是覆盖率/分类比例，不是准确率。必须提供真实授权标签才可计算准确率、precision、recall；没有标签则准确率 N/A。不能把事后收益当方向真值。未校准样本禁止宣称 80%/90% 命中或输出伪概率。

## 6. 暗池成本区与辅助研究

DPVWAP=Σ(P_i V_i)/ΣV_i，针对明确、有效的场外价格样本；与方向是否可判独立。分价格桶统计股数和金额，报告成交成本区；另列既有 unknown_cost 口径，避免混为同一指标。注意所有成交都有买卖双方，成交成本区不等于机构仓位或成本真值。

按 #73 区分 ≥$5M 09:30–16:30 ET 看板、正式研究常规盘门控与 ≥$1M 全时段归档。收盘后协商大宗可研究成本分布，但不计严格方向。次日成本位置、公开盘/期权共振可单独作为吸收/派发假设的验证，绝不改写历史逐笔 side。下一交易日确认仅能用于确认后可知的研究，不得回填当日实时信号。任何正式预测收益测试继续遵循已冻结 #73；未经批准不另开检验编号。

## 7. 学术算法参考与适用边界

1. Lee & Ready (1991), *Inferring Trade Direction from Intraday Data*：Quote Test + 中点 Tick Test。其经典历史报价滞后处理不可机械移植到现代 SIP；本规范按真实事件时间和报价匹配质量处理。
2. Ellis, Michaely & O'Hara (2000), *The Accuracy of Trade Classification Rules: Evidence from Nasdaq*（EMO）：Bid/Ask 边界优先，其余以 Tick Test 推断。历史 Nasdaq 实证不能移作今天场外大单的准确率。<https://www.cambridge.org/core/journals/journal-of-financial-and-quantitative-analysis/article/abs/accuracy-of-trade-classification-rulesevidence-from-nasdaq/A2CAD2206B562784527548F5283A9ECB>
3. Odders-White (2000), *On the occurrence and consequences of inaccurate trade classification*：关注分类偏误。<https://www.sciencedirect.com/science/article/pii/S1386418100000069>
4. Bulk Volume Classification (BVC, Easley/López de Prado/O'Hara)：按时间或成交量桶利用标准化价格变化估算买卖量比例，例如 V_buy=V_bucket Φ(ΔP/σ)，不是逐笔真值；σ 必须用此前可用数据估计、固定窗口，无有效 σ 不输出。只作为独立聚合对照研究，不加入 A/B/C 逐笔侧，未经批准不纳入模型。
5. 业界公开看板示例：Unusual Whales、Tradytics、Quant Data、FlowAlgo。仅参考成本区/大单可视化与公开解释，不声称掌握其专有方向算法。

## 8. 实施及验收（待 Claude 审核，未执行）

最小后续改动建议：核对 dark_side_resolve.py、live_flow_view.py、darkpool_board.py、scripts/dark_trades_store.py 的时间语义、报价保留、过滤与映射；先独立生成 dpim_* 影子列，不改变现有字段，不添加实时订阅成本。生产和私库的原始明细不进入公开库；公开仅存规范和合成夹具。任何真实数据统计留在获授权研究环境。

合成测试（B=99.90, A=100.10，有效因果报价，普通盘内成交）：
- P=100.10 -> ASK/A/+1；99.90 -> BID/A/-1。
- P=100.05 -> NEAR_ASK/B/+1；99.95 -> NEAR_BID/B/-1。
- P=100.00，前不同价 99.98 -> MID/C/side=0/tick_side=+1；反向例亦测。
- P=100.00，前成交同价，继续查找不同价；无合法前序 -> MID/U/0。
- P=100.20 或 99.80 -> X/0；不强行判方向。
- 报价锁盘、交叉、陈旧、未来、缺时间、无法定序、特殊成交、盘后 -> U 或 X，side=0。
- 重复/撤销/更正、跨股票、跨交易时段、无效价格、极窄价差、舍入边界、空样本、金额大单主导、笔数及金额守恒分别测试。
- 先逐日生成质量报告：缺 quote_ts/执行时间比例，报价年龄分位数，以上等级数/金额/原因及与旧口径的分歧；无真值则准确率 N/A。
- 实施、测试、数据覆盖和真实方向准确率均尚未验收；文档提交不代表代码上线。

## 9. 合并门控

Claude 独立审核本数学规范与 #73 的兼容性、条件码与时间语义、数据权限、影子列与现有字段隔离。后续任何代码由单独 PR 提交；完成合成测试和真实数据 QA 才能报告覆盖率；正式回测及交易权重必须遵循项目原有批准机制。当前 0 票/0.0 权重，不构成实盘交易指令。
