# SQRC-OIE O03 期权资金流数学研究：V1.0 与 V1.1 差异与测试报告

- **日期**：2026-12-25
- **分支**：`research/o03-option-flow-math`（基于 `main` 提交 `0a1ce1c`，不新建 PR，不合并）
- **模块版本**：`SQRC-OIE-O03` `1.0.0-research` → `1.1.0-research`
- **治理红线**：`PRODUCTION_WEIGHT = 0.0`，`CALIBRATION_STATUS = "UNCALIBRATED"`，已封存 O02 V2.3.1（`9a783fa`）与 O04 V1.1（`0a1ce1c`）**零改动**，无付费数据，无历史回测，无私有原始成交上传。

---

## 一、V1.0 → V1.1 八项核心数学整改总览

| 编号 | 整改项 | V1.0 缺陷 | V1.1 修复方案 | 对应反例/集成测试 |
| :--- | :--- | :--- | :--- | :--- |
| **1** | **未校准评分加权 Delta 与物理可行敞口、真实资金流严格分离** | 将 O02 的 `AllCand_Dollar_Delta_Min/Max`（评分加权区间）与 `AllCand_Expected_Dollar_Delta_Min/Max`（点评分期望）混入物理包络并用于收窄真实资金流区间；`SCORE_LEAN_*` 未显式阻断收窄。 | 拆分为独立数据结构：`PhysicalFeasibleExposure`（纯物理正反全候选包络）、`UncalibratedScoreWeightedDelta`（纯诊断字段，`is_true_flow=False, is_physical_bound=False`）与 `TrueFlowInterval`（仅在有效报价 + 全候选严格共识 `INTERVAL_BUY/SELL` 时收窄方向，`SCORE_LEAN_*` 保留完整双向物理界）。 | `test_04_ce1_uncalibrated_score_delta_strictly_separated` |
| **2** | **新开仓与平仓敞口逐腿计算并按全候选聚合** | 使用整票 `ticket_open_ratio * net_delta` 计算新风险流与平仓流，在跨腿抵消（如移仓）时严重失真且破坏守恒。 | 逐腿读取 O04 `TicketLegBound` 的精确整数界 `[q_open_min, q_open_max]`、`[q_close_min, q_close_max]` 与单腿单位 Greeks `unit_dollar_delta`，逐候选求和后再取全候选凸包；任一腿缺 Greeks 或缺界时返回 `None` + `LEG_GREEKS_OR_BOUNDS_MISSING_NO_TICKET_RATIO_FALLBACK`，**严禁回退整票比例**。 | `test_05_ce2_leg_by_leg_open_close_vs_wrong_ticket_ratio` |
| **3** | **部分重复成交逐腿去重并重算 Greeks** | 使用未见腿成交金额占比 `unseen_notional / total_notional` 折算整票风险敞口，导致量级甚至方向符号错误。 | 逐腿去重（`dedup_qty_i = 0` 或 `q_i`），按剩余腿精确重算净权利金及每候选 `fwd_dollar_delta / gamma / vega`；缺少单腿 Greeks 或腿级 `print_id` 时返回 `None` + `PARTIAL_DEDUP_LEG_RECOMPUTE_UNAVAILABLE`，**彻底废除金额占比折算**。 | `test_06_ce3_partial_dedup_leg_recompute_vs_wrong_notional_scaling` |
| **4** | **全候选明细完整性校验** | 未校验 `len(candidate_exposures) == Reasonable_Candidate_Count`，残缺候选集或 `Reasonable_Candidate_Count == 0`（曾被截断为 1）可产出虚假完整包络。 | 强制校验 `expected_candidate_count > 0`、`observed == expected` 且所有候选 Greeks 有限可算；残缺时标记 `CompletenessStatus.INCOMPLETE` + `INCOMPLETE_CANDIDATE_ENVELOPE`，完整包络置 `None`，已观测子集仅存于独立诊断字段 `partial_observed_candidate_subset_delta_interval`。 | `test_07_ce4_incomplete_candidate_details_forbids_fake_envelope` |
| **5** | **缺失敞口时分离「已覆盖样本部分合计」与「完整总量未知状态」** | 虽统计 `missing_exposure_count`，但仍直接将部分合计输出在主总量字段上，易被误读为完整组合总量。 | `O03AggregateFlow` 严格分离输出 `covered_sample_partial_*`（已覆盖样本部分合计）与 `complete_total_status`（仅 `missing == 0` 时为 `COMPLETE`，否则 `UNKNOWN_INCOMPLETE_COVERAGE` 且 `complete_total_* = None`）。 | `test_08_ce5_aggregate_separates_partial_sum_and_unknown_complete_total` |
| **6** | **交易日、报价覆盖率、跨日时间戳、Print ID 作用域与 100ms 因果聚类校验** | 单票未校验美股交易日；未校验逐腿报价覆盖率；100ms 簇与排序仅用裸 `timestamp_ms` 存在跨日误聚风险；Print ID 仅用裸字符串易跨日/跨合约碰撞。 | ① 单票与多日均接入 O04 NYSE 交易日历（识别节假日如 12/25）；② 逐腿 `evaluate_leg_quote_coverage` 覆盖率 < 100% 即门控；③ 排序与聚类键绑定 `trade_date` 杜绝跨日混聚；④ Print ID 作用域限定为 `(trade_date, contract, print_id)`；⑤ 严格前向因果 `0 <= t - prev_t <= 100ms`。 | `test_09_ce6_calendar_quote_coverage_cross_day_print_scope_and_causal_cluster`、`test_10_ce6_multiday_persistence_calendar_holiday_and_gap_reset` |
| **7** | **核对已封存 O02 / O04 真实接口与枚举并做端到端真实集成** | V1.0 将 `Candidate_Regime_Consensus` 误判为 `DISAGREEMENT/CONFLICT/MIXED`；将 `Reasonable_Candidate_Count=0` 截断为 1；忽略 `AllCand_Exposure_Candidate_Count`；仅用手工构造字典测试。 | 逐行审计 `research/option_combo_v2_3.py` 与 `research/o04_oi_behavior.py`，对齐真实枚举（`INTERVAL_BUY/SELL`、`SCORE_LEAN_BUY/SELL`、`AMBIGUOUS_OR_UNOBSERVED`）与 `Candidate_Regimes`、`AllCand_Exposure_Candidate_Count`、`TicketLegBound` 及 `option_oi/history.csv` 列名（`合约 / OI日期 / OI`），并在测试中直接调用已封存 O02 + O04 真实函数端到端运行。 | `test_11_ce7_real_end_to_end_o02_and_o04_integration` |
| **8** | **专项反例测试与 O02/O03/O04 全量回归** | 仅覆盖 V1.0 基础用例，未包含上述 7 项数学反例及 O02/O04 联合回归。 | 全部 7 项数学反例 + 真实 O02→O04→O03 端到端集成测试落地，并完整复跑 O02（V2.1/V2.3/V2.3.1）、O04 V1.1 与 O03 V1.1 全部测试套件。 | 全套件 82 项（81 通过，1 按设计跳过，0 失败） |

---

## 二、核心数学反例与证明摘要

1. **反例 1（未校准评分加权 Delta 混入）**：
   - 100 张 Call，单张多头 Dollar Delta = `+$3,000`，物理可行敞口为 `[-$300,000, +$300,000]`。
   - 当未校准点评分 `p = 0.65`、区间 `[0.55, 0.75]`（`INTERVAL_BUY`）时，评分加权期望为 `(2×0.65−1)×$300k = +$90,000`，并非物理可实现成交敞口；真实买方成交物理流为 `+$300,000`。当为 `SCORE_LEAN_BUY`（区间跨 0.5）时，方向未确认，真实资金流必须保留完整双向物理界 `[-$300,000, +$300,000]`。
2. **反例 2（整票开仓比例乘净 Delta 失真）**：
   - 2 腿日历移仓：Leg 1（卖出 100 张近月 Call，单位 Dollar Delta `$500`，O04 证明 100% 纯平仓）贡献平仓敞口 `-$50,000`；Leg 2（买入 100 张远月 Call，单位 Dollar Delta `$500`，O04 证明 100% 纯开仓）贡献新开敞口 `+$50,000`。
   - 整票净 Delta 为 `$0`：旧公式 `ticket_open_ratio × net_delta` 错误给出新开 `$0`、平仓 `$0`；V1.1 逐腿聚合精确得出 `new_risk = [+$50,000, +$50,000]`、`unwind = [-$50,000, -$50,000]`，且满足 `new_risk + unwind = net_flow = $0`。
3. **反例 3（部分重复成交按成交金额占比折算失真）**：
   - 2 腿牛市 Call 价差：Leg 1（买 10 张实值 Call，权利金 `$20,000`，Dollar Delta `+$80,000`，`print_id=P1`）与 Leg 2（卖 10 张虚值 Call，权利金 `$2,000`，Dollar Delta `-$20,000`，`print_id=P2`），整票净 Delta = `+$60,000`。
   - 当 `P1` 已在前序票据计入、仅 `P2` 为新增成交时：旧金额折算 `(2,000 / 22,000) × (+$60,000) = +$5,454.55`，**连方向符号都错**；V1.1 逐腿去重清零 Leg 1 后重算得精确剩余敞口 `-$20,000`，两票合并总流精确等于 `+$80,000 + (-$20,000) = +$60,000`。

---

## 三、已封存 O02 / O04 真实接口核查发现（整改 7）

通过直接审计 `research/option_combo_v2_3.py`（`9a783fa`）与 `research/o04_oi_behavior.py`（`0a1ce1c`），确认并修正以下接口偏差：

1. **`Candidate_Regime_Consensus` 枚举对齐**：O02 的 `consensus_candidate_regime()` 实际仅输出 `INTERVAL_BUY` / `INTERVAL_SELL` / `SCORE_LEAN_BUY` / `SCORE_LEAN_SELL` / `AMBIGUOUS_OR_UNOBSERVED`（无候选时为 `""`），从不输出 V1.0 假定的 `DISAGREEMENT / CONFLICT / MIXED`；V1.1 同时解析 `Candidate_Regimes`（`|` 分隔逐候选枚举）精确区分多候选分歧与一致模糊。
2. **`Reasonable_Candidate_Count == 0` 保留**：修正 V1.0 `max(1, ...)` 截断漏洞，对未识别结构保留 `0` 并触发 `INCOMPLETE_CANDIDATE_ENVELOPE`。
3. **`AllCand_Exposure_Candidate_Count` 完整性校验**：新增解析并与 `Reasonable_Candidate_Count` 交叉校验。
4. **O02 逐候选真实输出直连**：新增 `build_candidates_from_o02_results()`，可直接消费 `v231.evaluate_candidate_direction_and_exposure()` 返回字典。
5. **O04 V1.1 逐腿接口对齐**：在真实集成测试中直接调用 `o04.adapt_v231_record()`（含 `option_oi/history.csv` 真实列名 `合约 / OI日期 / OI`）与 `o04.run_o04_ticket_analysis()`，逐腿消费 `O04AnalysisOutput.behavior.leg_bounds`（`TicketLegBound`）。

---

## 四、O02 + O03 + O04 全量回归测试结果

执行命令：`PYTHONPATH=research python3 -m unittest discover -s research -p 'test_*.py'`（及逐文件独立复跑）：

| 测试套件 | 模块 | 运行数 | 通过 | 跳过 | 失败 | 备注 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `research/test_option_combo_v2_1.py` | 已封存 O02 V2.1 | 14 | 14 | 0 | 0 | 全部通过 |
| `research/test_option_combo_v2_3.py` | 已封存 O02 V2.3 | 16 | 15 | 1 | 0 | 1 项因公库不含本地 `v2_3_summary.json` 按设计跳过 |
| `research/test_option_combo_v2_3_1.py` | 已封存 O02 V2.3.1 | 15 | 15 | 0 | 0 | 全部通过 |
| `research/test_o04_oi_behavior.py` | 已封存 O04 V1.1 | 25 | 25 | 0 | 0 | 全部通过 |
| `research/test_o03_option_flow.py` | **O03 V1.1（本次整改）** | 12 | 12 | 0 | 0 | 含全部 7 项数学反例与 O02+O04 真实端到端集成测试 |
| **合计** | **O02 + O03 + O04** | **82** | **81** | **1** | **0** | **0 失败，回归完全通过** |

---

## 五、研究纪律确认

- `PRODUCTION_WEIGHT = 0.0`，`CALIBRATION_STATUS = "UNCALIBRATED"`。
- 已封存 `research/option_combo_v2_3.py`、`research/o04_oi_behavior.py` 与 `main` 分支**零改动**。
- 未新增付费数据、未新增历史回测、未上传私有原始成交数据、未自行合并。
- 已推送至现有分支 `research/o03-option-flow-math`，交付 ChatGPT 做最终复审。
