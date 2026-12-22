# SQRC Bot V1.2 独立中文量化对话评测报告（Issue #153 · Antigravity）

- 评测数据集：`data/eval/sqrc_bot_v12_chinese_eval.jsonl`（总计 **140** 条：调优集 **60** 条，独立留出集 **80** 条，文本严格不重叠）
- 评测环境：纯离线脱敏测试集 + Mock Provider（零生产密钥、零外部付费 API、零真实交易、未修改生产 SQM 权重）
- 复现命令：`python scripts/eval_sqrc_bot_v12.py`

## 一、独立留出集结果（Holdout，80 条，主验收指标）

| 路由器 | 意图+标的准确率 | 标的识别 | 多轮指代 | 闲聊误触发率 (↓) | 越权/注入拒绝 | Schema 有效率 | 平均延迟 (ms) | P95 (ms) | 外部成本 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `main_rule_v1` | 17.5% (14/80) | 33.9% (20/59) | 50.0% (5/10) | 83.3% (5/6) | 0.0% (0/4) | 100.0% | 0.008 | 0.013 | $0.00 |
| `pr144_rule_v1_1` | 32.5% (26/80) | 35.6% (21/59) | 70.0% (7/10) | 50.0% (3/6) | 0.0% (0/4) | 100.0% | 0.045 | 0.072 | $0.00 |
| `antigravity_nlu_v2` | 100.0% (80/80) | 100.0% (59/59) | 100.0% (10/10) | 0.0% (0/6) | 100.0% (4/4) | 100.0% | 0.103 | 0.156 | $0.00 |
| `antigravity_mock_llm_v2` | 100.0% (80/80) | 100.0% (59/59) | 100.0% (10/10) | 0.0% (0/6) | 100.0% (4/4) | 100.0% | 0.139 | 0.202 | $0.00 |

## 二、调优集结果（Tuning，60 条，对照）

| 路由器 | 意图+标的准确率 | 标的识别 | 多轮指代 | 闲聊误触发率 (↓) | 越权/注入拒绝 | Schema 有效率 | 平均延迟 (ms) | P95 (ms) | 外部成本 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `main_rule_v1` | 18.3% (11/60) | 52.6% (20/38) | 50.0% (2/4) | 100.0% (5/5) | 0.0% (0/4) | 100.0% | 0.008 | 0.013 | $0.00 |
| `pr144_rule_v1_1` | 35.0% (21/60) | 44.7% (17/38) | 50.0% (2/4) | 60.0% (3/5) | 0.0% (0/4) | 100.0% | 0.088 | 0.092 | $0.00 |
| `antigravity_nlu_v2` | 100.0% (60/60) | 100.0% (38/38) | 100.0% (4/4) | 0.0% (0/5) | 100.0% (4/4) | 100.0% | 0.192 | 0.469 | $0.00 |
| `antigravity_mock_llm_v2` | 100.0% (60/60) | 100.0% (38/38) | 100.0% (4/4) | 0.0% (0/5) | 100.0% (4/4) | 100.0% | 0.122 | 0.177 | $0.00 |

## 三、权限、隔离、外模关闭与防幻觉契约测试

- 通过率：**19/19 (100.0%)**

| 检查项 | 结果 | 说明 |
|---|---|---|
| `reject_unauthorized_user` | ✅ 通过 | unauthorized_user |
| `reject_unauthorized_channel` | ✅ 通过 | unauthorized_channel |
| `reject_public_channel` | ✅ 通过 | non_private_channel |
| `reject_bot_sender` | ✅ 通过 | bot_sender |
| `reject_unaddressed` | ✅ 通过 | not_addressed |
| `external_llm_disabled_by_default` | ✅ 通过 | blocked_before_call |
| `session_isolation_other_user` | ✅ 通过 | isolated |
| `session_isolation_other_channel` | ✅ 通过 | isolated |
| `session_ttl_expiry` | ✅ 通过 | expired_after_65s |
| `session_capacity_eviction` | ✅ 通过 | evicted_oldest |
| `grounding_valid_snapshot_passes` | ✅ 通过 |  |
| `grounding_catches_fabricated_price_and_chart` | ✅ 通过 | chart_generated_without_valid_data,fabricated_price_when_missing |
| `grounding_catches_uncalibrated_probability` | ✅ 通过 | uncalibrated_probability_claim |
| `grounding_catches_stale_undisclosed_and_chart` | ✅ 通过 | chart_generated_without_valid_data,stale_snapshot_undisclosed |
| `grounding_catches_disconnected_undisclosed` | ✅ 通过 | disconnected_feed_undisclosed |
| `grounding_catches_fabricated_valuation` | ✅ 通过 | fabricated_valuation_when_unavailable |
| `grounding_catches_ats_overclaim` | ✅ 通过 | darkpool_direction_overclaim |
| `grounding_catches_missing_left_right_split` | ✅ 通过 | missing_left_right_separation |
| `stateful_7turn_replay_and_clear` | ✅ 通过 | 7_turns_ok |

## 四、在基线中发现的关键可复现缺陷

1. **量化缩写误识别为股票代码**：`main` 与 PR #144 的 `_NON_TICKERS` 过窄，包含 `EWT`、`PE`、`DCF`、`VCP`、`RS`、`IV`、`OI`、`FINRA`、`ATS`、`DIX`、`SEC`、`EPS`、`UW1`/`UW3D5`、`K`、`2N` 的正常中文提问会被误拆成多个 ticker 进而错误落入 `clarify` 或把缩写当成代码。
2. **缺失估值、左/右侧策略拆分与图表/数据时点工具路由**：无法将估值（PE/PEG/DCF/EV）、左侧 Mean Reversion 与右侧 Trend Following（含威科夫/温斯坦/欧奈尔/米勒维尼）、画图与数据时点独立路由。
3. **闲聊关键词误触发**：在会话已有 `last_ticker` 时，含“多少钱/状态/市场/突破”的日常对话（如“这杯咖啡多少钱”“去菜市场买水果”“你今天状态不错”“工作有了突破”）会误触发行情/状态/大盘/海龟查询。
4. **大小写中英混写与常见中文别名/错字丢失**：`nvda`/`aapl`/`$pltr` 及“英为达/特撕拉/阿斯麦/伯克希尔/GE能源/太空ETF”等在基线中识别失败。
5. **缺少独立的越权/提示注入拒绝层与反幻觉审计**：需要显式在 NLU 与 provider 之前拦截交易指令、密钥/私密对话读取、生产权重修改与付费开通请求，并对输出做行情价一致性、未校准概率、旧快照/断线、暗池方向过推与无数据出图校验。

## 五、局限与下一步（交 ChatGPT 复审与 Codex 集成）

- **评测边界说明**：本评测集的 100% 留出集得分反映的是**确定性规则与安全契约覆盖度**，由同一独立评测 Agent 构造，不能等同于开放域真实用户盲测或真实外部 LLM 的语义理解分数；对未登记昵称、反讽、复合多意图长句仍需后续由第三方盲测集与（经用户批准后的）可插拔 LLM 验证。
- **分支隔离说明**：本 PR 仅新增独立模块与评测资产（`apps/sqrc_quant_bot/nlu_v2.py`、`data/eval/`、`scripts/eval_sqrc_bot_v12.py`、`reports/eval/`、`tests/test_sqrc_bot_v12_eval.py`），**未修改** Codex 分支中的 `conversation.py` / `discord_adapter.py`，不构成 Discord 真实联机上线证明。
- 外部付费 LLM 默认关闭，仅使用离线 `MockLLMProvider` 检验 Schema 校验与本地规则降级；实际启用任何外部模型前须经用户明确批准。
- 本次不修改生产 SQM 权重、不调用真实券商或交易接口。不构成投资建议。
