# SQRC V3.0 现状审计与统一接口方案

日期：2026-12-22（ET）  
审计基线：`main` @ `ff65d7c718c7b96965627b77fb3ab5b097e1e297`  
参考：PR #164（截至审计时仍为待审架构提案；其 base SHA 为 `18c9ded66ba289f7a091878e8f7e7748efb9dfb1`，当前 main 已前进至上列 SHA）  
范围：只读检查代码路径、规范、数据/报告合同及工作流目录。本文是架构审计和实施设计，不代表全仓动态运行验收。

## 1. 审计结论

1. **SQM 的可复用生产骨架已经存在**：`quant_lab/unified_model/{gate,scoring,discipline}.py` 实现闸门、正式选股评分及纪律，`__init__.py` 组装。评分模块把正式评分限于已批准且已实现的因子，默认 `价值因子: 1.0`。建议 V3 以此作为唯一正式模型 API，不新建第二个 scorer。
2. **“唯一正式入口”与周边消费路径尚未完全收口**：`docs/sixa.json` 记录正式因子并输出分析，但其自身 `schema_version=2.0`；`scripts/resonance_board.py`、`scripts/scorecard.py`、`scripts/sixa_v2.py` / `sixa_report.py` 等是生成器或观察报告。需逐个追踪是否调用 SQM，不能仅凭名称认定它们已经是正式决策入口。
3. **数据能力已分散在多个可工作的入口**：`quant_lab/data.py`（通用/研究数据加载）、`apps/sqrc_quant_bot/data.py`（只读、交易日新鲜度与质量标签）、`apps/sqrc_data_mcp/schemas.py` 与 `server.py`（规范化、质量验证、只读 MCP）均存在。它们的运行边界不同，属于“合同与校验逻辑可能重叠”，不是已证明可直接删除的重复实现。
4. **AQMRE 已有实质研究基础**：`quant_lab/research_protocol.py` 提供预算、登记、多重检验和封存段纪律；`quant_lab/mre/` 已承载 NW、校准/多重检验等数学函数；`backtest_utils.py` 保留兼容接口。V3 应统一调用和补齐元数据，不另建统计库或登记表。
5. **状态文档有冲突/时效差异**：`AGENTS.md` 的 Codex 当前任务引用旧交接队列；`CLAUDE.md` 状态段日期为 12-05；`shared/从这里开始.md` 含较新 12-21 决策；`shared/三套模型.md` 的历史表述仍列 6A/大道至简/西蒙斯旧入口。当前代码、`docs/sixa.json`、PR #164 各自应分层说明“执行代码”“运行快照”“拟议架构”，不能用旧文档覆盖运行事实。
6. **注册表不是单一正式权重源**：`data/model_registry.json` 是多信号成绩/跟踪记录；`quant_lab/unified_model/scoring.py` 另读 `data/simons/auto_upgrade.json` 的获准因子清单。正式权重在代码中仍受已实现因子白名单约束。V3 需把成绩状态、候选资格、正式权重来源关系说明清楚，不能将注册表分数当作生产权重。
7. 本次未运行完整 pytest、Actions 或市场数据回测；因此不对系统运行状态、数据覆盖率或模型表现作新结论。此 PR 仅提交文档，不改代码、权重、数据、交易规则或工作流。

## 2. V3 目标与现有实现对应

| V3 职责 | 现有实现/证据 | 审计状态与处理 |
|---|---|---|
| SSD/SDE：共享数据库、采集、质量、PIT | `data/kline/`, `data/flow/`, `data/macro/`, `data/options/`, Releases；`quant_lab/alpaca_data.py`, `sp500_members.py`, `fundamentals_pit.py`；`scripts/ssd_cli.py`, `data_watchdog.py`, `build_stock_data.py` | 已有多源数据和数据流程。先以 inventory/manifest 标注来源、频率、许可、PIT/退市及最近成功时间；不另造 DB。单凭仓库文件无法确认所有 Release 原件和 Secrets 下实际权限。 |
| DME：数据挖掘职责 | 数据扫描、质量及因子输入分散在 SDE 脚本、研究脚本和报告任务 | 属于职责命名，不是独立数据服务；作为既有 SDE/研究流程的标签即可。 |
| SEE：研究闭环与任务 | `simons_evolution/`（错误学习、预测复核、候选验证、纸面竞争、升级生命周期、队列等）；`see_daily/weekly/monthly` 脚本和 Actions | 模块已存在，闭环程度以各工作流成功运行及产物为准；本审计不宣称其无人值守完整运行。沿用当前队列、预算和审核权限。 |
| AQMRE/AME：数学与算法研究 | `quant_lab/research_protocol.py`, `quant_lab/mre/`, `backtest_utils.py`, `research_lab.py`, `alpha_batch.py` 及登记表 | 核心基础已存在。AME 为研究职责分组，不另建数学库、实验登记或调度器；统一调用协议并逐步去重纯函数。 |
| SQM：唯一正式模型 | `quant_lab/unified_model/`：`market_gate`、`score_candidates`、`apply_discipline`、`unified_calls` | 当前最合适的唯一正式实现边界。V3 先冻结现状；报告消费者通过 SQM API 获取正式结果，未验证域只输出 observation。 |
| 历史模型/研究对照 | `quant_lab/six_a.py`, `sixa.py`, `pro_model.py`, `resonance.py`, `model_arena.py` 等及历史脚本/报告 | 保留代码、配置、数据及历史结果。加 `role=legacy_comparator` 元数据/适配器须后续另 PR；不得直接删除或自动并入权重。 |
| 八大专业分析职责 | 技术：`elliott.py`, `turtle.py`, `resonance.py`; 资金：`flow_*`, `darkpool*`; 顶底：`resonance_board.py`; 估值：#149 相关；期权：`alpaca_options.py` 等；情绪：`sbi.py`, `fear_greed/`; 宏观：`regime.py` 与宏观数据模块；风险：`unified_model/discipline.py`, `mre/risk.py` | 是专业分析域，不等于八套模型。每域只输出带证据和状态的分析结果；汇入 SQM 需单独实证晋级。估值/期权覆盖与 PIT 要按真实数据状态报告。 |
| SMC/JSON 报告与 AI 共享 | `docs/sixa.json`, `docs/scorecard.json`, `scripts/scorecard.py`, `scripts/resonance_board.py`, 完整报告脚本；`apps/sqrc_data_mcp/` | JSON 与 MCP 已提供共享入口的部分基础。先兼容已有字段和消费者，不平行创建另一个互不兼容的“V3 JSON”。 |
| 自动运行 | 45 个 workflow（目录盘点）；数据类 `price-data`、`flow-backfill`、`flow-today`、`options-hist`、`ssd_quality`；研究类 `research-lab-check`、`alpha-batch`；SEE daily/weekly/monthly/knowledge 与测试等 | 多工作流已存在。必须从 workflow YAML 和 run 记录核实触发、数据依赖、并发组和最近成功；本次只确认目录/名称存在，未查每条最近运行结果。 |

### 2.1 GitHub Actions 工作流清单（按 main 基线 YAML 触发器静态盘点）

45 个文件按职责分组如下；方括号为触发方式（`manual`=workflow_dispatch，`schedule`=schedule，`push`=push，`PR`=pull_request，`issues/comment`=issues/comment/review_comment，`workflow_run`=workflow_run）。34 个文件声明了顶层 concurrency；这是 YAML 静态情况，不代表运行互不冲突，也不说明最近成功。

- **数据采集/更新/质检**：`price-data` [manual,schedule]、`flow-backfill` [manual,schedule,workflow_run]、`flow-today` [manual,schedule]、`sp500-members` [manual,schedule,workflow_run]、`options-hist` / `options-feat` / `options-free` / `occ-data` / `cboe-history` [manual,schedule]、`fundamentals-macro` / `extra-data` / `free-source-extensions` / `free-data` [manual,schedule]、`data-watchdog` / `ssd_quality` [manual,schedule；ssd_quality 另有 PR]、`finnhub-check` [manual]、`darkpool` [manual,schedule]、`darkpool-direction` [manual]、`unusual-options` [manual,schedule]、`news-sentiment` [manual]、`crypto` [manual,schedule]、`kline-patterns` [manual,schedule]。
- **研究、回测、统计及 SEE**：`backtest` [push,manual,schedule]、`research-lab-check` [push,PR]、`alpha-batch` / `ic-monthly` [manual,schedule]、`masters` [manual]、`aoe_queue` [manual,push,issues]、`aoe-tests` / `see-tests` [manual,PR]、`see_daily` [manual,schedule,issues]、`see_weekly` [manual,schedule,issues]、`see_monthly` [manual,schedule]、`see_knowledge` [manual,PR]。
- **报告、面板、监控与 Discord**：`daily-full-report` [manual,schedule]、`daily-volume` [manual,schedule,workflow_run]、`intraday-monitor` [manual,schedule]、`quick-report` [manual]、`w3-panel` [manual,schedule]、`w3-reverse` [manual]、`discord-test` [manual]、`sqrc-discord-query-only` [manual]。
- **纸面执行与集成机器人**：`paper-trading` / `paper_scout` [manual,schedule]；`claude` [issues/comment/review_comment]。

**重叠核查重点**：日线/价格更新与报告产物（price-data、daily-full-report、quick-report、SEE daily）；资金（flow-backfill、flow-today、daily-volume）；期权（options-hist、options-feat、options-free、occ-data、cboe-history、unusual-options）；研究（backtest、alpha-batch、research-lab-check、SEE 周/月任务）；暗池（darkpool、darkpool-direction）；Discord（discord-test、query-only、daily brief 的 workflow_run 关系）。这些属于运行依赖待核验，不预判重复。建议后续记录每个工作流的输入产物、写入路径、调用脚本、并发组、最近成功 run id；同一数据集指定一个写入者，工作流仅消费已有单源。

## 3. 重复与重叠清单

此处将“重复”分为**已看到相同责任实现**和**可能重叠、需调用链/输出对照才能确认**。

### 3.1 已有明确共通责任，应统一复用

- **统计基础**：NW 在 `quant_lab/mre/timeseries.py`，而 `backtest_utils.newey_west_t` 明确委托给 MRE；保留兼容 facade，不再添新的 NW 公式。
- **研究登记/封存/多重检验**：以 `research_protocol.py` 和 `mre/multitest.py` 为唯一研究协议；新脚本不应私建登记 CSV 或自行选择性报显著结果。
- **正式权重资格**：`unified_model/scoring.py` 已检查 auto-upgrade 获准名单并限制到实现白名单。保留该安全闸门，不让 report/registry 或模型竞技场另行决定正式权重。
- **共享数据源**：以既有 SSD 数据、Release、manifest 和许可接口为存储事实源；Bot/MCP 是读取适配，不再建第二个价格/资金库。

### 3.2 候选重叠，下一阶段需查计算结果一致性后再归并

| 范畴 | 相关入口 | 需核验的重复点 |
|---|---|---|
| 数据加载/质量 | `quant_lab/data.py`; `apps/sqrc_quant_bot/data.py`; `apps/sqrc_data_mcp/schemas.py` / `server.py`; `scripts/ssd_cli.py` | 标的规范、时区/session、复权、as-of/stale、missing/error、来源/feed 等是否各自实现。MCP 的实时权限语义不可简单搬到离线研究加载器；建议共用纯 schema/manifest，不强行合并传输层。 |
| 总分与分析榜 | `unified_model/scoring.py`; `six_a.py`/`sixa.py`; `pro_model.py`; `resonance_board.py` 的 `multi_signal_score` / `master_scores`; `scorecard.py`、`market_scorecard.py` | 正式因子评分、六维诊断分、大师分、榜单排名、市场闸门分别是什么语义？统一字段和 role 标签，不能把排名/风险分/校准概率混用。 |
| 技术指标 | 多处报告脚本 + 共振榜 + bot analysis | SMA/RSI/MACD/ADX/ATR 等是否共享实现与相同复权/窗口边界。先对固定快照比对数值，再决定调用公共纯函数；不重写指标。 |
| 回测执行/统计 | `backtest.py`, `event_study.py`, `backtest_utils.py`, `research_protocol.py`, `mre/*`, examples/studies | 区分交易模拟、事件面板构造、统计估计、研究登记各自边界；其代码职责不同，不能统称重复。旧接口应委托公共实现并保证旧结果可复现。 |
| 指标/信号登记 | `data/signals/`, `data/signal_matrix/`, `data/model_registry.json`, `data/research/test_registry.csv`, `data/simons/auto_upgrade.json` | 信号每日值、矩阵、预测成绩、研究实验、升级允许名单是不同实体。当前文件名易误解为“一个模型注册表”；V3 应维护数据字典/所有权，不能合并为一份表或互相覆盖。 |
| 生产与工作流 | `scorecard`, `resonance_board`, `sixa_v2`, full-report，SEE workflows | 可能重复生成/消费报告，也可能只是一个生成、一个展示。先记录触发链和产物 owner；只保留一个权威 SQM 计算路径，生成物可有多个呈现渠道。 |

## 4. 统一接口建议（设计，不在本 PR 实施）

统一分三层，保留已有调用者适配器，数据管道、MCP 传输和算法本体不混成一层。

### 4.1 输入：不可变 `DataSnapshot`

建议 schema 版本 `sqrc.data_snapshot.v1`，以已存在 MCP/Release 元数据为来源，至少包括：

| 字段 | 语义 |
|---|---|
| `instrument_id`, `symbol`, `asset_class` | 稳定证券标识 + 显示代码，不能仅靠 ticker 连接退市/改名历史 |
| `dataset`, `frequency`, `session`, `timezone`, `calendar_version` | 数据集、频率、交易时段和日历定义 |
| `as_of`, `event_time`, `available_at`, `generated_at` | 市场事件、数据可得时点、快照生成时刻分别记录，支持 PIT |
| `source`, `provider`, `feed`, `license_scope` | 来源、feed、允许使用/共享的范围；缺来源不得猜测 |
| `adjustment`, `units`, `corporate_action_version` | 价格复权/公司行动和量纲，避免混口径 |
| `snapshot_id`, `content_hash`, `manifest_version` | 既有快照/manifest 引用或确定性 hash；不得把传输延迟字段混入数据内容 hash |
| `quality.status` | 枚举建议：`ok` / `partial` / `stale` / `missing` / `unavailable` / `invalid` / `provisional` |
| `quality.coverage`, `quality.missing_fields`, `quality.reason`, `quality.checked_at` | 覆盖率、缺失字段、原因及检查时间；missing 不得填零或伪造实时 |

数据适配器必须显式返回缺失状态。多源合并须按指标指定优先源和冲突处理，并保留逐项 provenance；不同 feed/调整口径不得默默拼接。MCP 实时 entitlement/freshness 继续由 MCP 服务层执行，离线研究不虚报实时权限。

### 4.2 分析：`AnalysisResult`（每个专业域独立、可审计）

建议 schema `sqrc.analysis_result.v1`：`domain`、`instrument_id`、`signal_time`、`snapshot_ids[]`、`algorithm_id/version`、`parameters_hash`、`status`、`direction`、`score`、`probability`、`confidence`、`evidence[]`、`valid_until`、`invalidation`、`coverage/missing`。其中 direction/score/probability/confidence 分离；只有经过独立校准的概率才可填 `probability`。每一证据标明原始快照、计算版本、单位和确认状态。未经验证结果统一 `status=observation`、`vote_weight=0`。

### 4.3 唯一正式入口：SQM

维持 `SQM.evaluate(snapshot_bundle, context) -> SQMResult` 这一目标 facade，内部复用当前：

1. `gate.py`：市场状态及新开仓限制；把缺失/过期状态带到结果，避免默认为正常。
2. `scoring.py`：读取获批因子/冻结权重；每个输入带 experiment/registry 版本；禁止将 observation 得分混入。
3. `discipline.py`：将候选正式评分转换为纪律输出。

`SQMResult` 包含同一快照、`model_version`、`weights_version`、闸门、正式评分、退出/仓位纪律、因子贡献及 observation 分区。旧模型以 comparison adapter 输出，不得调用 SQM 写权重。迁移阶段可 parallel-run，但生产仍由当前 Champion 提供结果；切换另立 PR，完成兼容测试、复算和批准后执行。

### 4.4 兼容 JSON

继续维护 `docs/sixa.json` 的现有字段语义作为兼容输出；新增 schema 版本应另行评审，不可直接把 2.0 改名冒充 3.0。建议通过显式映射将新 envelope 的 `as_of/source/status/model_version` 映射到现有 market/instruments 字段，再经旧消费者测试。scorecard、榜单和报告均从同一批 `SQMResult` / `AnalysisResult` 展示，不再各自重算正式分。

## 5. 八大分析输出映射

| 分析域 | 已有重点实现/数据 | 统一输出要点 | 当前边界 |
|---|---|---|---|
| 技术 | 指标/策略、`elliott.py`, `turtle.py`, 共振榜 | 趋势、位置、指标值/窗、突破与失效位、确认/临时 | 只把正式获批信号交 SQM；其他观察 0 票。 |
| 资金 | `alpaca_data.py`, `data/flow/`, darkpool/FINRA 模块 | 方向估计方法、覆盖率、未知方向成交、累计区间 | 汇总成交不能等同真实机构身份；来源受授权限制。 |
| 顶部/底部 | 共振榜规则、威科夫/事件研究 | 事件定义、首次触发、确认时间、失效条件、误报基线 | 顶/底是独立诊断结果，不直接等同反向交易。 |
| 智能估值 | #149 及基本面/PIT 模块 | 估值方法、时点基本面、假设、区间/敏感性 | 多情景估值范围不能作为校准概率；缺财报应标 missing。 |
| 期权 | `alpaca_options.py`, `thetadata.py`, options 数据/工作流 | OI/IV/成交量口径、到期/时点、计算假设、缺链状态 | 无逐笔链不得宣称“大单”；不同来源不可无 provenance 混合。 |
| 情绪 | 恐惧贪婪、广度、Cboe/Put-Call | 原始观测、覆盖、数据发布时间、标准化窗口 | 外部发布时间晚于信号时点的数据禁止回填。 |
| 宏观周期 | `regime.py`, FRED/Fed/Treasury 等 | series ID、发布日期/vintage、观测期与可得日 | 修订值须保留 vintage/as-of，不能把当前修订当历史可得值。 |
| 风险 | `mre/risk.py`, SQM gate/discipline | 波动、回撤、敞口限制、规则版本、触发原因 | 风险分与上涨概率分开；纪律不越过批准的交易边界。 |

## 6. 分阶段实施建议与验收

**P0（本 PR：完成审计与设计）**  
产物：本映射、重复清单、合同建议、证据边界和后续拆分。无实现更改。由 Claude 审核、ChatGPT 独立复查；未获批前不动生产模型。

**P1（目录/事实源固化，独立 PR）**  
建立模块/数据集/脚本/workflow/消费者清单及 owner、来源、许可、最近运行证据；将文档冲突按日期标为“历史/当前/拟议”，不删历史。验收：每条对应路径和负责人，调用链待查项明确标记。

**P2（数据与结果合同适配，独立 PR）**  
从 MCP schemas、SSD manifest/Release 现状抽取共用纯 schema/枚举/序列化；首先让读取适配器输出同一快照元数据，不改提供商、存储及授权。验收：相同 fixture 的来源、as-of、缺失/过期、quality、hash 一致；PIT、复权、时区测试；旧 API 兼容。

**P3（分析适配层和重复函数收敛，按域分 PR）**  
先挑技术指标、资金方向/质量、统计 NW 等已确认重叠函数，做固定快照差分；纯函数有逐值一致性测试后再改消费者。八域各提供 `AnalysisResult`，暂不改 SQM 权重。验收：输出可重复、缺数显式、旧报告相同字段语义。

**P4（单一 SQM 门面及消费者改接，独立 PR）**  
所有正式评分生成器通过 SQM API；legacy 模型输出只标对照。验收：仓库搜索确认无第二个正式权重写入/生产评分路径；`docs/sixa.json`、scorecard、报告同快照共同字段一致；失败/缺数测试通过。不得改现行权重。

**P5（候选模型并行验证/切换，单独授权）**  
同 PIT 股票池、同数据快照、同成本比较；执行 AQMRE 发现/验证/封存及多重检验规则，完成回滚演练、独立审核和用户批准后才可能切换。该阶段不在当前授权内。

**共通门禁**：不删除旧模型；不新增付费/API；不调用模型直接交易；不允许观察因子进入正式评分；任何版本/权重改变都保留数据/代码/hash/参数；检查现有工作流与任务，不重复创建。

## 7. 未决问题与下一步审计点

- 对 `docs/sixa.json`、scorecard、共振榜和各日报告的完整调用链、生成时间、最近 workflow run，需用 main workflow 内容/运行记录另行确认。
- `data/model_registry.json` 当前条目多数描述纸面成绩或样本不足；需由维护方明确其是否为成绩册而非权重源，并让文档/看板使用一致术语。
- AQMRE 状态文档更新时间为 12-08，登记数据可能更新更晚；不得据该页摘要单独断言最新因子晋级结果。
- `docs/sixa.json` 生成日期为 12-21，数据字段带不同来源/日期；统一合同应明确“单一报告 snapshot bundle 可允许每域不同 as-of，但必须显示差值及 stale policy”，不可简单强制所有域同日。
- PR #164 为提案且当时未合并。若该提案在本审计 PR 审核期间合并，需确认差异并 rebase 后复核；本报告仍以审计基线 SHA 为准。

## 8. 本阶段验证

- 已查阅：`AGENTS.md`、`CLAUDE.md`、`shared/从这里开始.md`、`shared/统一训练方案.md`、`shared/三套模型.md`、`shared/设计/SQRC-V2.0-实施任务书-P0.md`、`shared/研究/AQMRE状态.md`、PR #164、`quant_lab/unified_model/`、`quant_lab/research_protocol.py`、`quant_lab/backtest_utils.py`、`quant_lab/mre/`、bot/MCP 数据模块、`docs/sixa.json`、`data/model_registry.json`。
- 结构盘点：main 上有 45 个 GitHub workflow；未逐个核对 YAML 与最近成功运行。
- 文档 PR：未运行 pytest；未新增/修改 Python、数据、权重、workflow；完整测试须在后续代码 PR 执行。
