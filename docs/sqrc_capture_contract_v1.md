# SQRC-OIE O01 · 收单 → 计算的存盘协议 v1.0（评审草案）

日期：2026-12-29 ET。任务 #424-2，承接 #407 的“大系统方案”及 #411（KP1）。
统一框架 blob：`b51696a4f0b953dbd00bcd7cdffe52f4183638bc`。基线 `ea2682e`。
**仅文档评审；Claude 批准后才实现检查器。** Grok 写收单，Claude 写计算/画面，Codex 写重放压力验收，GPT 写接口与检查器。观察、0 票，`PRODUCTION_WEIGHT = 0.0`。不改方向、门槛、生产录制或窗口，不新增订阅/连接。原始授权数据只留本人获准设备/私库；公开库仅协议及合成测试。

## 1. 最小落盘格式

在现有 `quant_lab/live_record_io.py` 的 JSONL 小时分片思想和 `docs/ocim01_field_mapping_and_data_gate.md` 的字段基础上做独立接口，不重写 OCIM、不覆盖旧目录。首版不引入数据库服务。一个写进程，一个目录；多个录制来源各自独立，计算只读，不能删/改原始数据。

```text
capture_v1/<recorder_id>/<capture_day_et>/
  option_trade/HH.part0001.jsonl
  option_quote/HH.part0001.jsonl
  dark_trade/HH.part0001.jsonl
  control/HH.part0001.jsonl
  manifest.json
```

打开的分片为普通 UTF-8 JSONL（无 BOM、LF、一行一完整对象）；结束分片可压缩为 `.jsonl.zst`（或 gzip），每片目标上限 100 MiB 未压缩，超限换新 part。计算可读取已提交的普通分片；压缩与私库 Parquet 归档由后台做，不阻塞收单。禁止真实逐笔进入公开 Git、CI 输出、Discord。私库入库须遵守现行授权及 #428 的限制，格式不授予再分发权限。

按**接收时间**的纽约日/小时分片（capture_day_et），不是成交时间；跨天迟报仍追加到当前分片，按实际 execution_ts 归属交易日（保留 report_ts），不重开已封存文件。夜盘、半日、休市以及 DST 使用交易日历和预设会话计划；小时重叠时换 part，不覆盖。旧 OCIM/CSV 的映射见第 6 节。

## 2. 公共信封（所有数据行）

字段存在性固定；标 * 为必有且非 null。其他键必有但来源没有时为 null，附 `missing_reasons`（字段→枚举/说明），严禁用 0、空串、当前时间伪充。扩展字段可追加，禁止改变已有语义。

| 字段 | 类型 / 语义 |
|---|---|
| schema_version* | 整数 1；manifest 同版本 |
| record_type* | option_trade / option_quote / dark_trade / control |
| recorder_id*, run_id* | 稳定采集端标识、本次进程运行唯一 ID（不含密钥/IP/账户） |
| source*, feed*, transport* | 例如 alpaca、opra/sip、ws/rest_snapshot；分别保留，不混淆 REST 与连续 WS |
| capture_seq* | 正整数；作用域 recorder_id+run_id+record_type；在接受记录时分配，从 1 连续递增，跨小时/part 不重置；重启换 run_id |
| event_key* | 稳定事件身份（见第 4 节）；不等于组合 ID 或成交方向 |
| source_event_id, source_sequence | 仅当提供者真实给出且语义已验证；source_sequence 另附 sequence_scope；不得用捕获序号冒充 |
| source_sequence_scope | 提供者序号所属 feed/channel/venue/symbol（按真实协议） |
| event_ts | 源消息真实市场时间，以 UTC Unix ns 整数表示；见各类型精确含义 |
| event_ts_precision_ns | 整数；来源可确认的时间精度（1/1000/1000000 等），未知 null | 
| event_ts_kind* | execution / quote / report / provider_event / unavailable；control 使用 local_control |
| received_at* | 本机收到该消息的 UTC Unix ns（WS 接入点，非处理完成时刻） |
| capture_day_et* | 由 received_at 转 America/New_York，YYYY-MM-DD |
| missing_reasons* | 对象；未知值原因，包括 NOT_PROVIDED / NOT_SUBSCRIBED / INVALID_SOURCE / ADJUSTED_UNKNOWN |
| raw_fields | 可选精确保留来源消息的允许字段（含原始 t、条件码等）；不含认证信息/账户数据 |

时间严格保留 64 位整数纳秒，RFC3339 解析小数部分补到 9 位、不可用 float timestamp 乘 1e9，原精度同时保留（毫秒来源不能伪称纳秒精度）。`event_ts` 不可提供时为 null + 原因；不能用 received_at 替代。若源 `t` 只保证报道/消息时间而非交易所撮合时间，则 event_ts_kind=report/provider_event，execution_ts=null。JavaScript 消费端必须使用无损整数解析（BigInt 或按 schema 读取十进制字符串再精确解析），禁止 Number 往返；Parquet 对应 int64。控制事件没有交易所时间，其 local_control 记本机时间，不用于成交因果匹配。

## 3. 三类数据必存字段

### 3.1 期权逐笔（option_trade）：每条腿独立保存

| 字段 | 记录内容 |
|---|---|
| symbol* | 源 OCC 合约代码，原样 |
| underlying, root, expiry, strike, right, multiplier, adjusted_deliverable, settlement | 合约元信息；非标准合约或调整交割未知保持 null；只在标准合约确认时 multiplier=100 |
| price*, size* | 原始每份报价和张数；price 按源精度的十进制字符串、size 为整数 |
| premium | 仅 multiplier 确认时计算 price×size×multiplier；十进制字符串 |
| exchange, condition, trade_id, sequence | 原交易所/条件码（大小写和顺序不变）、原生 ID/序号；无则 null |
| execution_ts, report_ts, trade_received_at* | 真实源成交/报告 ns 及 received_at 的别名；前两者不得互填 |
| native_complex_id, native_complex_id_available* | 无原生组合 ID 时 null/false，禁止以同秒/同大小生成“原生 ID” |
| is_cancel, is_correction, original_event_key | 仅根据确定的源消息含义标记；未知 null；撤销更正追加，绝不覆盖历史 |
| spot, spot_ts, iv, delta, gamma, vega, theta, greeks_asof | 可选附加观测，不是本模块计算；每项时间来源可追踪，缺失 null |
| oi, oi_asof, oi_available_at | 可选前次官方 OI；asof 为交易日、available_at ns；开平仓不在录制层推断 |

不得先按单腿大单金额丢掉可能属于达标组合的小腿：按现行已批准范围和条件码保留所有必要候选腿，整票门槛由计算判定；本协议不改变现有订阅预算或展示门槛。原始报价单独保存，不要求录制端计算方向、EWMA、结构或 Greeks。

### 3.2 期权报价（option_quote）：原始 L1 事件先于校验落盘

| 字段 | 记录内容 |
|---|---|
| symbol* | 同合约 OCC 代码 |
| quote_ts | 真实报价事件 ns，若无则 null |
| quote_received_at* | received_at 别名 |
| bid, ask | 源价格的十进制字符串，零价、锁价、交叉也如实保留 |
| bid_size, ask_size | 源挂单张数（零与 null 区别） |
| bid_exchange, ask_exchange, condition | 两侧场所/条件码，源没有则 null |
| quote_kind* | raw_stream / rest_snapshot / other；REST 快照不可冒充连续原始记录 |
| subscription_scope_id | 关联控制流当时实际确认的订阅集合 |

必填信封/成交字段无法解析时保留原始消息到私有隔离区、写 control INVALID_SOURCE 并计数；不得伪造合格数据行。不在原始层删掉坏报价；计算层按现有因果规则判缺失、过期、锁价、交叉。仅真实成交前、且当时已收到、同合约报价才能用作实时方向研究（原有 1500ms 质量门，#424 不调参）。迟收到的成交前报价/成交后报价仅用于诊断。无 Level2/COB/原生组合报价时明确缺失；不伪造。标的 L1 如有必要通过现有授权 SIP 录制另行映射，不增连接；可在 v1 用 spot、spot_ts 附加。

### 3.3 暗池/场外逐笔（dark_trade）

| 字段 | 记录内容 |
|---|---|
| symbol*, price*, size* | 股票代码、每股价格十进制字符串、股数整数 |
| exchange, tape, trade_id, sequence, conditions | 源 SIP 场所/TRF、tape、原 ID/序号、原始条件 |
| execution_ts, report_ts, trade_received_at* | 分离真实成交、报告及收到时间，未知不填 |
| notional | price×size（十进制字符串） |
| bid, ask, bid_size, ask_size, quote_ts, quote_received_at | 若已有匹配的实际 SIP L1，保存来源及时间；否则 null |
| quote_source, is_cancel, is_correction, original_event_key | 来源与更正关系，可空 |

TRF/场外不等同于已知买卖，真实买卖方向不在采集层判断。晚报和更正依据源字段处理，不能见到报告时刻就当成交时刻。

## 4. 事件身份、重复与缺口

### 4.1 去重（绝不误删同秒同价同张数的真实交易）

- capture identity = recorder_id/run_id/record_type/capture_seq。重放同一行同身份同有效载荷为明确重复；同身份不同内容为冲突，隔离并报警。capture_seq 缺号为本地记录序列缺口，不能等同交易所漏单数量。
- 若 OPRA/SIP 提供稳定原生 ID/序列且其作用域已经验证，市场身份为 provider/feed/record_type/有效交易日/venue/channel/ID 及必要的 symbol，使用确定性 canonical JSON + SHA-256 生成 event_key；更正/取消要另外区分事件类型/版本。不同采集端可依这一强身份对账。
- 无可靠原生 ID：沿用现有 `event_key`/occurrence 思路，以源、交易所、合约、源时间、价格、数量、原始条件等组成 fingerprint，另带同源独立 occurrence 或捕获身份；**fingerprint 相同只是疑似重复**。不能在本地/云端按 fingerprint 直接删除，也不能假装一条原始成交只出现一次。不同源多重集合对账；有歧义保留行，归档 manifest 报 uncertain_duplicate。报价同理，禁止只按 bid/ask 去重（尺寸或时间可能变）。
- 控制行用 capture identity，不混在市场事件去重。计算必须幂等消费 capture identity；原始行永久保留（受既有留存政策约束），纠错只追加。

### 4.2 缺口不是“没有成交的一分钟”

control 流至少每分钟输出覆盖记录，含 `control_type`、`range_start_ns`、`range_end_ns`（UTC 半开区间）、`feed`、`record_type_scope`、`subscription_scope_id`、`status`、`reason`、`received_count`、`committed_count`、`dropped_count`、`first_capture_seq`、`last_capture_seq`；变更时记录实际确认的订阅名单/范围（scope ID 对应清单）、连接建立/中断/恢复、重启、队列溢出、磁盘写失败及源序列缺口。控制源时间用 local_control。范围可以跨分钟，检查器按分钟取交集。

状态：OK（连接、订阅及采集健康已观察到），QUIET（健康但无事件），GAP（明确失联/丢失），UNSUBSCRIBED（范围外），UNKNOWN（没有证据），OUTSIDE_SESSION（计划外）。订阅确认不代表全市场连续数据已取得；无可靠源序列时 end-to-end completeness=unknown。断线前最后确认 healthy、重连后第一确认 healthy 之间记录缺口或未知区间；若无法精确界定，保守扩大 UNKNOWN，绝不声称补齐。没有 quote 订阅的合约不是“无成交”，记录 UNSUBSCRIBED。只有交易计划要求的分钟参与缺口统计。

计算层以 control + manifest 判定覆盖，不用事件数量猜测。时间倒流分开报告：源 event_ts 逆序可能正常晚报、乱序或修正；capture_seq 逆序/重复/跳号属于记录完整性异常；received_at 回退属本机时钟异常。所有事件保留，绝不用收到时间覆盖源时间。

## 5. 写盘、断电、manifest

1. 单写者；批量 append 完整 LF 行，禁止多进程写同一分片；flush 表示可读、不等于落盘，记录器用有界批次 fsync（评审默认建议 ≤1 秒，实际 P99 与丢失窗口由 #411/#410 压测验收，不在此硬改）；计算仅消费 durable watermark 前的数据。掉电可丢最后未 fsync 的批次，不能承诺零丢单。
2. 每次成功 fsync 后原子更新该分片 committed_bytes、last_seq、last_received_at 的 checkpoint（同目录临时文件→flush/fsync→os.replace；能 fsync 目录的平台也执行；Windows 语义实测）。checkpoint 绝不可超过实际文件长度。失败停止推进水位、报警；不丢尚未入盘的队列且不得无界增长。
3. 重启：新 run_id 且新 part（一个分片只包含一个 run_id），验证上次 checkpoint 到实际 EOF；逐行检查 UTF-8/JSON/版本/序列。已完整的尾部行即使超出旧 checkpoint，也作为 recovered/unverified 状态对账，验证后才能提交；残缺非 LF 尾行原字节拷贝私有 quarantine，记录文件偏移/长度/哈希后截断到最后完整 LF；中间坏行禁止自动删除/静默修复，隔离整片并报失败。发现 durable watermark 超过文件长度→明确缺口，不能自动改小假装成功。重启对账根据强身份；没有原生 ID 时保留歧义。记录重启缺口。
4. 关闭/压缩由后台：先封存并 fsync，压缩到临时文件，验证解压后的字节 SHA-256、行数与原文件相同；再原子发布 manifest，最后才按现行留存政策删除旧副本。失败保留原文件；归档不覆盖、不截断未经验证的旧数据。活跃分片禁止压缩/覆盖；磁盘满必须告警、停止水位推进。
5. manifest.json（原子发布）包含 schema_version、recorder_id、capture_day_et、state=OPEN/SEALED/INCOMPLETE、各 stream 计划时间范围（带日历版本和 scope ID）、各分片相对路径/codec/bytes/committed_bytes/完整行数/first-last_seq/run_id/最小最大 event_ts/received_at/封存内容 sha256（未压缩字节）、控制流路径、最后 checkpoint 时间、gap/unknown/duplicate_conflict 汇总及归档确认状态；活跃分片 hash 可 null，不可把未封存文件标 SEALED。manifest 只记录观察到的事实；若私库传输失败本地保留，不能因“上传成功”字样删除未验校数据。
6. 计算层消费顺序以 recorder/run/stream/capture_seq 与 received_at 为实时回放依据，市场 event_ts 是因果对齐依据；重放不偷看后到报价。既有 OPRA 连接限制不变：并行只读同一份盘或已审核镜像数据，不另开未授权 WS。

## 6. 与现版兼容

- 对齐 `ocim_v3/recording.py` 的 execution_ts、received_at、trade_received_at、quote_ts、quote_received_at、event_key、occurrence_index；不改封存研究代码。新 schema 的十进制字符串转换由计算 adapter 明确执行、校验精度，不直接覆盖 legacy 数据。
- 旧 `ocim01`、`nbbo`、19 列 CSV、OCIM 5 张归档表不改，v1 先用不同路径并行；现有 Parquet 归档格式和 `option_ocim_quotes_raw` 保持，由盘后适配器映射。原始 event_key 与 legacy key 分列，迁移不修改历史。
- 新旧同日对照只能验证录制/重放一致率；无真实主动方向标签就不能报方向准确率。控制事件、manifest 与原始记录都保留在获准私库/设备；公开仅合成用例和非敏感汇总。
- 仅 v1 解析器支持 schema_version=1，未知版本/不支持强制字段失败关闭，不能当 v1 猜测。将来破坏性字段变更升级主版本并保留旧读者；向后兼容的新可选键忽略但原行保留。

## 7. Claude 审批后实现的验收工具

`python scripts/check_capture_file.py <capture-day-directory> [--json] [--allow-open]`

输入一天 manifest 和分片（文本、zstd/gzip），也允许单文件校验（缺 manifest 时覆盖状态 UNKNOWN，只做行级检查）。只读，绝不修复原文件/上传/打印真实交易内容。逐行流式检查，重复身份索引用有界内存或临时 SQLite；报告计数、路径和行号、缺口区间、重复/冲突、坏行/残尾、源时间倒流/本机时间倒流/本地序号缺失、hash/行数、水位与范围，分别汇总各 stream；不能因 quiet 判 gap。输出 JSON schema 固定，并含 `coverage_status`、`issues` 与 `counts`，不包含原始载荷。退出码：0=按声明范围检查通过且无缺口/未知覆盖；1=可解析但有缺口/未知/疑似重复/时钟异常等需人工复核；2=坏行/冲突/损坏/hash 不符/未知版本/无法读、缺必需文件等完整性失败。OPEN 默认不通过完整日验收；--allow-open 仅检查水位内的一致性并报未完成，不能报覆盖完整。来源市场时间正常晚报单列诊断，不因单纯 event_ts 逆序判损坏。明确重复也报 1，不静默忽略。

合成验收（不得提交真实数据）：
1. 健康 session、quiet 分钟、休市/半日/DST、未订阅范围、缺 heartbeat 为 UNKNOWN。
2. OPRA 缺口 09:44–09:47，重启、队列溢出和源序列缺号须区分；不得从零成交推断丢单。
3. 同身份完全相同、冲突、两条同 ns/同价/同量而不同原生 ID 均按规则保留；无原生 ID 的双源相同打印报不确定。
4. 相邻 1ns 的事件必须可区分；原 timestamp 未提供不回填；晚报跨天、out-of-order 及 corrected/canceled 事件保留；收盘后才收到的报价不进入实时匹配证据。
5. 半行、坏 UTF-8、空行、重复 JSON keys、非有限数、未知版本、错误 hash/row_count、watermark 超 EOF、压缩损坏、manifest 引用缺失，均能报告。
6. 断电后已 durable 数据不丢；末尾未确认批次明确标记、第二次重跑幂等；压缩前后等值；Windows 实机断网/重启、磁盘满、高峰以及 2GB 整体内存最终由 #407 验收。
7. CLI 输出不泄露原始 payload/密钥；生产权重恒为 0。

## 8. 需要 Claude 确认的四点

1. 接收日/小时分片与现有 event-time 分片的转换是否接受；迟报按源交易日归档。
2. v1 十进制字符串与 int64 纳秒、legacy event_key 保留是否兼容计算侧。
3. 每分钟控制流、已确认订阅范围、检查器退出码是否接受。
4. ≤1 秒建议 fsync 周期及 durable watermark 是否符合 #407 内存与 #411 压测目标；请和 Grok 明确故障丢失窗口，不要声称绝对零丢失。

**审核通过后在同一任务 2 PR 增加检查器与合成单测。** 当前没有代码实现、未运行真实采集、未修改 main、未增加任何费用。
