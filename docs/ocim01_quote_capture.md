# OCIM-01 原始 L1 报价流记录

Issue #343 / 2026-12-28。当前先验收原始记录完整性；方向分类与准确率留待记录完整后。生产权重 0；只读，不下单。

## 采集边界
- 复用 scripts/option_side_recorder.py 已有的单条 Alpaca OPRA WebSocket。交易仍订阅现有通道；L1 报价沿用主干 `QUOTE_WS_BUDGET`（当前 1,000）和优先级保留逻辑，REST poll 上限仍为 2,000。动态名单继续在同一 socket 调整订阅。没有建立第二条 OPRA 连接。
- 账户未获报价权限、服务端拒绝订阅、额度打满或断线时，状态按真实错误记入加密快照 coverage；不把 REST 轮询、缺失报价或合成盘口冒充连续原始报价。现有 REST 快照仍留作来源分明的兼容/诊断。
- 当前接口提供 provider Level 1 报价事件。L2/COB、原生 complex ID、原生组合净报价及其可用性没有从字段推断；源未提供时为 NULL/不可用。
- 原始 q 事件进入 sides.quotes.enc：加密分帧、gzip、追加式、每 5 秒随原 recorder 快照归档。Actions artifact 仍加密且短期；收盘工作流解密后把原始事件写入私有 sqrc-data/option_ocim_quotes_raw/<ET-day>/ 下内容寻址 gzip shard。相同内容幂等复用；新增内容追加新 shard，manifest 保存行数和 SHA-256。公开仓库没有原始逐笔/报价内容。
- 私库旧的 19 列 CSV 和 OCIM-01 compatibility tables 保留。现有私库逐笔汇总可供后续回放，但不含完整 quote event/receive 时间和连续原始 q 序列。本 PR 不把这些派生汇总当作完整盘口，也不报告分类准确率。

## 字段字典
| 字段 | 类型 / 单位 | 来源 | 缺失处理 |
|---|---|---|---|
| event_id | string / SHA-256 | 接收时钟、发生序号、合约 | 必生成；不按报价值去重 |
| source / feed | string | alpaca_opra_websocket / opra | 固定来源标签 |
| symbol | string | Alpaca S OCC 合约 | 缺失标 symbol_missing |
| sequence | string / nullable | 原消息 q 或 sequence（若提供） | NULL；源未提供时如实空着 |
| event_ts_ns / receive_ts_ns | int ns UTC | Alpaca t / 本机接收时钟 | 无法解析则 NULL 并标缺失 |
| bid_exchange / ask_exchange | string / nullable | Alpaca bx / ax | NULL |
| bid_price / ask_price | float USD/contract | Alpaca bp / ap | NULL，不估算 |
| bid_size / ask_size | int contracts | Alpaca bs / as | NULL |
| conditions | string / nullable | Alpaca c | NULL |
| validity / missing_reason | enum / list | 本地校验 | 保留 locked、crossed、非正数、缺价状态 |
| raw | object | 原始 provider 消息 | 归档在加密私库 |

## 后续方向验收边界
- 完整原始 q 日志准备后再做成交前因果匹配、组合分组与方向分类。当前不据摘要字段补造报价时点或真值标签。
- 真实完整交易日的字段覆盖、连续性、丢包、断线恢复和私库归档 SHA 要在获准工作流产出后验收。合成测试不等于实盘验收；Accuracy=N/A。
