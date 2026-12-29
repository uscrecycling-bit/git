# OCIM-01 字段映射与数据门（Issue #335 P0）

日期：2026-12-28 ET  
框架：`shared/设计/SQRC-V3.0-统一框架.md`（本 PR 不改）  
审核依据：[Issue #335 P0 数据优先](https://github.com/uscrecycling-bit/git/issues/335#issuecomment-8159559571)  
状态：观察、0 票、`PRODUCTION_WEIGHT = 0.0`。不构成投资建议。  
公开库只放代码、合成测试和本清单。原始逐笔与报价事件只进已授权私库 `uscrecycling-bit/sqrc-data`。

## 1. 数据门（先于 M01–M04 真实数据验证）

| 门 | 规则 | 失败时 |
|---|---|---|
| 因果报价 | 只用 `quote_ts <= execution_ts` 且年龄 ≤ 1500ms 的原始 NBBO | 方向 UNKNOWN |
| 成交后报价 | 只进 `post_trade_quote`，不进原始 `bid/ask/quote_ts` | 实时方向不用 |
| 早报价迟收到 | `quote_ts <= trade_ts` 但 `quote_received_at > trade_received_at` | `EARLY_QUOTE_LATE_RECEIVE`，方向不用 |
| 过期 / 锁价 / 交叉 | STALE / LOCKED / CROSSED | 方向 UNKNOWN |
| EWMA / 合成 | 只进 `ewma_quote` | 不填原始 NBBO |
| 小腿 | 订阅名单内多腿/带股票成交不设单腿 $200k/$1M 门槛；整票过滤在重建之后 | 展示 CSV 仍按旧门槛 |
| 事件键 | 有 `trade_id` 用原生 ID；否则 `venue+source+sequence+occurrence_index` | 不可辨重复打标，不静默覆盖 |
| 缺失 | 交易所、complex id、IV、Greeks、OI 不可用则 NULL + 原因 | 不补造 |
| 权重 | 研究权重 0.0 | 不改正式权重 |

准确率：无授权真值时必须报 N/A。覆盖率 ≠ 准确率。

## 2. 字段映射

| ChatGPT 要求字段 | 来源 | 落盘键 | 可空 | Alpaca 边界 |
|---|---|---|---|---|
| symbol / underlying / root / expiry / strike / right | OCC 代码 `option_flow.parse` | OCIM JSONL / `option_ocim_trades` | 非标准合约为 NULL + `NONSTANDARD_OCC` | 只解析标准 OCC |
| multiplier / adjusted deliverable / settlement | 标准合约默认 100；调整交割未知 | `multiplier`, `adjusted_deliverable`, `settlement` | 调整项 NULL | Alpaca 免费档不提供调整交割明细 |
| price / size / premium | 逐笔 `p`,`s`；premium=`p*s*multiplier` | 同名 | 否 | OPRA trades |
| trade_id / sequence | 逐笔 `i` / `q`（若有） | `trade_id`, `sequence` | 无则 NULL + `TRADE_ID_UNAVAILABLE` | REST/WS 经常不给稳定 trade id |
| exchange | 逐笔 `x` | `exchange` | NULL + `EXCHANGE_UNAVAILABLE` | 有则记录 |
| condition 原文 + flags | 逐笔 `c` | `condition`, `condition_flags` | 可空字符串 | 条件码 ≠ 原生组合 ID |
| native_complex_id | 无 | `native_complex_id=null`, `native_complex_id_available=false` | 恒 NULL | Alpaca 不提供 |
| execution_ts / report_ts / received_at | 成交 `t`；报告时间若有；本机接收 ns | 纳秒整数 | `report_ts` 常 NULL | CSV 仍截到毫秒；归档保留 ns |
| cancel / correction / late / duplicate | 条件码 + 接收延迟 + occurrence | `is_cancel` 等 | 否（布尔） | 被撤销原单可能仍在流里 |
| bid / ask / bid_size / ask_size / quote_ts | 成交前因果 NBBO | 原始栏仅 `CAUSAL_OK` | 否则 NULL | `quotes/latest` 与 snapshots `latestQuote` |
| quote_received_at | 本机收到报价的 ns | `quote_received_at` | 可 NULL | 源不提供接收时间 |
| quote_age_ms | `execution_ts - quote_ts` | `quote_age_ms` | 无报价 NULL | |
| quote_quality | 本模块 | `CAUSAL_OK/MISSING/FUTURE/STALE/CROSSED/LOCKED` | 否 | |
| post_trade_quote | 成交后快照 | 独立对象 | 可 NULL | 只诊断 |
| ewma_quote | 录制端 EWMA | 独立对象 | 可 NULL | 非原始 NBBO |
| quote events ±2s | 每秒 `quotes/latest` 环 | `option_ocim_quotes` | 未轮询到则缺 | 非全市场连续 Level1 |
| underlying_price / IV / Greeks | snapshots `impliedVolatility`/`greeks`；正股现价 | 同名 | NULL + 原因 | 无则不估算、不用 0.3 日 0DTE 代理 |
| oi / oi_asof / oi_available_at | 前一日 OI；日期 ≥ 当日丢弃 | 同名 | NULL | 盘中不用当日未公布收盘 OI |
| structure/aggressor/position confidence | 录制阶段未分类 | 多为 NULL | 是 | 分类属 M01–M04，本 PR 不调参 |
| event_key | `option_sides.event_key` | `event_key` | 否 | 旧 CSV 仍用 `sides.key` |
| coverage | 录制计数 | `option_ocim_quality.coverage` | 是 | 不假定全市场完整 |

Level2 / COB / 原生组合 NBBO：未授权或不存在，明确缺失。

## 3. 归档

私库目录（旧 19 列 CSV 不改、不覆盖校验失败的旧文件）：

- `option_ocim_trades/<day>.parquet`，超过分片上限时改为 `<day>.part001.parquet`、`<day>.part002.parquet`…
- `option_ocim_quotes/<day>.parquet`（同样可分片）
- `option_ocim_match/<day>.parquet`（同样可分片）
- `option_ocim_combos/<day>.parquet`（同样可分片）
- `option_ocim_quality/<day>.json` + `<day>.manifest.json`（`schema_version` + `format` + SHA-256；manifest 列出实际文件名、分片校验和与总行数）

写入原子、Parquet + zstd（level 9）、按日幂等。嵌套字段（`condition_flags`、`companion_legs`、`data_quality`、`post_trade_quote`、`ewma_quote`、`residual`）以 JSON 字符串落盘，读回后与原始 dict/list/None/int/float/bool 一致；纳秒 `execution_ts` 保持 int64。小日仍写单个 `<day>.parquet`。单文件压缩后超过 45 MB 时按实测压缩大小分片，每片严格小于 50 MB。同一天若仍是旧的 `<day>.jsonl.gz` 或 `<day>.partNNN.jsonl.gz`，先读出全部旧行再合并去重，写成 Parquet 后删除旧 gzip，避免重复。读取按 `.parquet` → `.partNNN.parquet` → `.jsonl.gz` → `.partNNN.jsonl.gz`，残缺盘口不能盖掉 `CAUSAL_OK`。`write_day_jsonl` / `read_day_jsonl` 仍保留。`option-sides.yml` 日程不改。`option-trades-store.yml` 安装 `pyarrow`，不改 cron。

## 4. 已知阻塞（如实）

1. Alpaca 无经验证的 native complex order id / 组合 NBBO。  
2. 历史日在报价时间列出现前，大量行没有 quote_ts。  
3. SPX/SPXW/VIX 免费 OPRA 常见 0/0 盘口。  
4. 无授权主动方向标签，准确率 N/A。  
5. 1 天 artifact 过期后，只能靠当日已写入私库的 OCIM 归档；若当日 store 失败，不能事后补历史报价。
