# 开源学习：Alpaca-py / Cryptofeed / NautilusTrader → SQRC 录制层

日期：2026-12-29  
范围：SQRC-OIE **O01**（期权大单录制）与数据中心 SSD。录制 / 数据层先于方向分类。  
框架：已读 `shared/设计/SQRC-V3.0-统一框架.md` @ `28c90575a`（rebase 后的 main）。本文件不改框架、不改正式权重。`PRODUCTION_WEIGHT = 0.0`。  
性质：研究对照。观察用，不构成投资建议。

对照源码（浅克隆当日 HEAD，不是只读 README）：

| 项目 | commit | 日期 |
|---|---|---|
| [alpaca-py](https://github.com/alpacahq/alpaca-py) | [`d25b645fad5ca327d750e3c0bd63c0591f59ed46`](https://github.com/alpacahq/alpaca-py/commit/d25b645fad5ca327d750e3c0bd63c0591f59ed46) | 2026-12-28 |
| [cryptofeed](https://github.com/bmoscon/cryptofeed) | [`f7905b05aca8c3b18d9990e304efa047bc19d01a`](https://github.com/bmoscon/cryptofeed/commit/f7905b05aca8c3b18d9990e304efa047bc19d01a) | 2026-12-28 |
| [nautilus_trader](https://github.com/nautechsystems/nautilus_trader) | [`7571bc7f61d012c77d17a4fa591ce016ae32b666`](https://github.com/nautechsystems/nautilus_trader/commit/7571bc7f61d012c77d17a4fa591ce016ae32b666) | 2026-12-29 |

SQRC 已读：`scripts/live_window.py`（8765）、`scripts/option_side_recorder.py`（含 `_ocim01_capture`）、`quant_lab/live_tape.py`、`quant_lab/live_nbbo.py`、`quant_lab/recorder_nbbo.py`、`quant_lab/ocim_v3/recording.py`、`quant_lab/ocim_v3/archive.py`、`.github/workflows/option-trades-store.yml`、`scripts/dark_trades_store.py`、`quant_lab/arctic_store.py`。

不重复：已合入 main 的 [#365](https://github.com/uscrecycling-bit/git/pull/365) CSP 影子方向、[#366](https://github.com/uscrecycling-bit/git/pull/366) Cryptofeed Binance 录制；仍开放的 [#367](https://github.com/uscrecycling-bit/git/pull/367) 单腿方向 / 报价缓存持久化 / 预热 / REST snapshot。另有 WinSW、zstd 压缩录制（含去掉 `companion or True`）、Pandera、Perspective、Lightweight Charts 在做。本文件只对照录制层缺口。

---

## 0. 一句话

三家都把「交易所时间」和「本机收到时间」分开存，断线要能发现缺口，原始流要能按同一套组件重放。SQRC 云端录制已有成交 `execution_ts` / `received_at` 和因果门 `quote_ts <= execution_ts`，但报价收到时刻经常没写进 OCIM-01；8765 报价环第二格以前写的是行情时间不是本机收到时间；OPRA 流断线固定睡 3 秒、缺口只记次数不记窗口。本 PR 只补这三处里风险最低的两处：双时间戳落到 OCIM-01，以及断线缺口日志 + 指数退避。

---

## 1. Alpaca-py：实时期权成交和报价

SQRC **没有**引用 `alpaca-py` 包。云端录制自己用 `websocket-client` + `msgpack` 连 `wss://stream.data.alpaca.markets/v1beta1/opra`。8765 **故意不用**这条流，只 REST 轮询，把唯一 OPRA 连接留给 GitHub 录制。SQRC BOT（8767）不直连 Alpaca。

### 1.1 值得学的具体技术

| 技术 | 源码 | SQRC 现状 |
|---|---|---|
| `OptionDataStream` 订 `trades` / `quotes`，feed=`opra` | [`alpaca/data/live/option.py` `OptionDataStream`](https://github.com/alpacahq/alpaca-py/blob/d25b645fad5ca327d750e3c0bd63c0591f59ed46/alpaca/data/live/option.py) | 录制器手写 auth / subscribe；同一条连接上再订最多 1000 个报价合约（`QUOTE_WS_BUDGET`） |
| 连接头 `Content-Type: application/msgpack`，整帧 `msgpack.unpackb` | [`websocket.py` `_connect` / `_consume`](https://github.com/alpacahq/alpaca-py/blob/d25b645fad5ca327d750e3c0bd63c0591f59ed46/alpaca/data/live/websocket.py) | 已做：`Content-Type: application/msgpack`，`msgpack.unpackb(ws.recv())` |
| 默认 `ping_interval=10`、`ping_timeout=180`、`max_queue=1024` | 同上 `__init__` | 录制器用同步 `websocket.create_connection(..., timeout=30)`，超时才 `ws.ping()`。没有独立 ping 线程 |
| 可选 `data_timeout`：一段时间没有**行情**帧就当哑连接重连；订阅确认 / error **不**刷新时钟 | `_consume`、`_is_market_data` | 没有。30 秒没消息只 ping，不断开 |
| 指数退避 + equal jitter，1s→30s；真正收到行情才把 retries 清零 | [`alpaca/common/utils.py` `reconnect_delay`](https://github.com/alpacahq/alpaca-py/blob/d25b645fad5ca327d750e3c0bd63c0591f59ed46/alpaca/common/utils.py)、`_drive_run` | **本 PR 前**：失败后固定 `time.sleep(3)`。单连接被拒时容易打成重连风暴 |
| 订阅消息超过 32768 字节拆帧 | `_send_subscribe_msg` `_max_frame_size` | 报价订阅一次 `packb` 整包发出。1000 个 OCC 代码通常小于 32KB，但没有拆帧 |
| 动态 subscribe / unsubscribe，handlers 按 channel+symbol | `_subscribe` / `_unsubscribe` | 已有 `sync_quote_subscriptions`，同一条 OPRA 连接，不新开第二条 |
| REST：`get_option_latest_quote`、`get_option_snapshot`、分页 trades | [`alpaca/data/historical/option.py`](https://github.com/alpacahq/alpaca-py/blob/d25b645fad5ca327d750e3c0bd63c0591f59ed46/alpaca/data/historical/option.py) | 录制器 `/quotes/latest` 每秒、snapshots 预热；8765 REST 轮询成交。#367 在做 snapshot 回退，不在本 PR 重做 |
| REST 429 重试 | [`alpaca/common/rest.py` `_request`](https://github.com/alpacahq/alpaca-py/blob/d25b645fad5ca327d750e3c0bd63c0591f59ed46/alpaca/common/rest.py) | `alpaca_data._get` 对 429/5xx 退避；录制器按需 snapshot 把 429 记进 `coverage["http_429"]`，该笔记 missing，不编造 |
| Trade 模型保留交易所 `timestamp`、`id`、`conditions` | [`alpaca/data/models/trades.py`](https://github.com/alpacahq/alpaca-py/blob/d25b645fad5ca327d750e3c0bd63c0591f59ed46/alpaca/data/models/trades.py) | OCIM-01 已写 `execution_ts`、`trade_id`、`condition`。Alpaca 期权成交消息**没有**加密所那种连续 sequence；`sequence=msg.get("q") or msg.get("sequence")` 多数时候是空的，这是源数据限制，不是漏写字段名 |

### 1.2 缺口表

| 项 | SQRC 今天 | Alpaca-py | 具体改动 |
|---|---|---|---|
| 重连间隔 | 固定 3 秒 | 1–30s 指数退避 + jitter | **本 PR**：`reconnect_delay` |
| 哑连接 | 超时只 ping | `data_timeout` 强制重连 | 后续：开盘后若 N 秒无 `t`/`q` 则重连并记缺口 |
| ping | 30s 超时才 ping | 10s 间隔 | 后续：连接参数对齐，避免中间设备掐线 |
| 客户端库 | 自写同步循环 | asyncio `DataStream` | 不急着整库替换；先把缺口日志和退避补上。整库替换要单独评估 GitHub Actions 同步线程模型 |
| 订阅拆帧 | 整包发送 | 32KB 拆帧 | 后续：报价名单接近上限时再做 |
| 原始 msgpack 落盘 | 不存原始帧 | SDK 可 `raw_data=True` 把原始 dict 交给回调 | 后续：见 Cryptofeed 原始录制。公开日志仍禁止代码和价格 |

---

## 2. Cryptofeed：原始盘口录制和回放

#366 已把 Cryptofeed **接到 Binance** 并合入 main。那是加密货币独立进程，和本文件的「把 Cryptofeed 的录制/回放机制用到 OPRA」不是同一件事。本 PR 不改 cryptofeed 依赖，不碰 8765 `/api/crypto`。

### 2.1 值得学的具体技术

| 技术 | 源码 | SQRC 现状 |
|---|---|---|
| 每个回调同时给交易所时间和 `receipt_timestamp` | [`feed.py` `callback` / `book_callback`](https://github.com/bmoscon/cryptofeed/blob/f7905b05aca8c3b18d9990e304efa047bc19d01a/cryptofeed/feed.py) | 云端成交有 `received_at`；报价环 `seen` 第二格是本机 `time.time_ns()`。OCIM-01 的 `quote_received_at` 以前经常空着 |
| 后端写出时保留 `timestamp` + `receipt_timestamp` | [`backends/backend.py`](https://github.com/bmoscon/cryptofeed/blob/f7905b05aca8c3b18d9990e304efa047bc19d01a/cryptofeed/backends/backend.py) | OCIM-01 schema 已有 `quote_received_at` / `trade_received_at`，写入路径没填满 |
| 原始 WS/HTTP 进 PCAP，带 ns 时间、连接序号、订阅元数据 | [`capture/recorder.py` `PcapRecorder`](https://github.com/bmoscon/cryptofeed/blob/f7905b05aca8c3b18d9990e304efa047bc19d01a/cryptofeed/capture/recorder.py) | 没有原始帧。只有解析后的 sides.enc / OCIM JSONL / 报价事件（内存最多约 2 万条，重启后靠 sidecar） |
| 回放按到达时间合并多路流，可 fast / realtime | [`capture/playback.py` `PlaybackCoordinator`](https://github.com/bmoscon/cryptofeed/blob/f7905b05aca8c3b18d9990e304efa047bc19d01a/cryptofeed/capture/playback.py) | 8765 有历史回看，但是 REST 再拉，不是「当时那条连接上的字节」重放 |
| L2：先 snapshot，再按 `U`/`u` 接 delta；缺口则丢书重拉 | [`exchanges/binance.py` `_check_update_id`](https://github.com/bmoscon/cryptofeed/blob/f7905b05aca8c3b18d9990e304efa047bc19d01a/cryptofeed/exchanges/binance.py) | OPRA 给的是 NBBO 快照，不是可校验 checksum 的 L2。不能把 Binance 序号逻辑硬套到期权盘口 |
| 交叉盘口连续 N 次才报错 | `Feed.book_callback` `CROSSED_BOOK_TOLERANCE` | OCIM-01 已把 CROSSED / LOCKED 标出来，不当 CAUSAL_OK |
| 连接统计：reconnects、watchdog、last_message | [`connection.py` `ConnectionStats`](https://github.com/bmoscon/cryptofeed/blob/f7905b05aca8c3b18d9990e304efa047bc19d01a/cryptofeed/connection.py) | 只有 `drops` 次数和 Discord「断线超过 1 分钟」 |
| HTTP 429 读 `Retry-After` | `connection.retry_after` | `alpaca_data._get` 用固定指数睡眠，不读 Retry-After |
| FeedHandler 可 `record=` 打开原始录制 | [`feedhandler.py`](https://github.com/bmoscon/cryptofeed/blob/f7905b05aca8c3b18d9990e304efa047bc19d01a/cryptofeed/feedhandler.py) | 无对等开关 |

### 2.2 缺口表

| 项 | SQRC 今天 | Cryptofeed | 具体改动 |
|---|---|---|---|
| 双时间戳 | 成交有；报价收到时刻常空 | 每条消息都有 | **本 PR**：云端从 `seen` 回填 `quote_received_at`；8765 环上改记本机收到时刻并写入 OCIM-01 |
| 原始帧 | 无 | PCAP + meta | 后续：本机/私库滚动原始 msgpack，密钥帧不落盘。公开库不放原始逐笔 |
| 回放 | REST 历史 + sidecar | 同一 Feed 吃录制字节 | 后续：先能按 `received_at` 重放 OCIM JSONL；原始帧回放更后 |
| 序号缺口 | OPRA 无连续 book sequence | `U`/`u` 或 checksum | 期权侧改为「断线窗口 + REST sweep 是否补回」。不要假装有 Binance 序号 |
| 断线窗口 | `drops += 1`，sweep 回看 130 秒 | 连接 ordinal、resumed 标记 | **本 PR**：`gaps[]` 记断开/恢复 ns、最后一笔成交的交易所时间和收到时间 |

---

## 3. NautilusTrader：存储、时间戳匹配、历史重算

### 3.1 值得学的具体技术

| 技术 | 源码 / 文档 | SQRC 现状 |
|---|---|---|
| 每条数据强制 `ts_event`（事件发生）和 `ts_init`（进入系统），纳秒 | [`docs/concepts/data/quote_tick.md`](https://github.com/nautechsystems/nautilus_trader/blob/7571bc7f61d012c77d17a4fa591ce016ae32b666/docs/concepts/data/quote_tick.md) | OCIM-01 字段名是 `execution_ts`/`quote_ts` 对 `received_at`/`quote_received_at`。语义接近，但写入不全 |
| 回放可用 `ts_init` 排序，避免交易所时间回拨 | 文档例：FinFeed loader 用 receipt 做 `ts_init` 且保证不回拨 | 因果匹配用 `quote_ts <= execution_ts`（交易所时间）。这是对的。收到顺序另用双时间戳检查「早报价晚到」 |
| `ParquetDataCatalog`：Arrow schema、UTC ns、zstd、按类型分文件 | [`docs/concepts/data/catalog.md`](https://github.com/nautechsystems/nautilus_trader/blob/7571bc7f61d012c77d17a4fa591ce016ae32b666/docs/concepts/data/catalog.md) | OCIM 日归档已是 zstd Parquet 分片（# 近期 PR）。ArcticDB 是可重建查询缓存（#364），正本仍是私库 Parquet/CSV |
| 回测与实盘共用策略/引擎组件，时钟不同 | [`docs/concepts/live.md`](https://github.com/nautechsystems/nautilus_trader/blob/7571bc7f61d012c77d17a4fa591ce016ae32b666/docs/concepts/live.md)、[`architecture.md`](https://github.com/nautechsystems/nautilus_trader/blob/7571bc7f61d012c77d17a4fa591ce016ae32b666/docs/concepts/architecture.md) | 方向分类：8765 与云端录制大体同函数，但 8765 走 REST、云端走 WS，收到时钟不同。#365 在做 CSP 影子对照，不在本 PR |
| 期权链比较先 `ts_event` 再 `ts_init` | [`docs/concepts/options.md`](https://github.com/nautechsystems/nautilus_trader/blob/7571bc7f61d012c77d17a4fa591ce016ae32b666/docs/concepts/options.md) | 报价匹配只看 `quote_ts`。收到顺序用于质量标记，不改因果门 |

### 3.2 缺口表

| 项 | SQRC 今天 | Nautilus | 具体改动 |
|---|---|---|---|
| 双时间戳写全 | schema 有，路径漏填 | 类型上强制 | **本 PR** |
| 存储 | 盘中 JSONL + 加密快照；收盘 Parquet | 全程 catalog | 盘中仍 JSONL 合理。后续：盘中滚动 Parquet 要单独评估 8765 内存 |
| 确定性重算 | 归档可读，但缺原始到达序 | 同一引擎吃 catalog | 后续：用 OCIM-01 的 `trade_received_at` 排序重放分类；须等双时间戳填满 |
| 实盘=回测组件 | 两套入口 | 一套 kernel | 大改，单独立项。#365 只做影子对照 |

---

## 4. SQRC 录制路径（对照后的事实）

1. **云端 `option_side_recorder.py`**：全市场 OPRA 成交 `trades: ["*"]`；大单再取报价。`handle` 里成交 `received_at=time.time_ns()`。报价 WS / REST 进入 `seen[symbol] = ([bid, ask, quote_ts], recv_ns)`。`before()` 用 `quote_ts` 和收到时间做 2 秒窗，但以前不把 `recv_ns` 交给 OCIM-01。`_ocim01_capture` 读 `stored.quote_received_at`，而 `_store` 以前不写这个键，所以云端 OCIM 行上经常是空的。`quote_quality` 在缺少收到时刻时**跳过**「早报价晚到」检查。
2. **8765 `live_tape.py`**：REST 轮询。`record_ocim01_trades` 写了成交 `received_at`，以前不写 `quote_received_at`。`snap()` 把报价环第二格写成 `market_ns`（行情时间最大值），**不是**本机收到时间。因果查找本来就不使用第二格，所以改第二格不会改变 `quote_ts <= trade_ts`。
3. **归档**：`option-trades-store.yml` 调 `option_trades_store.py` / tickets / OCIM archive / 暗池 / OI。OCIM 已 Parquet+zstd。暗池存档是日 CSV，方向链见 `dark_side_resolve`。原始授权逐笔不进公开库。
4. **`companion or True`**：当前 main 的 `_ocim01_capture` 仍在，名单内几乎每笔都留。按协调约定本 PR 不动，留给正在删它的任务。

---

## 5. 按影响排序的改动清单

评分维度：零丢失、时间戳正确、OCIM-01 完整、存储效率、确定性重放。

| 优先级 | 改动 | 影响 | 风险 | 本 PR |
|---|---|---|---|---|
| 1 | OCIM-01 每条成交/所用报价写齐交易所时间 + 本机收到时间；收到顺序参与质量门 | 时间戳、完整性、重放 | 低：只补已有字段 | **做** |
| 2 | OPRA 断线记缺口窗口（断开/恢复 ns、最后成交双时间戳）+ 指数退避重连 | 零丢失可审计 | 低：不改订阅协议 | **做** |
| 3 | 开盘后 `data_timeout`：长时间无行情帧则重连 | 零丢失 | 中：阈值要避开清淡时段 | 后续 |
| 4 | 原始 msgpack 滚动落盘（去掉 auth 帧），供回放 | 零丢失、重放 | 中高：体积、密钥、公开日志 | 后续 |
| 5 | 用 `trade_received_at` 做确定性重放，和实盘同一分类函数 | 重放 | 中：依赖 1 填满 | 后续；#365 是方向影子，不是原始回放 |
| 6 | ping 间隔、订阅拆帧、REST Retry-After | 连接稳定 | 低到中 | 后续 |
| 7 | 盘中 Parquet 滚动 / 原始帧压缩 | 存储 | 中：与进行中的 zstd 任务重叠 | 不做 |
| 8 | 引入完整 Nautilus catalog 或整库换 alpaca-py | 长期架构 | 高 | 不做 |
| 9 | Cryptofeed Binance 原始盘口 | 加密货币 | — | #366 已合入，不重复 |
| 10 | 单腿方向、报价缓存落盘、REST snapshot | 分类覆盖 | — | #367，不重复 |

---

## 6. 本 PR 实际改动

- `quant_lab/live_nbbo.py`：`lookup_causal_quote_with_recv`，因果规则不变。
- `quant_lab/live_tape.py`：报价环第二格改为本机收到 ns；OCIM-01 写入 `quote_received_at` / `trade_received_at`。仅当环上报价就是实际采用的那一档才填写收到时刻，避免 REST 回退报价配错时钟。历史回放若成交收到时刻贴近 `execution_ts`、报价收到时刻却是墙上时钟，不把两套时钟混进「早报价晚到」判定。
- `scripts/option_side_recorder.py`：从 `seen` 回填 `quote_received_at`；成交收到时刻按 key 保留，避免后补报价时改写；`gaps` 写入 sides 状态；重连用 alpaca-py 同款退避。公开日志仍不写代码和价格。
- `quant_lab/ocim_v3/recording.py`：合并行时不丢掉已有收到时刻。
- 测试：`tests/test_recording_dual_timestamps.py`。

未改：冻结文件、正式权重、8767、方向规则、`companion or True`、归档 workflow、#365/#366/#367 的范围。

---

## 7. 局限

- 对照基于上述三个 commit 的源码阅读，没有在本 VM 连真实 OPRA 或重放私库原始带。
- Alpaca OPRA 成交没有加密所式连续序号，缺口检测只能靠断线窗口和 REST sweep，不能做 checksum。
- 8765 的「收到时间」是本机 REST 返回时刻，含轮询延迟，不能当成交易所网关时间。
- 本 PR 不把 `gaps` 送进私库归档表；先留在 sides 状态里，避免和归档任务抢 schema。
- 未在 Windows 家用机上跑 8765。
- 观察，0 票，不构成投资建议。
