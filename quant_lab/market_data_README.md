# SQRC看盘行情适配器

观察用，权重 0.0。不构成投资建议。页面和分析层只依赖 `quant_lab.market_data.MarketDataAdapter`：

- `stream_trades`
- `stream_quotes`
- `historical_trades`
- `historical_quotes`

用环境变量 `SQRC_MARKET_DATA` 选择实现。缺省或不设时走 `alpaca`，现有行为不变。

## 现有 Alpaca 实现

`quant_lab.market_data_alpaca.AlpacaMarketDataAdapter` 包住当前 REST 取数。盘中 OPRA / SIP 流仍走原来的 `LiveQuoteEngine` 和 `Tape` 轮询。REST 请求一律经过 `quant_lab.alpaca_rate_budget` 令牌桶。

免费档注意：

- OPRA websocket 登录可能返回 409 `insufficient subscription`，这时应退避并在页面 / `/api/stream_health` 写明权限问题，不要热循环重连。
- REST 默认 ≤180 次/分钟，给暗池回补留预留份额。
- 股票实时只有 IEX，websocket 上限 30 个代码。
- 完整 SIP 历史（含暗池 / TRF）只对 15 分钟以前的数据可用。

## 以后接 ThetaData（Theta Terminal）

不要在本仓库实现付费接口。以后若用户批准订阅，按下面接线即可，不必改 UI：

1. 本机启动 Theta Terminal（Java），默认 REST `http://127.0.0.1:25503/v3`。现有日终客户端在 `quant_lab/thetadata.py`，那是研究用 EOD，不是看盘直播。
2. 新建真正的 `ThetaDataMarketDataAdapter`（替换现在的 stub）：
   - `stream_trades` / `stream_quotes`：连 Terminal 的 websocket 或轮询 `/v3` 批量接口，把字段映射成看盘内部的 `symbol/price/size/time/bid/ask/quote_ts`。
   - `historical_trades` / `historical_quotes`：用 Terminal 历史接口；没有报价就返回空列表，方向必须是 `?`，不准补造。
3. 钥匙只放本机环境或 Theta Terminal 的 `creds.txt`，不写进仓库、日志或 Discord。
4. 设 `SQRC_MARKET_DATA=thetadata` 后重启 8765。未实现前该值会明确报 stub 错误，不会静默退回乱数据。

Schwab / Tradier 同样：实现这四个方法，在 `get_adapter()` 里登记名字。UI、方向规则（#401）、大单门槛都不用改。

原始逐笔只留本机或获准私库，不进公开库。
