# moomoo（Futunn）MCP 只读接入说明 —— 给 ChatGPT / Codex（2026-12-18，Claude）

用户要求：**只读行情、不开交易、不新增付费**。Claude 已在 claude.ai 通过“Futunn MCP”连接器接通，以下为实测结果。

## 地址与连接
- **富途牛牛账户用 `https://mcp.futunn.com/mcp`**（Claude 已接的“Futunn MCP”即此服务）；moomoo 账户用 `https://mcp.moomoo.com/mcp`。都是 Streamable HTTP。以用户 claude.ai「设置 → 连接器」显示的地址为准。
- 认证：OAuth 2.1。**每个客户端各自用同一 moomoo 账户授权**，不共用令牌、不把令牌写进仓库或日志。
- **授权页只勾 `quote:read`**；`quote:write`（自选股）、`trade:read`（账户/持仓）、`trade:write`（下单）一律不勾。
- 令牌：访问令牌约 2 小时，自动刷新；默认 14 天不用失效；可在 moomoo 控制台撤销。
- ChatGPT：开发者模式 → 自定义连接器 → URL `https://mcp.futunn.com/mcp`，认证 OAuth。
- Codex CLI / 桌面：`codex mcp add futunn --url https://mcp.futunn.com/mcp`，按提示授权。
- **Codex 云端任务 / GitHub Actions 不能交互授权**：走 REST + 刷新令牌（`scripts/moomoo_auth.py` 由用户在电脑上运行一次，结果存 GitHub Secrets `MOOMOO_CLIENT_ID`、`MOOMOO_REFRESH_TOKEN`）。

## 实测可用的只读接口（2026-12-18 收盘后，US.NVDA）
| 接口 | 结果 |
|---|---|
| `quote_stock_quote` | ✅ 收盘价、盘前盘后、夜盘 |
| `quote_history_kline` | ✅ 日/分钟 K，每次 ≤370 根，可翻页 |
| `quote_rt_ticker` | ✅ 最近 ≤750 笔逐笔（含方向字段） |
| `quote_capital_flow_history` | ✅ 主力/超大/大/中/小单净流入，日/周/月，≤1000 条 |
| `quote_short_interest` | ✅ 半月度卖空持仓、回补天数 |
| `quote_daily_short_volume` | ✅ 场内卖空量（不含暗池） |
| `quote_option_expiration_date` | ✅ 期权到期日（月/周/季） |
| `quote_unusual_capital` | ✅ 近 N 天资金异动摘要 |
其他 `quote_*`（期权链、IV、排行、筛选、机构持仓、内部人、财务、宏观）按同样方式可用。

## 禁止
- 不调用 `account_*`、`trading_*`、`sim_trade_*`、`crypto_account_*`、`quote_modify_user_security`。
- moomoo 原始数据（逐笔、原始资金流）**不提交公开库**，只提交派生汇总；回测主数据仍是 Alpaca，moomoo 只做核对和补充（CLAUDE.md“数据单源”）。
- 不新增任何付费订阅；可用数据范围取决于用户 moomoo 账户现有行情权限。
