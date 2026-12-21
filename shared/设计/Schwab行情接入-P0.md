# Schwab 免费行情接入 P0（2026-12-20）
用户要求接通 Schwab API。当前未取得账户授权，不代表上线。按 AGENTS.md 与 shared/给ChatGPT的说明.md 由 Claude/Codex 实现、Claude 审核；ChatGPT 独立验收。

## 目标
只读 market data，零新增订阅，不触碰账户、持仓、订单、交易接口。不替换 Alpaca 既有训练主源，不改权重、策略或自动交易。用于交叉验证实时股票/ETF报价、分钟及日线、当前期权链，并在许可明确后积累历史快照。
官方入口：https://developer.schwab.com/products/trader-api--individual
非官方 SDK 文档：https://schwab-py.readthedocs.io/en/stable/client.html
OAuth：https://schwab-py.readthedocs.io/en/stable/auth.html

## 用户授权（必须由用户完成）
注册 Individual Developer，申请 Trader API – Individual、Market Data Production，等待 Ready for Use。确认个人行情授权、交易所许可、存储/训练/派生数据展示条款；只申请数据功能，如门户要求额外产品，先确认权限而非默认开通。回调 URL 与应用注册严格匹配（例如私有本地 HTTPS 回调）。用户在可信私有环境填入 App Key/Secret，完成 OAuth 登录；不要在聊天、仓库、日志中贴密钥、授权码或 token。现有公开 GitHub Actions secrets 不适合直接保存不断刷新的 token 文件，优先单一私有运行器加加密/受限权限 token 存储；如后续迁移到 GitHub Actions，需单独设计持久化、并发锁和秘钥管理。文档显示 refresh token 通常 7 天过期，提前 24 小时提示重新授权，禁止自动化账号登录或绕过 MFA。

## Claude/Codex 实施合同
1. 独立只读适配器（建议 quant_lab/data_sources/schwab.py；具体路径沿用现有数据层），采用官方 REST 或明确版本的 schwab-py，固定允许的 HTTP GET 行情接口：quotes、pricehistory、chains；OAuth token 交换独立处理。无交易、账户接口。
2. 先试 TSLA、SPY、QQQ、NVDA，SPX 等指数代码需核验供应商符号映射；先 REST 再考虑 WebSocket。默认禁用，明确授权和配置后才可启用；设置速率限制、超时、指数退避，401/403/429 单独状态，缺失留空，不把缓存当实时。WebSocket 订阅范围及许可按实际授权验收。
3. 标准化：symbol、provider=schwab、exchange_time（UTC）、received_at、is_delayed（未知则 unknown）、source/entitlement、OHLCV、bid/ask/last；期权链含合约标识、到期、执行价、put/call、bid/ask、volume、open_interest、IV、delta/gamma/theta/vega，字段缺失为 null。区分 OI 更新日期与盘中成交量；不把 OI 当实时资金流，不把期权报价推断为机构交易方向。不把 GEX 估算当真实经销商头寸。
4. 按许可配置私有快照存储（未确认许可则不持久化）。不把原始数据放到公开仓库、Pages、Discord、Actions artifact 或日志；派生数据也必须明确许可才发布。机构数据中心仅显示允许的状态元数据，不展示账号、原始报价、token；状态为未配置/待授权/已验证/延迟/过期/接口失败，未授权不可显示已接通。
5. 不承诺历史期权链、完整逐笔或暗池专用数据；日线复权、交易时段、时间戳单位、历史深度需实测；现有训练样本不混入未核验源。P0 不增加任何交易信号。

## 验收
- mock tests: missing creds, 401/403/429, timeout, stale/delayed, malformed payload, option missing Greeks/OI, timezone, symbol mapping, no secret leakage, no trading endpoints.
- 用户授权后真实只读测试：4 个报价、至少 1 个日线/分钟接口、TSLA/SPY 期权链；记录北京时间无关，统一 UTC 和美东交易日、HTTP 状态、覆盖率、延迟标记和最近成功时间。与同一交易时段的 Alpaca 对照价格/时间差，异常明示；休市不假装实时成交。口径/许可无法验证则保留禁用。
- Claude 复核全量 pytest；只在真实数据接口成功、权限确认、数据来源状态可见后标记已接通。失败保留 Alpaca 生产逻辑，不默默切换。
- 本文仅设计交接，尚未提交运行代码或执行 API 实测。
