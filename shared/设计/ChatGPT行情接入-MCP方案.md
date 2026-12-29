# ChatGPT 独立行情接入：远程 MCP 方案（待审核，未部署）
日期：2026-12-23（ET）。只做了可行性检查和小测试，没有建服务、没有改工作流、没有新密钥。

## 1. 结论
**免费部署可行，但有两个前提要先确认：**
1. 用户的 ChatGPT 账号能添加自定义 MCP。各来源对 Plus 的说法互相矛盾，必须用户自己打开 chatgpt.com/plugins → “+” → 看有没有 “Add custom MCP server”。没有这个选项，后面都不用做。
2. 换成轻量加密。现有客户端每次生成 RSA-3072，本机实测约 226 毫秒；Cloudflare Workers 免费版每次请求只有 10 毫秒 CPU。改用 P-256（ECDH）约 0.8 毫秒，仍是“每次一对临时密钥”。

**不部署也能先用：** ChatGPT 的 GitHub 连接已有私库 `sqrc-data` 权限，里面 `live/latest.csv`（5 分钟）、`live/big_orders.md`（30 分钟）、日线、资金、期权都能直接读。MCP 多出来的只有“随时指定股票、当场取数”。

## 2. 结构
```mermaid
flowchart LR
  C["ChatGPT"] -->|"OAuth 登录"| W["Cloudflare Worker<br/>MCP 接口（免费版）"]
  W -->|"只启动 alpaca-live.yml"| G["GitHub Actions"]
  G -->|"现有 Secrets 里的钥匙"| A["Alpaca 行情"]
  G -->|"加密结果进日志"| W
  W -->|"解密后返回"| C
```
Alpaca 钥匙始终只在 GitHub Secrets，不进 Cloudflare，也不给 ChatGPT。

## 3. 工具（全部标 `readOnlyHint`）
| 工具 | 作用 | 对应现有 mode |
|---|---|---|
| `start_market_overview` | 大盘、重点股、暗池大单、期权大单 | `now` |
| `start_money_flow` | 今日资金方向 | `flow` |
| `start_bars(symbol)` | 单只股票 K 线 | `bars` |
| `get_result(job_id)` | 取结果；没跑完返回“还在跑” | — |

分两步是因为一次运行实测约 1–3 分钟（最近 12 次为 56–184 秒，多数约 60 秒），一次调用等不了这么久。

## 4. 认证和权限
- **ChatGPT → Worker：** OAuth 2.1 + PKCE，支持动态客户端注册；登录用 GitHub，**只允许 `uscrecycling-bit` 这一个账号**，其他人登录直接拒绝。
- **Worker → GitHub：** 新的细粒度钥匙，只限 `git` 一个仓库、只有 Actions 读写，90 天到期，存 Cloudflare Secret。
- **写死在代码里：** 只能启动 `alpaca-live.yml`、`ref=main`；mode 只收上面三种；股票代码只收 `^[A-Z][A-Z.]{0,6}$`；`discord` 固定为 false。
- **限速：** 每小时 20 次，同时最多 2 个。
- 没有任何交易、账户、持仓工具，工作流本身也不碰账户接口。

## 5. 加密回传
1. 每次任务生成一对 P-256 临时密钥；公钥随任务传给 GitHub。
2. `alpaca_live_monitor.py` 用 ECDH + HKDF-SHA256 + AES-256-GCM 加密，任务编号写进附加认证数据，防止拿错或重放。
3. 私钥用 Cloudflare Secret 再加密后放 KV，30 分钟过期，取完即删。
4. 这条通道不回传图片：现有一次日志约 0.6 MB，大多是两张图，去掉后解析才稳稳落在 10 毫秒内。

需要改动：`alpaca-live.yml` 加可选输入 `ecdh_pub`；`alpaca_live_monitor.py` 加一种加密。原来的 RSA 方式和 `alpaca_live_client.py` 不变，Claude 照旧能用。

## 6. 免费额度
| 项目 | 免费上限 | 预计用量 |
|---|---|---|
| Worker 请求 | 每天 10 万次 | 每天几百次以内 |
| CPU | 每次 10 毫秒 | **要实测**；OAuth 和解密是主要风险 |
| 外部调用 | 每次 50 个 | 每次 5 个以内 |
| KV 写入 | 每天 1,000 次 | 每次查询 3–5 次 |
| GitHub Actions | 公开仓库免费 | 不变 |

不需要信用卡和付费订阅。若 CPU 超限，先精简；仍不行就停下告诉用户，不自动升级到每月 5 美元的付费版。

## 7. 风险（要用户知道）
1. **GitHub 没有“只能启动某一个工作流”的权限。** Worker 若被攻破，那把钥匙理论上能启动别的工作流，包括虚拟盘（模拟账户，不是真钱）。代码写死目标、单账号登录、短期钥匙可以降低但不能消除。
2. 解密后的行情会进入 ChatGPT 对话，由 OpenAI 按其条款处理。Alpaca 不允许再分发 API 数据，对话不要公开分享。
3. 不是实时推送，每次约等 1–3 分钟；GitHub 繁忙时更久。
4. 钥匙 90 天要换；Alpaca 付费到期后，期权和全市场实时会变差。

## 8. 步骤和验收
| 步 | 做什么 | 谁 |
|---|---|---|
| 0 | 确认 ChatGPT 能加自定义 MCP | 用户 |
| 1 | 写 Worker 和加密改动，本机模拟测试，开 PR | Claude |
| 2 | 注册 Cloudflare 免费账号、GitHub OAuth App，存钥匙 | 用户（一步步带着做） |
| 3 | 部署，实测 CPU | Claude 准备命令，用户确认 |
| 4 | 在 ChatGPT 里连接并实测 | 用户 + Claude |

验收：未登录和其他 GitHub 账号都被拒；四个工具各成功 3 次；公开日志搜不到股票价格；非法代码和工作流名被拒；私钥取完即删；CPU 95% 分位低于 8 毫秒。完成后交付 MCP URL、认证方式和实测记录。

依据：Cloudflare Workers limits / pricing、OpenAI developer-mode 文档（2026-12-23 查阅）；运行时间和日志大小取自本仓库实际运行。
