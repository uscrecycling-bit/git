# Grok 研究指挥端（客户端）

对应 issue #158。这是 Grok 侧的只读编排，不是行情服务，也不是交易程序。

真实 MCP 还没有验收，也没有用户授权的地址。默认结果是「未接通」。测试里的行情来自 mock，不能当成联机证据。

## 能做什么

- 中文自由说法：状态、详细报告、波浪、海龟、左侧、右侧、资金、期权、估值、新闻、对比、追问。
- 记住本轮会话里的代码、周期、上一次意图和请求编号。
- 只调用已经写明的只读工具名。写操作、改权重、读密钥、任意路径和任意 URL 会拒绝。
- 报告只转述工具载荷。没有逐笔就不写机构净流入。期权链成交量不当成大单。概率没有校准标记就不填。
- 休市和日线快照一律写成「不是实时」。
- 归档只核对对方已经返回、且 `archive_authorized=true` 的报告编号。本端不发消息。
- 调用记录进内存账本。事后结果由调用方填入。改进建议保持「待审核」。不能写正式权重。

## 不能做什么

- 不连接 #145 / #152，直到对应 PR 被接受并且有人给出允许的 https 主机。
- 不修改 `apps/sqrc_quant_bot/`、数据 MCP、Schwab 适配器或正式模型权重。
- 不实现 #149 估值、#153 服务端中文训练、#154 实时大单采集。
- 不新增付费数据，不抓新闻，不把 mock 说成真实联机。

## 本地检查

```bash
python -m pip install pytest
python -m pytest -q tests/test_grok_research_client.py
python -m apps.grok_research_client "详细分析 TSLA"
```

第三条会打印未接通报告，不会访问网络。

## 接口依赖

| 能力 | 契约来源 | 本端行为 | 状态 |
|---|---|---|---|
| get_status、get_quote、analyze_stock、get_elliott_wave、get_turtle_signal、get_main_force_flow、get_report、list_watchlist、get_alerts | #145，尚未合并 | 只准备调用，默认不连接 | 待接通 |
| quote、ohlcv、option_chain、data_status、flow、fundamentals、market_context | #152 / PR #157，尚未作为生产依赖 | 只准备调用，默认不连接 | 待接通 |
| 左侧 Mean Reversion、右侧 Trend Following | 需要 #145 补只读字段 | 不计算，标不可用 | 需求已记录 |
| PE / PEG / DCF | #149 | 不计算，不转发未审核数字 | 需求已记录 |
| 合规期权大单、逐笔资金 | #152 / #154 | 没有 `prints_available` 或 `block_prints` 就不下结论 | 需求已记录 |
| 归档编号 | 既有归档服务 | 只认 `archive_report_id` + `archive_authorized=true` | 待接通 |
| 新闻证据 | 已有许可载荷 | 区分发布时间与事件时间，去重；许可不足则隐藏正文 | 不新增抓取 |

协议形状与数据 MCP 草案一致：`POST /mcp`，JSON-RPC 2.0，协议版本 `2026-07-28`，`tools/call`。没有被注入的 opener、允许的 https 主机和调用方自己提供的令牌时，live 模式也不会发出请求。令牌不从环境变量读取，也不写进返回文本。

## 证据分开

- `not_connected`：没有调用远端。
- `mock`：单元测试注入的假载荷。
- `dependency`：意图明确，但没有已审核工具。
- `live`：只有测试里的假 opener，或将来授权后的真实主机。本 PR 没有真实联机记录。

## 交给 ChatGPT 复审

请核对：有没有编造价格或概率，有没有读取密钥，有没有改到 #156 / #157 的服务端文件，有没有把未校准信号写成买卖指令。不要自动合并。
