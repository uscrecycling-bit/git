# SQRC AI Quant Bot V1.1 Chinese chat MVP

## What is included

- Natural Chinese messages are handled only when they explicitly mention the bot or reply to a bot message.
- The handler fails closed unless the message is in a guild, the user and channel both match the configured allowlists, and @everyone cannot view the channel.
- A local Chinese intent router maps a small fixed set of read-only tools to the existing AnalysisService and chart renderer. No model provider or external AI API is called by this MVP.
- Short-term context is memory-only and isolated by guild/channel/user. It expires after 30 minutes, stores only structured ticker/tool context (never raw chat text), keeps at most 8 records across 2048 sessions, and allows one request every two seconds per session. “清除记忆” clears that user's channel session.
- Supported follow-ups include “分析特斯拉” → “它现在第几浪？” → “有没有大单买入？” → “给我详细报告”. Missing intraday flow, options, fundamental or macro data is labelled unavailable.
- /report TICKER produces a detailed read-only report and available charts. /analyze remains compatible and has an optional detail flag. Existing slash commands are retained.

## Discord setup

Continue using the existing SQRC_DISCORD_BOT_TOKEN, SQRC_DISCORD_USER_IDS, and SQRC_DISCORD_CHANNEL_IDS configuration. User and channel allowlists are both required. Keep the configured chat channel private by denying View Channel to @everyone and granting access only to approved users/roles plus the bot.

Free-form chat is disabled by default. To enable it, first enable the privileged Message Content Intent in Discord Developer Portal, then set `SQRC_DISCORD_MESSAGE_CONTENT_ENABLED=true`. Without this opt-in, the bot requests no privileged message-content intent and existing slash commands remain available. Free-form responses are sent only as direct messages to the authorized user; the bot never falls back to a public channel reply. Do not paste credentials into chat, logs, Issues, or this file.

Run the existing read-only service using python scripts/sqrc_quant_bot.py discord. This change does not start the Alpaca stream, create alerts, access a broker order client, or enable any paid provider.

## Data and model limits

Responses use committed SQRC daily snapshots and identify their date/source. They do not claim live prices. The bot does not infer institutional identity or live large-order direction when the needed verified feed is unavailable. The detailed report does not invent options/fundamental/macro coverage, probabilities, win rates, or positions. All outputs remain observation-only with formal model weight zero.

## 私人分析报告归档（单独显式启用）
- 默认关闭。只有设定 `SQRC_DISCORD_REPORT_CHANNEL_ID` 后才尝试归档；目标必须是本次请求所在服务器的私有文字频道，@everyone 和普通角色均不可见，只允许白名单用户及机器人账号的直接成员覆盖查看；不接受任何角色级可见权限。机器人需要查看历史、发送消息、嵌入和附件权限。
- `/report`、默认深度分析的 `/analyze` 及自然语言“分析特斯拉/给我详细报告”在数据为可用且当次三张图均成功生成后，发送一份含结论卡、完整 Markdown 和图表的普通持久消息。用户原始问题、Discord ID、凭据、持仓不会写入报告；用户回复本身仍是 DM/ephemeral。
- `.sqrc_bot_runtime/report-archive.sqlite3` 只保存 report_id、ticker、行情日期、状态和时间。report_id 基于报告内容/版本生成；送出前扫描历史消息恢复“Discord 已收到但本地确认前崩溃”的情况，已送出的相同版本不重复发送。失败保留待重试。
- 频道未配置或权限不满足时，不向任意频道降级发送；本次临时私密回复仍可见，并明确提示未归档。真实 Discord 频道权限和手机重开后的持久可见性仍需用户授权环境联测。