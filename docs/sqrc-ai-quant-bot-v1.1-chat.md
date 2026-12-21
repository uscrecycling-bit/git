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

