# SQRC AI Quant Bot V1.0

## What it does

The bot is a read-only monitoring and research interface over the repository's existing Alpaca-derived daily files and existing SQM modules. It does not write to model weights, place orders, or connect to a trading endpoint. All outputs are observations with formal weight `0`.

It reuses `scripts.tech_report`, `quant_lab.elliott`, `quant_lab.turtle`, and the existing Wyckoff/Weinstein/Minervini functions. It displays SMA20/60/200, RSI, MACD, ADX, ATR, RVOL, OBV, support/resistance, Elliott labels/pivots, Turtle S1/S2 state, daily main-fund snapshots, and the existing per-stock fear/greed snapshot. Missing or stale inputs are labeled. The Murphy and O'Neil entries are explicitly limited to implemented observations; no RS percentile or unsupported win rate is invented.

Intraday flow uses a tick-rule estimate only for eligible on-exchange trades. It is provisional and not a validated institutional-flow measure. Off-exchange turnover and the 16:00 ET auction window are counted separately and excluded from directional estimates. Daily flow remains a historical snapshot, not live flow.

## Install and use

```powershell
python -m pip install -r requirements.txt
python scripts/sqrc_quant_bot.py analyze MU
python scripts/sqrc_quant_bot.py wave TSLA --chart
python scripts/sqrc_quant_bot.py turtle VST --chart
python scripts/sqrc_quant_bot.py dashboard --symbols MU SPCX TSLA VST
python scripts/sqrc_quant_bot.py status
python scripts/sqrc_quant_bot.py check-feeds --feeds sip boats overnight
python scripts/sqrc_quant_bot.py replay MU --system S1
```

Dashboard and chart files are written to ignored `.sqrc_bot_runtime/`. The replay command walks historical bars through the existing Turtle state function, shows state changes, and has no simulated fills or orders.

## Optional Discord gateway

Set `SQRC_DISCORD_BOT_TOKEN`, `SQRC_DISCORD_USER_IDS` and/or `SQRC_DISCORD_CHANNEL_IDS` as environment secrets. At least one ID allowlist is required. Then run:

```powershell
python scripts/sqrc_quant_bot.py discord
```

Slash commands are `/analyze`, `/wave`, `/turtle`, `/flow`, `/market`, `/status`, and `/ask`. `/flow` shows the daily fund snapshot, provisional in-memory intraday estimate and fear/greed value with timestamps. The Chinese `/ask` router uses a fixed local vocabulary and does not call an LLM. Alerts are limited to configured channels and deduplicated per level/event/day. The bot process must stay running for streaming/Discord operation; this PR does not deploy or claim a running service.

## Alpaca feed authorization

The client uses the existing `APCA_API_KEY_ID` and `APCA_API_SECRET_KEY` environment variables and `SQRC_ALPACA_FEED` (default `sip`). `check-feeds` performs authentication only and sends no symbol subscription. The current account's SIP/BOATS/overnight permissions have not been verified in deployment. Use a feed already included in the account; this code does not request or purchase access. A connected authenticated feed is still labeled with its actual feed and timestamps.

## Validation and boundaries

Tests cover parsing/normalization, missing data, flow classification, New York session rollover, authorization-probe behavior, and real snapshot cards for MU/SPCX/TSLA/VST when the repository data is present. Discord gateway and live Alpaca delivery require credentials and cannot be established by offline tests. No model is promoted and no live or paper order is supported.

