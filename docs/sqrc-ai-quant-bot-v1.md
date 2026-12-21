# SQRC AI Quant Bot V1.0

## What it does

The bot is a read-only monitoring and research interface over the repository's existing Alpaca-derived daily files and existing SQM modules. It does not write to model weights, place orders, or connect to a trading endpoint. All outputs are observations with formal weight `0`.

It reuses `scripts.tech_report`, `quant_lab.elliott`, `quant_lab.turtle`, and the existing Wyckoff/Weinstein/Minervini functions. It displays SMA20/60/200, RSI, MACD, ADX, ATR, close-time RVOL20 (today's volume divided by the prior 20 completed sessions), OBV, support/resistance, Elliott labels/pivots, Turtle S1/S2 state, daily main-fund snapshots, and the existing per-stock fear/greed snapshot. Intraday same-time RVOL is omitted because no historical minute-volume baseline is provided. Missing, stale, future-dated, and gappy inputs are labeled using the NYSE calendar. The Murphy and O'Neil entries are explicitly limited to implemented observations; no RS percentile or unsupported win rate is invented.

Intraday flow uses a tick-rule estimate only for eligible regular-session on-exchange trades. It is provisional and is not institutional net flow. Off-exchange turnover and the 16:00 ET auction window are counted separately and excluded from direction. Trade IDs are deduplicated; out-of-order and non-finite trades are rejected. Daily flow remains a historical snapshot, not live flow.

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

Slash commands are `/analyze`, `/wave`, `/turtle`, `/flow`, `/quote`, `/market`, `/status`, and `/ask`. `/flow` shows the daily fund snapshot, provisional in-memory intraday estimate and fear/greed value with timestamps. `/quote` is explicitly the latest repository close, not a real-time quote. If both user and channel allowlists are configured, both must match. Chinese `/ask` is a fixed local router with only per-user last-symbol context; it is not a conversational AI and makes no external model calls. Alerts are persisted and direction-gated, and are suppressed when data is stale, delayed or has an unresolved reconnect gap. The bot process must stay running for streaming/Discord operation; this PR does not deploy or claim a running service.

## Alpaca feed authorization

The client uses the existing `APCA_API_KEY_ID` and `APCA_API_SECRET_KEY` environment variables and `SQRC_ALPACA_FEED` (default `sip`). `check-feeds` performs authentication only and sends no symbol subscription. The current account's SIP/BOATS/overnight permissions have not been verified in deployment. Use a feed already included in the account; this code does not request or purchase access. A connected authenticated feed is still labeled with its actual feed and timestamps. Optional reconnect backfill is off by default; set `SQRC_ALPACA_GAP_BACKFILL=1` only after confirming existing historical-data access. It requests 1-minute bars for the single affected symbol/feed, has a 20-request-per-reconnect cap and no retries/pagination. An unfilled gap remains blocked and is never papered over with fabricated data.

## Validation and boundaries

Tests cover parsing/normalization, NYSE-calendar freshness, RVOL against prior completed sessions, flow event dedup/order/session filtering, mocked WebSocket auth/subscription/disconnect/gap backfill, alert direction/persistence/staleness, three separate chart types and real snapshot cards for MU/SPCX/TSLA/VST. Discord gateway and live Alpaca delivery require credentials and cannot be established by offline tests. An unresolved same-session gap remains `gap_detected_backfill_required` and blocks direction alerts; missing bars are never fabricated. No paper broker fills or orders are implemented, no model is promoted, and no live/paper order is supported.

