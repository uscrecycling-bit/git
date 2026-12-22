# SQRC AI Quant Bot V1.0

## What it does

The bot is a read-only monitoring and research interface over the repository's existing Alpaca-derived daily files and existing SQM modules. It does not write to model weights, place orders, or connect to a trading endpoint. All outputs are observations with formal weight `0`.

It reuses `scripts.tech_report`, `quant_lab.elliott`, `quant_lab.turtle`, and the existing Wyckoff/Weinstein/Minervini functions. It displays SMA20/60/200, RSI, MACD, ADX, ATR, close-time RVOL20 (today's volume divided by the prior 20 completed sessions), OBV, support/resistance, Elliott labels/pivots, Turtle S1/S2 state, daily main-fund snapshots, and the existing per-stock fear/greed snapshot. Intraday same-time RVOL is omitted because no historical minute-volume baseline is provided. Missing, stale, future-dated, and gappy inputs are labeled using the NYSE calendar. The Murphy and O'Neil entries are explicitly limited to implemented observations; no RS percentile or unsupported win rate is invented.

Intraday flow uses a tick-rule estimate only for eligible regular-session on-exchange trades. It is provisional and is not institutional net flow. Off-exchange turnover and the 16:00 ET auction window are counted separately and excluded from direction. Trade IDs are deduplicated; globally out-of-order and non-finite trades are rejected. Coverage is always marked partial because minute-bar recovery cannot restore missing trade-level flow. Daily flow remains a historical snapshot, not live flow.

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

`discord` runs only in isolated query-only mode: it reads repository snapshots, never starts an Alpaca WebSocket or alert delivery worker, and does not load prior alert outbox state. The live-alert CLI option has been removed and the adapter rejects attempts to enable it. In GitHub Actions, manually run the workflow from the `main` branch. The workflow checks out a fixed reviewed bot implementation separately from the latest `main` data snapshot, then verifies `/status` connectivity separately from `/quote TSLA`, `/analyze SPCX`, `/wave MU`, and `/turtle TSLA`. Analysis and quote acceptance require fresh dated data; chart commands also require their expected attachments to be sent. Audit output records only fixed acceptance case names/results and aggregate counts; it excludes IDs, usernames, arbitrary tickers, and free text.

Dashboard and chart files are written to ignored `.sqrc_bot_runtime/`. The replay command walks historical bars through the existing Turtle state function, shows state changes, and has no simulated fills or orders.

## Optional Discord gateway

Set `SQRC_DISCORD_BOT_TOKEN`, `SQRC_DISCORD_USER_IDS`, and `SQRC_DISCORD_CHANNEL_IDS` in the host's protected environment. Both the user and channel allowlists are required. On a denied slash command, the bot privately reports whether the user or channel ID matched when exactly one side matched; if neither matched, it returns a generic denial. It never echoes IDs or weakens authorization. The bot checks that it can read each allowlisted channel before registering guild commands. Then run:

```powershell
python scripts/sqrc_quant_bot.py discord
```

The manual GitHub Actions workflow `SQRC Discord 只读联机测试` runs a bounded 5/10/15-minute session, passes only the Discord bot token and the two allowlists, verifies all configured channels, and registers slash commands in those guilds. It checks in-run `/status`, `/quote TSLA`, `/analyze SPCX`, `/wave MU`, and `/turtle TSLA` responses before passing. Data freshness is checked against the latest repository snapshot, while the executable bot code stays pinned to a reviewed SHA. It does not receive Alpaca or broker secrets. Run it only from `main`; a green run records login/connectivity and command results separately.

### One Discord gateway at a time

Only one process may use a given Discord bot token at a time. Do not overlap the bounded GitHub Actions test with the Windows Task Scheduler, systemd, launchd, or another host. Stop the service before a GitHub Actions test; confirm the Actions run has ended before starting the service. Do not run the same token on multiple hosts. Confirm the selected owner with the host supervisor status and the Actions run page.

### Long-running read-only service

The Discord library reconnects the Gateway after transient network loss. scripts/sqrc_discord_supervisor.py restarts the bot process after an unrecoverable exit with capped exponential backoff and writes credential-free health files under .sqrc_bot_runtime/. It removes APCA_* and SQRC_ALPACA_* from the child process. Its optional --env-file accepts the three required Discord settings plus two validated optional settings, does not execute shell syntax, and never includes values in errors. `SQRC_DISCORD_MESSAGE_CONTENT_ENABLED=true` is opt-in only and requires Message Content Intent in the Developer Portal; `SQRC_DISCORD_REPORT_CHANNEL_ID` is omitted by default and must point to a private channel checked by the bot. On POSIX, group/world-readable env files are refused.

#### Windows (Task Scheduler)

From the repository root, run:

    python -m pip install -r requirements.txt
    .\deploy\windows\install-sqrc-discord-task.ps1

The installer asks for the Discord token with hidden input, the two allowlists, and whether to enable free-form chat (default false); a private report channel ID is optional. It writes them under %LOCALAPPDATA%\SQRC\discord-bot.env and restricts the file to the current Windows account and SYSTEM. It separately asks for the Windows account password so Task Scheduler can run at boot after sign-out. Neither value is written to the repository or printed. The task starts after boot, runs with least privilege, has no time limit, retries a stopped supervisor, and writes .sqrc_bot_runtime\supervisor.log (rotated during runtime at 5 MB with two backups).

    python scripts/sqrc_discord_supervisor.py status --root .
    Get-ScheduledTask -TaskName "SQRC Discord Read-Only Bot"
    Get-Content .sqrc_bot_runtime\supervisor.log -Wait
    Stop-ScheduledTask -TaskName "SQRC Discord Read-Only Bot"
    Start-ScheduledTask -TaskName "SQRC Discord Read-Only Bot"
    Unregister-ScheduledTask -TaskName "SQRC Discord Read-Only Bot" -Confirm:$false

The host must stay powered, awake, and connected. Disable sleep on AC power in Windows power settings; after an update or power loss, the task starts again at boot. A task cannot provide service while the computer is asleep or offline. The local env file is plaintext protected by Windows ACL; anyone with access to the service account or SYSTEM can read it. Use a dedicated account if other people share the computer.

#### Linux (systemd)

Install the repository for an unprivileged sqrcbot user, create /opt/sqrc/git/.sqrc_bot_runtime writable by that account, and copy deploy/systemd/sqrc-discord.service to /etc/systemd/system/. Put the three NAME=value lines in /etc/sqrc/discord-bot.env and restrict it with chmod 600. Update paths in the unit if needed, then run:

    sudo systemctl daemon-reload
    sudo systemctl enable --now sqrc-discord.service
    sudo systemctl status sqrc-discord.service
    sudo journalctl -u sqrc-discord.service -f
    sudo systemctl restart sqrc-discord.service
    sudo systemctl stop sqrc-discord.service

#### macOS (launchd)

Copy deploy/macos/com.uscrecycling.sqrc-discord.plist to ~/Library/LaunchAgents/, replace each /Users/CHANGE_ME path with absolute paths for the service account, and create ~/.config/sqrc/discord-bot.env with mode 600 using the same three names. Load with launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.uscrecycling.sqrc-discord.plist; inspect with launchctl print gui/$(id -u)/com.uscrecycling.sqrc-discord; stop with launchctl bootout gui/$(id -u)/com.uscrecycling.sqrc-discord. A LaunchAgent starts at user login, so keep that account logged in and prevent sleep for continuous service. For unattended service before login, use an appropriately administered LaunchDaemon and dedicated account.

These are deployment artifacts only. No host in this task has been authorized or configured, so this PR does not claim that the bot is online. No GitHub Actions loop is used as a 24/7 host. The service is query-only; it does not enable live alerts, Alpaca streaming, paper/live orders, or model weight changes.

## Alpaca feed authorization

The client uses the existing `APCA_API_KEY_ID` and `APCA_API_SECRET_KEY` environment variables and `SQRC_ALPACA_FEED` (default `sip`). `check-feeds` performs authentication only and sends no symbol subscription. The current account's SIP/BOATS/overnight permissions have not been verified in deployment. Use a feed already included in the account; this code does not request or purchase access. A connected authenticated feed is still labeled with its actual feed and timestamps. Every bar is checked for event age, regular-session membership and one-minute continuity. A stale/future baseline or a missing minute suppresses directional alerts until a fresh baseline and verified sequence are established. Optional reconnect backfill is off by default; set `SQRC_ALPACA_GAP_BACKFILL=1` only after confirming existing historical-data access. It requests 1-minute bars for the single affected symbol/feed, has a 20-request-per-reconnect cap and no retries/pagination. Recovery clears a gap only when the full expected interval is present; minute bars do not restore tick-level flow. An unfilled gap remains blocked and is never papered over with fabricated data. The stream-to-analysis queue is bounded; overflow marks the affected symbol untrusted and is exposed in `/status`.

## Validation and boundaries

Tests cover parsing/normalization, NYSE-calendar freshness and non-session dates, RVOL against prior completed sessions, flow event dedup/order/session filtering, mocked WebSocket auth/subscription/disconnect/staleness/gaps/partial backfill/queue overflow, alert direction and per-channel outbox acknowledgement/retry, three separate chart types and real snapshot cards for MU/SPCX/TSLA/VST. Discord gateway and live Alpaca delivery require credentials and cannot be established by offline tests. An unresolved same-session gap remains `gap_detected_backfill_required` and blocks direction alerts; missing bars are never fabricated. No paper broker fills or orders are implemented, no model is promoted, and no live/paper order is supported.
