# Schwab read-only adapter foundation

This PR adds a disabled-by-default contract adapter with injected transport and deterministic mocks. It does not start OAuth, persist tokens, or call Schwab.

Configuration names: `SCHWAB_APP_KEY`, `SCHWAB_APP_SECRET`, `SCHWAB_CALLBACK_URL`; explicit opt-in `SQRC_SCHWAB_ENABLED=true`. Never put credentials in the repository, Actions artifacts, Discord, or logs. The callback must exactly match the registered app URL. Complete first OAuth only on a trusted private device, not GitHub-hosted Actions.

**BLOCKED — live authorization and licensing.** App Ready For Use, OAuth approval, quote/history/options access, entitlements, data license, latency, and authorized-channel behavior have not been verified. Adapter status always reports license/live verification false. No production credentials were available. This foundation must not be described as connected.

Only GET quote, price-history, and option-chain contracts exist. No account, position, or order methods. Returned snapshots are not trades, institutional flow, or verified live data. No Alpaca fallback is implemented here.
