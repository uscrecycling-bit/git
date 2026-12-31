# External market verification (personal research only)

No subscriptions are started, no credentials are stored, and no production signal weights change.

- SquawkFlow: official anonymous daily API https://squawkflow.com/docs, 10 requests per UTC day per IP; personal non-commercial use and link attribution required. Opt-in CLI only. Cache outside repo until `meta.next_update`; no intraday alerts, raw prints, public dashboard or shared bot distribution. Live tests: SPX GEX, SPY Max Pain and VIX term structure returned 200; GOOGL max-pain returned 404 (unsupported). Supported Max Pain symbols SPX, SPY, QQQ, IWM.
- Stocknear: https://stocknear.com/mcp ; URL https://mcp.stocknear.com/mcp, OAuth via provider sign-in. Free tier quotes/chart/news only, options and dark pool require Pro. No credentials configured; use read-only market tools after authorization.
- Obelion: https://obelion.net/terms explicitly prohibits automated extraction/database archiving without written permission. Human viewing only.
- OptionScout: https://optionscout.ai/about states no public API. Human viewing only or authorized provider export where permitted by subscription.
- Alpaca remains primary trade tape. Independent daily analytics cannot validate trade-level direction or opening vs closing.
 
Run:
```sh
python scripts/squawkflow_daily.py --personal-use spx_gex
python scripts/squawkflow_daily.py --personal-use max_pain_spy
python scripts/squawkflow_daily.py --personal-use vix_term
cd scripts && python -m unittest test_squawkflow_daily -v
```
