import sys, requests, pandas as pd; sys.path.insert(0, ".")
from quant_lab import alpaca_data as ad
def st(n, u, **p):
    r = requests.get(u, params=p, headers=ad._headers(), timeout=60); print("TIER", n, r.status_code, "limit", r.headers.get("X-RateLimit-Limit"), flush=True)
O = "https://data.alpaca.markets/v1beta1/options"
st("SIP latest", f"{ad.BASE}/SPY/trades/latest", feed="sip")
st("OPRA snapshot", f"{O}/snapshots/MU", feed="opra", limit=1)
st("OPRA latest quote", f"{O}/quotes/latest", symbols="SPY270115C00700000", feed="opra")
st("option hist quotes", f"{O}/quotes", symbols="SPY270115C00700000", start="2026-12-22T15:00:00Z", end="2026-12-22T15:01:00Z", limit=1)
