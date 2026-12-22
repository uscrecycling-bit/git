import sys; sys.path.insert(0, ".")
from quant_lab import alpaca_data as ad
for k, v in ad._get("https://data.alpaca.markets/v1beta1/options/meta/conditions/trade", {}).items(): print("META", k, v, flush=True)
