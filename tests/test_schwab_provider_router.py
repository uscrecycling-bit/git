from apps.sqrc_quant_bot.provider_router import select_market_data_provider

class Fake:
 name="alpaca"
 status={"authorized":False,"license_verified":False}

def test_provider_defaults_to_existing_fallback_with_attribution():
 out=select_market_data_provider(schwab=Fake(),fallback=Fake())
 assert out["provider"]=="existing_fallback" and out["fallback_used"] is True
 assert out["fallback_name"]=="alpaca" and out["source_attribution_required"]

def test_schwab_requires_authorization_and_license():
 out=select_market_data_provider(schwab=Fake(),fallback=Fake(),prefer_schwab=True)
 assert out["provider"]=="existing_fallback"
