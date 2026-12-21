from apps.sqrc_quant_bot.analysis import AnalysisService
from apps.sqrc_quant_bot.schwab import SchwabConfig, SchwabReadOnly
class FakeTransport:
 def request(self,*a,**k): return {}
def test_analysis_service_keeps_existing_provider_by_default():
 service=AnalysisService()
 route=service.market_data_status()
 assert route["provider"]=="existing_fallback" and route["fallback_used"]
 assert route["fallback_name"]=="repository_alpaca_yahoo"
def test_analysis_service_never_selects_schwab_without_verified_license():
 provider=SchwabReadOnly(SchwabConfig(),FakeTransport())
 service=AnalysisService(market_data_provider=provider,prefer_schwab=True)
 assert service.market_data_status()["provider"]=="existing_fallback"
