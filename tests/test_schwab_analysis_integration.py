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

class ReadyMock:
 status={"authorized":True,"license_verified":True}
 def quote(self,symbol,**kw): return {"status":"ok","source":"schwab","as_of":"2026-12-21T15:00:00Z","quality":"snapshot","data":{"symbol":symbol},"license_verified":True}
 def history(self,symbol,**kw): return self.quote(symbol)
 def option_chain(self,symbol,**kw): return self.quote(symbol)

def test_explicit_verified_provider_routes_all_reads_with_metadata():
 service=AnalysisService(market_data_provider=ReadyMock(),prefer_schwab=True)
 for kind in ("quote","history","option_chain"):
  out=service.market_data_request(kind,"SPY")
  assert out["provider"]=="schwab" and out["source"]=="schwab"
  assert out["as_of"] and out["quality"]=="snapshot" and out["data"]["symbol"]=="SPY"

def test_unverified_provider_falls_back_to_reader_history():
 class Reader:
  def history(self,ticker):
   from types import SimpleNamespace
   return SimpleNamespace(source="alpaca",as_of="2026-12-20",status="fresh",frame=None,detail="x")
 service=AnalysisService(reader=Reader(),market_data_provider=type("P",(),{"status":{"authorized":True,"license_verified":False}})(),prefer_schwab=True)
 out=service.market_data_request("history","SPY")
 assert out["provider"]=="existing_fallback" and out["source"]=="alpaca" and out["as_of"]=="2026-12-20"
