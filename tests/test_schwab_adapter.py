from datetime import datetime, timedelta, timezone
import os, pytest, time
from apps.sqrc_quant_bot.schwab import *

class Mock:
 def __init__(self): self.calls=[]; self.result={"symbol":"SPY","ok":True}
 def request(self,*a,**kw): self.calls.append((a,kw)); return self.result
class HttpError(Exception):
 def __init__(self,status_code): self.status_code=status_code

def cfg(): return SchwabConfig(True,"k","secret","https://127.0.0.1:8182")
def test_disabled_and_expired_fail_closed():
 m=Mock(); c=SchwabReadOnly(SchwabConfig(),m,Token("a","r",time.time()+10))
 assert c.quote("SPY")["status"]=="disabled_or_unconfigured" and not m.calls
 c=SchwabReadOnly(cfg(),m,Token("a","r",time.time()-1))
 assert c.quote("SPY")["status"]=="reauthorization_required" and not m.calls
def test_refresh_rotates_and_persists(tmp_path):
 m=Mock(); m.result={"access_token":"new","refresh_token":"rotated","expires_in":3600}
 store=TokenStore(tmp_path/"token.json"); oauth=LocalOAuth(cfg(),m,store)
 t=oauth.refresh(Token("old","refresh",0))
 assert t.access_token=="new" and store.load().refresh_token=="rotated"
 assert m.calls[0][1]["headers"]["Authorization"].startswith("Basic ")
 assert m.calls[0][1]["data"]["grant_type"]=="refresh_token"
def test_oauth_never_auto_starts_interactive_listener():
 with pytest.raises(RuntimeError,match="trusted-device"): LocalOAuth(cfg(),Mock(),TokenStore("/tmp/nope")).authorize()
def test_get_contract_and_metadata():
 m=Mock(); c=SchwabReadOnly(cfg(),m,Token("a","r",time.time()+100))
 out=c.quote("SPY")
 assert out["status"]=="ok" and out["source"]=="schwab" and out["as_of"] and out["license_verified"] is False
 assert m.calls[0][0][0]=="GET" and not hasattr(c,"order") and not hasattr(c,"account")
@pytest.mark.parametrize("status,expected",[(401,"reauthorization_required"),(403,"permission_denied"),(429,"rate_limited"),(500,"provider_unavailable")])
def test_http_statuses(status,expected):
 m=Mock(); m.request=lambda *a,**kw: (_ for _ in ()).throw(HttpError(status))
 c=SchwabReadOnly(cfg(),m,Token("a","r",time.time()+100))
 assert c.history("SPY")["status"]==expected
def test_timeout_and_redaction():
 m=Mock(); m.request=lambda *a,**kw: (_ for _ in ()).throw(TimeoutError())
 assert SchwabReadOnly(cfg(),m,Token("a","r",time.time()+100)).option_chain("SPY")["status"]=="timeout"
 assert redact({"access_token":"x","refresh_token":"y"})=={"access_token":"[REDACTED]","refresh_token":"[REDACTED]"}
def test_store_private_and_config_default(tmp_path):
 store=TokenStore(tmp_path/"token.json"); store.save(Token("a","r",time.time()+20))
 assert store.load().valid()
 assert config_from_env({}).enabled is False