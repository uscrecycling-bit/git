from datetime import datetime, timedelta, timezone
from apps.sqrc_quant_bot.schwab import SchwabConfig, SchwabReadOnly, Token, config_from_env, redact

class Mock:
    def __init__(self): self.calls=[]
    def request(self,*a,**kw): self.calls.append((a,kw)); return {"symbol":"SPY","mock":True}

def test_disabled_default_makes_no_request():
    m=Mock(); c=SchwabReadOnly(SchwabConfig(),m,Token("x",datetime.now(timezone.utc)+timedelta(hours=1)))
    assert c.quote("SPY")["status"]=="disabled_or_unconfigured" and not m.calls

def test_expired_token_fails_closed():
    m=Mock(); c=SchwabReadOnly(SchwabConfig(True,"k","s","https://127.0.0.1:8182"),m,Token("x",datetime.now(timezone.utc)-timedelta(seconds=1)))
    assert c.history("SPY")["status"]=="reauthorization_required" and not m.calls

def test_read_methods_only_and_mock_contract():
    m=Mock(); c=SchwabReadOnly(SchwabConfig(True,"k","s","https://127.0.0.1:8182"),m,Token("x",datetime.now(timezone.utc)+timedelta(hours=1)))
    assert c.quote("SPY")["data"]["mock"]
    assert len(m.calls)==1 and m.calls[0][0][0]=="GET"
    assert not hasattr(c,"order") and not hasattr(c,"account")

def test_status_and_redaction():
    c=SchwabReadOnly(SchwabConfig(),Mock())
    assert c.status["license_verified"] is False and c.status["live_verified"] is False
    assert redact({"access_token":"secret","nested":{"client_secret":"abc"}})=={"access_token":"[REDACTED]","nested":{"client_secret":"[REDACTED]"}}
    assert config_from_env({}) .enabled is False
