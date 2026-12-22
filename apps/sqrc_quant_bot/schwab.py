"""Disabled-by-default, local-only Schwab Market Data OAuth client.

No browser/listener starts unless caller explicitly invokes LocalOAuth.authorize().
Transport is injected. This module has no account, position or order endpoints.
"""
from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime, timezone, timedelta
import json, os, secrets, tempfile, time, base64
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlencode, urlparse, parse_qs

def redact(value: Any) -> Any:
    if isinstance(value,dict):
        return {k:("[REDACTED]" if any(s in str(k).lower() for s in ("token","secret","authorization","code")) else redact(v)) for k,v in value.items()}
    if isinstance(value,(tuple,list)): return [redact(v) for v in value]
    return value

@dataclass(frozen=True)
class SchwabConfig:
    enabled: bool=False
    app_key: str=""
    app_secret: str=""
    callback_url: str=""
    @classmethod
    def from_env(cls,env=None):
        e=os.environ if env is None else env
        return cls(str(e.get("SQRC_SCHWAB_ENABLED","")).lower() in {"1","true","yes"},e.get("SCHWAB_APP_KEY",""),e.get("SCHWAB_APP_SECRET",""),e.get("SCHWAB_CALLBACK_URL",""))
    def ready(self): return self.enabled and bool(self.app_key and self.app_secret and self.callback_url)

@dataclass
class Token:
    access_token:str
    refresh_token:str
    expires_at:float
    def valid(self,now=None): return bool(self.access_token and self.expires_at>(time.time() if now is None else now))

class Transport(Protocol):
    def request(self,method:str,url:str,*,headers:dict,params:dict|None=None,data:dict|None=None,timeout:float=10): ...

class TokenStore:
    """Atomic private local token JSON. Never upload/commit this path."""
    def __init__(self,path): self.path=Path(path)
    def save(self,token:Token):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        fd,name=tempfile.mkstemp(prefix=".schwab-token-",dir=self.path.parent)
        try:
            if os.name!="nt": os.chmod(name,0o600)
            with os.fdopen(fd,"w",encoding="utf-8") as f:
                json.dump({"access_token":token.access_token,"refresh_token":token.refresh_token,"expires_at":token.expires_at},f)
                f.flush(); os.fsync(f.fileno())
            os.replace(name,self.path)
            if os.name!="nt": os.chmod(self.path,0o600)
        finally:
            try: os.unlink(name)
            except OSError: pass
    def load(self):
        try:
            if os.name!="nt" and self.path.stat().st_mode & 0o077: return None
            d=json.loads(self.path.read_text(encoding="utf8"))
            return Token(d["access_token"],d["refresh_token"],float(d["expires_at"]))
        except (OSError,ValueError,KeyError,TypeError): return None

class LocalOAuth:
    AUTH="https://api.schwabapi.com/v1/oauth/authorize"
    TOKEN="https://api.schwabapi.com/v1/oauth/token"
    def __init__(self,config,transport,store):
        self.config,self.transport,self.store=config,transport,store
    def authorization_url(self,state):
        if not self.config.ready(): raise RuntimeError("schwab_disabled_or_unconfigured")
        return self.AUTH+"?"+urlencode({"client_id":self.config.app_key,"redirect_uri":self.config.callback_url,"response_type":"code","state":state})
    def exchange(self,code):
        if not self.config.ready(): raise RuntimeError("schwab_disabled_or_unconfigured")
        result=self.transport.request("POST",self.TOKEN,headers={"Content-Type":"application/x-www-form-urlencoded","Authorization":"Basic "+base64.b64encode((self.config.app_key+":"+self.config.app_secret).encode()).decode()},data={"grant_type":"authorization_code","code":code,"redirect_uri":self.config.callback_url},timeout=10)
        token=Token(result["access_token"],result["refresh_token"],time.time()+float(result.get("expires_in",1800)))
        self.store.save(token); return token
    def refresh(self,token):
        result=self.transport.request("POST",self.TOKEN,headers={"Content-Type":"application/x-www-form-urlencoded","Authorization":"Basic "+base64.b64encode((self.config.app_key+":"+self.config.app_secret).encode()).decode()},data={"grant_type":"refresh_token","refresh_token":token.refresh_token},timeout=10)
        updated=Token(result["access_token"],result.get("refresh_token",token.refresh_token),time.time()+float(result.get("expires_in",1800)))
        self.store.save(updated); return updated
    def authorize(self):
        raise RuntimeError("interactive OAuth must be performed by an explicit trusted-device operator; no listener is started")

class SchwabReadOnly:
    BASE="https://api.schwabapi.com/marketdata/v1"
    def __init__(self,config,transport,token=None,oauth=None):
        self.config,self.transport,self.token,self.oauth=config,transport,token,oauth
    @property
    def status(self):
        return {"provider":"schwab","enabled":self.config.enabled,"configured":self.config.ready(),"authorized":bool(self.token and self.token.valid()),"capability":"read_only_market_data","account_access":False,"orders":False,"license_verified":False,"live_verified":False}
    def _get(self,path,params=None):
        if not self.config.ready(): return {"status":"disabled_or_unconfigured","source":"schwab","data":None}
        if not self.token: return {"status":"reauthorization_required","source":"schwab","data":None}
        try:
            if not self.token.valid():
                if not self.oauth: return {"status":"reauthorization_required","source":"schwab","data":None}
                self.token=self.oauth.refresh(self.token)
            res=self.transport.request("GET",self.BASE+path,headers={"Authorization":"Bearer "+self.token.access_token},params=params,timeout=10)
            return {"status":"ok","source":"schwab","data":res,"as_of":datetime.now(timezone.utc).isoformat(),"quality":"provider_snapshot","license_verified":False}
        except TimeoutError: return {"status":"timeout","source":"schwab","data":None}
        except Exception as exc:
            status=getattr(exc,"status_code",None)
            label={401:"reauthorization_required",403:"permission_denied",429:"rate_limited"}.get(status,"provider_unavailable" if status and status>=500 else "provider_error")
            return {"status":label,"source":"schwab","data":None,"error":type(exc).__name__}
    def quote(self,symbol): return self._get("/quotes",{"symbols":symbol})
    def history(self,symbol,**params): return self._get("/pricehistory",{"symbol":symbol,**params})
    def option_chain(self,symbol,**params): return self._get("/chains",{"symbol":symbol,**params})


def config_from_env(env=None):
    """Load only the documented app settings; disabled unless explicitly enabled."""
    return SchwabConfig.from_env(env)
