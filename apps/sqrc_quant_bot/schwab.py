"""Disabled-by-default, read-only Schwab Market Data contract foundation.

No OAuth browser flow is started by importing this module. Transport is injected
for deterministic tests. This module intentionally has no account/order methods.
"""
from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from typing import Any, Protocol
from urllib.parse import urlencode

TOKEN_KEYS = ("access_token", "refresh_token", "id_token", "client_secret", "SCHWAB_APP_SECRET")
def redact(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: ("[REDACTED]" if any(s in str(k).lower() for s in ("token", "secret", "authorization")) else redact(v)) for k,v in value.items()}
    if isinstance(value, (list, tuple)): return [redact(v) for v in value]
    if isinstance(value, str):
        for key in TOKEN_KEYS:
            value = value.replace(key, "[REDACTED]")
        return value
    return value

@dataclass(frozen=True)
class SchwabConfig:
    enabled: bool = False
    app_key: str = ""
    app_secret: str = ""
    callback_url: str = ""
    def ready(self) -> bool:
        return bool(self.enabled and self.app_key and self.app_secret and self.callback_url)

@dataclass(frozen=True)
class Token:
    access_token: str
    expires_at: datetime
    def valid(self, now: datetime | None = None) -> bool:
        return bool(self.access_token and self.expires_at.tzinfo and self.expires_at > (now or datetime.now(timezone.utc)))

class Transport(Protocol):
    def request(self, method: str, url: str, *, headers: dict, params: dict | None = None, json_body: dict | None = None, timeout: float = 10) -> Any: ...

class SchwabReadOnly:
    BASE = "https://api.schwabapi.com/marketdata/v1"
    def __init__(self, config: SchwabConfig, transport: Transport, token: Token | None = None):
        self.config, self.transport, self.token = config, transport, token
    @property
    def status(self):
        return {"provider":"schwab","enabled":self.config.enabled,"configured":self.config.ready(),
                "authorized":bool(self.token and self.token.valid()),"capability":"read_only_market_data",
                "account_access":False,"orders":False,"license_verified":False,"live_verified":False}
    def _get(self, path, params=None):
        if not self.config.ready(): return {"status":"disabled_or_unconfigured","source":"schwab","data":None}
        if not self.token or not self.token.valid(): return {"status":"reauthorization_required","source":"schwab","data":None}
        try:
            response=self.transport.request("GET",self.BASE+path,headers={"Authorization":"Bearer "+self.token.access_token},params=params,timeout=10)
            return {"status":"ok","source":"schwab","data":response,"as_of":datetime.now(timezone.utc).isoformat(),"license_verified":False}
        except Exception as exc:
            return {"status":"provider_error","source":"schwab","data":None,"error":type(exc).__name__}
    def quote(self, symbol): return self._get("/quotes",{"symbols":symbol})
    def history(self, symbol, **params): return self._get("/pricehistory",{"symbol":symbol,**params})
    def option_chain(self, symbol, **params): return self._get("/chains",{"symbol":symbol,**params})

def config_from_env(env=None):
    e=os.environ if env is None else env
    return SchwabConfig(str(e.get("SQRC_SCHWAB_ENABLED","")).lower() in {"1","true","yes"},
        e.get("SCHWAB_APP_KEY",""),e.get("SCHWAB_APP_SECRET",""),e.get("SCHWAB_CALLBACK_URL",""))
