"""Read-only MCP adapter.

Default mode is not_connected. Mock mode is for tests. Live mode refuses
unless the caller passes an allowlisted https host, an explicit token
callback, and an injected opener. Nothing here reads secrets from the
process environment or opens a socket by itself.

Authorization and argument checks run before the cache. A request id is
bound to endpoint + session + subject + tool + arguments. Reuse with a
different binding is a collision, not a hit.
"""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from collections import OrderedDict
from typing import Any, Callable
from urllib.parse import urlparse

from .contracts import BOT_TOOLS, DATA_TOOLS, DENIED_TOOLS, MCP_PATH, PROTOCOL_VERSION
from .evidence import claim_realtime, map_payload, unwrap_rpc
from .safety import arguments_ok, redact

Handler = Callable[[str, dict], dict]
Opener = Callable[[dict], dict]
TokenSupplier = Callable[[], str]

_CACHE_LIMIT = 64
_CACHE_TTL = 30.0
_REALTIME_TTL = 5.0


def _strip_secret(value, secret: str):
    if isinstance(value, str):
        return value.replace(secret, "[redacted]")
    if isinstance(value, dict):
        return {key: _strip_secret(item, secret) for key, item in value.items()}
    if isinstance(value, list):
        return [_strip_secret(item, secret) for item in value]
    return value


def host_allowed(url: str, allowed: set[str]) -> bool:
    parts = urlparse(url)
    host = parts.hostname or ""
    return parts.scheme == "https" and host in allowed and bool(host)


class ReadOnlyMcpClient:
    def __init__(
        self,
        name: str,
        *,
        mode: str = "not_connected",
        handler: Handler | None = None,
        allow_live: bool = False,
        endpoint: str | None = None,
        allowed_hosts: set[str] | None = None,
        token_supplier: TokenSupplier | None = None,
        opener: Opener | None = None,
        limit: int = 30,
        window: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        if name == "bot":
            allowed = BOT_TOOLS
        elif name == "data":
            allowed = DATA_TOOLS
        else:
            raise ValueError("unknown_endpoint")
        if mode not in {"not_connected", "mock", "live"}:
            raise ValueError("unknown_mode")
        self.name = name
        self.mode = mode
        self.handler = handler
        self.allow_live = allow_live
        self.endpoint = endpoint
        self.allowed_hosts = set(allowed_hosts or ())
        self.token_supplier = token_supplier
        self.opener = opener
        self.limit = limit
        self.window = window
        self.clock = clock
        self._allowed = allowed
        self._hits: list[float] = []
        self._cache: OrderedDict[str, dict] = OrderedDict()

    def auth_stamp(self) -> str:
        return json.dumps(
            {
                "mode": self.mode,
                "allow_live": bool(self.allow_live),
                "endpoint": self.endpoint or "",
                "hosts": sorted(self.allowed_hosts),
                "opener": self.opener is not None,
                "token": self.token_supplier is not None,
            },
            sort_keys=True,
        )

    def _token_digest(self) -> str | None:
        if self.token_supplier is None:
            return None
        try:
            token = self.token_supplier()
        except Exception:
            return None
        if not isinstance(token, str) or not token or token.startswith("env:"):
            return None
        return hashlib.sha256(token.encode()).hexdigest()

    def _live_permission_current(self, previous: str | None) -> bool:
        if self.mode != "live" or not self.allow_live:
            return False
        if not self.endpoint or not host_allowed(self.endpoint, self.allowed_hosts):
            return False
        if self.opener is None:
            return False
        digest = self._token_digest()
        return bool(digest) and digest == previous

    def revoke_cache(self) -> None:
        self._cache.clear()

    def call(
        self,
        tool: str,
        arguments: dict | None = None,
        request_id: str | None = None,
        *,
        session_id: str | None = None,
        subject: str | None = None,
    ) -> dict:
        arguments = dict(arguments or {})
        ephemeral = not request_id or request_id == "missing-request-id"
        if ephemeral:
            request_id = "ephemeral-" + uuid.uuid4().hex
        denied = self._denied(tool, arguments, request_id)
        if denied is not None:
            return denied
        if self.mode == "live" and not (isinstance(subject, str) and subject.strip()):
            return self._envelope(
                tool, arguments, request_id, ok=False, status="unauthorized",
                reason="unknown_subject", invoked=False,
            )
        binding = self._binding(tool, arguments, session_id, subject)
        if not ephemeral:
            cached = self._lookup(request_id, binding, tool, arguments)
            if cached is not None:
                return cached
        if self._limited():
            return self._envelope(
                tool, arguments, request_id, ok=False, status="rate_limited",
                reason="client_rate_limit", invoked=False,
            )
        if self.mode == "not_connected":
            env = self._envelope(
                tool, arguments, request_id, ok=False, status="unavailable",
                reason="mcp_not_connected", invoked=False,
            )
        elif self.mode == "mock":
            env = self._from_handler(tool, arguments, request_id)
        elif self.mode == "live":
            env = self._live(tool, arguments, request_id)
        else:
            env = self._envelope(
                tool, arguments, request_id, ok=False, status="unavailable",
                reason="unknown_mode", invoked=False,
            )
        env = redact(env)
        if not ephemeral:
            self._remember(request_id, binding, env)
        return env

    def build_request(self, tool: str, arguments: dict, request_id: str, token: str) -> dict:
        base = (self.endpoint or "").rstrip("/")
        return {
            "url": base + MCP_PATH,
            "headers": {
                "Authorization": "Bearer " + token,
                "Content-Type": "application/json",
                "MCP-Protocol-Version": PROTOCOL_VERSION,
                "Mcp-Method": "tools/call",
                "Mcp-Name": tool,
            },
            "body": {
                "jsonrpc": "2.0",
                "id": request_id,
                "method": "tools/call",
                "params": {
                    "name": tool,
                    "arguments": arguments,
                    "_meta": {"io.modelcontextprotocol/protocolVersion": PROTOCOL_VERSION},
                },
            },
        }

    def _denied(self, tool: str, arguments: dict, request_id: str) -> dict | None:
        if tool in DENIED_TOOLS or tool not in self._allowed:
            return self._envelope(
                tool, arguments, request_id, ok=False, status="denied",
                reason="tool_not_authorized", invoked=False,
            )
        spec = self._allowed[tool]
        if set(arguments) - set(spec):
            return self._envelope(
                tool, arguments, request_id, ok=False, status="denied",
                reason="unexpected_tool_argument", invoked=False,
            )
        bad = arguments_ok(arguments)
        if bad:
            return self._envelope(
                tool, arguments, request_id, ok=False, status="denied",
                reason=bad, invoked=False,
            )
        return None

    def _binding(self, tool: str, arguments: dict, session_id: str | None, subject: str | None) -> str:
        return json.dumps(
            {
                "endpoint": self.name,
                "session_id": session_id or "",
                "subject": subject or "",
                "tool": tool,
                "arguments": arguments,
            },
            ensure_ascii=False,
            sort_keys=True,
        )

    def _lookup(self, request_id: str, binding: str, tool: str, arguments: dict) -> dict | None:
        entry = self._cache.get(request_id)
        if entry is None:
            return None
        if entry["binding"] != binding:
            return self._envelope(
                tool, arguments, request_id, ok=False, status="denied",
                reason="request_id_collision", invoked=False,
            )
        if entry.get("auth") != self.auth_stamp():
            self._cache.pop(request_id, None)
            return None
        if entry["env"].get("evidence") == "live" and not self._live_permission_current(entry.get("token_digest")):
            self._cache.pop(request_id, None)
            return None
        age = self.clock() - entry["stored_at"]
        ttl = _REALTIME_TTL if entry["env"].get("is_realtime") is True else _CACHE_TTL
        if age > ttl:
            self._cache.pop(request_id, None)
            return None
        cached = dict(entry["env"])
        cached["duplicate"] = True
        cached["invoked"] = False
        if cached.get("is_realtime") is True and not claim_realtime(cached):
            cached["is_realtime"] = False
            cached["reason"] = cached.get("reason") or "stale_cache"
        return cached

    def _remember(self, request_id: str, binding: str, env: dict) -> None:
        self._cache[request_id] = {
            "binding": binding,
            "stored_at": self.clock(),
            "auth": self.auth_stamp(),
            "token_digest": self._token_digest() if env.get("evidence") == "live" else None,
            "env": dict(env),
        }
        self._cache.move_to_end(request_id)
        while len(self._cache) > _CACHE_LIMIT:
            self._cache.popitem(last=False)

    def _from_handler(self, tool: str, arguments: dict, request_id: str) -> dict:
        if self.handler is None:
            return self._envelope(
                tool, arguments, request_id, ok=False, status="unavailable",
                reason="mock_handler_missing", invoked=False,
            )
        attempts = 0
        while True:
            attempts += 1
            try:
                raw = self.handler(tool, arguments)
                break
            except TimeoutError:
                if attempts < 2:
                    continue
                return self._envelope(
                    tool, arguments, request_id, ok=False, status="timeout",
                    reason="timeout", invoked=True, attempts=attempts,
                )
            except PermissionError:
                return self._envelope(
                    tool, arguments, request_id, ok=False, status="unauthorized",
                    reason="unauthorized", invoked=True, attempts=attempts,
                )
            except ConnectionError:
                return self._envelope(
                    tool, arguments, request_id, ok=False, status="disconnected",
                    reason="service_disconnected", invoked=True, attempts=attempts,
                )
            except Exception:
                return self._envelope(
                    tool, arguments, request_id, ok=False, status="unavailable",
                    reason="handler_error", invoked=True, attempts=attempts,
                )
        return self._normalize(tool, arguments, request_id, raw, attempts=attempts, require_id=False)

    def _live(self, tool: str, arguments: dict, request_id: str) -> dict:
        if not self.allow_live:
            return self._envelope(
                tool, arguments, request_id, ok=False, status="unavailable",
                reason="live_not_authorized", invoked=False,
            )
        if not self.endpoint or not host_allowed(self.endpoint, self.allowed_hosts):
            return self._envelope(
                tool, arguments, request_id, ok=False, status="unavailable",
                reason="live_host_not_authorized", invoked=False,
            )
        if self.opener is None:
            return self._envelope(
                tool, arguments, request_id, ok=False, status="unavailable",
                reason="live_transport_not_configured", invoked=False,
            )
        if self.token_supplier is None:
            return self._envelope(
                tool, arguments, request_id, ok=False, status="unauthorized",
                reason="unauthorized", invoked=False,
            )
        try:
            token = self.token_supplier()
        except Exception:
            return self._envelope(
                tool, arguments, request_id, ok=False, status="unauthorized",
                reason="unauthorized", invoked=False,
            )
        if not isinstance(token, str) or not token or token.startswith("env:"):
            return self._envelope(
                tool, arguments, request_id, ok=False, status="unauthorized",
                reason="unauthorized", invoked=False,
            )
        request = self.build_request(tool, arguments, request_id, token)
        try:
            raw = self.opener(request)
        except TimeoutError:
            return self._envelope(
                tool, arguments, request_id, ok=False, status="timeout",
                reason="timeout", invoked=True,
            )
        except ConnectionError:
            return self._envelope(
                tool, arguments, request_id, ok=False, status="disconnected",
                reason="service_disconnected", invoked=True,
            )
        except PermissionError:
            return self._envelope(
                tool, arguments, request_id, ok=False, status="unauthorized",
                reason="unauthorized", invoked=True,
            )
        except Exception:
            return self._envelope(
                tool, arguments, request_id, ok=False, status="unavailable",
                reason="handler_error", invoked=True,
            )
        status = raw.get("http_status", 200) if isinstance(raw, dict) else 500
        if status == 401:
            return self._envelope(
                tool, arguments, request_id, ok=False, status="unauthorized",
                reason="unauthorized", invoked=True,
            )
        if status != 200 or not isinstance(raw, dict):
            return self._envelope(
                tool, arguments, request_id, ok=False, status="unavailable",
                reason="bad_gateway", invoked=True,
            )
        body = raw.get("body") if isinstance(raw.get("body"), dict) else raw
        return _strip_secret(
            self._normalize(tool, arguments, request_id, body, attempts=1, require_id=True),
            token,
        )

    def _normalize(
        self,
        tool: str,
        arguments: dict,
        request_id: str,
        raw: Any,
        attempts: int,
        *,
        require_id: bool,
    ) -> dict:
        payload, rpc_error = unwrap_rpc(raw, request_id, require_id=require_id)
        if rpc_error:
            return self._envelope(
                tool, arguments, request_id, ok=False, status="unavailable",
                reason=rpc_error, invoked=True, attempts=attempts,
            )
        mapped = map_payload(payload if isinstance(payload, dict) else {})
        requested = arguments.get("symbol") or arguments.get("ticker")
        observed = _observed_symbol(payload if isinstance(payload, dict) else {}, mapped)
        if requested and not observed:
            mapped["data"] = None
            mapped["events"] = None
            mapped["is_realtime"] = False
            if mapped["ok"] is True:
                mapped["ok"] = False
                mapped["status"] = "rejected"
                mapped["reason"] = "symbol_missing"
        elif requested and observed != requested:
            mapped["ok"] = False
            mapped["status"] = "rejected"
            mapped["reason"] = "symbol_mismatch"
            mapped["data"] = None
            mapped["events"] = None
            mapped["is_realtime"] = False
        if self.mode != "live":
            mapped["is_realtime"] = False
        env = self._envelope(
            tool, arguments, request_id,
            ok=mapped["ok"] is True,
            status=mapped["status"],
            reason=mapped["reason"],
            invoked=True,
            attempts=attempts,
            source=mapped["source"],
            source_provider=mapped["source_provider"],
            source_verified=mapped["source_verified"],
            as_of=mapped["as_of"],
            freshness=mapped["freshness"],
            coverage=mapped["coverage"],
            quality=mapped["quality"],
            license_flags=mapped["license_flags"],
            license_status=mapped["license_status"],
            model_version=mapped["model_version"],
            market_session=mapped["market_session"],
            market_open=mapped["market_open"],
            is_realtime=mapped["is_realtime"] is True,
            realtime_entitled=mapped["realtime_entitled"],
            schema_version=mapped["schema_version"],
            contract=mapped["contract"],
            frequency=mapped["frequency"],
            delay_seconds=mapped["delay_seconds"],
            connection_mode=mapped["connection_mode"],
            stream_status=mapped["stream_status"],
            heartbeat_age_seconds=mapped["heartbeat_age_seconds"],
            archive_report_id=mapped["archive_report_id"],
            archive_authorized=mapped["archive_authorized"] is True,
            events=mapped["events"],
            data=mapped["data"],
        )
        if env["is_realtime"] is True and not claim_realtime(env):
            env["is_realtime"] = False
        return env

    def _limited(self) -> bool:
        now = self.clock()
        self._hits = [stamp for stamp in self._hits if now - stamp < self.window]
        if len(self._hits) >= self.limit:
            return True
        self._hits.append(now)
        return False

    def _channel(self, *, invoked: bool, ok: bool) -> str:
        if self.mode == "mock":
            return "mock"
        if self.mode == "live" and self.allow_live and invoked and ok:
            return "live"
        return "not_connected"

    def _envelope(self, tool: str, arguments: dict, request_id: str, **fields: Any) -> dict:
        symbol = arguments.get("symbol") or arguments.get("ticker")
        ok = fields.get("ok") is True
        invoked = fields.get("invoked") is True
        env = {
            "endpoint": self.name,
            "tool": tool,
            "symbol": symbol,
            "request_id": request_id,
            "ok": False,
            "status": "unavailable",
            "reason": None,
            "invoked": False,
            "duplicate": False,
            "attempts": 0,
            "source": None,
            "source_provider": None,
            "source_verified": False,
            "as_of": None,
            "freshness": None,
            "coverage": None,
            "quality": None,
            "license_flags": [],
            "license_status": None,
            "model_version": None,
            "market_session": None,
            "market_open": None,
            "is_realtime": False,
            "realtime_entitled": False,
            "schema_version": None,
            "contract": None,
            "frequency": None,
            "delay_seconds": None,
            "connection_mode": None,
            "stream_status": None,
            "heartbeat_age_seconds": None,
            "archive_report_id": None,
            "archive_authorized": False,
            "events": None,
            "data": None,
            "evidence": "not_connected",
        }
        env.update(fields)
        env["ok"] = env.get("ok") is True
        env["evidence"] = self._channel(invoked=bool(env.get("invoked")), ok=env["ok"])
        if env["evidence"] != "live":
            env["is_realtime"] = False
        return env


def _observed_symbol(raw: dict, mapped: dict) -> str | None:
    data = mapped.get("data") if isinstance(mapped.get("data"), dict) else {}
    for candidate in (raw.get("ticker"), raw.get("symbol"), data.get("ticker"), data.get("symbol")):
        if isinstance(candidate, str) and candidate:
            return candidate
    return None
