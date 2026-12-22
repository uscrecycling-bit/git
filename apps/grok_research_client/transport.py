"""Read-only MCP adapter.

Default mode is not_connected. Mock mode is for tests. Live mode refuses
unless the caller passes an allowlisted https host, an explicit token
callback, and an injected opener. Nothing here reads secrets from the
process environment or opens a socket by itself.
"""

from __future__ import annotations

import time
from collections import deque
from typing import Any, Callable
from urllib.parse import urlparse

from .contracts import BOT_TOOLS, DATA_TOOLS, DENIED_TOOLS, MCP_PATH, PROTOCOL_VERSION
from .safety import arguments_ok, redact

Handler = Callable[[str, dict], dict]
Opener = Callable[[dict], dict]
TokenSupplier = Callable[[], str]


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
        self._hits: deque[float] = deque()
        self._cache: dict[str, dict] = {}

    def call(self, tool: str, arguments: dict | None = None, request_id: str | None = None) -> dict:
        arguments = dict(arguments or {})
        request_id = request_id or "missing-request-id"
        if request_id in self._cache:
            cached = dict(self._cache[request_id])
            cached["duplicate"] = True
            cached["invoked"] = False
            return cached
        if tool in DENIED_TOOLS or tool not in self._allowed:
            return self._store(self._envelope(
                tool, arguments, request_id, ok=False, status="denied",
                reason="tool_not_authorized", invoked=False,
            ))
        spec = self._allowed[tool]
        if set(arguments) - set(spec):
            return self._store(self._envelope(
                tool, arguments, request_id, ok=False, status="denied",
                reason="unexpected_tool_argument", invoked=False,
            ))
        bad = arguments_ok(arguments)
        if bad:
            return self._store(self._envelope(
                tool, arguments, request_id, ok=False, status="denied",
                reason=bad, invoked=False,
            ))
        if self._limited():
            return self._store(self._envelope(
                tool, arguments, request_id, ok=False, status="rate_limited",
                reason="client_rate_limit", invoked=False,
            ))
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
        return self._store(redact(env))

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
        return self._normalize(tool, arguments, request_id, raw, attempts=attempts)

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
        token = self.token_supplier()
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
        result = body.get("result") if isinstance(body, dict) else None
        content = result.get("structuredContent") if isinstance(result, dict) else None
        if not isinstance(content, dict):
            return self._envelope(
                tool, arguments, request_id, ok=False, status="unavailable",
                reason="malformed_result", invoked=True,
            )
        return _strip_secret(self._normalize(tool, arguments, request_id, content, attempts=1), token)

    def _normalize(self, tool: str, arguments: dict, request_id: str, raw: Any, attempts: int) -> dict:
        if not isinstance(raw, dict):
            raw = {}
        status = str(raw.get("status") or ("ok" if raw.get("ok") else "unavailable"))
        ok = raw.get("ok")
        if ok is None:
            ok = status in {"ok", "snapshot", "available"}
        archive_ok = raw.get("archive_authorized") is True and isinstance(raw.get("archive_report_id"), str)
        return self._envelope(
            tool, arguments, request_id,
            ok=bool(ok),
            status=status,
            reason=raw.get("reason") or raw.get("detail"),
            invoked=True,
            attempts=attempts,
            source=raw.get("source"),
            as_of=raw.get("as_of"),
            freshness=raw.get("freshness"),
            coverage=raw.get("coverage"),
            quality=raw.get("quality") or raw.get("data_quality"),
            license_flags=list(raw.get("license_flags") or []),
            model_version=raw.get("model_version"),
            market_session=raw.get("session") or raw.get("market_session"),
            market_open=raw.get("market_open") if isinstance(raw.get("market_open"), bool) else None,
            archive_report_id=raw.get("archive_report_id") if archive_ok else None,
            archive_authorized=archive_ok,
            events=raw.get("events") if isinstance(raw.get("events"), list) else None,
            data=raw.get("data") if isinstance(raw.get("data"), dict) else None,
        )

    def _limited(self) -> bool:
        now = self.clock()
        while self._hits and now - self._hits[0] >= self.window:
            self._hits.popleft()
        if len(self._hits) >= self.limit:
            return True
        self._hits.append(now)
        return False

    def _store(self, env: dict) -> dict:
        self._cache[env["request_id"]] = env
        return dict(env)

    def _envelope(self, tool: str, arguments: dict, request_id: str, **fields: Any) -> dict:
        symbol = arguments.get("symbol") or arguments.get("ticker")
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
            "as_of": None,
            "freshness": None,
            "coverage": None,
            "quality": None,
            "license_flags": [],
            "model_version": None,
            "market_session": None,
            "market_open": None,
            "archive_report_id": None,
            "archive_authorized": False,
            "events": None,
            "data": None,
            "evidence": self.mode,
        }
        env.update(fields)
        return env
