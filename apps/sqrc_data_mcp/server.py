"""Authenticated, read-only JSON-RPC / Streamable-HTTP MCP data center for SQRC.

Upgrades PR #157 per Issue #152 and ChatGPT independent review:
1. Validates tool name, argument schema, ticker, limit, and provider BEFORE
   accessing any reader/provider; handles missing reader methods without AttributeError.
2. Preserves explicit `date` and `event_time` on every OHLCV bar, checking
   monotonic order, duplicates, trading-day gaps, and OHLCV numeric bounds.
3. `data_status` returns health/freshness/integrity metadata ONLY (`data: None`);
   `snapshot_id` includes schema version and a stable SHA-256 content hash.
4. Enforces per-agent x per-dataset x per-license default-deny gating; unknown
   licenses are denied by default and metadata tags never replace authorization.
5. Standardizes timestamps (`as_of`, `received_at`), `session`, `delay_seconds`,
   `freshness`, `is_realtime` guard, and `stream_status` disconnect detection.
6. Supports unified read-only formatting for Alpaca/repository, Yahoo Finance,
   and Schwab schema payloads (Schwab live stays disabled; zero OAuth code here).
7. Never reads/leaks secrets, never fabricates quotes/flow/option block orders,
   and never exposes trading, account, or arbitrary execution capabilities.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler
import json
import re
import threading
import time
from typing import Any, Callable

from .schemas import (
    SCHEMA_VERSION,
    assess_freshness_and_stream,
    compute_snapshot_id,
    normalize_alpaca_ohlcv,
    normalize_alpaca_quote,
    normalize_schwab_ohlcv,
    normalize_schwab_quote,
    normalize_yahoo_ohlcv,
    normalize_yahoo_quote,
    utc_now_iso,
)

try:
    from apps.sqrc_quant_bot.data import RepositoryReader, normalize_symbol
except ImportError:  # pragma: no cover - allows stdlib-only offline testing without pandas
    RepositoryReader = Any  # type: ignore[misc, assignment]
    _FALLBACK_SYMBOL_RE = re.compile(r"^[A-Z][A-Z0-9.-]{0,9}$")

    def normalize_symbol(raw: str) -> str:
        symbol = str(raw).strip().upper().replace("/", "-")
        if not _FALLBACK_SYMBOL_RE.fullmatch(symbol):
            raise ValueError("invalid_ticker_format")
        return symbol.replace(".", "-")


PROTOCOL_VERSION = "2026-07-28"

TOOLS: dict[str, dict[str, str]] = {
    "quote": {"ticker": "string", "provider": "string"},
    "ohlcv": {"ticker": "string", "limit": "integer", "provider": "string"},
    "option_chain": {"ticker": "string", "provider": "string"},
    "data_status": {"ticker": "string", "provider": "string"},
    "flow": {"ticker": "string", "provider": "string"},
    "fundamentals": {"ticker": "string", "provider": "string"},
    "market_context": {"ticker": "string", "provider": "string"},
}

SUPPORTED_PROVIDERS = frozenset({"repository", "alpaca", "yahoo_finance", "schwab"})

# Known verified data licenses (any license NOT explicitly approved for an agent is denied!)
VERIFIED_REPOSITORY_LICENSES = frozenset({
    "repository_snapshot_private",
    "alpaca_sip_derived_snapshot",
    "yahoo_unofficial_delayed",
})

VERIFIED_SOURCE_PREFIXES = (
    "data/kline",
    "data/flow",
    "data/fear_greed",
    "alpaca",
    "yahoo_finance",
    "schwab",
    "repository_snapshot",
)


class LicenseDeniedError(PermissionError):
    """Raised when an agent lacks explicit dataset or license authorization."""


@dataclass(frozen=True)
class AgentGrant:
    """Explicit per-agent dataset and license permissions (default-deny)."""

    allowed_tools: frozenset[str]
    allowed_licenses: frozenset[str]


class LicensePolicy:
    """Per-agent x per-dataset x per-license default-deny authorization gate.

    Metadata `license_flags` are descriptive ONLY and never substitute for an
    explicit grant verified here. Unknown licenses or unknown agents are denied.
    """

    DEFAULT_READONLY_TOOLS = frozenset({
        "quote",
        "ohlcv",
        "data_status",
        "flow",
        "option_chain",
        "fundamentals",
        "market_context",
    })
    DEFAULT_PRIVATE_LICENSES = frozenset({
        "repository_snapshot_private",
        "alpaca_sip_derived_snapshot",
        "yahoo_unofficial_delayed",
    })

    def __init__(
        self,
        grants: dict[str, AgentGrant] | None = None,
        *,
        default_grant_for_authenticated_agents: AgentGrant | None = None,
    ):
        self._grants: dict[str, AgentGrant] = dict(grants or {})
        self._default_grant = default_grant_for_authenticated_agents or AgentGrant(
            allowed_tools=self.DEFAULT_READONLY_TOOLS,
            allowed_licenses=self.DEFAULT_PRIVATE_LICENSES,
        )

    def grant_for(self, agent: str | None) -> AgentGrant | None:
        if not agent:
            return None
        if agent in self._grants:
            return self._grants[agent]
        # Explicit grants dictionary restricts unknown agents when custom grants are configured
        if self._grants:
            return None
        return self._default_grant

    def check(self, *, agent: str | None, tool: str, source_license: str | None) -> tuple[bool, str]:
        grant = self.grant_for(agent)
        if grant is None:
            return False, "agent_not_granted"
        if tool not in grant.allowed_tools:
            return False, f"tool_not_granted:{tool}"
        # Status metadata checks only require tool permission (never expose rows)
        if tool == "data_status":
            return True, "ok"
        if not source_license or source_license in ("unknown", "unverified", "default_denied", "restricted_third_party"):
            return False, f"license_default_denied:{source_license or 'unknown'}"
        if source_license not in grant.allowed_licenses:
            return False, f"license_not_granted:{source_license}"
        return True, "ok"


class AccessControl:
    """Independent per-Agent bearer tokens; only SHA-256 digests are retained in process."""

    def __init__(
        self,
        tokens: dict[str, str],
        *,
        revoked: set[str] | None = None,
        limit: int = 60,
        window: int = 60,
        clock: Callable[[], float] = time.monotonic,
        policy: LicensePolicy | None = None,
    ):
        self._tokens = {hashlib.sha256(k.encode()).hexdigest(): v for k, v in tokens.items() if k}
        self._revoked = {hashlib.sha256(k.encode()).hexdigest() for k in (revoked or set())}
        self.limit, self.window, self.clock = limit, window, clock
        self.has_custom_policy = policy is not None
        self.policy = policy or LicensePolicy()
        self._hits: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    def authorize(self, token: str) -> str | None:
        digest = hashlib.sha256(str(token).encode()).hexdigest()
        with self._lock:
            agent = self._tokens.get(digest)
            if agent is None or digest in self._revoked:
                return None
            now = self.clock()
            hits = [stamp for stamp in self._hits.get(digest, []) if now - stamp < self.window]
            if len(hits) >= self.limit:
                self._hits[digest] = hits
                return None
            hits.append(now)
            self._hits[digest] = hits
            return agent

    def revoke(self, token: str) -> None:
        digest = hashlib.sha256(str(token).encode()).hexdigest()
        with self._lock:
            self._revoked.add(digest)


def _infer_source_license(source: str | None, provider: str, explicit_license: str | None = None) -> str:
    if explicit_license:
        return str(explicit_license)
    src = str(source or "").lower()
    if provider == "schwab" or src.startswith("schwab"):
        return "schwab_unlicensed"
    if provider == "yahoo_finance" or src.startswith("yahoo"):
        return "yahoo_unofficial_delayed"
    if src.startswith("data/kline") or src.startswith("data/flow") or src.startswith("repository_snapshot"):
        return "repository_snapshot_private"
    if provider == "alpaca" or src.startswith("alpaca"):
        return "alpaca_sip_derived_snapshot"
    return "unknown"


def _is_verified_source(source: str | None) -> bool:
    if not source:
        return False
    low = str(source).strip().lower()
    return any(low.startswith(prefix) for prefix in VERIFIED_SOURCE_PREFIXES)


def _sanitize_flow_row(raw: dict[str, Any]) -> dict[str, Any]:
    clean: dict[str, Any] = {}
    for k, v in raw.items():
        if hasattr(v, "item"):
            v = v.item()
        if isinstance(v, float) and v != v:
            v = None
        clean[str(k)] = v
    return json.loads(json.dumps(clean, default=str, allow_nan=False))


class DataTools:
    """Stateless, read-only SQRC data tool executor with strict validation and gating."""

    def __init__(
        self,
        reader: RepositoryReader,
        *,
        license_policy: LicensePolicy | None = None,
        now_fn: Callable[[], datetime] | None = None,
        schwab_enabled: bool = False,
    ):
        self.reader = reader
        self.license_policy = license_policy or LicensePolicy()
        self._now_fn = now_fn or (lambda: datetime.now(timezone.utc))
        self.schwab_enabled = bool(schwab_enabled)

    def _received_at(self) -> str:
        return utc_now_iso(self._now_fn())

    def call(
        self,
        name: str,
        args: dict,
        *,
        agent: str = "internal_verified",
        policy: LicensePolicy | None = None,
    ) -> dict[str, Any]:
        # 1) Strict schema / argument validation BEFORE touching any reader/provider!
        if name not in TOOLS or not isinstance(args, dict):
            raise ValueError("tool_or_arguments_invalid")
        allowed_args = set(TOOLS[name])
        if set(args) - allowed_args:
            raise ValueError("unexpected_tool_argument")
        if "ticker" in args and (not isinstance(args["ticker"], str) or not args["ticker"].strip()):
            raise ValueError("invalid_ticker")
        ticker = normalize_symbol(args.get("ticker", "SPY"))

        provider = args.get("provider", "repository")
        if not isinstance(provider, str) or provider not in SUPPORTED_PROVIDERS:
            raise ValueError("unsupported_provider")

        limit: int | None = None
        if name == "ohlcv":
            limit = args.get("limit", 20)
            if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 500:
                raise ValueError("limit_must_be_1_to_500")

        # 2) Schwab remains disabled by default pending Codex #156 OAuth + licensing acceptance
        if provider == "schwab" and not self.schwab_enabled:
            return self._unavailable(
                ticker,
                source="schwab",
                provider="schwab",
                reason="schwab_disabled_pending_oauth_and_license_validation",
                tool=name,
                inference_boundary="schwab_live_feed_disabled_no_fabricated_quotes",
            )

        # 3) Explicit default-deny tools pending upstream rights/provider validation
        if name == "option_chain":
            return self._unavailable(
                ticker,
                source="option_chain",
                provider=provider,
                reason="license_and_provider_validation_pending",
                tool=name,
                inference_boundary="option_chain_volume_is_not_directional_block_flow",
            )
        if name == "fundamentals":
            return self._unavailable(
                ticker,
                source="fundamentals",
                provider=provider,
                reason="point_in_time_provider_not_configured",
                tool=name,
            )
        if name == "market_context":
            return self._unavailable(
                ticker,
                source="market_context",
                provider=provider,
                reason="not_implemented_in_data_mcp_v1",
                tool=name,
            )

        # 4) Resolve reader method safely (never raise AttributeError on incomplete readers!)
        method_name = "flow" if name == "flow" else "history"
        reader_method = getattr(self.reader, method_name, None)
        if not callable(reader_method):
            return self._unavailable(
                ticker,
                source=f"{provider}:{method_name}",
                provider=provider,
                reason=f"provider_method_unavailable:{method_name}",
                tool=name,
            )

        dataset = reader_method(ticker)
        received_at = self._received_at()
        source = str(getattr(dataset, "source", "") or "unknown")
        as_of = getattr(dataset, "as_of", None)
        ds_status = str(getattr(dataset, "status", "missing") or "missing")
        ds_detail = str(getattr(dataset, "detail", "") or "")
        ds_provider = str(getattr(dataset, "provider", "") or (provider if provider != "repository" else "alpaca"))
        explicit_license = getattr(dataset, "license_id", None)
        source_license = _infer_source_license(source, ds_provider, explicit_license)
        source_verified = _is_verified_source(source)
        is_streaming = bool(getattr(dataset, "is_streaming", False))
        last_heartbeat_at = getattr(dataset, "last_heartbeat_at", None)
        is_daily_snapshot = bool(getattr(dataset, "is_daily_snapshot", not is_streaming))

        # 5) Enforce per-agent x per-dataset x per-license gate (default-deny)
        active_policy = policy or self.license_policy
        allowed, policy_reason = active_policy.check(
            agent=agent,
            tool=name,
            source_license=source_license,
        )
        if not allowed:
            raise LicenseDeniedError(policy_reason)

        frame = getattr(dataset, "frame", None)
        if frame is None:
            timing = assess_freshness_and_stream(
                as_of=as_of,
                quality_status=ds_status,
                received_at=received_at,
                is_streaming=is_streaming,
                last_heartbeat_at=last_heartbeat_at,
                is_daily_snapshot=is_daily_snapshot,
            )
            snapshot_id = compute_snapshot_id(
                schema_version=SCHEMA_VERSION,
                source=source,
                tool=name,
                ticker=ticker,
                as_of=as_of,
                payload={"status": ds_status, "detail": ds_detail},
            )
            return {
                "ticker": ticker,
                "source": source,
                "source_provider": ds_provider,
                "source_verified": source_verified,
                "source_license": source_license,
                "license_status": "granted",
                "as_of": timing["as_of"],
                "received_at": timing["received_at"],
                "session": timing["session"],
                "delay": timing["delay"],
                "delay_seconds": timing["delay_seconds"],
                "freshness": timing["freshness"],
                "is_realtime": False,
                "stream_status": timing["stream_status"],
                "heartbeat_age_seconds": timing["heartbeat_age_seconds"],
                "coverage": 0,
                "quality": timing["freshness"],
                "detail": ds_detail,
                "license_flags": ["repository_snapshot", "verify_upstream_terms"],
                "schema_version": SCHEMA_VERSION,
                "snapshot_id": snapshot_id,
                "data": None,
            }

        # 6) Normalize by tool & provider preserving explicit dates and metadata
        license_flags = self._license_flags_for(ds_provider)
        ohlcv_integrity = None
        payload_data: Any = None
        hash_material: Any = None
        extra: dict[str, Any] = {}

        if name == "flow":
            raw_rows = self._extract_generic_rows(frame)
            latest_flow = _sanitize_flow_row(raw_rows[-1]) if raw_rows else None
            payload_data = latest_flow
            hash_material = latest_flow
            coverage = len(raw_rows)
            extra["tick_level_available"] = False
            extra["institutional_net_flow_inferred"] = False
            extra["inference_boundary"] = "daily_derived_aggregate_only_no_tick_level_institutional_attribution"
        else:
            bars, ohlcv_integrity = self._normalize_bars_for_provider(frame, ds_provider, limit=limit if name == "ohlcv" else None)
            coverage = len(bars)
            latest_bar = bars[-1] if bars else None
            if not as_of and latest_bar and latest_bar.get("date"):
                as_of = latest_bar["date"]

            if name == "ohlcv":
                payload_data = bars
                hash_material = bars
                extra["ohlcv_integrity"] = ohlcv_integrity.to_dict()
            elif name == "quote":
                quote_raw = latest_bar or {}
                payload_data = self._normalize_quote_for_provider(
                    ticker,
                    quote_raw,
                    ds_provider,
                    received_at=received_at,
                    is_realtime=False,  # refined after freshness check below
                )
                hash_material = payload_data
                extra["ohlcv_integrity"] = ohlcv_integrity.to_dict()
            elif name == "data_status":
                # Metadata ONLY: NEVER leak actual market/OHLCV/quote rows!
                payload_data = None
                hash_material = {
                    "bars_digest": hashlib.sha256(
                        json.dumps(bars, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")
                    ).hexdigest(),
                    "integrity": ohlcv_integrity.to_dict(),
                }
                extra["metadata"] = {
                    "bar_count": coverage,
                    "first_date": bars[0]["date"] if bars else None,
                    "last_date": bars[-1]["date"] if bars else None,
                    "ohlcv_integrity": ohlcv_integrity.to_dict(),
                    "rows_redacted": True,
                }

        timing = assess_freshness_and_stream(
            as_of=as_of,
            quality_status=ds_status,
            received_at=received_at,
            is_streaming=is_streaming,
            last_heartbeat_at=last_heartbeat_at,
            is_daily_snapshot=is_daily_snapshot,
            ohlcv_integrity=ohlcv_integrity,
        )

        # Synchronize quote realtime/session metadata with freshness & stream guard
        if name == "quote" and isinstance(payload_data, dict):
            payload_data["is_realtime"] = timing["is_realtime"]
            payload_data["session"] = timing["session"]
            hash_material = payload_data

        snapshot_id = compute_snapshot_id(
            schema_version=SCHEMA_VERSION,
            source=source,
            tool=name,
            ticker=ticker,
            as_of=timing["as_of"],
            payload=hash_material,
        )

        result = {
            "ticker": ticker,
            "source": source,
            "source_provider": ds_provider,
            "source_verified": source_verified,
            "source_license": source_license,
            "license_status": "granted",
            "as_of": timing["as_of"],
            "received_at": timing["received_at"],
            "session": timing["session"],
            "delay": timing["delay"],
            "delay_seconds": timing["delay_seconds"],
            "freshness": timing["freshness"],
            "is_realtime": timing["is_realtime"],
            "stream_status": timing["stream_status"],
            "heartbeat_age_seconds": timing["heartbeat_age_seconds"],
            "coverage": coverage,
            "quality": timing["freshness"],
            "detail": ds_detail,
            "license_flags": license_flags,
            "schema_version": SCHEMA_VERSION,
            "snapshot_id": snapshot_id,
            "data": payload_data,
        }
        result.update(extra)
        return result

    @staticmethod
    def _normalize_bars_for_provider(frame: Any, provider: str, *, limit: int | None):
        if provider == "yahoo_finance":
            return normalize_yahoo_ohlcv(frame, limit=limit)
        if provider == "schwab":
            return normalize_schwab_ohlcv(frame, limit=limit)
        return normalize_alpaca_ohlcv(frame, limit=limit, provider=provider)

    @staticmethod
    def _normalize_quote_for_provider(
        ticker: str,
        raw: dict[str, Any],
        provider: str,
        *,
        received_at: str,
        is_realtime: bool,
    ) -> dict[str, Any]:
        if provider == "yahoo_finance":
            return normalize_yahoo_quote(ticker, raw, received_at=received_at)
        if provider == "schwab":
            return normalize_schwab_quote(ticker, raw, received_at=received_at, is_realtime=is_realtime)
        return normalize_alpaca_quote(ticker, raw, received_at=received_at, is_realtime=is_realtime, provider=provider)

    @staticmethod
    def _extract_generic_rows(frame: Any) -> list[dict[str, Any]]:
        if isinstance(frame, list):
            return [dict(r) for r in frame]
        if hasattr(frame, "iterrows"):
            out = []
            for idx, series in frame.iterrows():
                rec = {str(k): (v.item() if hasattr(v, "item") else v) for k, v in series.to_dict().items()}
                if not any(k in rec for k in ("date", "Date", "日期")):
                    rec["date"] = str(idx)[:10]
                out.append(rec)
            return out
        return []

    @staticmethod
    def _license_flags_for(provider: str) -> list[str]:
        if provider == "yahoo_finance":
            return ["yahoo_unofficial_delayed", "research_only_no_redistribution"]
        if provider == "schwab":
            return ["schwab_private_oauth_required", "not_for_third_party_redistribution"]
        return ["repository_snapshot", "verify_upstream_terms", "not_for_third_party_redistribution"]

    def _unavailable(
        self,
        ticker: str,
        *,
        source: str,
        provider: str,
        reason: str,
        tool: str,
        inference_boundary: str = "",
    ) -> dict[str, Any]:
        received_at = self._received_at()
        snapshot_id = compute_snapshot_id(
            schema_version=SCHEMA_VERSION,
            source=source,
            tool=tool,
            ticker=ticker,
            as_of=None,
            payload={"quality": "unavailable", "detail": reason},
        )
        out: dict[str, Any] = {
            "ticker": ticker,
            "source": source,
            "source_provider": provider,
            "source_verified": False,
            "source_license": "default_denied",
            "license_status": "default_denied",
            "as_of": None,
            "received_at": received_at,
            "session": None,
            "delay": "unavailable",
            "delay_seconds": None,
            "freshness": "unavailable",
            "is_realtime": False,
            "stream_status": "disconnected",
            "heartbeat_age_seconds": None,
            "coverage": 0,
            "quality": "unavailable",
            "detail": reason,
            "license_flags": ["default_denied"],
            "schema_version": SCHEMA_VERSION,
            "snapshot_id": snapshot_id,
            "data": None,
        }
        if inference_boundary:
            out["inference_boundary"] = inference_boundary
        return out


class UnifiedMarketDataClient:
    """Unified multi-Agent read-only query interface (in-process or MCP HTTP)."""

    def __init__(
        self,
        *,
        tools: DataTools | None = None,
        access: AccessControl | None = None,
        host: str | None = None,
        port: int | None = None,
    ):
        self._tools = tools
        self._access = access
        self._host = host
        self._port = port

    def query(self, *, token: str, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if self._host is not None and self._port is not None:
            return self._query_http(token=token, tool=tool, arguments=arguments)
        if self._tools is None or self._access is None:
            raise ValueError("client_not_configured")
        agent = self._access.authorize(token)
        if agent is None:
            raise PermissionError("unauthorized_or_rate_limited")
        return self._tools.call(tool, dict(arguments), agent=agent)

    def _query_http(self, *, token: str, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
        conn = HTTPConnection(self._host, self._port, timeout=10)
        body = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "_meta": {"io.modelcontextprotocol/protocolVersion": PROTOCOL_VERSION},
                "name": tool,
                "arguments": dict(arguments),
            },
        }
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "MCP-Protocol-Version": PROTOCOL_VERSION,
            "Mcp-Method": "tools/call",
            "Mcp-Name": tool,
        }
        try:
            conn.request("POST", "/mcp", json.dumps(body, allow_nan=False), headers)
            resp = conn.getresponse()
            raw = resp.read()
        finally:
            conn.close()
        payload = json.loads(raw) if raw else {}
        if resp.status == 401:
            raise PermissionError("unauthorized_or_rate_limited")
        if resp.status == 403:
            raise LicenseDeniedError(payload.get("error", {}).get("message", "license_denied"))
        if resp.status != 200:
            raise ValueError(payload.get("error", {}).get("message", f"http_{resp.status}"))
        return payload["result"]["structuredContent"]


def make_handler(tools: DataTools, access: AccessControl):
    """Stateless MCP Streamable HTTP transport (protocol 2026-07-28)."""
    version = PROTOCOL_VERSION

    class Handler(BaseHTTPRequestHandler):
        server_version = "SQRCDataMCP/2"

        def log_message(self, fmt, *args):
            return

        def send(self, status: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self) -> None:
            if self.path != "/mcp":
                return self.send(404, {"error": "not_found"})
            auth = self.headers.get("Authorization", "")
            agent = access.authorize(auth[7:]) if auth.startswith("Bearer ") else None
            if not agent:
                return self.send(401, {"error": "unauthorized_or_rate_limited"})
            req_id = None
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 65536:
                    raise ValueError("request_size_invalid")
                req = json.loads(self.rfile.read(size))
                if not isinstance(req, dict) or req.get("jsonrpc") != "2.0":
                    raise ValueError("jsonrpc_invalid")
                req_id = req.get("id")
                method = req.get("method")
                params = req.get("params") or {}
                if not isinstance(params, dict):
                    raise ValueError("params_invalid")
                meta = params.get("_meta") or {}
                body_version = meta.get("io.modelcontextprotocol/protocolVersion") if isinstance(meta, dict) else None
                header_version = self.headers.get("MCP-Protocol-Version")
                if body_version != version or header_version != body_version:
                    return self.send(
                        400,
                        {
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "error": {
                                "code": -32002,
                                "message": "UnsupportedProtocolVersionError",
                                "data": {"supported": [version]},
                            },
                        },
                    )
                if self.headers.get("Mcp-Method") != method:
                    raise ValueError("method_header_body_mismatch")
                name = params.get("name")
                if method == "tools/call" and self.headers.get("Mcp-Name") != name:
                    raise ValueError("name_header_body_mismatch")

                if method == "server/discover":
                    result = {
                        "protocolVersions": [version],
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "sqrc-data-readonly", "version": "2"},
                    }
                elif method == "tools/list":
                    result = {
                        "tools": [
                            {
                                "name": tool_name,
                                "description": "Read-only SQRC data; missing/unlicensed inputs are explicit.",
                                "inputSchema": {
                                    "type": "object",
                                    "properties": {k: {"type": v} for k, v in spec.items()},
                                    "required": ["ticker"],
                                    "additionalProperties": False,
                                },
                            }
                            for tool_name, spec in TOOLS.items()
                        ]
                    }
                elif method == "tools/call":
                    args = params.get("arguments")
                    if args is None:
                        args = {}
                    if not isinstance(args, dict):
                        raise ValueError("arguments_must_be_object")
                    call_args = dict(args)
                    if name == "ohlcv" and "limit" not in call_args:
                        call_args["limit"] = 20
                    data = tools.call(
                        name,
                        call_args,
                        agent=agent,
                        policy=access.policy if access.has_custom_policy else None,
                    )
                    result = {
                        "content": [{"type": "text", "text": json.dumps(data, ensure_ascii=False, allow_nan=False)}],
                        "structuredContent": data,
                        "isError": False,
                    }
                else:
                    raise ValueError("method_not_supported")
                self.send(200, {"jsonrpc": "2.0", "id": req_id, "result": result})
            except LicenseDeniedError as exc:
                self.send(403, {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32003, "message": str(exc)}})
            except (ValueError, TypeError, json.JSONDecodeError) as exc:
                self.send(400, {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": str(exc)}})
            except Exception:
                # Never drop HTTP connection or expose internals/tokens/paths.
                self.send(500, {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32603, "message": "internal_error"}})

        def do_GET(self) -> None:
            self.send(405, {"error": "stateless_server_no_get_stream"})

        def do_DELETE(self) -> None:
            self.send(405, {"error": "stateless_server_no_session"})

    return Handler
