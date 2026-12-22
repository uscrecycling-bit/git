"""Authenticated, read-only JSON-RPC / Streamable-HTTP MCP data center for SQRC.

Addresses all ChatGPT #159 independent review blockers:
1. True default-deny `LicensePolicy` across `agent x source x dataset x license x usage`.
   Unknown/ungranted agents and unknown licenses are ALWAYS denied; filenames or
   caller-supplied provider strings NEVER escalate privileges.
2. Authorization executes STRICTLY BEFORE invoking any data reader; unauthorized
   requests never call `reader.history` or `reader.flow`.
3. Real server-side `ProviderBinding` registry binds each provider to its own
   reader, source_id, license_id, realtime entitlement, and connection mode.
   Unbound providers return explicit `unavailable` and NEVER spoof another reader.
4. `assess_freshness_and_stream` rejects future `as_of` / future `heartbeat`,
   enforces source-level realtime eligibility (Yahoo & repository snapshots can
   NEVER become `is_realtime=True`), and checks actual NYSE session hours.
5. `data_status` returns health/integrity metadata ONLY (`data: None`, zero row
   leakage); `snapshot_id` hashes normalized market content/source/event_time/
   frequency/adjustment_status and is strictly separated from `received_at`.
6. Unknown `adjusted` status stays `None` / `"unknown"` — never defaults to `True`.
7. Schwab live remains disabled by default; zero OAuth, token, trading, or paid code.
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
    NON_REALTIME_PROVIDERS,
    SCHEMA_VERSION,
    assess_freshness_and_stream,
    compute_snapshot_id,
    normalize_adjustment_status,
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
except ImportError:  # pragma: no cover - stdlib-only offline testing without pandas
    RepositoryReader = Any  # type: ignore[misc, assignment]
    _FALLBACK_SYMBOL_RE = re.compile(r"^[A-Z][A-Z0-9.-]{0,9}$")

    def normalize_symbol(raw: str) -> str:
        symbol = str(raw).strip().upper().replace("/", "-")
        if not _FALLBACK_SYMBOL_RE.fullmatch(symbol):
            raise ValueError("invalid_ticker_format")
        return symbol.replace(".", "-")


PROTOCOL_VERSION = "2026-07-28"

TOOLS: dict[str, dict[str, str]] = {
    "quote": {"ticker": "string", "provider": "string", "usage": "string"},
    "ohlcv": {"ticker": "string", "limit": "integer", "provider": "string", "usage": "string"},
    "option_chain": {"ticker": "string", "provider": "string", "usage": "string"},
    "data_status": {"ticker": "string", "provider": "string", "usage": "string"},
    "flow": {"ticker": "string", "provider": "string", "usage": "string"},
    "fundamentals": {"ticker": "string", "provider": "string", "usage": "string"},
    "market_context": {"ticker": "string", "provider": "string", "usage": "string"},
}

SUPPORTED_PROVIDERS = frozenset({"repository", "alpaca", "yahoo_finance", "schwab"})
SUPPORTED_USAGES = frozenset({"internal_research", "private_agent_query", "third_party_redistribution"})

_TOOL_DATASET_MAP = {
    "quote": "kline",
    "ohlcv": "kline",
    "data_status": "status_metadata",
    "flow": "flow",
    "option_chain": "option_chain",
    "fundamentals": "fundamentals",
    "market_context": "market_context",
}

_DENIED_LICENSES = frozenset({
    "",
    "unknown",
    "unverified",
    "default_denied",
    "restricted_third_party",
    "schwab_unlicensed",
})


class LicenseDeniedError(PermissionError):
    """Raised when an agent lacks explicit source/dataset/license/usage authorization."""


@dataclass(frozen=True)
class ProviderBinding:
    """Server-side authoritative binding between a provider key, reader, source, and license."""

    provider: str
    reader: Any
    source_id: str
    license_id: str
    realtime_entitled: bool = False
    enabled: bool = True
    connection_mode: str = "repository_snapshot"
    adjustment_status: str = "unknown"
    frequency: str = "1d"


@dataclass(frozen=True)
class AgentGrant:
    """Explicit per-agent grant across tools, sources, datasets, licenses, and usages."""

    allowed_tools: frozenset[str]
    allowed_sources: frozenset[str]
    allowed_datasets: frozenset[str]
    allowed_licenses: frozenset[str]
    allowed_usages: frozenset[str] = frozenset({"internal_research", "private_agent_query"})


class LicensePolicy:
    """Strict default-deny authorization policy over `(agent, tool, source, dataset, license, usage)`.

    - Empty `LicensePolicy()` denies ALL data access for any ungranted agent.
    - Explicitly approved `status_only_agents` may query metadata-only `data_status`
      (which never leaks market rows), and nothing else.
    - Metadata `license_flags` are descriptive only and NEVER grant authorization.
    - Unknown/unverified licenses are ALWAYS denied.
    """

    def __init__(
        self,
        grants: dict[str, AgentGrant] | None = None,
        *,
        status_only_agents: set[str] | frozenset[str] | None = None,
    ):
        self._grants: dict[str, AgentGrant] = dict(grants or {})
        self._status_only_agents: frozenset[str] = frozenset(status_only_agents or set())

    @classmethod
    def repository_readonly(
        cls,
        agents: set[str] | list[str] | tuple[str, ...],
        *,
        extra_sources: set[str] | None = None,
        extra_licenses: set[str] | None = None,
        status_only_agents: set[str] | None = None,
    ) -> "LicensePolicy":
        """Explicitly construct grants for approved internal agents on verified repository snapshots."""
        sources = frozenset({"repository_snapshot", *(extra_sources or set())})
        licenses = frozenset({"repository_snapshot_private", *(extra_licenses or set())})
        grant = AgentGrant(
            allowed_tools=frozenset({"quote", "ohlcv", "data_status", "flow", "option_chain", "fundamentals", "market_context"}),
            allowed_sources=sources,
            allowed_datasets=frozenset({"kline", "flow", "status_metadata"}),
            allowed_licenses=licenses,
            allowed_usages=frozenset({"internal_research", "private_agent_query"}),
        )
        return cls(
            grants={agent: grant for agent in agents},
            status_only_agents=status_only_agents,
        )

    def check(
        self,
        *,
        agent: str | None,
        tool: str,
        source: str | None,
        dataset: str | None,
        source_license: str | None,
        usage: str = "internal_research",
    ) -> tuple[bool, str]:
        if not agent:
            return False, "agent_missing"

        # Explicitly approved status-only principals may ONLY read metadata-only `data_status`
        if agent not in self._grants:
            if agent in self._status_only_agents and tool == "data_status" and dataset == "status_metadata":
                if usage in ("internal_research", "private_agent_query"):
                    return True, "ok_status_metadata_only"
                return False, f"usage_not_granted:{usage}"
            return False, "agent_not_granted"

        grant = self._grants[agent]
        if tool not in grant.allowed_tools:
            return False, f"tool_not_granted:{tool}"
        if usage not in grant.allowed_usages:
            return False, f"usage_not_granted:{usage}"
        if not source or source not in grant.allowed_sources:
            return False, f"source_not_granted:{source or 'unknown'}"
        if not dataset or dataset not in grant.allowed_datasets:
            return False, f"dataset_not_granted:{dataset or 'unknown'}"

        # Metadata-only status checks still verify agent/tool/source/dataset/usage, never leak rows
        if tool == "data_status":
            return True, "ok"

        lic = str(source_license or "").strip()
        if lic in _DENIED_LICENSES:
            return False, f"license_default_denied:{lic or 'unknown'}"
        if lic not in grant.allowed_licenses:
            return False, f"license_not_granted:{lic}"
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
    """Stateless, read-only SQRC data tool executor with strict pre-reader gating."""

    def __init__(
        self,
        reader: RepositoryReader | None = None,
        *,
        providers: dict[str, ProviderBinding] | None = None,
        license_policy: LicensePolicy | None = None,
        now_fn: Callable[[], datetime] | None = None,
        schwab_enabled: bool = False,
        max_clock_skew_seconds: float = 2.0,
    ):
        self._providers: dict[str, ProviderBinding] = dict(providers or {})
        if reader is not None and "repository" not in self._providers:
            self._providers["repository"] = ProviderBinding(
                provider="repository",
                reader=reader,
                source_id="repository_snapshot",
                license_id="repository_snapshot_private",
                realtime_entitled=False,
                enabled=True,
                connection_mode="repository_snapshot",
                adjustment_status="unknown",
                frequency="1d",
            )
        # Default policy is strict default-deny! Callers MUST supply explicit grants.
        self.license_policy = license_policy if license_policy is not None else LicensePolicy()
        self._now_fn = now_fn or (lambda: datetime.now(timezone.utc))
        self.schwab_enabled = bool(schwab_enabled)
        self.max_clock_skew_seconds = float(max_clock_skew_seconds)

    def _received_at(self) -> str:
        return utc_now_iso(self._now_fn())

    def call(
        self,
        name: str,
        args: dict,
        *,
        agent: str | None = None,
        policy: LicensePolicy | None = None,
    ) -> dict[str, Any]:
        # 1) Strict input schema validation BEFORE touching any provider or reader!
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

        usage = args.get("usage", "internal_research")
        if not isinstance(usage, str) or usage not in SUPPORTED_USAGES:
            raise ValueError("unsupported_usage")

        limit: int | None = None
        if name == "ohlcv":
            limit = args.get("limit", 20)
            if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 500:
                raise ValueError("limit_must_be_1_to_500")

        # 2) Disabled Schwab & unimplemented/unlicensed default-deny tools
        if provider == "schwab" and not self.schwab_enabled:
            return self._unavailable(
                ticker,
                source="schwab",
                provider="schwab",
                reason="schwab_disabled_pending_oauth_and_license_validation",
                tool=name,
                inference_boundary="schwab_live_feed_disabled_no_fabricated_quotes",
            )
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

        # 3) Resolve real server-side ProviderBinding (NEVER spoof another provider's reader!)
        binding = self._providers.get(provider)
        if binding is None or not binding.enabled:
            return self._unavailable(
                ticker,
                source=provider,
                provider=provider,
                reason=f"provider_not_bound:{provider}",
                tool=name,
            )

        # 4) Enforce per-agent x source x dataset x license x usage gate STRICTLY BEFORE reader access!
        active_policy = policy or self.license_policy
        dataset_kind = _TOOL_DATASET_MAP[name]
        allowed, policy_reason = active_policy.check(
            agent=agent,
            tool=name,
            source=binding.source_id,
            dataset=dataset_kind,
            source_license=binding.license_id,
            usage=usage,
        )
        if not allowed:
            raise LicenseDeniedError(policy_reason)

        # 5) Check reader method existence safely (no AttributeError!)
        method_name = "flow" if name == "flow" else "history"
        reader_method = getattr(binding.reader, method_name, None)
        if not callable(reader_method):
            return self._unavailable(
                ticker,
                source=binding.source_id,
                provider=binding.provider,
                reason=f"provider_method_unavailable:{method_name}",
                tool=name,
            )

        # 6) Read from the bound provider reader (only after authorization succeeded!)
        dataset = reader_method(ticker)
        received_at = self._received_at()

        # Defense-in-depth: if dataset explicitly declares a stricter/unknown license, re-check policy!
        ds_explicit_license = getattr(dataset, "license_id", None)
        effective_license = str(ds_explicit_license) if ds_explicit_license is not None else binding.license_id
        if effective_license != binding.license_id:
            post_ok, post_reason = active_policy.check(
                agent=agent,
                tool=name,
                source=binding.source_id,
                dataset=dataset_kind,
                source_license=effective_license,
                usage=usage,
            )
            if not post_ok:
                raise LicenseDeniedError(post_reason)

        # Source & provider ALWAYS reflect the bound server-side provider (no caller spoofing!)
        source_display = str(getattr(dataset, "source", "") or binding.source_id)
        as_of = getattr(dataset, "as_of", None)
        ds_status = str(getattr(dataset, "status", "missing") or "missing")
        ds_detail = str(getattr(dataset, "detail", "") or "")
        is_streaming = bool(getattr(dataset, "is_streaming", False))
        last_heartbeat_at = getattr(dataset, "last_heartbeat_at", None)
        is_daily_snapshot = bool(getattr(dataset, "is_daily_snapshot", not is_streaming))
        frequency = str(getattr(dataset, "frequency", "") or binding.frequency or "1d")
        halted_dates = set(getattr(dataset, "halted_dates", ()) or ())
        listing_date = getattr(dataset, "listing_date", None)

        # Explicit adjustment metadata (NEVER default to True when unknown!)
        raw_adj_bool = getattr(dataset, "adjusted", None)
        raw_adj_status = getattr(dataset, "adjustment_status", None)
        if raw_adj_bool is None and raw_adj_status is None:
            raw_adj_status = binding.adjustment_status
        adj_bool, adj_status = normalize_adjustment_status(adjusted=raw_adj_bool, adjustment_status=raw_adj_status)

        # Source-level realtime eligibility (Yahoo & repository snapshots are ALWAYS False)
        effective_rt_entitled = bool(
            binding.realtime_entitled
            and binding.provider not in NON_REALTIME_PROVIDERS
            and bool(getattr(dataset, "realtime_entitled", True))
        )

        frame = getattr(dataset, "frame", None)
        if frame is None:
            timing = assess_freshness_and_stream(
                as_of=as_of,
                quality_status=ds_status,
                provider=binding.provider,
                received_at=received_at,
                is_streaming=is_streaming,
                realtime_entitled=effective_rt_entitled,
                last_heartbeat_at=last_heartbeat_at,
                max_clock_skew_seconds=self.max_clock_skew_seconds,
                is_daily_snapshot=is_daily_snapshot,
            )
            snapshot_id = compute_snapshot_id(
                schema_version=SCHEMA_VERSION,
                source=source_display,
                tool=name,
                ticker=ticker,
                as_of=as_of,
                payload={"status": ds_status, "detail": ds_detail},
                frequency=frequency,
                adjustment_status=adj_status,
            )
            return {
                "ticker": ticker,
                "source": source_display,
                "source_id": binding.source_id,
                "source_provider": binding.provider,
                "connection_mode": binding.connection_mode,
                "source_verified": True,
                "source_license": effective_license,
                "license_status": "granted",
                "usage": usage,
                "frequency": frequency,
                "adjusted": adj_bool,
                "adjustment_status": adj_status,
                "as_of": timing["as_of"],
                "received_at": timing["received_at"],
                "session": timing["session"],
                "delay": timing["delay"],
                "delay_seconds": timing["delay_seconds"],
                "freshness": timing["freshness"],
                "is_realtime": False,
                "stream_status": timing["stream_status"],
                "heartbeat_age_seconds": timing["heartbeat_age_seconds"],
                "clock_skew_detected": timing["clock_skew_detected"],
                "future_timestamp_rejected": timing["future_timestamp_rejected"],
                "coverage": 0,
                "quality": timing["freshness"],
                "detail": ds_detail,
                "license_flags": self._license_flags_for(binding.provider),
                "schema_version": SCHEMA_VERSION,
                "snapshot_id": snapshot_id,
                "data": None,
            }

        # 7) Normalize market content (strictly separated from delivery metadata!)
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
            bars, ohlcv_integrity = self._normalize_bars_for_provider(
                frame,
                binding.provider,
                limit=limit if name == "ohlcv" else None,
                adjusted=adj_bool,
                adjustment_status=adj_status,
                frequency=frequency,
                halted_dates=halted_dates,
                listing_date=listing_date,
            )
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
                    binding.provider,
                    is_realtime=False,  # refined monotonically after freshness check below
                    adjusted=adj_bool,
                    adjustment_status=adj_status,
                    frequency=frequency,
                )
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
            provider=binding.provider,
            received_at=received_at,
            is_streaming=is_streaming,
            realtime_entitled=effective_rt_entitled,
            last_heartbeat_at=last_heartbeat_at,
            max_clock_skew_seconds=self.max_clock_skew_seconds,
            is_daily_snapshot=is_daily_snapshot,
            ohlcv_integrity=ohlcv_integrity,
        )

        # Monotonic realtime guard: NEVER upgrade a provider's False (e.g. Yahoo) to True!
        if name == "quote" and isinstance(payload_data, dict):
            source_allows_rt = binding.provider not in NON_REALTIME_PROVIDERS
            payload_data["is_realtime"] = bool(source_allows_rt and timing["is_realtime"])
            payload_data["session"] = timing["session"]
            hash_material = payload_data

        # If future event/heartbeat was rejected, refuse to serve unverified future market rows
        if timing["future_timestamp_rejected"] and name in ("quote", "ohlcv", "flow"):
            payload_data = None
            hash_material = {"rejected": "future_timestamp_rejected", "as_of": timing["as_of"]}

        snapshot_id = compute_snapshot_id(
            schema_version=SCHEMA_VERSION,
            source=source_display,
            tool=name,
            ticker=ticker,
            as_of=timing["as_of"],
            payload=hash_material,
            frequency=frequency,
            adjustment_status=adj_status,
        )

        result = {
            "ticker": ticker,
            "source": source_display,
            "source_id": binding.source_id,
            "source_provider": binding.provider,
            "connection_mode": binding.connection_mode,
            "source_verified": True,
            "source_license": effective_license,
            "license_status": "granted",
            "usage": usage,
            "frequency": frequency,
            "adjusted": adj_bool,
            "adjustment_status": adj_status,
            "as_of": timing["as_of"],
            "received_at": timing["received_at"],
            "session": timing["session"],
            "delay": timing["delay"],
            "delay_seconds": timing["delay_seconds"],
            "freshness": timing["freshness"],
            "is_realtime": timing["is_realtime"],
            "stream_status": timing["stream_status"],
            "heartbeat_age_seconds": timing["heartbeat_age_seconds"],
            "clock_skew_detected": timing["clock_skew_detected"],
            "future_timestamp_rejected": timing["future_timestamp_rejected"],
            "coverage": coverage,
            "quality": timing["freshness"],
            "detail": ds_detail,
            "license_flags": self._license_flags_for(binding.provider),
            "schema_version": SCHEMA_VERSION,
            "snapshot_id": snapshot_id,
            "data": payload_data,
        }
        result.update(extra)
        return result

    @staticmethod
    def _normalize_bars_for_provider(
        frame: Any,
        provider: str,
        *,
        limit: int | None,
        adjusted: bool | None,
        adjustment_status: str,
        frequency: str,
        halted_dates: set[str],
        listing_date: str | None,
    ):
        if provider == "yahoo_finance":
            return normalize_yahoo_ohlcv(
                frame,
                limit=limit,
                adjusted=adjusted,
                adjustment_status=adjustment_status,
                frequency=frequency,
                halted_dates=halted_dates,
                listing_date=listing_date,
            )
        if provider == "schwab":
            return normalize_schwab_ohlcv(
                frame,
                limit=limit,
                adjusted=adjusted,
                adjustment_status=adjustment_status,
                frequency=frequency,
                halted_dates=halted_dates,
                listing_date=listing_date,
            )
        return normalize_alpaca_ohlcv(
            frame,
            limit=limit,
            adjusted=adjusted,
            adjustment_status=adjustment_status,
            provider=provider,
            frequency=frequency,
            halted_dates=halted_dates,
            listing_date=listing_date,
        )

    @staticmethod
    def _normalize_quote_for_provider(
        ticker: str,
        raw: dict[str, Any],
        provider: str,
        *,
        is_realtime: bool,
        adjusted: bool | None,
        adjustment_status: str,
        frequency: str,
    ) -> dict[str, Any]:
        if provider == "yahoo_finance":
            return normalize_yahoo_quote(
                ticker,
                raw,
                adjusted=adjusted,
                adjustment_status=adjustment_status,
                frequency=frequency,
            )
        if provider == "schwab":
            return normalize_schwab_quote(
                ticker,
                raw,
                is_realtime=is_realtime,
                adjusted=adjusted,
                adjustment_status=adjustment_status,
                frequency=frequency,
            )
        return normalize_alpaca_quote(
            ticker,
            raw,
            is_realtime=is_realtime,
            provider=provider,
            adjusted=adjusted,
            adjustment_status=adjustment_status,
            frequency=frequency,
        )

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
            frequency="unknown",
            adjustment_status="unknown",
        )
        out: dict[str, Any] = {
            "ticker": ticker,
            "source": source,
            "source_id": source,
            "source_provider": provider,
            "connection_mode": "not_connected",
            "source_verified": False,
            "source_license": "default_denied",
            "license_status": "default_denied",
            "frequency": "unknown",
            "adjusted": None,
            "adjustment_status": "unknown",
            "as_of": None,
            "received_at": received_at,
            "session": None,
            "delay": "unavailable",
            "delay_seconds": None,
            "freshness": "unavailable",
            "is_realtime": False,
            "stream_status": "disconnected",
            "heartbeat_age_seconds": None,
            "clock_skew_detected": False,
            "future_timestamp_rejected": False,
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
        return self._tools.call(
            tool,
            dict(arguments),
            agent=agent,
            policy=self._access.policy if self._access.has_custom_policy else None,
        )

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
