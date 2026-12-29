"""Turn Chinese research requests into read-only tool plans and a report."""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field

from .feedback import FeedbackLedger
from .intent import Parsed, parse
from .report import authorized_archive_id, render_report
from .session import ResearchSession
from .transport import ReadOnlyMcpClient


@dataclass
class TurnResult:
    reply: str
    kind: str
    tickers: list[str]
    request_ids: list[str]
    calls: list[dict] = field(default_factory=list)
    duplicate: bool = False
    refused: bool = False
    evidence: str = "not_connected"
    archive_report_id: str | None = None


class _Ids:
    def __init__(self):
        self.prefix = uuid.uuid4().hex[:8]
        self.n = 0

    def __call__(self) -> str:
        self.n += 1
        return f"req-{self.prefix}-{self.n}"


class ResearchCommander:
    def __init__(
        self,
        bot: ReadOnlyMcpClient | None = None,
        data: ReadOnlyMcpClient | None = None,
        ledger: FeedbackLedger | None = None,
        ids=None,
        clock=None,
    ):
        self.bot = bot or ReadOnlyMcpClient("bot")
        self.data = data or ReadOnlyMcpClient("data")
        self.ledger = ledger or FeedbackLedger()
        self._ids = ids or _Ids()
        self.clock = clock or time.monotonic

    def handle(self, text: str, session: ResearchSession | None = None) -> TurnResult:
        session = session or ResearchSession(session_id="local")
        parsed = parse(text, session)
        if parsed.kind in {"refuse", "clarify"}:
            evidence = "refused" if parsed.kind == "refuse" else "not_connected"
            return TurnResult(
                reply=parsed.message or "",
                kind=parsed.kind,
                tickers=parsed.tickers,
                request_ids=[],
                refused=parsed.kind == "refuse",
                evidence=evidence,
            )

        timeframe = parsed.timeframe or session.timeframe
        plan = build_plan(parsed.kind, parsed.tickers, parsed.kinds)
        signature = json.dumps(
            {"kind": parsed.kind, "tickers": parsed.tickers, "timeframe": timeframe, "plan": plan},
            ensure_ascii=False,
        )
        if (
            session.last_signature == signature
            and session.last_reply
            and not parsed.refresh
            and _can_replay(self, session)
        ):
            previous = session.history[-1]["request_ids"] if session.history else []
            turn_id = previous[0] if previous else "dup"
            replay_results = _scoped(session.last_results, parsed.tickers)
            archive_id = authorized_archive_id(replay_results, parsed.tickers)
            reply = render_report(
                kind=parsed.kind,
                tickers=parsed.tickers,
                timeframe=timeframe,
                timeframe_requested=parsed.timeframe,
                timeframe_sent=False,
                request_id=turn_id,
                evidence=session.last_evidence or "not_connected",
                results=replay_results,
                wants_archive=parsed.wants_archive,
                duplicate=True,
                archive_id=archive_id,
                kinds=parsed.kinds,
            )
            return TurnResult(
                reply=reply,
                kind=parsed.kind,
                tickers=list(parsed.tickers),
                request_ids=list(previous),
                calls=[],
                duplicate=True,
                evidence=session.last_evidence or "not_connected",
                archive_report_id=archive_id,
            )

        turn_id = self._ids()
        results: list[dict] = []
        calls: list[dict] = []
        if plan:
            for endpoint, tool, args in plan:
                request_id = self._ids()
                client = self.bot if endpoint == "bot" else self.data
                result = client.call(
                    tool, args, request_id,
                    session_id=session.session_id,
                    subject=session.session_id,
                )
                results.append(result)
                calls.append({
                    "endpoint": endpoint,
                    "tool": tool,
                    "arguments": dict(args),
                    "request_id": request_id,
                    "invoked": bool(result.get("invoked")),
                    "status": result.get("status"),
                })
        scoped = _scoped(results, parsed.tickers)
        evidence = _evidence(parsed, plan, scoped)
        archive_id = authorized_archive_id(scoped, parsed.tickers)
        reply = render_report(
            kind=parsed.kind,
            tickers=parsed.tickers,
            timeframe=timeframe,
            timeframe_requested=parsed.timeframe,
            timeframe_sent=False,
            request_id=turn_id,
            evidence=evidence,
            results=scoped,
            wants_archive=parsed.wants_archive,
            duplicate=False,
            archive_id=archive_id,
            kinds=parsed.kinds,
        )
        per_ticker = _per_ticker(scoped)
        directions = [row["direction"] for row in per_ticker if row.get("direction")]
        invalidations = [row["invalidation"] for row in per_ticker if row.get("invalidation")]
        self.ledger.record({
            "request_id": turn_id,
            "tickers": parsed.tickers,
            "kind": parsed.kind,
            "model_versions": [row.get("model_version") or "未提供" for row in scoped] or ["未提供"],
            "as_of": [row.get("as_of") for row in scoped],
            "direction": directions[0] if len(set(directions)) == 1 and len(parsed.tickers) <= 1 else None,
            "invalidation": invalidations[0] if len(invalidations) == 1 and len(parsed.tickers) <= 1 else None,
            "per_ticker": per_ticker,
            "evidence": evidence,
        })
        session.last_evidence = evidence
        session.last_results = scoped
        session.last_cached_at = self.clock()
        session.last_auth = _auth_stamp(self)
        session.last_subject = session.session_id
        session.last_bot_digest = _safe_digest(self.bot)
        session.last_data_digest = _safe_digest(self.data)
        session.last_ok = (not scoped and evidence == "dependency") or (
            bool(scoped) and all(row.get("ok") is True for row in scoped)
        )
        session.remember(
            kind=parsed.kind,
            tickers=parsed.tickers,
            timeframe=parsed.timeframe,
            request_ids=[turn_id, *[call["request_id"] for call in calls]],
            signature=signature,
            reply=reply,
        )
        session.last_kinds = list(parsed.kinds or [parsed.kind])
        return TurnResult(
            reply=reply,
            kind=parsed.kind,
            tickers=list(parsed.tickers),
            request_ids=[turn_id, *[call["request_id"] for call in calls]],
            calls=calls,
            evidence=evidence,
            archive_report_id=archive_id,
        )


def _can_replay(self, session: ResearchSession) -> bool:
    if session.last_evidence in {None, "not_connected"} or not session.last_ok:
        return False
    if session.last_subject != session.session_id:
        _drop_market_cache(session)
        return False
    if session.last_auth != _auth_stamp(self):
        _drop_market_cache(session)
        return False
    if not _credentials_current(self, session):
        _drop_market_cache(session)
        return False
    if session.last_cached_at is None:
        return False
    ttl = 5.0 if session.last_evidence in {"live", "mixed"} else 30.0
    if self.clock() - session.last_cached_at > ttl:
        _drop_market_cache(session)
        return False
    return True


def _credentials_current(self, session: ResearchSession) -> bool:
    for client, saved in ((self.bot, session.last_bot_digest), (self.data, session.last_data_digest)):
        if getattr(client, "mode", "") != "live":
            continue
        current = _safe_digest(client)
        if not current or current != saved:
            return False
        if hasattr(client, "_live_permission_current") and not client._live_permission_current(saved):
            return False
    return True


def _safe_digest(client) -> str | None:
    digest = getattr(client, "_token_digest", None)
    if digest is None:
        return None
    try:
        return digest()
    except Exception:
        return None


def _drop_market_cache(session: ResearchSession) -> None:
    session.last_reply = None
    session.last_results = []
    session.last_ok = False
    session.last_signature = None
    session.last_evidence = None
    session.last_bot_digest = None
    session.last_data_digest = None


def _auth_stamp(self) -> str:
    bot = self.bot.auth_stamp() if hasattr(self.bot, "auth_stamp") else ""
    data = self.data.auth_stamp() if hasattr(self.data, "auth_stamp") else ""
    return bot + "|" + data


def build_plan(kind: str, tickers: list[str], kinds: list[str] | None = None) -> list[tuple[str, str, dict]]:
    selected = [item for item in (kinds or [kind]) if item]
    calls: list[tuple[str, str, dict]] = []
    seen: set[str] = set()
    for item in selected:
        for endpoint, tool, args in _calls_for(item, tickers):
            key = endpoint + "\n" + tool + "\n" + json.dumps(args, ensure_ascii=False, sort_keys=True)
            if key in seen:
                continue
            seen.add(key)
            calls.append((endpoint, tool, args))
    return calls


def _calls_for(kind: str, tickers: list[str]) -> list[tuple[str, str, dict]]:
    if kind == "status":
        return [("bot", "get_status", {})]
    if kind == "watchlist":
        return [("bot", "list_watchlist", {})]
    if kind == "alerts":
        return [("bot", "get_alerts", {})]
    if kind in {"mean_reversion", "trend", "valuation", "news"}:
        return []
    calls: list[tuple[str, str, dict]] = []
    for ticker in tickers:
        if kind == "report":
            calls.append(("bot", "analyze_stock", {"symbol": ticker}))
            calls.append(("data", "data_status", {"ticker": ticker}))
        elif kind == "quote":
            calls.append(("data", "quote", {"ticker": ticker}))
            calls.append(("bot", "get_quote", {"symbol": ticker}))
        elif kind == "ewt":
            calls.append(("bot", "get_elliott_wave", {"symbol": ticker}))
        elif kind == "turtle":
            calls.append(("bot", "get_turtle_signal", {"symbol": ticker}))
        elif kind == "flow":
            calls.append(("bot", "get_main_force_flow", {"symbol": ticker}))
            calls.append(("data", "flow", {"ticker": ticker}))
        elif kind == "options":
            calls.append(("data", "option_chain", {"ticker": ticker}))
    return calls


def _evidence(parsed: Parsed, plan: list, results: list[dict]) -> str:
    requested = set(parsed.kinds or [parsed.kind])
    if not plan and requested and requested <= {"mean_reversion", "trend", "valuation", "news"}:
        return "dependency"
    if not results:
        return "not_connected"
    modes = {row.get("evidence") for row in results}
    if "mock" in modes and "live" in modes:
        return "mixed"
    if modes == {"mock"}:
        return "mock"
    if modes == {"live"} and all(row.get("ok") is True for row in results):
        return "live"
    if "live" in modes:
        return "mixed"
    return "not_connected"


def _scoped(results: list[dict], tickers: list[str]) -> list[dict]:
    if not tickers:
        return list(results)
    return [row for row in results if not row.get("symbol") or row.get("symbol") in tickers]


def _per_ticker(results: list[dict]) -> list[dict]:
    found = []
    for row in results:
        data = row.get("data") if isinstance(row.get("data"), dict) else {}
        symbol = row.get("symbol")
        if not isinstance(symbol, str):
            continue
        direction = data.get("direction") if data.get("direction") in {"多", "空", "中性"} else None
        invalidation = data.get("invalidation") if isinstance(data.get("invalidation"), str) else None
        if direction or invalidation:
            found.append({
                "ticker": symbol,
                "direction": direction,
                "invalidation": invalidation,
                "model_version": row.get("model_version"),
            })
    return found
