"""Turn Chinese research requests into read-only tool plans and a report."""

from __future__ import annotations

import json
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
        self.n = 0

    def __call__(self) -> str:
        self.n += 1
        return f"req-{self.n}"


class ResearchCommander:
    def __init__(
        self,
        bot: ReadOnlyMcpClient | None = None,
        data: ReadOnlyMcpClient | None = None,
        ledger: FeedbackLedger | None = None,
        ids=None,
    ):
        self.bot = bot or ReadOnlyMcpClient("bot")
        self.data = data or ReadOnlyMcpClient("data")
        self.ledger = ledger or FeedbackLedger()
        self._ids = ids or _Ids()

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
        plan = build_plan(parsed.kind, parsed.tickers)
        signature = json.dumps(
            {"kind": parsed.kind, "tickers": parsed.tickers, "timeframe": timeframe, "plan": plan},
            ensure_ascii=False,
        )
        if session.last_signature == signature and session.last_reply and not parsed.refresh:
            previous = session.history[-1]["request_ids"] if session.history else []
            return TurnResult(
                reply="（重复请求，未再次调用模型）\n" + session.last_reply,
                kind=parsed.kind,
                tickers=list(parsed.tickers),
                request_ids=list(previous),
                calls=[],
                duplicate=True,
                evidence=session.last_evidence or "not_connected",
                archive_report_id=authorized_archive_id(session.last_results),
            )

        turn_id = self._ids()
        results: list[dict] = []
        calls: list[dict] = []
        if plan:
            for endpoint, tool, args in plan:
                request_id = self._ids()
                client = self.bot if endpoint == "bot" else self.data
                result = client.call(tool, args, request_id)
                results.append(result)
                calls.append({
                    "endpoint": endpoint,
                    "tool": tool,
                    "arguments": dict(args),
                    "request_id": request_id,
                    "invoked": bool(result.get("invoked")),
                    "status": result.get("status"),
                })
        elif parsed.kind == "news":
            results = list(session.last_results)

        evidence = _evidence(parsed, plan, results)
        archive_id = authorized_archive_id(results)
        reply = render_report(
            kind=parsed.kind,
            tickers=parsed.tickers,
            timeframe=timeframe,
            request_id=turn_id,
            evidence=evidence,
            results=results,
            wants_archive=parsed.wants_archive,
            duplicate=False,
            archive_id=archive_id,
        )
        direction = _direction(results)
        invalidation = _invalidation(results)
        self.ledger.record({
            "request_id": turn_id,
            "tickers": parsed.tickers,
            "kind": parsed.kind,
            "model_versions": [row.get("model_version") or "未提供" for row in results] or ["未提供"],
            "as_of": [row.get("as_of") for row in results],
            "direction": direction,
            "invalidation": invalidation,
            "evidence": evidence,
        })
        session.last_evidence = evidence
        if plan:
            session.last_results = results
        session.remember(
            kind=parsed.kind,
            tickers=parsed.tickers,
            timeframe=parsed.timeframe,
            request_ids=[turn_id, *[call["request_id"] for call in calls]],
            signature=signature,
            reply=reply,
        )
        return TurnResult(
            reply=reply,
            kind=parsed.kind,
            tickers=list(parsed.tickers),
            request_ids=[turn_id, *[call["request_id"] for call in calls]],
            calls=calls,
            evidence=evidence,
            archive_report_id=archive_id,
        )


def build_plan(kind: str, tickers: list[str]) -> list[tuple[str, str, dict]]:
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
    if not plan and parsed.kind in {"mean_reversion", "trend", "valuation"}:
        return "dependency"
    if not results:
        return "not_connected"
    modes = {row.get("evidence") for row in results}
    if modes == {"mock"}:
        return "mock"
    if modes == {"live"}:
        return "live"
    if "live" in modes or "mock" in modes:
        return "mock" if "live" not in modes else "live"
    return "not_connected"


def _direction(results: list[dict]):
    for row in results:
        data = row.get("data") if isinstance(row.get("data"), dict) else {}
        if data.get("direction") in {"多", "空", "中性"}:
            return data["direction"]
    return None


def _invalidation(results: list[dict]):
    for row in results:
        data = row.get("data") if isinstance(row.get("data"), dict) else {}
        if isinstance(data.get("invalidation"), str):
            return data["invalidation"]
    return None
