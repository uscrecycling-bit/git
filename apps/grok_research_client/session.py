"""Multi-turn research memory. Stores choices, not market history."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ResearchSession:
    session_id: str
    ticker: str | None = None
    timeframe: str = "1d"
    models: list[str] = field(default_factory=list)
    request_ids: list[str] = field(default_factory=list)
    last_kind: str | None = None
    last_kinds: list[str] = field(default_factory=list)
    last_signature: str | None = None
    last_reply: str | None = None
    last_evidence: str | None = None
    last_results: list[dict] = field(default_factory=list)
    last_cached_at: float | None = None
    last_auth: str | None = None
    last_ok: bool = False
    last_subject: str | None = None
    last_bot_digest: str | None = None
    last_data_digest: str | None = None
    history: list[dict] = field(default_factory=list)

    def remember(
        self,
        *,
        kind: str,
        tickers: list[str],
        timeframe: str | None,
        request_ids: list[str],
        signature: str,
        reply: str,
    ) -> None:
        if len(tickers) == 1:
            self.ticker = tickers[0]
        if timeframe:
            self.timeframe = timeframe
        self.models = [kind]
        self.last_kind = kind
        self.request_ids.extend(request_ids)
        self.last_signature = signature
        self.last_reply = reply
        self.history.append({
            "kind": kind,
            "tickers": list(tickers),
            "request_ids": list(request_ids),
        })
        if len(self.history) > 20:
            del self.history[:-20]
