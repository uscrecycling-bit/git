"""Remember what the client showed, and compare a later supplied outcome.

Outcomes are caller-supplied observations. This module does not download
prices and cannot change formal model weights.
"""

from __future__ import annotations

from datetime import datetime, timezone


class FeedbackLedger:
    def __init__(self):
        self.entries: dict[str, dict] = {}
        self.cases: list[dict] = []
        self.suggestions: list[dict] = []

    def record(self, entry: dict) -> dict:
        request_id = str(entry.get("request_id") or "")
        if not request_id:
            raise ValueError("request_id_required")
        saved = {
            "request_id": request_id,
            "tickers": list(entry.get("tickers") or []),
            "kind": entry.get("kind"),
            "model_versions": list(entry.get("model_versions") or ["unspecified"]),
            "as_of": list(entry.get("as_of") or []),
            "direction": entry.get("direction") if entry.get("direction") in {"多", "空", "中性"} else None,
            "per_ticker": [
                row for row in (entry.get("per_ticker") or [])
                if isinstance(row, dict) and isinstance(row.get("ticker"), str)
            ],
            "evidence": entry.get("evidence"),
            "invalidation": entry.get("invalidation") if isinstance(entry.get("invalidation"), str) else None,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "weights_changed": False,
        }
        self.entries[request_id] = saved
        return saved

    def record_outcome(self, request_id: str, outcome: dict) -> dict:
        snap = self.entries.get(request_id)
        if snap is None:
            raise KeyError("unknown_request")
        if not isinstance(outcome, dict):
            raise ValueError("outcome_must_be_object")
        realized = outcome.get("direction") if outcome.get("direction") in {"多", "空", "中性"} else None
        case = {
            "request_id": request_id,
            "compared": snap.get("direction") is not None and realized is not None,
            "mismatch": bool(snap.get("direction") and realized and snap["direction"] != realized),
            "invalidation": outcome.get("invalidation_hit") is True,
            "weights_changed": False,
        }
        if not case["compared"]:
            case["note"] = "无法对比：缺少原始方向或事后方向。"
        elif case["mismatch"]:
            case["note"] = "方向与随后结果不一致，记为错误判断案例。"
        else:
            case["note"] = "方向与随后结果一致。这不是新的概率。"
        if case["invalidation"]:
            case["note"] += " 信号失效条件已被标记。"
        self.cases.append(case)
        return case

    def suggest(self, request_id: str, note: str) -> dict:
        if request_id not in self.entries:
            raise KeyError("unknown_request")
        if not isinstance(note, str) or not note.strip() or len(note) > 500:
            raise ValueError("suggestion_rejected")
        item = {
            "request_id": request_id,
            "note": note.strip(),
            "status": "pending_reviewer",
            "weights_changed": False,
        }
        self.suggestions.append(item)
        return item

    def apply_update(self, *_args, **_kwargs):
        raise PermissionError("formal_weights_are_not_writable")
