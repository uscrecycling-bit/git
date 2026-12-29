"""Argument checks and redaction. This module never reads the environment."""

from __future__ import annotations

import re
from typing import Any

_SECRET_VALUE = re.compile(
    r"(?i)(bearer\s+[a-z0-9._\-]{8,}|sk-[a-z0-9]{8,}|"
    r"(?:api[_-]?key|token|secret|password)\s*[:=]\s*\S+)"
)
_SENSITIVE_KEY = re.compile(r"(?i)secret|token|password|api[_-]?key|authorization|credential")
_ARG_NAME = re.compile(r"^[a-z_]{1,32}$")
_ARG_TEXT = re.compile(r"^[A-Za-z0-9._:\-]{1,32}$")


def sensitive_key(key: str) -> bool:
    return _SENSITIVE_KEY.search(str(key)) is not None


def redact(value: Any) -> Any:
    if isinstance(value, str):
        return _SECRET_VALUE.sub("[redacted]", value)
    if isinstance(value, dict):
        return {str(k): redact(v) for k, v in value.items() if not sensitive_key(str(k))}
    if isinstance(value, list):
        return [redact(v) for v in value]
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return value
    if isinstance(value, bool) or value is None:
        return value
    return "[unsupported]"


def arguments_ok(args: dict) -> str | None:
    if not isinstance(args, dict):
        return "arguments_must_be_object"
    for key, val in args.items():
        if not _ARG_NAME.fullmatch(str(key)):
            return "argument_name_rejected"
        if isinstance(val, bool) or val is None:
            return "argument_value_rejected"
        if isinstance(val, int):
            if not 1 <= val <= 500:
                return "argument_value_rejected"
            continue
        if isinstance(val, str) and _ARG_TEXT.fullmatch(val):
            continue
        return "argument_value_rejected"
    return None
