"""Bounds for untrusted MCP/CLI arguments.

Queries and topics are only length- and character-checked here: they reach
SQLite as bound parameters and FTS5 through :func:`gnews_agent.query.fts_match_query`,
so SQL- or FTS-looking text is inert and is passed through unchanged.
"""
from __future__ import annotations

import datetime as _dt
import unicodedata
from typing import Any

from gnews_agent.exceptions import GNewsAgentError

MAX_QUERY_CHARS = 256
MAX_DAYS = 365
MAX_LIMIT = 100
MAX_TOPICS = 20


class InputValidationError(GNewsAgentError, ValueError):
    """Raised when an MCP/CLI argument is outside its allowed shape or range."""


def strip_invisible(text: str) -> str:
    """Drop control (Cc) and format (Cf: zero-width, bidi override, BOM) characters."""
    return "".join(ch for ch in text if unicodedata.category(ch) not in ("Cc", "Cf"))


def check_text(value: Any, *, name: str = "query") -> str:
    if not isinstance(value, str):
        raise InputValidationError(f"{name} must be a string")
    if len(value) > MAX_QUERY_CHARS:
        raise InputValidationError(f"{name} longer than {MAX_QUERY_CHARS} characters")
    if not strip_invisible(value).strip():
        raise InputValidationError(f"{name} is empty")
    return value


def check_topics(value: Any) -> list[str]:
    if not isinstance(value, list) or not 1 <= len(value) <= MAX_TOPICS:
        raise InputValidationError(f"topics must be a list of 1..{MAX_TOPICS} strings")
    return [check_text(t, name="topic") for t in value]


def _check_int(value: Any, *, name: str, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= maximum:
        raise InputValidationError(f"{name} must be an integer in 1..{maximum}")
    return value


def check_days(value: Any) -> int:
    return _check_int(value, name="days", maximum=MAX_DAYS)


def check_limit(value: Any, *, name: str = "limit") -> int:
    return _check_int(value, name=name, maximum=MAX_LIMIT)


def check_iso_date(value: Any, *, name: str) -> str:
    try:
        _dt.date.fromisoformat(value)
    except (TypeError, ValueError) as exc:
        raise InputValidationError(f"{name} must be a YYYY-MM-DD date") from exc
    if len(value) != 10:
        raise InputValidationError(f"{name} must be a YYYY-MM-DD date")
    return value
