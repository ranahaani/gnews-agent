"""Cited brief generation.

Article fields and the topic are untrusted (indirect prompt injection). The
prompt wraps each article in an ``<article id="n">`` data block with angle
brackets escaped, and :func:`enforce_citations` drops every URL in the model
output that is not one of the supplied article URLs. See docs/SECURITY.md.
"""
from __future__ import annotations

import logging
import re
import time
from importlib.resources import files
from typing import Any

from gnews_agent.ai.client import LLMClient
from gnews_agent.tracing import get_tracer
from gnews_agent.validation import MAX_QUERY_CHARS, strip_invisible

logger = logging.getLogger(__name__)

PROMPT_VERSION = "brief_v2"
MAX_FIELD_CHARS = {
    "title": 300,
    "publisher": 120,
    "published_date": 64,
    "url": 2048,
    "summary": 1500,
    "full_text": 2000,
}
FALLBACK_SUMMARY = (
    "Brief unavailable: the model returned a malformed response. "
    "See the cited source articles."
)
SENTIMENTS = frozenset({"positive", "negative", "neutral", "mixed"})
LINK_REMOVED = "[link removed]"

_WHITESPACE = re.compile(r"\s+")
_MARKDOWN_LINK = re.compile(r"(!?)\[([^\]]*)\]\(\s*<?([^)\s>]*)>?(?:\s+\"[^\"]*\")?\s*\)")
_BARE_URL = re.compile(r"https?://[^\s<>()\[\]\"'`]+", re.IGNORECASE)
_TRAILING_PUNCTUATION = ".,;:!?"


def _load_template(version: str = PROMPT_VERSION) -> str:
    return files("gnews_agent.ai.prompts").joinpath(f"{version}.txt").read_text(encoding="utf-8")


def _neutralise(value: Any, max_chars: int) -> str:
    """Flatten whitespace, drop control/format chars, cap length, escape ``<`` and ``>``."""
    text = strip_invisible(_WHITESPACE.sub(" ", str(value or ""))).strip()
    if len(text) > max_chars:
        text = text[:max_chars].rstrip() + "…"
    return text.replace("<", "&lt;").replace(">", "&gt;")


def article_context(article: dict[str, Any]) -> str:
    """The text of one article exactly as it appears inside its prompt block."""
    return "\n".join(
        f"{field}: {_neutralise(article.get(field), cap)}"
        for field, cap in MAX_FIELD_CHARS.items()
        if article.get(field)
    )


def _format_articles(articles: list[dict[str, Any]]) -> str:
    return "\n".join(
        f'<article id="{idx}">\n{article_context(article)}\n</article>'
        for idx, article in enumerate(articles, 1)
    )


def build_prompt(*, topic: str, days: int, articles: list[dict[str, Any]]) -> str:
    return _load_template().format(
        topic=_neutralise(topic, MAX_QUERY_CHARS),
        days=int(days),
        articles_block=_format_articles(articles),
    )


def _allowed_urls(articles: list[dict[str, Any]]) -> list[str]:
    urls = [a.get("url") for a in articles]
    return list(dict.fromkeys(u for u in urls if isinstance(u, str) and u.startswith(("https://", "http://"))))


def _guard_summary(summary: str, allowed: set[str], removed: list[str]) -> str:
    def link(match: re.Match[str]) -> str:
        is_image, text, url = match.groups()
        if url in allowed:
            return match.group(0)
        removed.append(url)
        return "" if is_image else text

    def bare(match: re.Match[str]) -> str:
        raw = match.group(0)
        url = raw.rstrip(_TRAILING_PUNCTUATION)
        if url in allowed:
            return raw
        removed.append(url)
        return LINK_REMOVED + raw[len(url):]

    return _BARE_URL.sub(bare, _MARKDOWN_LINK.sub(link, summary))


def _guard_citations(raw: Any, allowed: set[str], removed: list[str]) -> tuple[list[str], bool]:
    items = [raw] if isinstance(raw, str) else raw if isinstance(raw, list) else []
    malformed = not isinstance(raw, (str, list))
    kept: list[str] = []
    for item in items:
        if not isinstance(item, str):
            malformed = True
        elif item in allowed:
            kept.append(item)
        else:
            removed.append(item)
    return list(dict.fromkeys(kept)), malformed


def enforce_citations(brief: Any, allowed_urls: list[str]) -> dict[str, Any]:
    """Return a new brief whose links and citations are limited to ``allowed_urls``.

    Never raises: a non-dict response or non-string summary degrades to
    :data:`FALLBACK_SUMMARY`. Only ``summary``, ``citations`` and a valid
    ``sentiment`` survive; ``guardrails`` lists every URL that was removed.
    """
    allowed = set(allowed_urls)
    response = brief if isinstance(brief, dict) else {}
    removed: list[str] = []
    summary = response.get("summary")
    malformed = not isinstance(brief, dict) or not isinstance(summary, str)
    summary = FALLBACK_SUMMARY if not isinstance(summary, str) else _guard_summary(summary, allowed, removed)
    citations, bad_citations = _guard_citations(
        response.get("citations", list(allowed_urls)), allowed, removed
    )
    sentiment = response.get("sentiment", "neutral")
    valid_sentiment = isinstance(sentiment, str) and sentiment in SENTIMENTS
    return {
        "summary": summary,
        "citations": citations,
        "sentiment": sentiment if valid_sentiment else "neutral",
        "guardrails": {
            "removed_urls": removed,
            "flagged": bool(removed) or malformed or bad_citations or not valid_sentiment,
        },
    }


def make_brief(
    llm: LLMClient,
    *,
    topic: str,
    days: int,
    articles: list[dict[str, Any]],
) -> dict[str, Any]:
    """Render the brief prompt, call the model, enforce citations on the reply."""
    prompt = build_prompt(topic=topic, days=days, articles=articles)
    with get_tracer().observation(
        "llm.brief",
        as_type="generation",
        model=llm.config.model,
        version=PROMPT_VERSION,
        input={"topic": topic, "days": days, "article_ids": [a.get("id") for a in articles]},
    ) as generation:
        started = time.perf_counter()
        try:
            response = llm.complete_json(prompt)
        except ValueError:  # json.JSONDecodeError after the client's retries
            logger.warning("brief model response was not valid JSON; using fallback", exc_info=True)
            response = None
        latency_ms = round((time.perf_counter() - started) * 1000, 1)
        result = enforce_citations(response, _allowed_urls(articles))
        generation.update(
            output={"summary": result["summary"], "citations": result["citations"]},
            metadata={"prompt_version": PROMPT_VERSION, "provider": llm.config.provider,
                      "latency_ms": latency_ms, "guardrails": result["guardrails"]},
            **_usage_fields(llm),
        )
    return {**result, "article_count": len(articles), "prompt_version": PROMPT_VERSION}


def _usage_fields(llm: LLMClient) -> dict[str, Any]:
    """Langfuse ``usage_details``/``cost_details`` from the client's last LiteLLM call."""
    fields: dict[str, Any] = {}
    usage = getattr(llm, "last_usage", None)
    if usage:
        fields["usage_details"] = {"input": usage["prompt_tokens"], "output": usage["completion_tokens"]}
    cost = getattr(llm, "last_cost_usd", None)
    if cost is not None:
        fields["cost_details"] = {"total": cost}
    return fields
