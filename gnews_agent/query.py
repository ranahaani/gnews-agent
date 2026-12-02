"""Query helpers — date parsing, hydration, re-ranking.

Kept in a dedicated module so ``NewsMemory`` stays an orchestration facade.
"""
from __future__ import annotations

import datetime as _dt
import math
import re
from collections.abc import Sequence

RRF_K = 60
_FTS_TOKEN = re.compile(r"\w+", re.UNICODE)
# Hybrid search drops keyword candidates that contain fewer than this share of
# the query's content words (Elasticsearch-style ``minimum_should_match``).
# Measured on the eval sets; see evals/reports/HYBRID_RETRIEVAL.md.
KEYWORD_MIN_COVERAGE = 0.5
# Lucene's default English stop set: words that never count toward coverage.
STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "if", "in", "into",
    "is", "it", "no", "not", "of", "on", "or", "such", "that", "the", "their", "then",
    "there", "these", "they", "this", "to", "was", "will", "with",
})


def parse_date(value: str | None) -> _dt.datetime | None:
    """Best-effort parser for the date formats GNews returns.

    Returns ``None`` when the input is missing or unparseable — callers
    decide what to do with unparseable dates rather than the parser raising.
    """
    if not value:
        return None
    fmts = (
        "%a, %d %b %Y %H:%M:%S %Z",   # RFC822 GNews default ("Mon, 16 Jun 2026 12:00:00 GMT")
        "%a, %d %b %Y %H:%M:%S GMT",
        "%Y-%m-%dT%H:%M:%S%z",
        "%Y-%m-%dT%H:%M:%SZ",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d",
    )
    for fmt in fmts:
        try:
            return _dt.datetime.strptime(value, fmt)
        except (ValueError, TypeError):
            continue
    return None


def recency_score(published: _dt.datetime | None, *, half_life_days: float = 3.0) -> float:
    """Exponential decay toward 0 as ``published`` ages, anchored at 1.0 for "now".

    Articles with no parseable date score 0.5 — a neutral midpoint rather
    than being filtered out, since some publishers ship missing dates.
    """
    if published is None:
        return 0.5
    now = _dt.datetime.now(published.tzinfo) if published.tzinfo else _dt.datetime.now()
    age_days = max(0.0, (now - published).total_seconds() / 86400.0)
    return math.exp(-age_days / half_life_days)


def blend(similarity: float, recency: float, *, recency_weight: float = 0.3) -> float:
    """Convex combination of semantic similarity and recency."""
    return (1 - recency_weight) * similarity + recency_weight * recency


def fts_match_query(query: str) -> str:
    """Turn free text into a safe FTS5 MATCH expression.

    Every word token is double-quoted (so FTS5 operators such as ``NEAR``,
    ``AND``, ``*`` or column filters lose their meaning) and the tokens are
    joined with ``OR``. Returns ``""`` when the query has no word tokens.
    """
    return " OR ".join(f'"{token}"' for token in _FTS_TOKEN.findall(query))


def term_coverage(query: str, text: str) -> float:
    """Share of the query's distinct non-stopword tokens that occur in ``text``.

    Case-insensitive; returns 1.0 when the query has no content tokens.
    """
    wanted = {t.casefold() for t in _FTS_TOKEN.findall(query)} - STOPWORDS
    if not wanted:
        return 1.0
    present = {t.casefold() for t in _FTS_TOKEN.findall(text)}
    return len(wanted & present) / len(wanted)


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[int]], *, k: int = RRF_K
) -> dict[int, float]:
    """Sum ``1 / (k + rank)`` per id over every ranking (ranks start at 1)."""
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, item_id in enumerate(ranking, 1):
            fused[item_id] = fused.get(item_id, 0.0) + 1.0 / (k + rank)
    return fused
