"""Public :class:`NewsMemory` facade.

Stage 1 wires ingestion and stats. Query/AI/MCP land in later stages and are
left as ``NotImplementedError`` stubs that point at the responsible stage.
"""
from __future__ import annotations

import datetime as _dt
import logging
import sqlite3
import time
from typing import Any

from gnews_agent.ai.client import LLMClient, LLMConfig
from gnews_agent.ai.sentiment import score_sentiment, score_sentiment_timeline
from gnews_agent.ai.summarizer import make_brief
from gnews_agent.config import NewsMemoryConfig
from gnews_agent.exceptions import LLMKeyMissingError
from gnews_agent.ingestion.embedder import Embedder, make_embedder
from gnews_agent.ingestion.enricher import enriched_text
from gnews_agent.ingestion.fetcher import Fetcher
from gnews_agent.query import (
    KEYWORD_MIN_COVERAGE,
    RRF_K,
    blend,
    parse_date,
    recency_score,
    reciprocal_rank_fusion,
    term_coverage,
)
from gnews_agent.storage.sqlite_store import SqliteStore
from gnews_agent.storage.vector_store import VectorHit, VectorStore, make_vector_store
from gnews_agent.tracing import Tracer, article_refs, get_tracer

logger = logging.getLogger(__name__)


class NewsMemory:
    """Persistent semantic memory over GNews articles."""

    def __init__(
        self,
        config: NewsMemoryConfig | None = None,
        *,
        fetcher: Fetcher | None = None,
        embedder: Embedder | None = None,
        sqlite_store: SqliteStore | None = None,
        vector_store: VectorStore | None = None,
        llm_client: LLMClient | None = None,
        **overrides: Any,
    ) -> None:
        self.config = config or NewsMemoryConfig(**overrides)
        self.config.ensure_dirs()

        self._sqlite = sqlite_store or SqliteStore(self.config.db_path)
        self._embedder = embedder or make_embedder(
            backend=self.config.embed_backend,
            embed_model=self.config.embed_model,
            embed_dim=self.config.embed_dim,
        )
        self._vectors = vector_store or make_vector_store(
            self.config.vector_backend,
            persist_path=str(self.config.vector_path),
            embed_model=self._embedder.embed_model,
            embed_dim=self._embedder.embed_dim,
            qdrant_url=self.config.qdrant_url,
        )
        self._fetcher = fetcher or Fetcher(
            language=self.config.language,
            country=self.config.country,
            max_results=self.config.max_fetch_results,
            min_interval_seconds=self.config.fetch_min_interval_seconds,
        )
        self._llm = llm_client  # built lazily by _get_llm()

    # ------------------------------------------------------------------
    # ingestion
    # ------------------------------------------------------------------

    def ingest(
        self,
        topics: str | list[str],
        *,
        method: str = "get_news",
    ) -> dict[str, dict[str, int]]:
        """Fetch + dedup + embed + store articles for one or many topics.

        Returns ``{topic: {fetched, new, skipped, status}}``.
        """
        if isinstance(topics, str):
            topics = [topics]

        summary: dict[str, dict[str, int]] = {}
        for topic in topics:
            summary[topic] = self._ingest_topic(topic, method=method)
        return summary

    def _ingest_topic(self, topic: str, *, method: str) -> dict[str, int | str]:
        started = time.monotonic()
        run_id = self._sqlite.start_crawl_run(topic=topic, method=method)

        try:
            result = self._fetcher.fetch(topic, method=method)
        except Exception as exc:
            self._sqlite.finish_crawl_run(
                run_id,
                fetched=0,
                new_articles=0,
                skipped_dupes=0,
                status="failed",
                error_message=str(exc),
                duration_seconds=time.monotonic() - started,
            )
            raise

        if result.rate_limited:
            self._sqlite.finish_crawl_run(
                run_id,
                fetched=0,
                new_articles=0,
                skipped_dupes=0,
                status="rate_limited",
                error_message=result.error,
                duration_seconds=time.monotonic() - started,
            )
            return {"fetched": 0, "new": 0, "skipped": 0, "status": "rate_limited"}

        new_count = 0
        skipped = 0
        for raw in result.articles:
            if not raw.get("title") or not raw.get("url"):
                continue
            raw.setdefault("country", self.config.country)
            raw.setdefault("language", self.config.language)
            raw["embed_model"] = self._embedder.embed_model
            raw["embed_dim"] = self._embedder.embed_dim

            if self._sqlite.is_duplicate(raw["title"], raw.get("publisher_name")):
                skipped += 1
                self._sqlite.record_seen(raw["title"], raw.get("publisher_name"), None)
                continue

            try:
                article_id = self._sqlite.insert_article(raw)
            except sqlite3.IntegrityError:
                # url_hash UNIQUE backstop fired — a different headline shares the URL.
                skipped += 1
                continue

            text = enriched_text(raw)
            embedding = self._embedder.embed([text])[0]
            self._vectors.upsert(
                article_id,
                embedding,
                metadata={
                    "topic": raw.get("topic"),
                    "country": raw.get("country"),
                    "language": raw.get("language"),
                    "publisher": raw.get("publisher_name"),
                    "published_date": raw.get("published_date"),
                    "title": raw.get("title"),
                    "url": raw.get("url"),
                    "document": text,
                },
            )
            self._sqlite.record_seen(raw["title"], raw.get("publisher_name"), article_id)
            new_count += 1

        self._sqlite.finish_crawl_run(
            run_id,
            fetched=len(result.articles),
            new_articles=new_count,
            skipped_dupes=skipped,
            status="success",
            duration_seconds=time.monotonic() - started,
        )
        return {
            "fetched": len(result.articles),
            "new": new_count,
            "skipped": skipped,
            "status": "success",
        }

    # ------------------------------------------------------------------
    # introspection
    # ------------------------------------------------------------------

    def stats(self) -> dict[str, Any]:
        total = self._sqlite.count_articles()
        vector_count = self._vectors.count()
        return {
            "total_articles": total,
            "vector_count": vector_count,
            "embed_model": self._embedder.embed_model,
            "embed_dim": self._embedder.embed_dim,
        }

    # ------------------------------------------------------------------
    # later-stage stubs — fail loudly until wired up
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # query
    # ------------------------------------------------------------------

    def search(
        self,
        query: str,
        *,
        days: int | None = None,
        country: str | None = None,
        language: str | None = None,
        semantic: bool | None = None,
        limit: int = 10,
        mode: str | None = None,
    ) -> list[dict[str, Any]]:
        """Search stored articles with metadata filters + recency-blended re-rank.

        ``mode`` is ``"hybrid"`` (default), ``"semantic"`` or ``"keyword"``.
        ``semantic`` is the legacy alias: ``True`` means ``"semantic"`` and
        ``False`` means ``"keyword"``. Any mode falls back to SQLite FTS5
        keyword search when the vector store reports zero rows (cold cache).

        Hybrid fuses the vector and FTS5 BM25 rankings with Reciprocal Rank
        Fusion, after dropping keyword candidates that contain less than
        ``KEYWORD_MIN_COVERAGE`` of the query's content words. When the best
        vector score is below ``config.vector_weak_threshold`` or the vector
        branch errors, it returns the keyword ranking tagged
        ``search_mode="keyword_fallback"``.
        """
        mode = _resolve_mode(mode, semantic)
        since_iso = self._since_iso(days)
        try:
            cold_cache = mode != "keyword" and self._vectors.count() == 0
        except Exception:
            if mode != "hybrid":
                raise
            logger.warning("vector store unavailable; using keyword fallback", exc_info=True)
            return self._keyword_fallback(self._sqlite.fts_search(
                query, limit=limit, country=country, language=language, since_iso=since_iso
            ))
        if mode == "keyword" or cold_cache:
            return self._keyword_search(
                query, limit=limit, country=country, language=language, since_iso=since_iso
            )
        if mode == "semantic":
            hits = self._vector_candidates(
                query, limit=limit, country=country, language=language, since_iso=since_iso
            )
            results = [
                {**self._row_to_article(row), "score": self._blend(hit.score, row),
                 "search_mode": "semantic"}
                for hit, row in hits
            ]
            results.sort(key=lambda r: r["score"], reverse=True)
            return results[:limit]
        return self._hybrid_search(
            query, limit=limit, country=country, language=language, since_iso=since_iso
        )

    def _keyword_search(
        self,
        query: str,
        *,
        limit: int,
        country: str | None,
        language: str | None,
        since_iso: str | None,
    ) -> list[dict[str, Any]]:
        rows = self._sqlite.fts_search(
            query, limit=limit, country=country, language=language, since_iso=since_iso
        )
        return [
            {**self._row_to_article(row), "score": 0.0, "search_mode": "keyword"}
            for row in rows
        ]

    def _vector_candidates(
        self,
        query: str,
        *,
        limit: int,
        country: str | None,
        language: str | None,
        since_iso: str | None,
    ) -> list[tuple[VectorHit, dict[str, Any]]]:
        """Vector hits hydrated from SQLite, in vector order, after metadata filters."""
        embedding = self._embedder.embed([query])[0]
        where = _build_where_clause(country=country, language=language)
        # Fetch a wider candidate window so post-filter still hits ``limit``.
        candidates = self._vectors.query(embedding, k=max(limit * 3, limit), where=where)
        articles = self._sqlite.get_articles([hit.article_id for hit in candidates])
        hydrated: list[tuple[VectorHit, dict[str, Any]]] = []
        for hit in candidates:
            row = articles.get(hit.article_id)
            if row is None:
                continue
            if since_iso and (row.get("published_at") or "") < since_iso:
                continue
            hydrated.append((hit, row))
        return hydrated

    def _hybrid_search(
        self,
        query: str,
        *,
        limit: int,
        country: str | None,
        language: str | None,
        since_iso: str | None,
    ) -> list[dict[str, Any]]:
        keyword_rows = self._sqlite.fts_search(
            query,
            limit=max(limit * 3, limit),
            country=country,
            language=language,
            since_iso=since_iso,
        )
        try:
            vector_hits = self._vector_candidates(
                query, limit=limit, country=country, language=language, since_iso=since_iso
            )
        except Exception:
            logger.warning("vector branch failed; using keyword fallback", exc_info=True)
            vector_hits = []
        best = max((hit.score for hit, _ in vector_hits), default=None)
        if best is None or best < self.config.vector_weak_threshold:
            return self._keyword_fallback(keyword_rows[:limit])

        # OR-joined FTS matches on common words would otherwise collect a
        # second RRF term for unrelated articles and outrank vector-only hits.
        keyword_rows = [
            row for row in keyword_rows
            if term_coverage(query, _searchable_text(row)) >= KEYWORD_MIN_COVERAGE
        ]
        vector_ids = [hit.article_id for hit, _ in vector_hits]
        keyword_ids = [int(row["id"]) for row in keyword_rows]
        fused = reciprocal_rank_fusion([vector_ids, keyword_ids])
        # Normalise by the best possible fused score (rank 1 in both branches).
        max_fused = 2.0 / (RRF_K + 1)
        rows = {**{int(r["id"]): r for r in keyword_rows}, **{h.article_id: r for h, r in vector_hits}}
        vector_rank = {aid: rank for rank, aid in enumerate(vector_ids, 1)}
        keyword_rank = {aid: rank for rank, aid in enumerate(keyword_ids, 1)}
        results = [
            {
                **self._row_to_article(rows[aid]),
                "score": self._blend(score / max_fused, rows[aid]),
                "search_mode": "hybrid",
                "vector_rank": vector_rank.get(aid),
                "keyword_rank": keyword_rank.get(aid),
            }
            for aid, score in fused.items()
        ]
        results.sort(key=lambda r: r["score"], reverse=True)
        return results[:limit]

    def _keyword_fallback(self, keyword_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {**self._row_to_article(row), "score": 0.0, "search_mode": "keyword_fallback",
             "vector_rank": None, "keyword_rank": rank}
            for rank, row in enumerate(keyword_rows, 1)
        ]

    @staticmethod
    def _blend(relevance: float, row: dict[str, Any]) -> float:
        published = parse_date(row.get("published_at") or row.get("published_date"))
        return blend(relevance, recency_score(published))

    def timeline(
        self,
        topic: str | None = None,
        *,
        days: int | None = None,
        start: str | None = None,
        end: str | None = None,
    ) -> list[dict[str, Any]]:
        """Day-by-day article counts for ``topic`` (keyless, SQL only)."""
        start_iso = start or self._since_iso(days)
        end_iso = end
        return self._sqlite.timeline(topic, start_iso=start_iso, end_iso=end_iso)

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _since_iso(days: int | None) -> str | None:
        if days is None:
            return None
        cutoff = _dt.datetime.now(_dt.timezone.utc) - _dt.timedelta(days=days)
        return cutoff.strftime("%Y-%m-%d")

    @staticmethod
    def _row_to_article(row: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": row["id"],
            "title": row["title"],
            "url": row["url"],
            "publisher": row.get("publisher_name"),
            "published_date": row.get("published_date"),
            "summary": row.get("summary"),
            "country": row.get("country"),
            "language": row.get("language"),
            "topic": row.get("topic"),
        }

    # ------------------------------------------------------------------
    # AI layer
    # ------------------------------------------------------------------

    def brief(
        self,
        topic: str,
        *,
        days: int = 7,
        max_articles: int = 20,
        include_citations: bool = True,
    ) -> dict[str, Any]:
        """Cited brief on ``topic`` for the last ``days`` days.

        Requires an LLM key — raises :class:`LLMKeyMissingError` otherwise.
        v1 ships without story clustering; articles are passed in
        recency-blended search order.
        """
        tracer = get_tracer()
        with tracer.observation(
            "gnews.brief", input={"topic": topic, "days": days, "max_articles": max_articles}
        ) as root:
            articles = self._traced_search(tracer, topic, days=days, limit=max_articles)
            if not articles:
                result = {
                    "summary": f"No articles for {topic!r} in the last {days} days.",
                    "citations": [],
                    "sentiment": "neutral",
                    "article_count": 0,
                }
            else:
                result = make_brief(self._get_llm(), topic=topic, days=days, articles=articles)
            root.update(output={
                "article_count": result["article_count"],
                "citation_count": len(result["citations"]),
                "sentiment": result["sentiment"],
            })
        if not include_citations:
            result.pop("citations", None)
        return result

    def _traced_search(self, tracer: Tracer, topic: str, *, days: int, limit: int) -> list[dict[str, Any]]:
        with tracer.observation(
            "retrieval", as_type="retriever",
            input={"query": topic, "mode": "hybrid", "k": limit, "days": days},
        ) as retrieval:
            started = time.perf_counter()
            articles = self.search(topic, days=days, limit=limit)
            retrieval.update(
                output=article_refs(articles),
                metadata={"latency_ms": round((time.perf_counter() - started) * 1000, 1)},
            )
        return articles

    def sentiment(
        self,
        topic: str,
        *,
        days: int = 14,
        timeline: bool = False,
        max_articles: int = 15,
    ) -> dict[str, Any]:
        """Sentiment over the corpus for ``topic`` — optional day-by-day breakdown.

        Caps articles fed to the LLM at ``max_articles`` (default 15) to keep
        the prompt small enough for small models (Groq llama-3.1-8b etc.) to
        produce valid JSON within the token budget.
        """
        articles = self.search(topic, days=days, limit=max_articles)
        llm = self._get_llm()
        if timeline:
            return {
                "overall": _aggregate_overall(score_sentiment(llm, topic=topic, articles=articles)),
                "timeline": score_sentiment_timeline(llm, topic=topic, articles=articles),
                "article_count": len(articles),
            }
        return score_sentiment(llm, topic=topic, articles=articles)

    def _get_llm(self) -> LLMClient:
        if self._llm is not None:
            return self._llm
        if not self.config.llm_provider or not self.config.llm_model:
            raise LLMKeyMissingError(
                "brief()/sentiment() require llm_provider + llm_model on NewsMemoryConfig. "
                "Set them explicitly or pass an LLMClient when constructing NewsMemory."
            )
        self._llm = LLMClient(LLMConfig(
            provider=self.config.llm_provider,
            model=self.config.llm_model,
        ))
        return self._llm

    def monitor(self, topics: list[str], **kwargs: Any) -> dict[str, Any]:
        raise NotImplementedError("NewsMemory.monitor lands alongside the MCP server in Stage 5")

    def export(self, path: str, **kwargs: Any) -> str:
        raise NotImplementedError("NewsMemory.export is post-v1")

    # ------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        self._sqlite.close()


def _aggregate_overall(corpus_level: dict[str, Any]) -> dict[str, Any]:
    """Pluck the corpus-wide verdict for the timeline mode's ``overall`` slot."""
    return {
        "label": corpus_level.get("overall", "neutral"),
        "score": corpus_level.get("score", 0.0),
        "rationale": corpus_level.get("rationale"),
    }


SEARCH_MODES = ("hybrid", "semantic", "keyword")


def _searchable_text(row: dict[str, Any]) -> str:
    """The columns ``articles_fts`` indexes."""
    return " ".join(str(row.get(col) or "") for col in ("title", "summary", "full_text"))


def _resolve_mode(mode: str | None, semantic: bool | None) -> str:
    """Merge ``mode`` with the legacy ``semantic`` flag; reject contradictions."""
    legacy = None if semantic is None else ("semantic" if semantic else "keyword")
    if mode is None:
        return legacy or "hybrid"
    if mode not in SEARCH_MODES:
        raise ValueError(f"unknown search mode {mode!r}; expected one of {SEARCH_MODES}")
    if legacy is not None and legacy != mode:
        raise ValueError(f"semantic={semantic} contradicts mode={mode!r}")
    return mode


def _build_where_clause(*, country: str | None, language: str | None) -> dict[str, Any] | None:
    """Build a Chroma-compatible ``where`` filter.

    Chroma requires ``$and`` to combine more than one field; a flat
    ``{country, language}`` dict is rejected. Single-key filters pass
    through as-is. Returns ``None`` when no filter is needed.
    """
    clauses: list[dict[str, Any]] = []
    if country:
        clauses.append({"country": country})
    if language:
        clauses.append({"language": language})
    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}
