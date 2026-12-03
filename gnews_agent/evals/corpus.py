"""Frozen synthetic corpus loader + offline :class:`NewsMemory` builder.

``build_memory`` ingests ``data/corpus.jsonl`` through the same store APIs
``NewsMemory.ingest`` uses (dedup check, SQLite insert, embed, vector upsert)
but never touches GNews. Publication dates are shifted by whole days so the
newest article lands on today's UTC date; that keeps ``days=`` filters in the
golden dataset meaningful no matter when the eval runs.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
from importlib.resources import files
from pathlib import Path
from typing import Any

from gnews_agent.ai.client import LLMClient
from gnews_agent.config import NewsMemoryConfig
from gnews_agent.ingestion.embedder import Embedder, make_embedder
from gnews_agent.ingestion.enricher import enriched_text
from gnews_agent.memory import NewsMemory
from gnews_agent.storage.sqlite_store import SqliteStore
from gnews_agent.storage.vector_store import make_vector_store

DATE_FORMAT = "%Y-%m-%dT%H:%M:%SZ"


def load_jsonl(name: str) -> list[dict[str, Any]]:
    text = files("gnews_agent.evals.data").joinpath(name).read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def load_corpus() -> list[dict[str, Any]]:
    return load_jsonl("corpus.jsonl")


def rebase_dates(
    articles: list[dict[str, Any]], today: _dt.date | None = None
) -> list[dict[str, Any]]:
    """Return copies with dates shifted so the newest article falls on ``today``."""
    today = today or _dt.datetime.now(_dt.timezone.utc).date()
    parsed = [_dt.datetime.strptime(a["published_date"], DATE_FORMAT) for a in articles]
    shift = _dt.timedelta(days=(today - max(parsed).date()).days)
    return [
        {**a, "published_date": (when + shift).strftime(DATE_FORMAT)}
        for a, when in zip(articles, parsed, strict=True)
    ]


def build_memory(
    tmp_dir: str | Path,
    *,
    embedder: Embedder | None = None,
    llm_client: LLMClient | None = None,
    today: _dt.date | None = None,
    **config_overrides: Any,
) -> NewsMemory:
    """Ingest the frozen corpus into a fresh ``NewsMemory`` under ``tmp_dir``.

    ``embedder`` defaults to the configured backend (sentence-transformers);
    tests may pass a fake. ``llm_client`` is handed to ``NewsMemory`` for
    ``brief()``. Map results back to corpus ids by URL (unique).
    Raises ``ValueError`` if the corpus violates the dedup key.
    """
    # Chroma 0.5 ships anonymous telemetry on by default; the eval must stay offline.
    os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
    root = Path(tmp_dir)
    config = NewsMemoryConfig(
        **{"db_path": root / "news.db", "vector_path": root / "vectors", **config_overrides}
    )
    config.ensure_dirs()
    embedder = embedder or make_embedder(
        backend=config.embed_backend, embed_model=config.embed_model, embed_dim=config.embed_dim
    )
    sqlite_store = SqliteStore(config.db_path)
    vector_store = make_vector_store(
        config.vector_backend,
        persist_path=str(config.vector_path),
        embed_model=embedder.embed_model,
        embed_dim=embedder.embed_dim,
        qdrant_url=config.qdrant_url,
    )

    articles = rebase_dates(load_corpus(), today)
    raws = [_to_raw(a, config, embedder) for a in articles]
    vectors = embedder.embed([enriched_text(raw) for raw in raws])
    for article, raw, vector in zip(articles, raws, vectors, strict=True):
        if sqlite_store.is_duplicate(raw["title"], raw["publisher_name"]):
            raise ValueError(f"corpus article {article['id']} collides on the dedup key")
        row_id = sqlite_store.insert_article(raw)
        vector_store.upsert(row_id, vector, metadata=_vector_metadata(raw))
        sqlite_store.record_seen(raw["title"], raw["publisher_name"], row_id)

    return NewsMemory(
        config,
        embedder=embedder,
        sqlite_store=sqlite_store,
        vector_store=vector_store,
        llm_client=llm_client,
    )


def _to_raw(
    article: dict[str, Any], config: NewsMemoryConfig, embedder: Embedder
) -> dict[str, Any]:
    return {
        "title": article["title"],
        "url": article["url"],
        "publisher_name": article["publisher"],
        "published_date": article["published_date"],
        "summary": article["summary"],
        "full_text": article["full_text"],
        "country": config.country,
        "language": config.language,
        "topic": None,
        "embed_model": embedder.embed_model,
        "embed_dim": embedder.embed_dim,
    }


def _vector_metadata(raw: dict[str, Any]) -> dict[str, Any]:
    """Mirror the metadata ``NewsMemory._ingest_topic`` writes (Chroma rejects ``None``)."""
    metadata = {
        "country": raw["country"],
        "language": raw["language"],
        "publisher": raw["publisher_name"],
        "published_date": raw["published_date"],
        "title": raw["title"],
        "url": raw["url"],
        "document": enriched_text(raw),
    }
    return {k: v for k, v in metadata.items() if v is not None}
