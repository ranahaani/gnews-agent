"""Backend-agnostic vector store contract.

Backends: ``backends/chroma.py`` (default), ``backends/lance.py``
(``gnews-agent[lance]``, embedded) and ``backends/qdrant.py``
(``gnews-agent[qdrant]``, server URL or embedded local mode).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True)
class VectorHit:
    """Single semantic search result — ids hydrate against SQLite separately."""

    article_id: int
    score: float
    metadata: dict[str, Any]


class VectorStore(Protocol):
    """Minimal surface required by ingestion + query layers."""

    def upsert(self, article_id: int, embedding: list[float], metadata: dict[str, Any]) -> None:
        ...

    def query(
        self,
        embedding: list[float],
        *,
        k: int = 10,
        where: dict[str, Any] | None = None,
    ) -> list[VectorHit]:
        ...

    def count(self) -> int:
        ...

    def delete(self, article_id: int) -> None:
        ...


def make_vector_store(
    backend: str,
    *,
    persist_path: str,
    embed_model: str,
    embed_dim: int,
    qdrant_url: str | None = None,
) -> VectorStore:
    """Construct the configured backend lazily so optional extras stay opt-in.

    ``qdrant_url`` selects Qdrant server mode; without it Qdrant runs embedded
    under ``persist_path``. Other backends ignore it.
    """
    if backend == "chroma":
        from gnews_agent.storage.backends.chroma import ChromaVectorStore

        return ChromaVectorStore(
            persist_path=persist_path,
            embed_model=embed_model,
            embed_dim=embed_dim,
        )
    if backend == "lance":
        from gnews_agent.storage.backends.lance import LanceVectorStore

        return LanceVectorStore(
            persist_path=persist_path,
            embed_model=embed_model,
            embed_dim=embed_dim,
        )
    if backend == "qdrant":
        from gnews_agent.storage.backends.qdrant import QdrantVectorStore

        return QdrantVectorStore(
            persist_path=persist_path,
            embed_model=embed_model,
            embed_dim=embed_dim,
            qdrant_url=qdrant_url,
        )
    raise ValueError(f"unknown vector backend: {backend!r}")
