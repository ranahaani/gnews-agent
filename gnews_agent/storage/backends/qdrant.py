"""Qdrant vector-store backend (``gnews-agent[qdrant]``).

Two modes behind one class:

- server: ``QdrantClient(url=qdrant_url)`` when ``NewsMemoryConfig.qdrant_url``
  is set (e.g. ``http://localhost:6333``);
- embedded local mode: ``QdrantClient(path=persist_path)`` otherwise, so tests
  and CI need no Docker. Local mode holds a file lock, so only one client per
  path can be open at a time.

The ``articles`` collection uses cosine distance. The embedding model and
dimension are written into the collection metadata on creation; opening it
with a different model or dimension raises :class:`EmbeddingDimMismatchError`.
Qdrant reports cosine similarity; scores are converted to Chroma's scale
(``2*cos - 1``) so ``NewsMemoryConfig.vector_weak_threshold`` is shared.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from gnews_agent.exceptions import EmbeddingDimMismatchError
from gnews_agent.storage.backends.lance import METADATA_COLUMNS
from gnews_agent.storage.vector_store import VectorHit

INSTALL_HINT = 'Qdrant backend requires the qdrant extra: pip install "gnews-agent[qdrant]"'


def _import_qdrant() -> tuple[Any, Any]:
    try:
        from qdrant_client import QdrantClient, models
    except ImportError as exc:
        raise ImportError(INSTALL_HINT) from exc
    return QdrantClient, models


def _match_value(value: Any) -> Any:
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise ValueError(f"unsupported filter value {value!r}; expected str or int")
    return value


def _conditions(where: dict[str, Any], models: Any) -> list[Any]:
    if len(where) != 1:
        raise ValueError(f"where must have exactly one key (use $and to combine): {where!r}")
    (key, value), = where.items()
    if key == "$and":
        if not isinstance(value, list) or not value:
            raise ValueError(f"$and expects a non-empty list of clauses: {where!r}")
        return [condition for clause in value for condition in _conditions(clause, models)]
    if key not in METADATA_COLUMNS:
        raise ValueError(f"unsupported filter field {key!r}; expected one of {METADATA_COLUMNS}")
    if isinstance(value, dict):
        if set(value) != {"$eq"}:
            raise ValueError(f"unsupported operator in {where!r}; only $eq is supported")
        value = value["$eq"]
    return [models.FieldCondition(key=key, match=models.MatchValue(value=_match_value(value)))]


def where_to_filter(where: dict[str, Any] | None, models: Any) -> Any:
    """Translate the Chroma ``where`` shapes NewsMemory builds into a Qdrant ``Filter``.

    Supported: ``{"field": value}``, ``{"field": {"$eq": value}}`` and
    ``{"$and": [clause, ...]}``. Unknown fields or operators raise ``ValueError``.
    """
    if not where:
        return None
    return models.Filter(must=_conditions(where, models))


class QdrantVectorStore:
    """Qdrant collection (server or embedded local mode) scoped to one embedding model."""

    collection_name = "articles"

    def __init__(
        self,
        *,
        persist_path: str,
        embed_model: str,
        embed_dim: int,
        qdrant_url: str | None = None,
    ) -> None:
        client_cls, self._models = _import_qdrant()
        self._embed_model = embed_model
        self._embed_dim = embed_dim
        if qdrant_url:
            self._client = client_cls(url=qdrant_url)
        else:
            Path(persist_path).mkdir(parents=True, exist_ok=True)
            self._client = client_cls(path=str(persist_path))
        if self._client.collection_exists(self.collection_name):
            self._check_model_lock()
        else:
            self._client.create_collection(
                self.collection_name,
                vectors_config=self._models.VectorParams(
                    size=embed_dim, distance=self._models.Distance.COSINE
                ),
                metadata={"embed_model": embed_model, "embed_dim": embed_dim},
            )

    def _check_model_lock(self) -> None:
        config = self._client.get_collection(self.collection_name).config
        stored_model = (config.metadata or {}).get("embed_model")
        stored_dim = config.params.vectors.size
        if stored_model != self._embed_model or stored_dim != self._embed_dim:
            raise EmbeddingDimMismatchError(
                f"qdrant collection was created with embed_model={stored_model!r}, "
                f"embed_dim={stored_dim} but this instance is configured for "
                f"embed_model={self._embed_model!r}, embed_dim={self._embed_dim}. "
                "Use a separate vector_path/collection or delete the existing one."
            )

    def _check_dim(self, embedding: list[float], what: str) -> None:
        if len(embedding) != self._embed_dim:
            raise EmbeddingDimMismatchError(
                f"{what} has dim={len(embedding)} but collection expects dim={self._embed_dim}"
            )

    def upsert(self, article_id: int, embedding: list[float], metadata: dict[str, Any]) -> None:
        self._check_dim(embedding, "embedding")
        payload = {
            **{name: str(metadata[name]) for name in METADATA_COLUMNS if metadata.get(name) is not None},
            "embed_model": self._embed_model,
            "embed_dim": self._embed_dim,
        }
        # Point id == article_id, so a second upsert overwrites the first.
        point = self._models.PointStruct(
            id=int(article_id), vector=[float(x) for x in embedding], payload=payload
        )
        self._client.upsert(self.collection_name, points=[point])

    def query(
        self,
        embedding: list[float],
        *,
        k: int = 10,
        where: dict[str, Any] | None = None,
    ) -> list[VectorHit]:
        self._check_dim(embedding, "query embedding")
        response = self._client.query_points(
            self.collection_name,
            query=[float(x) for x in embedding],
            query_filter=where_to_filter(where, self._models),
            limit=k,
            with_payload=True,
        )
        # Qdrant's cosine score is cos; Chroma's squared-L2 score on unit
        # vectors is 2*cos - 1, so report that for cross-backend parity.
        return [
            VectorHit(
                article_id=int(point.id),
                score=2.0 * float(point.score) - 1.0,
                metadata=dict(point.payload or {}),
            )
            for point in response.points
        ]

    def count(self) -> int:
        return int(self._client.count(self.collection_name, exact=True).count)

    def delete(self, article_id: int) -> None:
        self._client.delete(
            self.collection_name,
            points_selector=self._models.PointIdsList(points=[int(article_id)]),
        )
