"""LanceDB vector-store backend (``gnews-agent[lance]``).

Embedded and serverless: the ``articles`` table lives as Lance files under
``persist_path``. The embedding model and dimension are written into the
Arrow schema metadata when the table is created; opening the table with a
different model or dimension raises :class:`EmbeddingDimMismatchError`.

Search is exact (flat) cosine search with filters applied before the top-k
cut, so results match a brute-force scan. Scores are reported on Chroma's
scale (``1 - squared L2 = 2*cos - 1`` for unit vectors) so
``NewsMemoryConfig.vector_weak_threshold`` means the same thing on both
backends.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from gnews_agent.exceptions import EmbeddingDimMismatchError
from gnews_agent.storage.vector_store import VectorHit

METADATA_COLUMNS = (
    "country",
    "language",
    "topic",
    "published_date",
    "publisher",
    "url",
    "title",
)
INSTALL_HINT = 'LanceDB backend requires the lance extra: pip install "gnews-agent[lance]"'


def _import_lancedb() -> tuple[Any, Any]:
    try:
        import lancedb
        import pyarrow as pa
    except ImportError as exc:
        raise ImportError(INSTALL_HINT) from exc
    return lancedb, pa


def _sql_literal(value: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise ValueError(f"unsupported filter value {value!r}; expected str, int or float")
    if isinstance(value, str):
        return "'" + value.replace("'", "''") + "'"
    return repr(value)


def where_to_sql(where: dict[str, Any] | None) -> str | None:
    """Translate the Chroma ``where`` shapes NewsMemory builds into a LanceDB filter.

    Supported: ``{"field": value}``, ``{"field": {"$eq": value}}`` and
    ``{"$and": [clause, ...]}``. Field names must be known metadata columns;
    anything else raises ``ValueError`` rather than silently matching nothing.
    """
    if not where:
        return None
    if len(where) != 1:
        raise ValueError(f"where must have exactly one key (use $and to combine): {where!r}")
    (key, value), = where.items()
    if key == "$and":
        if not isinstance(value, list) or not value:
            raise ValueError(f"$and expects a non-empty list of clauses: {where!r}")
        return " AND ".join(f"({where_to_sql(clause)})" for clause in value)
    if key not in METADATA_COLUMNS:
        raise ValueError(f"unsupported filter field {key!r}; expected one of {METADATA_COLUMNS}")
    if isinstance(value, dict):
        if set(value) != {"$eq"}:
            raise ValueError(f"unsupported operator in {where!r}; only $eq is supported")
        value = value["$eq"]
    return f"{key} = {_sql_literal(value)}"


class LanceVectorStore:
    """Persistent LanceDB table scoped to a single embedding model."""

    table_name = "articles"

    def __init__(self, *, persist_path: str, embed_model: str, embed_dim: int) -> None:
        lancedb, pa = _import_lancedb()
        self._embed_model = embed_model
        self._embed_dim = embed_dim
        Path(persist_path).mkdir(parents=True, exist_ok=True)
        self._db = lancedb.connect(str(persist_path))
        # create_table(exist_ok=True) rejects a differing schema with a generic
        # error, so open first and compare against the stored model lock.
        if self.table_name in self._db.list_tables().tables:
            self._table = self._db.open_table(self.table_name)
            self._check_model_lock()
        else:
            self._table = self._db.create_table(self.table_name, schema=self._schema(pa))

    def _schema(self, pa: Any) -> Any:
        fields = [
            pa.field("article_id", pa.int64(), nullable=False),
            pa.field("vector", pa.list_(pa.float32(), self._embed_dim)),
            *(pa.field(name, pa.string()) for name in METADATA_COLUMNS),
            pa.field("embed_model", pa.string()),
            pa.field("embed_dim", pa.int32()),
        ]
        metadata = {"embed_model": self._embed_model, "embed_dim": str(self._embed_dim)}
        return pa.schema(fields, metadata=metadata)

    def _check_model_lock(self) -> None:
        schema = self._table.schema
        stored = {k.decode(): v.decode() for k, v in (schema.metadata or {}).items()}
        stored_model = stored.get("embed_model")
        stored_dim = schema.field("vector").type.list_size
        if stored_model != self._embed_model or stored_dim != self._embed_dim:
            raise EmbeddingDimMismatchError(
                f"lance table was created with embed_model={stored_model!r}, "
                f"embed_dim={stored_dim} but this instance is configured for "
                f"embed_model={self._embed_model!r}, embed_dim={self._embed_dim}. "
                "Use a separate vector_path or delete the existing table."
            )

    def _check_dim(self, embedding: list[float], what: str) -> None:
        if len(embedding) != self._embed_dim:
            raise EmbeddingDimMismatchError(
                f"{what} has dim={len(embedding)} but table expects dim={self._embed_dim}"
            )

    def upsert(self, article_id: int, embedding: list[float], metadata: dict[str, Any]) -> None:
        self._check_dim(embedding, "embedding")
        row = {
            "article_id": int(article_id),
            "vector": [float(x) for x in embedding],
            **{name: _optional_str(metadata.get(name)) for name in METADATA_COLUMNS},
            "embed_model": self._embed_model,
            "embed_dim": self._embed_dim,
        }
        (
            self._table.merge_insert("article_id")
            .when_matched_update_all()
            .when_not_matched_insert_all()
            .execute([row])
        )

    def query(
        self,
        embedding: list[float],
        *,
        k: int = 10,
        where: dict[str, Any] | None = None,
    ) -> list[VectorHit]:
        self._check_dim(embedding, "query embedding")
        search = self._table.search(embedding).distance_type("cosine").limit(k)
        sql = where_to_sql(where)
        if sql:
            search = search.where(sql, prefilter=True)
        hits: list[VectorHit] = []
        for row in search.to_list():
            # Cosine distance d = 1 - cos; Chroma's squared-L2 score on unit
            # vectors is 1 - 2d, so report that for cross-backend parity.
            score = 1.0 - 2.0 * float(row.pop("_distance"))
            row.pop("vector", None)
            article_id = int(row.pop("article_id"))
            metadata = {key: value for key, value in row.items() if value is not None}
            hits.append(VectorHit(article_id=article_id, score=score, metadata=metadata))
        return hits

    def count(self) -> int:
        return int(self._table.count_rows())

    def delete(self, article_id: int) -> None:
        self._table.delete(f"article_id = {int(article_id)}")


def _optional_str(value: Any) -> str | None:
    return None if value is None else str(value)
