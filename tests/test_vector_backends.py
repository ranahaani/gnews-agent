"""VectorStore contract tests run against every real embedded backend.

Each parametrised backend gets a fresh on-disk store under ``tmp_path``; no
fakes, no network. Qdrant runs in embedded local mode. The LanceDB and Qdrant
params are skipped when their extras are not installed; the Qdrant server
test is ``integration`` and also needs ``GNEWS_QDRANT_TEST_URL``.
"""
from __future__ import annotations

import datetime as _dt
import importlib.util
import math
import os

import pytest

from gnews_agent import NewsMemory, NewsMemoryConfig
from gnews_agent.evals.corpus import DATE_FORMAT, load_corpus, load_jsonl, rebase_dates
from gnews_agent.exceptions import EmbeddingDimMismatchError
from gnews_agent.ingestion.fetcher import Fetcher
from gnews_agent.storage.vector_store import VectorStore, make_vector_store
from tests.conftest import FakeEmbedder
from tests.test_fetcher import FakeGNews

LANCE_MISSING = importlib.util.find_spec("lancedb") is None
LANCE_SKIP_REASON = 'lancedb not installed; install with pip install "gnews-agent[lance]"'
QDRANT_MISSING = importlib.util.find_spec("qdrant_client") is None
QDRANT_SKIP_REASON = 'qdrant-client not installed; install with pip install "gnews-agent[qdrant]"'
BACKENDS = [
    "chroma",
    pytest.param("lance", marks=pytest.mark.skipif(LANCE_MISSING, reason=LANCE_SKIP_REASON)),
    pytest.param("qdrant", marks=pytest.mark.skipif(QDRANT_MISSING, reason=QDRANT_SKIP_REASON)),
]
DIM = 4
MODEL = "contract-embed"


def _unit(*values: float) -> list[float]:
    norm = math.sqrt(sum(v * v for v in values))
    return [v / norm for v in values]


def _meta(country: str = "US", language: str = "en", **extra: str) -> dict[str, str]:
    return {
        "country": country,
        "language": language,
        "topic": "robots",
        "published_date": "2026-11-17T08:10:00Z",
        "publisher": "Wire",
        "url": f"https://news.example/{country}-{language}",
        "title": f"Story {country} {language}",
        **extra,
    }


@pytest.fixture(autouse=True)
def _chroma_offline(monkeypatch):
    monkeypatch.setenv("ANONYMIZED_TELEMETRY", "False")


def _open(backend: str, path, *, model: str = MODEL, dim: int = DIM) -> VectorStore:
    return make_vector_store(backend, persist_path=str(path), embed_model=model, embed_dim=dim)


@pytest.mark.parametrize("backend", BACKENDS)
class TestVectorStoreContract:
    @pytest.fixture
    def store(self, backend, tmp_path) -> VectorStore:
        return _open(backend, tmp_path / backend)

    def test_empty_store(self, store):
        assert store.count() == 0
        assert store.query(_unit(1, 0, 0, 0), k=5) == []

    def test_upsert_count_delete(self, store):
        store.upsert(1, _unit(1, 0, 0, 0), _meta())
        store.upsert(2, _unit(0, 1, 0, 0), _meta("GB"))
        assert store.count() == 2
        store.delete(1)
        assert store.count() == 1
        assert [h.article_id for h in store.query(_unit(1, 0, 0, 0), k=5)] == [2]

    def test_upsert_is_idempotent_per_article_id(self, store):
        store.upsert(7, _unit(1, 0, 0, 0), _meta(title="old"))
        store.upsert(7, _unit(0, 1, 0, 0), _meta(title="new"))
        assert store.count() == 1
        (hit,) = store.query(_unit(0, 1, 0, 0), k=5)
        assert hit.article_id == 7
        assert hit.metadata["title"] == "new"
        assert hit.score == pytest.approx(1.0, abs=1e-5)

    def test_top_k_ordering_and_score_scale(self, store):
        vectors = {
            1: _unit(1, 0, 0, 0),
            2: _unit(1, 1, 0, 0),
            3: _unit(1, 1, 1, 0),
            4: _unit(0, 0, 0, 1),
        }
        for article_id, vector in vectors.items():
            store.upsert(article_id, vector, _meta())
        query = _unit(1, 0, 0, 0)
        hits = store.query(query, k=3)
        assert [h.article_id for h in hits] == [1, 2, 3]
        for hit in hits:
            cos = sum(a * b for a, b in zip(query, vectors[hit.article_id], strict=True))
            # Both backends report Chroma's scale: 1 - squared L2 = 2*cos - 1.
            assert hit.score == pytest.approx(2 * cos - 1, abs=1e-5)
        assert hits[0].score > hits[1].score > hits[2].score

    def test_single_key_filter(self, store):
        store.upsert(1, _unit(1, 0, 0, 0), _meta("US"))
        store.upsert(2, _unit(1, 0.1, 0, 0), _meta("GB"))
        hits = store.query(_unit(1, 0, 0, 0), k=5, where={"country": "GB"})
        assert [h.article_id for h in hits] == [2]
        assert hits[0].metadata["country"] == "GB"

    def test_and_filter(self, store):
        store.upsert(1, _unit(1, 0, 0, 0), _meta("US", "en"))
        store.upsert(2, _unit(1, 0.1, 0, 0), _meta("US", "fr"))
        store.upsert(3, _unit(1, 0.2, 0, 0), _meta("GB", "fr"))
        where = {"$and": [{"country": "US"}, {"language": "fr"}]}
        assert [h.article_id for h in store.query(_unit(1, 0, 0, 0), k=5, where=where)] == [2]

    def test_filter_is_applied_before_top_k(self, store):
        for article_id in range(1, 6):
            store.upsert(article_id, _unit(1, article_id / 10, 0, 0), _meta("US"))
        store.upsert(99, _unit(0, 0, 1, 0), _meta("GB"))
        hits = store.query(_unit(1, 0, 0, 0), k=1, where={"country": "GB"})
        assert [h.article_id for h in hits] == [99]

    def test_dimension_mismatch_on_upsert_and_query(self, store):
        with pytest.raises(EmbeddingDimMismatchError):
            store.upsert(1, [1.0, 0.0, 0.0], _meta())
        with pytest.raises(EmbeddingDimMismatchError):
            store.query([1.0, 0.0, 0.0], k=1)

    def test_reopen_with_other_model_is_refused(self, backend, tmp_path):
        path = tmp_path / backend
        _open(backend, path).upsert(1, _unit(1, 0, 0, 0), _meta())
        assert _open(backend, path).count() == 1
        with pytest.raises(EmbeddingDimMismatchError, match="embed_model"):
            _open(backend, path, model="other-embed")


EMBEDDED_EXTRA_BACKENDS = [
    pytest.param("lance", marks=pytest.mark.skipif(LANCE_MISSING, reason=LANCE_SKIP_REASON)),
    pytest.param("qdrant", marks=pytest.mark.skipif(QDRANT_MISSING, reason=QDRANT_SKIP_REASON)),
]


@pytest.mark.parametrize("backend", EMBEDDED_EXTRA_BACKENDS)
def test_reopen_with_other_dim_is_refused(backend, tmp_path):
    _open(backend, tmp_path).upsert(1, _unit(1, 0, 0, 0), _meta())
    with pytest.raises(EmbeddingDimMismatchError, match="embed_dim"):
        _open(backend, tmp_path, dim=DIM + 1)


@pytest.mark.parametrize("backend", EMBEDDED_EXTRA_BACKENDS)
@pytest.mark.parametrize(
    "where",
    [{"country": "US", "language": "en"}, {"url; DROP": "x"}, {"country": {"$ne": "US"}}],
)
def test_rejects_unsupported_where(backend, tmp_path, where):
    store = _open(backend, tmp_path)
    with pytest.raises(ValueError):
        store.query(_unit(1, 0, 0, 0), k=1, where=where)


@pytest.mark.skipif(LANCE_MISSING, reason=LANCE_SKIP_REASON)
def test_lance_filter_escapes_quotes(tmp_path):
    store = _open("lance", tmp_path)
    store.upsert(1, _unit(1, 0, 0, 0), _meta(publisher="O'Brien Wire"))
    store.upsert(2, _unit(1, 0.1, 0, 0), _meta(publisher="Wire"))
    hits = store.query(_unit(1, 0, 0, 0), k=5, where={"publisher": "O'Brien Wire"})
    assert [h.article_id for h in hits] == [1]


@pytest.mark.parametrize(("backend", "module"), [("lance", "lancedb"), ("qdrant", "qdrant_client")])
def test_import_error_points_to_extra(monkeypatch, tmp_path, backend, module):
    import builtins

    real_import = builtins.__import__

    def blocked(name, *args, **kwargs):
        if name == module:
            raise ImportError(f"No module named {module!r}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked)
    with pytest.raises(ImportError, match=rf'pip install "gnews-agent\[{backend}\]"'):
        _open(backend, tmp_path)


@pytest.mark.integration
@pytest.mark.skipif(QDRANT_MISSING, reason=QDRANT_SKIP_REASON)
@pytest.mark.skipif(
    not os.environ.get("GNEWS_QDRANT_TEST_URL"),
    reason="set GNEWS_QDRANT_TEST_URL (e.g. http://localhost:6333) to run against a Qdrant server",
)
def test_qdrant_server_mode_round_trip(monkeypatch, tmp_path):
    import uuid

    from qdrant_client import QdrantClient

    from gnews_agent.storage.backends.qdrant import QdrantVectorStore

    url = os.environ["GNEWS_QDRANT_TEST_URL"]
    collection = f"gnews_contract_{uuid.uuid4().hex}"
    monkeypatch.setattr(QdrantVectorStore, "collection_name", collection)
    store = make_vector_store(
        "qdrant", persist_path=str(tmp_path), embed_model=MODEL, embed_dim=DIM, qdrant_url=url
    )
    try:
        store.upsert(1, _unit(1, 0, 0, 0), _meta("US"))
        store.upsert(2, _unit(1, 0.1, 0, 0), _meta("GB"))
        hits = store.query(_unit(1, 0, 0, 0), k=5, where={"country": "GB"})
        assert [h.article_id for h in hits] == [2]
        assert not any(tmp_path.iterdir())
    finally:
        QdrantClient(url=url).delete_collection(collection)


def _corpus_items() -> list[dict]:
    return [
        {
            "title": a["title"],
            "url": a["url"],
            "description": a["summary"],
            "published date": _dt.datetime.strptime(a["published_date"], DATE_FORMAT)
            .strftime("%a, %d %b %Y %H:%M:%S GMT"),
            "publisher": {"title": a["publisher"], "href": "https://news.example"},
        }
        for a in rebase_dates(load_corpus())
    ]


@pytest.mark.parametrize("backend", EMBEDDED_EXTRA_BACKENDS)
def test_news_memory_ingest_then_hybrid_search(backend, tmp_path):
    corpus = load_corpus()
    memory = NewsMemory(
        config=NewsMemoryConfig(
            db_path=tmp_path / "news.db",
            vector_path=tmp_path / backend,
            vector_backend=backend,
            embed_model="fake-embed",
            embed_dim=8,
            vector_weak_threshold=float("-inf"),
        ),
        fetcher=Fetcher(gnews_client=FakeGNews(items=_corpus_items()), min_interval_seconds=0),
        embedder=FakeEmbedder(),
    )
    try:
        summary = memory.ingest("frozen-corpus")
        assert summary["frozen-corpus"]["new"] == len(corpus)
        assert memory.stats()["vector_count"] == len(corpus)

        query = next(q for q in load_jsonl("retrieval_queries.jsonl") if q["id"] == "lex01")
        url_to_id = {a["url"]: a["id"] for a in corpus}
        results = memory.search(query["query"], mode="hybrid", limit=10, country="US", language="en")
        assert results
        assert {r["search_mode"] for r in results} == {"hybrid"}
        assert any(r["vector_rank"] is not None for r in results)
        # FakeEmbedder vectors are arbitrary, so only the keyword branch's top
        # hit is pinned; it must survive fusion and be a relevant article.
        top_keyword = next(r for r in results if r["keyword_rank"] == 1)
        assert url_to_id[top_keyword["url"]] in query["expected_article_ids"]
    finally:
        memory.close()


@pytest.mark.skipif(LANCE_MISSING, reason=LANCE_SKIP_REASON)
def test_backend_parity_report_with_fake_embedder(tmp_path):
    from gnews_agent.evals import backend_parity

    report = backend_parity.run_parity(tmp_path, embedder=FakeEmbedder())
    assert set(report["backends"]) == {"chroma", "lance"}
    semantic = report["same_ranking"]["retrieval_queries/semantic"]
    assert semantic["n"] == 30
    assert semantic["identical"] == semantic["n"]
    assert report["backends"]["lance"]["store"]["upsert"]["n"] == report["corpus_size"]
    assert "lance r@5" in backend_parity.format_table(report)
