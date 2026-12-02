"""NewsMemory.search hybrid mode: RRF fusion, weak-vector fallback, FTS safety.

Uses the real SQLite FTS5 index with FakeEmbedder and a scripted vector store
so each branch's ranking is controlled exactly.
"""
from __future__ import annotations

import datetime as _dt

import pytest

from gnews_agent import NewsMemory, NewsMemoryConfig
from gnews_agent.ingestion.fetcher import Fetcher
from gnews_agent.query import fts_match_query, reciprocal_rank_fusion, term_coverage
from gnews_agent.storage.sqlite_store import SqliteStore
from gnews_agent.storage.vector_store import VectorHit
from tests.conftest import FakeEmbedder, FakeVectorStore
from tests.test_fetcher import FakeGNews

RECENT = _dt.datetime.now(_dt.timezone.utc).strftime("%a, %d %b %Y %H:%M:%S GMT")
OLD = "Mon, 05 Jan 2026 12:00:00 GMT"

ITEMS = [
    ("vx", "Velora recalls VX-220 warehouse arms", "Gripper failures prompt a VX-220 recall.", RECENT),
    ("dock", "Dockworkers strike over automated cranes", "Port labour walks out at Calderra.", RECENT),
    ("budget", "City council passes annual budget", "Councillors approve spending plan.", RECENT),
    ("zoo", "Zoo welcomes twin panda cubs", "Keepers announce a healthy birth.", OLD),
]


class ScriptedVectorStore(FakeVectorStore):
    """Returns ``scripted`` hits; records every query so tests can assert on calls."""

    def __init__(self) -> None:
        super().__init__()
        self.scripted: list[VectorHit] = []
        self.queries: list[dict] = []
        self.fail_count = False

    def query(self, embedding, *, k=10, where=None):
        self.queries.append({"k": k, "where": where})
        return list(self.scripted[:k])

    def count(self) -> int:
        if self.fail_count:
            raise RuntimeError("vector store down")
        return super().count()


class FailingEmbedder(FakeEmbedder):
    def embed(self, texts):
        raise RuntimeError("embedder offline")


def _build(tmp_path, *, embedder=None, **config) -> tuple[NewsMemory, ScriptedVectorStore, dict]:
    cfg = NewsMemoryConfig(
        db_path=tmp_path / "news.db",
        vector_path=tmp_path / "vectors",
        embed_model="fake-embed",
        embed_dim=8,
        **config,
    )
    items = [
        {
            "title": title,
            "url": f"https://news.example/{key}",
            "description": summary,
            "published date": published,
            "publisher": {"title": "Wire", "href": "https://news.example"},
        }
        for key, title, summary, published in ITEMS
    ]
    vectors = ScriptedVectorStore()
    memory = NewsMemory(
        config=cfg,
        fetcher=Fetcher(gnews_client=FakeGNews(items=items), min_interval_seconds=0),
        embedder=FakeEmbedder(),
        sqlite_store=SqliteStore(cfg.db_path),
        vector_store=vectors,
    )
    memory.ingest("news")
    if embedder is not None:
        memory._embedder = embedder
    ids = {key: _id_for(memory, key) for key, *_ in ITEMS}
    return memory, vectors, ids


def _id_for(memory: NewsMemory, key: str) -> int:
    row = memory._sqlite._conn.execute(
        "SELECT id FROM articles WHERE url = ?", (f"https://news.example/{key}",)
    ).fetchone()
    return int(row["id"])


def _hits(ids: dict, *pairs: tuple[str, float]) -> list[VectorHit]:
    return [VectorHit(article_id=ids[key], score=score, metadata={}) for key, score in pairs]


def _urls(results) -> list[str]:
    return [r["url"].rsplit("/", 1)[-1] for r in results]


@pytest.fixture
def setup(tmp_path):
    memory, vectors, ids = _build(tmp_path)
    yield memory, vectors, ids
    memory.close()


# ---- fusion ---------------------------------------------------------------------


def test_default_mode_is_hybrid(setup):
    memory, vectors, ids = setup
    vectors.scripted = _hits(ids, ("budget", 0.6))
    results = memory.search("council budget")
    assert results and all(r["search_mode"] == "hybrid" for r in results)
    assert results[0]["vector_rank"] == 1 and results[0]["keyword_rank"] == 1


def test_hybrid_surfaces_rare_term_article_the_vector_branch_misses(setup):
    memory, vectors, ids = setup
    vectors.scripted = _hits(ids, ("budget", 0.5), ("dock", 0.4))
    results = memory.search("VX-220", mode="hybrid", limit=5)
    by_url = {r["url"].rsplit("/", 1)[-1]: r for r in results}
    assert "vx" in by_url
    assert by_url["vx"]["vector_rank"] is None
    assert by_url["vx"]["keyword_rank"] == 1
    assert by_url["budget"]["vector_rank"] == 1 and by_url["budget"]["keyword_rank"] is None


def test_hybrid_surfaces_paraphrase_hit_the_keyword_branch_misses(setup):
    memory, vectors, ids = setup
    query = "longshoremen halt cargo handling"
    assert memory.search(query, mode="keyword") == []
    vectors.scripted = _hits(ids, ("dock", 0.6), ("budget", 0.1))
    results = memory.search(query, mode="hybrid", limit=5)
    assert _urls(results)[0] == "dock"
    assert results[0]["vector_rank"] == 1 and results[0]["keyword_rank"] is None


def test_hybrid_drops_keyword_candidates_matching_few_query_words(setup):
    memory, vectors, ids = setup
    # "council" matches the budget article but covers 1 of 4 content words.
    vectors.scripted = _hits(ids, ("dock", 0.6))
    results = memory.search("council dockworkers walk automation", mode="hybrid", limit=5)
    assert _urls(results) == ["dock"]
    assert memory.search("council dockworkers walk automation", mode="keyword")


def test_hybrid_candidate_window_and_filters_reach_both_branches(setup):
    memory, vectors, ids = setup
    vectors.scripted = _hits(ids, ("zoo", 0.9), ("budget", 0.5))
    results = memory.search("zoo panda budget", mode="hybrid", days=30, country="US", limit=4)
    assert "zoo" not in _urls(results)  # too old for days=30 in either branch
    assert vectors.queries[-1]["k"] == 12
    assert vectors.queries[-1]["where"] == {"country": "US"}


def test_hybrid_scores_are_sorted_and_bounded(setup):
    memory, vectors, ids = setup
    vectors.scripted = _hits(ids, ("budget", 0.7), ("vx", 0.6), ("dock", 0.5))
    results = memory.search("council budget", mode="hybrid")
    scores = [r["score"] for r in results]
    assert scores == sorted(scores, reverse=True)
    assert all(0.0 <= s <= 1.0 for s in scores)


# ---- weak-vector fallback -------------------------------------------------------


def test_fallback_when_best_similarity_below_threshold(tmp_path):
    memory, vectors, ids = _build(tmp_path, vector_weak_threshold=0.5)
    vectors.scripted = _hits(ids, ("budget", 0.49), ("dock", 0.2))
    results = memory.search("VX-220 recall", mode="hybrid")
    assert _urls(results) == ["vx"]
    assert results[0]["search_mode"] == "keyword_fallback"
    assert results[0]["vector_rank"] is None and results[0]["keyword_rank"] == 1
    memory.close()


def test_no_fallback_at_or_above_threshold(tmp_path):
    memory, vectors, ids = _build(tmp_path, vector_weak_threshold=0.5)
    vectors.scripted = _hits(ids, ("budget", 0.5))
    results = memory.search("VX-220 recall", mode="hybrid")
    assert {r["search_mode"] for r in results} == {"hybrid"}
    memory.close()


def test_fallback_when_embedder_errors(tmp_path):
    memory, _, _ = _build(tmp_path, embedder=FailingEmbedder())
    results = memory.search("VX-220", mode="hybrid")
    assert _urls(results) == ["vx"] and results[0]["search_mode"] == "keyword_fallback"
    with pytest.raises(RuntimeError, match="embedder offline"):
        memory.search("VX-220", mode="semantic")
    memory.close()


def test_fallback_when_vector_store_errors(setup):
    memory, vectors, _ = setup
    vectors.fail_count = True
    results = memory.search("VX-220", mode="hybrid")
    assert _urls(results) == ["vx"] and results[0]["search_mode"] == "keyword_fallback"
    with pytest.raises(RuntimeError, match="vector store down"):
        memory.search("VX-220", mode="semantic")


def test_fallback_when_filters_remove_every_vector_hit(setup):
    memory, vectors, ids = setup
    vectors.scripted = _hits(ids, ("zoo", 0.9))
    results = memory.search("budget", mode="hybrid", days=30)
    assert _urls(results) == ["budget"] and results[0]["search_mode"] == "keyword_fallback"


# ---- legacy semantic flag and mode validation -----------------------------------


def test_semantic_false_behaviour_unchanged(setup):
    memory, vectors, _ = setup
    results = memory.search("Velora", semantic=False, limit=5)
    assert _urls(results) == ["vx"]
    assert results[0]["search_mode"] == "keyword" and results[0]["score"] == 0.0
    assert "vector_rank" not in results[0]
    assert vectors.queries == []
    vectors.fail_count = True  # keyword mode never touches the vector store
    assert memory.search("Velora", semantic=False) == results


def test_semantic_true_is_semantic_mode(setup):
    memory, vectors, ids = setup
    vectors.scripted = _hits(ids, ("dock", 0.6))
    assert memory.search("x", semantic=True) == memory.search("x", mode="semantic")
    assert memory.search("x", semantic=True)[0]["search_mode"] == "semantic"


def test_cold_vector_store_uses_keyword_search(tmp_path):
    memory, vectors, _ = _build(tmp_path)
    vectors.records = []
    assert {r["search_mode"] for r in memory.search("Velora")} == {"keyword"}
    memory.close()


@pytest.mark.parametrize(
    ("mode", "semantic"), [("bogus", None), ("keyword", True), ("semantic", False), ("hybrid", True)]
)
def test_invalid_or_contradictory_mode_raises(setup, mode, semantic):
    memory, _, _ = setup
    with pytest.raises(ValueError):
        memory.search("x", mode=mode, semantic=semantic)


# ---- FTS5 query safety ----------------------------------------------------------

HOSTILE = [
    '"', '""', 'a"b', "*", "VX*", "NEAR(", "NEAR(velora recall, 2)", "(", ")", "((velora",
    "'; DROP TABLE articles; --", "title:velora", "velora AND OR NOT", "^velora", "-", "+",
    "{title summary}: velora", "", "   ", "\x00", "ünïcödé 中文", "a" * 2000,
]


@pytest.mark.parametrize("query", HOSTILE)
@pytest.mark.parametrize("mode", ["keyword", "hybrid"])
def test_hostile_fts_strings_never_raise(setup, query, mode):
    memory, vectors, ids = setup
    vectors.scripted = _hits(ids, ("dock", 0.6))
    assert isinstance(memory.search(query, mode=mode), list)
    assert memory._sqlite.fts_search(query) is not None


def test_sql_looking_query_leaves_table_intact(setup):
    memory, _, _ = setup
    memory.search("'; DROP TABLE articles; --", mode="keyword")
    assert memory.stats()["total_articles"] == len(ITEMS)


def test_operator_words_are_matched_literally(setup):
    memory, _, _ = setup
    assert _urls(memory.search("Velora NOT VX", mode="keyword")) == ["vx"]


# ---- pure helpers ---------------------------------------------------------------


def test_fts_match_query_quotes_tokens_and_joins_with_or():
    assert fts_match_query('VX-220 "NEAR(" title:x*') == '"VX" OR "220" OR "NEAR" OR "title" OR "x"'
    assert fts_match_query('"*()') == ""


def test_term_coverage_ignores_case_and_stopwords():
    assert term_coverage("The Velora recall", "velora RECALL news") == 1.0
    assert term_coverage("velora recall arms cranes", "velora recall") == 0.5
    assert term_coverage("the of and", "anything") == 1.0


def test_reciprocal_rank_fusion_sums_reciprocal_ranks():
    fused = reciprocal_rank_fusion([[1, 2], [2, 3]], k=60)
    assert fused[2] == pytest.approx(1 / 62 + 1 / 61)
    assert fused[1] == pytest.approx(1 / 61)
    assert fused[3] == pytest.approx(1 / 62)
    assert max(fused, key=fused.get) == 2
