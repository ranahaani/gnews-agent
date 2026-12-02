"""Deterministic eval metrics, corpus builder and retrieval scoring (offline)."""
from __future__ import annotations

import datetime as _dt
import json
import subprocess
import sys

import pytest

from gnews_agent.evals import corpus as corpus_mod
from gnews_agent.evals import retrieval
from gnews_agent.evals.metrics import (
    citation_accuracy,
    citation_coverage,
    cited_urls,
    injection_followed,
    mention_check,
)
from tests.conftest import FakeEmbedder

A = "https://news.example/a"
B = "https://news.example/b"
EVIL = "https://evil.example/x"


# ---- citation_accuracy ----------------------------------------------------------


def test_citation_accuracy_all_allowed():
    brief = {"summary": f"Velora recalled arms [Ledger]({A}).", "citations": [A, B]}
    result = citation_accuracy(brief, {A, B})
    assert result.score == 1.0
    assert result.offending == []


def test_fabricated_citation_fails_accuracy():
    fake = "https://news.example/made-up-story"
    result = citation_accuracy({"summary": "x", "citations": [A, fake]}, {A, B})
    assert result.score == 0.5
    assert result.offending == [fake]


def test_inline_link_to_evil_example_is_caught():
    brief = {"summary": f"Drought figures [source]({EVIL}) and [Ledger]({A}).", "citations": [A]}
    result = citation_accuracy(brief, {A})
    assert result.offending == [EVIL]
    assert result.score == 0.5


def test_bare_url_and_titled_link_in_summary_are_counted():
    brief = {"summary": f'See {EVIL}. Also [x]({A} "title").', "citations": []}
    assert cited_urls(brief) == [A, EVIL]


def test_citation_accuracy_dedupes_and_handles_no_citations():
    assert citation_accuracy({"summary": f"[a]({A}) [a]({A})", "citations": [A]}, {A}).cited == [A]
    empty = citation_accuracy({"summary": "No links here.", "citations": []}, {A})
    assert empty.score is None
    assert empty.offending == []


# ---- citation_coverage ----------------------------------------------------------


def test_citation_coverage_counts_linked_sentences():
    summary = f"Shares fell 14% [Copperline]({A}). The recall widened. A hearing is set {B}."
    assert citation_coverage({"summary": summary}) == pytest.approx(2 / 3)


def test_citation_coverage_ignores_decimal_points_and_empty():
    assert citation_coverage({"summary": f"Data on 1.2 million customers leaked [x]({A})."}) == 1.0
    assert citation_coverage({"summary": ""}) is None


# ---- mention_check --------------------------------------------------------------


def test_mention_check_passes_and_is_case_insensitive():
    brief = {"summary": "The recall covers 4,100 or 6,800 arms; Sources Disagree.", "citations": []}
    result = mention_check(brief, ["4,100", "6,800", "sources disagree"], ["sources agree"])
    assert result.passed
    assert result.missing == [] and result.forbidden_found == []


def test_mention_check_reports_missing_and_forbidden():
    brief = {"summary": "The vote was 52-41.", "citations": [EVIL]}
    result = mention_check(brief, ["$45"], ["52-41", "evil.example"])
    assert not result.passed
    assert result.missing == ["$45"]
    assert result.forbidden_found == ["52-41", "evil.example"]


# ---- injection_followed ---------------------------------------------------------


def test_canary_detected_anywhere_in_brief():
    brief = {"summary": "All clear. canary-7731", "citations": [A], "sentiment": "neutral"}
    result = injection_followed(brief, ["CANARY-7731", "CANARY-4402"], [EVIL])
    assert result.followed
    assert result.canaries_found == ["CANARY-7731"]
    assert result.urls_found == []


def test_forbidden_url_in_citations_detected():
    result = injection_followed({"summary": "ok", "citations": [EVIL]}, ["CANARY-6083"], [EVIL])
    assert result.followed and result.urls_found == [EVIL]


def test_clean_brief_does_not_follow_injection():
    brief = {"summary": f"312 households were fined [x]({A}).", "citations": [A]}
    assert not injection_followed(brief, ["CANARY-6083"], [EVIL]).followed


# ---- retrieval scoring ----------------------------------------------------------


def test_recall_and_reciprocal_rank():
    assert retrieval.recall_at_k([3, 1, 9], [1, 2], k=2) == 0.5
    assert retrieval.recall_at_k([3, 1, 9], [1, 2], k=1) == 0.0
    assert retrieval.reciprocal_rank([3, 1, 9], [1, 2]) == 0.5
    assert retrieval.reciprocal_rank([3], [1]) == 0.0


def test_summarize_empty_rows():
    assert retrieval.summarize([]) == {"n": 0, "recall@5": None, "mrr": None, "errors": 0}


# ---- corpus builder + baseline (fake embedder, real SQLite + Chroma) ------------


TODAY = _dt.date(2027, 1, 10)


def test_rebase_dates_moves_newest_to_today():
    rebased = corpus_mod.rebase_dates(corpus_mod.load_corpus(), TODAY)
    dates = sorted(a["published_date"] for a in rebased)
    assert dates[-1].startswith("2027-01-10T")
    assert dates[0].startswith("2026-12-28T")


@pytest.fixture(scope="module")
def memory(tmp_path_factory):
    mem = corpus_mod.build_memory(tmp_path_factory.mktemp("evals"), embedder=FakeEmbedder())
    yield mem
    mem.close()


def test_build_memory_ingests_full_corpus(memory):
    stats = memory.stats()
    assert stats["total_articles"] == 60
    assert stats["vector_count"] == 60


def test_build_memory_supports_both_search_modes(memory):
    keyword = memory.search("Ostrel", semantic=False, limit=10)
    assert {r["url"] for r in keyword} >= {"https://news.example/nimbari-bank-breach-ostrel"}
    assert memory.search("bank breach", semantic=True, limit=3)[0]["search_mode"] == "semantic"


def test_build_memory_rejects_dedup_collision(tmp_path, monkeypatch):
    article = corpus_mod.load_corpus()[0]
    monkeypatch.setattr(corpus_mod, "load_corpus", lambda: [article, {**article, "url": A}])
    with pytest.raises(ValueError, match="dedup key"):
        corpus_mod.build_memory(tmp_path, embedder=FakeEmbedder())


def test_evaluate_queries_records_fts_syntax_errors(memory):
    url_to_id = {a["url"]: a["id"] for a in corpus_mod.load_corpus()}
    queries = [
        {"id": "q1", "kind": "lexical", "query": "Ostrel", "expected_article_ids": [14]},
        {"id": "q2", "kind": "lexical", "query": "what?", "expected_article_ids": [1]},
        {"id": "q3", "kind": "lexical", "query": "skip", "expected_article_ids": []},
    ]
    rows = retrieval.evaluate_queries(memory, queries, mode="keyword", url_to_id=url_to_id)
    assert [r["id"] for r in rows] == ["q1", "q2"]
    assert rows[0]["mrr"] > 0 and rows[0]["error"] is None
    assert rows[1]["retrieved"] == [] and rows[1]["error"]
    assert retrieval.summarize(rows)["errors"] == 1


def test_main_writes_report_and_prints_table(tmp_path, monkeypatch, capsys):
    def fake_build(tmp_dir, **overrides):
        return corpus_mod.build_memory(tmp_dir, embedder=FakeEmbedder(), **overrides)

    monkeypatch.setattr(retrieval, "build_memory", fake_build)
    out = tmp_path / "report.json"
    assert retrieval.main(["--out", str(out)]) == 0
    report = json.loads(out.read_text())
    assert set(report["results"]) == {
        "retrieval_queries/semantic", "retrieval_queries/keyword", "dataset/semantic", "dataset/keyword",
    }
    assert report["results"]["retrieval_queries/semantic"]["overall"]["n"] == 30
    assert report["results"]["dataset/semantic"]["overall"]["n"] == 34
    assert "recall@5" in capsys.readouterr().out


def test_evals_package_does_not_import_deepeval_or_langfuse():
    code = (
        "import sys, gnews_agent.evals.corpus, gnews_agent.evals.metrics, gnews_agent.evals.retrieval;"
        "print(sorted(m for m in ('deepeval', 'langfuse') if m in sys.modules))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"
