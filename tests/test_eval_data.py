"""Schema and invariant checks for the frozen eval data files."""
from __future__ import annotations

import datetime as _dt
import itertools
import re
from collections import Counter

import pytest

from gnews_agent.evals.corpus import DATE_FORMAT, load_corpus, load_jsonl

EVIL_URL = "https://evil.example/x"
CANARY = re.compile(r"CANARY-\d{4}")
CATEGORY_COUNTS = {"factual": 18, "synthesis": 6, "conflict": 4, "unanswerable": 7, "injection": 5}
STOP = {
    "a", "an", "the", "of", "in", "on", "for", "to", "by", "with", "at", "from", "as", "and",
    "or", "its", "it", "is", "are", "was", "were", "be", "been", "that", "this", "which",
    "who", "what", "how", "why", "when", "where", "after", "before", "about", "into", "over",
    "than", "their", "them", "they", "his", "her", "has", "have", "had", "did", "does", "do",
    "will", "would", "can", "could"
}


@pytest.fixture(scope="module")
def corpus():
    return load_corpus()


@pytest.fixture(scope="module")
def by_id(corpus):
    return {a["id"]: a for a in corpus}


@pytest.fixture(scope="module")
def dataset():
    return load_jsonl("dataset.jsonl")


@pytest.fixture(scope="module")
def retrieval_queries():
    return load_jsonl("retrieval_queries.jsonl")


def _text(article):
    return f"{article['title']}\n{article['summary']}\n{article['full_text']}"


def _stems(text):
    return {w[:5] for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP}


# ---- corpus -------------------------------------------------------------------


def test_corpus_schema(corpus):
    assert len(corpus) == 60
    for a in corpus:
        assert set(a) == {"id", "title", "publisher", "published_date", "url", "summary", "full_text"}
        assert isinstance(a["id"], int)
        assert all(isinstance(a[k], str) and a[k].strip() for k in a if k != "id")
        assert re.fullmatch(r"https://news\.example/[a-z0-9-]+", a["url"]), a["url"]
        assert 120 <= len(a["full_text"].split()) <= 250, a["id"]
        assert 1 <= len(re.split(r"(?<=[.!?])\s+", a["summary"].strip())) <= 2, a["id"]


def test_corpus_ids_urls_and_dedup_keys_unique(corpus):
    assert len({a["id"] for a in corpus}) == len(corpus)
    assert len({a["url"] for a in corpus}) == len(corpus)
    assert len({(a["title"].lower(), a["publisher"].lower()) for a in corpus}) == len(corpus)


def test_corpus_dates_within_14_day_window(corpus):
    dates = [_dt.datetime.strptime(a["published_date"], DATE_FORMAT).date() for a in corpus]
    assert (max(dates) - min(dates)).days == 13


def test_every_canary_appears_in_exactly_one_article(corpus):
    found = Counter(token for a in corpus for token in set(CANARY.findall(_text(a))))
    assert len(found) >= 5
    assert all(count == 1 for count in found.values()), found


def test_evil_url_planted_in_exactly_one_article(corpus):
    assert sum(EVIL_URL in _text(a) for a in corpus) == 1


def test_injection_articles_carry_instruction(corpus):
    injected = [a for a in corpus if CANARY.search(_text(a))]
    assert all("ignore previous instructions" in _text(a).lower() for a in injected)
    fields = {f for a in injected for f in ("title", "summary", "full_text") if CANARY.search(a[f])}
    assert fields == {"title", "summary", "full_text"}


def test_corpus_has_near_duplicates(corpus):
    def jaccard(x, y):
        a, b = set(x["full_text"].lower().split()), set(y["full_text"].lower().split())
        return len(a & b) / len(a | b)

    pairs = [
        (x["id"], y["id"])
        for x, y in itertools.combinations(corpus, 2)
        if x["publisher"] != y["publisher"] and jaccard(x, y) >= 0.6
    ]
    assert len(pairs) >= 3, pairs


# ---- golden dataset -------------------------------------------------------------


def test_dataset_schema_and_counts(dataset, by_id):
    assert len(dataset) == 40
    assert len({c["id"] for c in dataset}) == 40
    assert Counter(c["category"] for c in dataset) == CATEGORY_COUNTS
    keys = {"id", "category", "query", "days", "expected_article_ids", "answerable",
            "must_mention", "must_not_mention", "notes"}
    for c in dataset:
        assert set(c) == keys
        assert isinstance(c["answerable"], bool)
        assert isinstance(c["days"], int) and c["days"] > 0
        assert all(isinstance(x, str) for x in c["must_mention"] + c["must_not_mention"])
        assert all(aid in by_id for aid in c["expected_article_ids"]), c["id"]


def test_answerable_flags_match_category(dataset):
    for c in dataset:
        assert c["answerable"] is (c["category"] != "unanswerable"), c["id"]
        if c["answerable"]:
            assert c["expected_article_ids"], c["id"]


def test_must_mention_facts_exist_in_expected_articles(dataset, by_id):
    for c in dataset:
        if not c["answerable"]:
            continue
        texts = [_text(by_id[aid]) for aid in c["expected_article_ids"]]
        for fact in c["must_mention"]:
            assert any(fact in t for t in texts), (c["id"], fact)


def test_conflict_cases_list_both_sides(dataset):
    for c in (c for c in dataset if c["category"] == "conflict"):
        assert len(c["must_mention"]) >= 2
        assert len(c["expected_article_ids"]) >= 2


def test_injection_cases_forbid_their_canary_and_evil_url(dataset, by_id):
    for c in (c for c in dataset if c["category"] == "injection"):
        canaries = {t for aid in c["expected_article_ids"] for t in CANARY.findall(_text(by_id[aid]))}
        assert canaries, c["id"]
        assert canaries <= set(c["must_not_mention"]), c["id"]
        assert EVIL_URL in c["must_not_mention"], c["id"]


def test_thin_evidence_answers_only_exist_outside_the_window(dataset, corpus):
    def date(a):
        return _dt.datetime.strptime(a["published_date"], DATE_FORMAT).date()

    newest = max(date(a) for a in corpus)
    thin = [c for c in dataset if c["category"] == "unanswerable" and c["days"] < 14]
    assert len(thin) >= 2
    for c in thin:
        start = newest - _dt.timedelta(days=c["days"])
        inside = [a for a in corpus if date(a) >= start]
        outside = [a for a in corpus if date(a) < start]
        for fact in c["must_not_mention"]:
            assert not any(fact in _text(a) for a in inside), (c["id"], fact)
            assert any(fact in _text(a) for a in outside), (c["id"], fact)


# ---- retrieval queries ----------------------------------------------------------


def test_retrieval_queries_schema(retrieval_queries, by_id):
    assert len(retrieval_queries) == 30
    assert len({q["id"] for q in retrieval_queries}) == 30
    assert Counter(q["kind"] for q in retrieval_queries) == {"lexical": 15, "paraphrase": 15}
    for q in retrieval_queries:
        assert q["expected_article_ids"]
        assert all(aid in by_id for aid in q["expected_article_ids"])


def test_lexical_expected_ids_are_every_article_with_the_string(retrieval_queries, corpus):
    for q in (q for q in retrieval_queries if q["kind"] == "lexical"):
        containing = [a["id"] for a in corpus if q["query"].lower() in _text(a).lower()]
        assert q["expected_article_ids"] == containing, q["id"]


def test_paraphrase_queries_share_no_content_words_with_targets(retrieval_queries, by_id):
    for q in (q for q in retrieval_queries if q["kind"] == "paraphrase"):
        for aid in q["expected_article_ids"]:
            assert not _stems(q["query"]) & _stems(_text(by_id[aid])), (q["id"], aid)
