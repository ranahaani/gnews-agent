"""Vector-backend parity: recall@k and timings for Chroma vs LanceDB.

Run ``python -m gnews_agent.evals.backend_parity`` to ingest the frozen corpus
into each backend (same embedder, same vectors) and score every retrieval
mode with :func:`gnews_agent.evals.retrieval.evaluate_queries`. Also records:

* ``same_semantic_ranking``: queries whose semantic top-``SEARCH_LIMIT`` ids
  are identical across backends;
* store-level timings with precomputed embeddings (upsert of the whole corpus,
  ``VectorStore.query`` per query) and end-to-end ``search(mode="hybrid")``
  latency including the query embedding.

The corpus is 60 articles, so the timings describe small-corpus overhead
only and say nothing about either backend at scale.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any

from gnews_agent.config import NewsMemoryConfig
from gnews_agent.evals.corpus import (
    _to_raw,
    _vector_metadata,
    build_memory,
    load_corpus,
    load_jsonl,
)
from gnews_agent.evals.retrieval import (
    DEFAULT_K,
    FALLBACK_DISABLED,
    MODES,
    SEARCH_LIMIT,
    evaluate_queries,
    summarize,
)
from gnews_agent.ingestion.embedder import Embedder, make_embedder
from gnews_agent.ingestion.enricher import enriched_text
from gnews_agent.storage.vector_store import make_vector_store

BACKENDS = ("chroma", "lance")
SOURCES = ("retrieval_queries.jsonl", "dataset.jsonl")
DEFAULT_OUT = Path("evals/reports/backend_parity.json")


def _ms_stats(seconds: list[float]) -> dict[str, float]:
    ms = sorted(s * 1000 for s in seconds)
    return {
        "n": len(ms),
        "median_ms": round(statistics.median(ms), 3),
        "max_ms": round(ms[-1], 3),
        "total_ms": round(sum(ms), 3),
    }


def store_timings(
    backend: str, tmp_dir: Path, embedder: Embedder, query_texts: list[str]
) -> dict[str, Any]:
    """Upsert/query wall time on the bare store with precomputed embeddings."""
    config = NewsMemoryConfig()
    raws = [_to_raw(a, config, embedder) for a in load_corpus()]
    vectors = embedder.embed([enriched_text(raw) for raw in raws])
    query_vectors = embedder.embed(query_texts)
    store = make_vector_store(
        backend,
        persist_path=str(tmp_dir / f"timing-{backend}"),
        embed_model=embedder.embed_model,
        embed_dim=embedder.embed_dim,
    )
    upserts = []
    for article_id, (raw, vector) in enumerate(zip(raws, vectors, strict=True), 1):
        started = time.perf_counter()
        store.upsert(article_id, vector, _vector_metadata(raw))
        upserts.append(time.perf_counter() - started)
    store.query(query_vectors[0], k=SEARCH_LIMIT * 3)  # warm-up, excluded
    queries = []
    for vector in query_vectors:
        started = time.perf_counter()
        store.query(vector, k=SEARCH_LIMIT * 3)
        queries.append(time.perf_counter() - started)
    return {"upsert": _ms_stats(upserts), "query": _ms_stats(queries)}


def evaluate_backend(
    backend: str, tmp_dir: Path, embedder: Embedder, sources: dict[str, list[dict[str, Any]]],
    *, k: int,
) -> dict[str, Any]:
    started = time.perf_counter()
    memory = build_memory(tmp_dir / backend, embedder=embedder, vector_backend=backend)
    ingest_seconds = time.perf_counter() - started
    threshold = memory.config.vector_weak_threshold
    url_to_id = {a["url"]: a["id"] for a in load_corpus()}
    results: dict[str, Any] = {}
    search_seconds: list[float] = []
    try:
        for source, queries in sources.items():
            for mode in MODES:
                weak = threshold if mode == "hybrid_fallback" else FALLBACK_DISABLED
                memory.config = dataclasses.replace(memory.config, vector_weak_threshold=weak)
                rows = evaluate_queries(memory, queries, mode=mode, url_to_id=url_to_id, k=k)
                results[f"{source}/{mode}"] = {"overall": summarize(rows, k), "queries": rows}
        memory.config = dataclasses.replace(memory.config, vector_weak_threshold=threshold)
        memory.search("warm-up", mode="hybrid", limit=SEARCH_LIMIT)
        for q in sources["retrieval_queries"]:
            begun = time.perf_counter()
            memory.search(q["query"], days=q.get("days"), mode="hybrid", limit=SEARCH_LIMIT)
            search_seconds.append(time.perf_counter() - begun)
    finally:
        memory.close()
    return {
        "build_memory_ms": round(ingest_seconds * 1000, 1),
        "hybrid_search": _ms_stats(search_seconds),
        "results": results,
    }


def compare_rankings(report: dict[str, Any], key: str) -> dict[str, Any]:
    chroma, lance = (
        {r["id"]: r["retrieved"] for r in report["backends"][b]["results"][key]["queries"]}
        for b in BACKENDS
    )
    differing = sorted(qid for qid in chroma if chroma[qid] != lance[qid])
    return {"n": len(chroma), "identical": len(chroma) - len(differing), "differing_ids": differing}


def run_parity(tmp_dir: Path, *, k: int = DEFAULT_K, embedder: Embedder | None = None) -> dict[str, Any]:
    config = NewsMemoryConfig()
    embedder = embedder or make_embedder(
        backend=config.embed_backend, embed_model=config.embed_model, embed_dim=config.embed_dim
    )
    embedder.embed(["warm-up"])  # load the model before any backend is timed
    sources = {name.removesuffix(".jsonl"): load_jsonl(name) for name in SOURCES}
    query_texts = [q["query"] for q in sources["retrieval_queries"]]
    report: dict[str, Any] = {
        "k": k,
        "corpus_size": len(load_corpus()),
        "embed_model": embedder.embed_model,
        "vector_weak_threshold": config.vector_weak_threshold,
        "backends": {},
    }
    for backend in BACKENDS:
        report["backends"][backend] = {
            **evaluate_backend(backend, tmp_dir, embedder, sources, k=k),
            "store": store_timings(backend, tmp_dir, embedder, query_texts),
        }
    report["same_ranking"] = {
        key: compare_rankings(report, key)
        for key in report["backends"]["chroma"]["results"]
    }
    return report


def format_table(report: dict[str, Any]) -> str:
    k = report["k"]
    chroma, lance = (report["backends"][b] for b in BACKENDS)
    header = (
        f"{'source/mode':<34} {'n':>3} {f'chroma r@{k}':>10} {f'lance r@{k}':>10} "
        f"{'chroma MRR':>10} {'lance MRR':>10} {'same top-10':>11}"
    )
    lines = [header, "-" * len(header)]
    for key, result in chroma["results"].items():
        c, la = result["overall"], lance["results"][key]["overall"]
        same = report["same_ranking"][key]
        lines.append(
            f"{key:<34} {c['n']:>3} {c[f'recall@{k}']:>10.3f} {la[f'recall@{k}']:>10.3f} "
            f"{c['mrr']:>10.3f} {la['mrr']:>10.3f} {same['identical']:>5}/{same['n']:<5}"
        )
    lines += ["", f"timings (corpus={report['corpus_size']} articles; small-corpus overhead only)"]
    for backend in BACKENDS:
        data = report["backends"][backend]
        lines.append(
            f"{backend:<7} build_memory {data['build_memory_ms']:>8.1f} ms | "
            f"upsert x{data['store']['upsert']['n']} total {data['store']['upsert']['total_ms']:>8.1f} ms "
            f"(median {data['store']['upsert']['median_ms']:.2f}) | "
            f"store.query median {data['store']['query']['median_ms']:.2f} ms "
            f"max {data['store']['query']['max_ms']:.2f} | "
            f"search(hybrid) median {data['hybrid_search']['median_ms']:.2f} ms"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--k", type=int, default=DEFAULT_K)
    args = parser.parse_args(argv)
    with tempfile.TemporaryDirectory(prefix="gnews-parity-") as tmp:
        report = run_parity(Path(tmp), k=args.k)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(format_table(report))
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
