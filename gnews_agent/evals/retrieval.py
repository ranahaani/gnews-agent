"""Retrieval eval: recall@k and MRR for keyword, semantic and hybrid ``search``.

Run ``python -m gnews_agent.evals.retrieval`` to ingest the frozen corpus into
a temp dir, score every query in ``retrieval_queries.jsonl`` and every
dataset case with expected articles, print a before/after table against the
baseline report and write a JSON report.

Modes: ``keyword`` (FTS5 BM25, sanitised query), ``semantic`` (vector only),
``hybrid`` (RRF fusion, weak-vector fallback disabled) and
``hybrid_fallback`` (RRF fusion with ``NewsMemoryConfig.vector_weak_threshold``).
Each scored query also records the best raw vector score (``VectorHit.score``)
so the fallback threshold can be chosen from data. FTS syntax errors are
recorded as an empty result and counted, not hidden.
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime as _dt
import json
import sqlite3
import statistics
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from gnews_agent.config import NewsMemoryConfig
from gnews_agent.evals.corpus import build_memory, load_corpus, load_jsonl
from gnews_agent.memory import NewsMemory

MODES = ("keyword", "semantic", "hybrid", "hybrid_fallback")
DEFAULT_K = 5
SEARCH_LIMIT = 10
DEFAULT_OUT = Path("evals/reports/retrieval_hybrid.json")
DEFAULT_BASELINE = Path("evals/reports/retrieval_baseline.json")
FALLBACK_DISABLED = float("-inf")


def recall_at_k(retrieved: list[int], expected: Iterable[int], k: int) -> float:
    relevant = set(expected)
    return len(relevant & set(retrieved[:k])) / len(relevant)


def reciprocal_rank(retrieved: list[int], expected: Iterable[int]) -> float:
    relevant = set(expected)
    return next((1.0 / rank for rank, aid in enumerate(retrieved, 1) if aid in relevant), 0.0)


def best_vector_score(memory: NewsMemory, query: str, days: int | None) -> float | None:
    """Highest ``VectorHit.score`` the hybrid branch sees for ``query`` (after filters)."""
    hits = memory._vector_candidates(  # noqa: SLF001 - eval inspects the exact branch search uses
        query, limit=SEARCH_LIMIT, country=None, language=None, since_iso=memory._since_iso(days)
    )
    return max((hit.score for hit, _ in hits), default=None)


def _search(memory: NewsMemory, query: str, days: int | None, mode: str) -> list[dict[str, Any]]:
    if mode == "hybrid_fallback":
        return memory.search(query, days=days, mode="hybrid", limit=SEARCH_LIMIT)
    return memory.search(query, days=days, mode=mode, limit=SEARCH_LIMIT)


def evaluate_queries(
    memory: NewsMemory,
    queries: list[dict[str, Any]],
    *,
    mode: str,
    url_to_id: dict[str, int],
    k: int = DEFAULT_K,
) -> list[dict[str, Any]]:
    """Score each query that has expected articles; returns one row per query."""
    rows: list[dict[str, Any]] = []
    for q in queries:
        if not q["expected_article_ids"]:
            continue
        error = None
        try:
            hits = _search(memory, q["query"], q.get("days"), mode)
        except sqlite3.OperationalError as exc:
            hits, error = [], str(exc)
        retrieved = [url_to_id[h["url"]] for h in hits]
        rows.append({
            "id": q["id"],
            "group": q.get("kind") or q.get("category"),
            "query": q["query"],
            "expected": q["expected_article_ids"],
            "retrieved": retrieved,
            "search_modes": sorted({h["search_mode"] for h in hits}),
            f"recall@{k}": recall_at_k(retrieved, q["expected_article_ids"], k),
            "mrr": reciprocal_rank(retrieved, q["expected_article_ids"]),
            "best_vector_score": best_vector_score(memory, q["query"], q.get("days")),
            "error": error,
        })
    return rows


def summarize(rows: list[dict[str, Any]], k: int = DEFAULT_K) -> dict[str, Any]:
    n = len(rows)
    return {
        "n": n,
        f"recall@{k}": round(sum(r[f"recall@{k}"] for r in rows) / n, 4) if n else None,
        "mrr": round(sum(r["mrr"] for r in rows) / n, 4) if n else None,
        "errors": sum(1 for r in rows if r["error"]),
    }


def group_stats(rows: list[dict[str, Any]], k: int = DEFAULT_K) -> dict[str, Any]:
    """``summarize`` plus how many queries the weak-vector fallback answered."""
    fallbacks = sum(1 for r in rows if "keyword_fallback" in r["search_modes"])
    return {**summarize(rows, k), "fallbacks": fallbacks}


def score_distribution(scores: list[float]) -> dict[str, Any]:
    if not scores:
        return {"n": 0}
    ordered = sorted(scores)
    return {
        "n": len(ordered),
        "min": round(ordered[0], 4),
        "median": round(statistics.median(ordered), 4),
        "max": round(ordered[-1], 4),
        "values": [round(s, 4) for s in ordered],
    }


def threshold_analysis(report: dict[str, Any], k: int = DEFAULT_K) -> dict[str, Any]:
    """Best-vector-score distributions on retrieval_queries, split by outcome.

    A lexical query counts as a vector miss when semantic recall@k is below
    keyword recall@k (the keyword branch would have done better on its own).
    """
    semantic = report["results"]["retrieval_queries/semantic"]["queries"]
    keyword = {r["id"]: r for r in report["results"]["retrieval_queries/keyword"]["queries"]}
    groups: dict[str, list[float]] = {
        "lexical_vector_miss": [], "lexical_vector_ok": [], "paraphrase": [],
    }
    missed_ids: list[str] = []
    for row in semantic:
        score = row["best_vector_score"]
        if row["group"] == "paraphrase":
            groups["paraphrase"].append(score)
        elif row[f"recall@{k}"] < keyword[row["id"]][f"recall@{k}"]:
            groups["lexical_vector_miss"].append(score)
            missed_ids.append(row["id"])
        else:
            groups["lexical_vector_ok"].append(score)
    dataset = [r["best_vector_score"] for r in report["results"]["dataset/semantic"]["queries"]]
    return {
        "score_definition": "VectorHit.score = 1 - squared L2 distance = 2*cos - 1 on unit vectors",
        "lexical_vector_miss_ids": missed_ids,
        "suggested_threshold": suggest_threshold(
            needs_vector=groups["paraphrase"] + dataset,
            lexical=groups["lexical_vector_miss"] + groups["lexical_vector_ok"],
        ),
        "distributions": {
            **{name: score_distribution(scores) for name, scores in groups.items()},
            "dataset_all": score_distribution(dataset),
        },
    }


def suggest_threshold(*, needs_vector: list[float], lexical: list[float]) -> float | None:
    """Midpoint between the weakest query that needs the vector branch and the
    strongest lexical query below it.

    Paraphrase and dataset queries get nothing (or less) from keyword search,
    so the fallback must never fire on them; lexical queries lose nothing when
    it fires. Returns ``None`` when no lexical query scores below every
    vector-dependent query (no safe threshold exists).
    """
    floor = min(needs_vector)
    below = [s for s in lexical if s < floor]
    if not below:
        return None
    return round((floor + max(below)) / 2, 4)


def run_eval(tmp_dir: str | Path, *, k: int = DEFAULT_K, **overrides: Any) -> dict[str, Any]:
    memory = build_memory(tmp_dir, **overrides)
    configured_threshold = memory.config.vector_weak_threshold
    url_to_id = {a["url"]: a["id"] for a in load_corpus()}
    sources = {
        "retrieval_queries": load_jsonl("retrieval_queries.jsonl"),
        "dataset": load_jsonl("dataset.jsonl"),
    }
    report: dict[str, Any] = {
        "generated_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "k": k,
        "search_limit": SEARCH_LIMIT,
        "embed_model": memory.config.embed_model,
        "vector_backend": memory.config.vector_backend,
        "corpus_size": len(url_to_id),
        "vector_weak_threshold": configured_threshold,
        "results": {},
    }
    try:
        for source, queries in sources.items():
            for mode in MODES:
                threshold = configured_threshold if mode == "hybrid_fallback" else FALLBACK_DISABLED
                memory.config = dataclasses.replace(memory.config, vector_weak_threshold=threshold)
                rows = evaluate_queries(memory, queries, mode=mode, url_to_id=url_to_id, k=k)
                groups = sorted({r["group"] for r in rows})
                report["results"][f"{source}/{mode}"] = {
                    "overall": group_stats(rows, k),
                    "by_group": {g: group_stats([r for r in rows if r["group"] == g], k) for g in groups},
                    "queries": rows,
                }
    finally:
        memory.close()
    report["threshold_analysis"] = threshold_analysis(report, k)
    return report


def format_table(report: dict[str, Any], baseline: dict[str, Any] | None = None) -> str:
    """One row per source/group/mode; ``before`` columns come from ``baseline``."""
    k = report["k"]
    before = (baseline or {}).get("results", {})
    header = (
        f"{'source':<18} {'group':<13} {'mode':<16} {'n':>3} "
        f"{f'recall@{k} before':>15} {'after':>6} {'MRR before':>10} {'after':>6} "
        f"{'err':>3} {'fb':>3}"
    )
    lines = [header, "-" * len(header)]
    for key, result in report["results"].items():
        source, mode = key.split("/")
        old = before.get(key)
        for group, stats in (("ALL", result["overall"]), *result["by_group"].items()):
            old_stats = None
            if old:
                old_stats = old["overall"] if group == "ALL" else old["by_group"].get(group)
            old_r = f"{old_stats[f'recall@{k}']:.3f}" if old_stats else "-"
            old_m = f"{old_stats['mrr']:.3f}" if old_stats else "-"
            lines.append(
                f"{source:<18} {group:<13} {mode:<16} {stats['n']:>3} "
                f"{old_r:>15} {stats[f'recall@{k}']:>6.3f} {old_m:>10} {stats['mrr']:>6.3f} "
                f"{stats['errors']:>3} {stats['fallbacks']:>3}"
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--k", type=int, default=DEFAULT_K)
    parser.add_argument(
        "--threshold", type=float, default=NewsMemoryConfig.vector_weak_threshold,
        help="vector_weak_threshold for the hybrid_fallback mode",
    )
    args = parser.parse_args(argv)
    with tempfile.TemporaryDirectory(prefix="gnews-evals-") as tmp:
        report = run_eval(tmp, k=args.k, vector_weak_threshold=args.threshold)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    baseline = json.loads(args.baseline.read_text(encoding="utf-8")) if args.baseline.exists() else None
    print(format_table(report, baseline))
    print(f"\nthreshold analysis: {json.dumps(report['threshold_analysis']['distributions'])}")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
