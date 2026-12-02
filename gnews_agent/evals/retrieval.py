"""Retrieval baseline: recall@k and MRR for semantic vs keyword ``search``.

Run ``python -m gnews_agent.evals.retrieval`` to ingest the frozen corpus into
a temp dir, score every query in ``retrieval_queries.jsonl`` and every
dataset case with expected articles, print a table and write a JSON report.
Keyword mode passes the query to SQLite FTS5 unchanged, exactly as
``NewsMemory.search(semantic=False)`` does; FTS syntax errors are recorded
as an empty result and counted, not hidden.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import sqlite3
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from gnews_agent.evals.corpus import build_memory, load_corpus, load_jsonl
from gnews_agent.memory import NewsMemory

MODES = ("semantic", "keyword")
DEFAULT_K = 5
SEARCH_LIMIT = 10
DEFAULT_OUT = Path("evals/reports/retrieval_baseline.json")


def recall_at_k(retrieved: list[int], expected: Iterable[int], k: int) -> float:
    relevant = set(expected)
    return len(relevant & set(retrieved[:k])) / len(relevant)


def reciprocal_rank(retrieved: list[int], expected: Iterable[int]) -> float:
    relevant = set(expected)
    return next((1.0 / rank for rank, aid in enumerate(retrieved, 1) if aid in relevant), 0.0)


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
            hits = memory.search(
                q["query"], days=q.get("days"), semantic=mode == "semantic", limit=SEARCH_LIMIT
            )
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


def run_baseline(tmp_dir: str | Path, *, k: int = DEFAULT_K, **overrides: Any) -> dict[str, Any]:
    memory = build_memory(tmp_dir, **overrides)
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
        "results": {},
    }
    try:
        for source, queries in sources.items():
            for mode in MODES:
                rows = evaluate_queries(memory, queries, mode=mode, url_to_id=url_to_id, k=k)
                groups = sorted({r["group"] for r in rows})
                report["results"][f"{source}/{mode}"] = {
                    "overall": summarize(rows, k),
                    "by_group": {g: summarize([r for r in rows if r["group"] == g], k) for g in groups},
                    "queries": rows,
                }
    finally:
        memory.close()
    return report


def format_table(report: dict[str, Any]) -> str:
    k = report["k"]
    header = f"{'source':<18} {'group':<13} {'mode':<9} {'n':>3} {f'recall@{k}':>9} {'MRR':>6} {'errors':>6}"
    lines = [header, "-" * len(header)]
    for key, result in report["results"].items():
        source, mode = key.split("/")
        for group, stats in (("ALL", result["overall"]), *result["by_group"].items()):
            lines.append(
                f"{source:<18} {group:<13} {mode:<9} {stats['n']:>3} "
                f"{stats[f'recall@{k}']:>9.3f} {stats['mrr']:>6.3f} {stats['errors']:>6}"
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--k", type=int, default=DEFAULT_K)
    args = parser.parse_args(argv)
    with tempfile.TemporaryDirectory(prefix="gnews-evals-") as tmp:
        report = run_baseline(tmp, k=args.k)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(format_table(report))
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
