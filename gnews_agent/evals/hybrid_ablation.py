"""Hybrid-search ablation: why plain RRF loses to semantic on paraphrases.

Run ``python -m gnews_agent.evals.hybrid_ablation`` to ingest the frozen
corpus and, for every query in ``retrieval_queries.jsonl`` and the dataset,

* measure the keyword branch: how many FTS candidates the OR-joined query
  returns and how many of them are also vector candidates (both get two RRF
  terms), before and after the coverage filter;
* score ``NewsMemory.search(mode="hybrid")`` (fallback disabled) while sweeping
  ``KEYWORD_MIN_COVERAGE``; 0.0 is plain RRF with no keyword filter.

Writes ``evals/reports/hybrid_ablation.json`` and prints a table.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import statistics
import tempfile
from pathlib import Path
from typing import Any

from gnews_agent import memory as memory_mod
from gnews_agent.evals.corpus import build_memory, load_corpus, load_jsonl
from gnews_agent.evals.retrieval import (
    DEFAULT_K,
    FALLBACK_DISABLED,
    SEARCH_LIMIT,
    evaluate_queries,
    summarize,
)
from gnews_agent.query import term_coverage

COVERAGES = (0.0, 0.25, 0.34, 0.5, 0.67, 0.75, 1.0)
DEFAULT_OUT = Path("evals/reports/hybrid_ablation.json")


def branch_stats(mem: memory_mod.NewsMemory, queries: list[dict[str, Any]]) -> dict[str, Any]:
    """Mean keyword-candidate count and vector overlap per query group."""
    per_group: dict[str, list[tuple[int, int, int, int]]] = {}
    for q in queries:
        since = mem._since_iso(q.get("days"))  # noqa: SLF001 - mirrors the hybrid branch
        keyword = mem._sqlite.fts_search(q["query"], limit=SEARCH_LIMIT * 3, since_iso=since)  # noqa: SLF001
        vector = {
            hit.article_id
            for hit, _ in mem._vector_candidates(  # noqa: SLF001
                q["query"], limit=SEARCH_LIMIT, country=None, language=None, since_iso=since
            )
        }
        kept = [
            r for r in keyword
            if term_coverage(q["query"], memory_mod._searchable_text(r)) >= memory_mod.KEYWORD_MIN_COVERAGE  # noqa: SLF001
        ]
        per_group.setdefault(q.get("kind") or q["category"], []).append((
            len(keyword), len({int(r["id"]) for r in keyword} & vector),
            len(kept), len({int(r["id"]) for r in kept} & vector),
        ))
    names = ("keyword_candidates", "overlap_with_vector", "kept_after_filter", "kept_overlap")
    return {
        group: {name: round(statistics.mean(col), 2) for name, col in zip(names, zip(*rows, strict=True), strict=True)}
        for group, rows in per_group.items()
    }


def run_ablation(tmp_dir: str | Path, *, k: int = DEFAULT_K) -> dict[str, Any]:
    mem = build_memory(tmp_dir)
    mem.config = dataclasses.replace(mem.config, vector_weak_threshold=FALLBACK_DISABLED)
    url_to_id = {a["url"]: a["id"] for a in load_corpus()}
    sources = {
        "retrieval_queries": load_jsonl("retrieval_queries.jsonl"),
        "dataset": [c for c in load_jsonl("dataset.jsonl") if c.get("expected_article_ids")],
    }
    configured = memory_mod.KEYWORD_MIN_COVERAGE
    report: dict[str, Any] = {"k": k, "configured_coverage": configured, "branches": {}, "sweep": {}}
    try:
        for source, queries in sources.items():
            report["branches"][source] = branch_stats(mem, queries)
        for coverage in COVERAGES:
            memory_mod.KEYWORD_MIN_COVERAGE = coverage
            for source, queries in sources.items():
                rows = evaluate_queries(mem, queries, mode="hybrid", url_to_id=url_to_id, k=k)
                groups = sorted({r["group"] for r in rows})
                report["sweep"][f"{source}/{coverage}"] = {
                    "ALL": summarize(rows, k),
                    **{g: summarize([r for r in rows if r["group"] == g], k) for g in groups},
                }
    finally:
        memory_mod.KEYWORD_MIN_COVERAGE = configured
        mem.close()
    return report


def format_table(report: dict[str, Any]) -> str:
    k = report["k"]
    lines = [f"{'source':<18} {'coverage':>8} {'group':<13} {f'recall@{k}':>9} {'MRR':>6}"]
    for key, groups in report["sweep"].items():
        source, coverage = key.split("/")
        for group, stats in groups.items():
            lines.append(
                f"{source:<18} {coverage:>8} {group:<13} {stats[f'recall@{k}']:>9.3f} {stats['mrr']:>6.3f}"
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    with tempfile.TemporaryDirectory(prefix="gnews-ablation-") as tmp:
        report = run_ablation(tmp)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["branches"], indent=2))
    print(format_table(report))
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
