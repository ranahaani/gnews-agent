"""Regenerate the number tables in README.md from the committed eval reports.

Each table sits between ``<!-- BEGIN <name> -->`` and ``<!-- END <name> -->``
markers in README.md and is rewritten from ``evals/reports/*.json`` and
``thresholds.yaml``, so no number in those tables is typed by hand::

    python -m gnews_agent.evals.readme_tables            # rewrite README.md
    python -m gnews_agent.evals.readme_tables --check    # exit 1 if README.md is stale
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from gnews_agent.evals.gate import THRESHOLDS, metric_value
from gnews_agent.evals.report_md import _category_row, _table
from gnews_agent.evals.retrieval import SEARCH_LIMIT

REPO = Path(__file__).resolve().parents[2]
README = REPO / "README.md"
REPORTS = REPO / "evals" / "reports"
DATA = Path(__file__).resolve().parent / "data"
MODES = ("keyword", "semantic", "hybrid", "hybrid_fallback")
RULE_SYMBOLS = {"min": ">=", "max": "<=", "equals": "=="}


def _load(name: str) -> dict[str, Any] | None:
    path = REPORTS / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _pair(stats: dict[str, Any] | None, k: int) -> str:
    return f"{stats[f'recall@{k}']:.3f} / {stats['mrr']:.3f}" if stats else "n/a"


def _jsonl(name: str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (DATA / name).read_text(encoding="utf-8").splitlines() if line.strip()]


def eval_data() -> str:
    rows: list[list[Any]] = [["corpus.jsonl", "synthetic articles", len(_jsonl("corpus.jsonl"))]]
    for name, field in (("dataset.jsonl", "category"), ("retrieval_queries.jsonl", "kind")):
        records = _jsonl(name)
        counts: dict[str, int] = {}
        for record in records:
            counts[record[field]] = counts.get(record[field], 0) + 1
        rows += [[name, label, n] for label, n in sorted(counts.items(), key=lambda item: (-item[1], item[0]))]
        rows.append([name, "**total**", len(records)])
    return "\n".join(_table(["file", "category", "rows"], rows))


def retrieval_results(report: dict[str, Any]) -> str:
    k = report["k"]
    results = report["results"]
    rows = []
    for source in ("retrieval_queries", "dataset"):
        groups = ["ALL", *results[f"{source}/hybrid"]["by_group"]]
        for group in groups:
            cells = []
            for mode in MODES:
                block = results[f"{source}/{mode}"]
                cells.append(_pair(block["overall"] if group == "ALL" else block["by_group"].get(group), k))
            rows.append([f"{source} / {group}", results[f"{source}/hybrid"]["overall"]["n"]
                         if group == "ALL" else results[f"{source}/hybrid"]["by_group"][group]["n"], *cells])
    meta = (f"Source: `evals/reports/retrieval_hybrid.json`, generated {report['generated_at']}, "
            f"{report['corpus_size']}-article synthetic corpus, `{report['embed_model']}`, "
            f"`{report['vector_backend']}` backend, `vector_weak_threshold` {report['vector_weak_threshold']}. "
            f"Cells are recall@{k} / MRR.")
    return "\n".join([meta, "", *_table(["set / group", "n", *MODES], rows)])


def threshold_table(report: dict[str, Any]) -> str:
    analysis = report["threshold_analysis"]
    rows = [[group, d["n"], d["min"], d["median"], d["max"]] for group, d in analysis["distributions"].items()]
    lines = _table(["queries", "n", "min", "median", "max"], rows)
    dists = analysis["distributions"]
    floor = min(dists["paraphrase"]["values"] + dists["dataset_all"]["values"])
    lexical = dists["lexical_vector_miss"]["values"] + dists["lexical_vector_ok"]["values"]
    below = max(s for s in lexical if s < floor)
    return "\n".join([
        *lines,
        "",
        f"Weakest paraphrase/dataset query: {floor}. Strongest lexical query below it: {below}. "
        f"Margin: {floor - below:.4f}.",
        f"Suggested threshold (midpoint): {analysis['suggested_threshold']} "
        f"(score = {analysis['score_definition']}).",
    ])


def ablation_line(ablation: dict[str, Any], hybrid: dict[str, Any]) -> str:
    plain = ablation["sweep"]["retrieval_queries/0.0"]["paraphrase"]
    filtered = ablation["sweep"][f"retrieval_queries/{ablation['configured_coverage']}"]["paraphrase"]
    semantic = hybrid["results"]["retrieval_queries/semantic"]["by_group"]["paraphrase"]
    return (f"Paraphrase recall@{ablation['k']}: plain RRF (coverage 0.0) {plain['recall@5']:.3f}, "
            f"semantic only {semantic['recall@5']:.3f}, hybrid with coverage "
            f"{ablation['configured_coverage']} {filtered['recall@5']:.3f} "
            f"(`evals/reports/hybrid_ablation.json`).")


def backend_parity(report: dict[str, Any]) -> str:
    rows = [[name, d["n"], d["identical"], len(d["differing_ids"])] for name, d in report["same_ranking"].items()]
    meta = (f"Source: `evals/reports/backend_parity.json` "
            f"({' vs '.join(report['backends'])}, `{report['embed_model']}`). "
            f"\"identical\" = the same ordered list of retrieved article ids "
            f"(up to `SEARCH_LIMIT` = {SEARCH_LIMIT}).")
    return "\n".join([meta, "", *_table(["set / mode", "queries", "identical", "differing"], rows)])


def eval_results(report: dict[str, Any] | None) -> str:
    rows = []
    for metric, rule in THRESHOLDS.items():
        (kind, target), = rule.items()
        actual = metric_value(report, metric) if report else None
        rows.append([metric, f"{RULE_SYMBOLS[kind]} {json.dumps(target)}", actual])
    lines = _table(["metric", "threshold", "latest run"], rows)
    if report is None:
        return "\n".join([
            "No judge run exists yet: `evals/reports/latest.json` is missing, so every",
            "\"latest run\" cell is n/a and `gnews-agent eval gate` fails. Thresholds come",
            "from `gnews_agent/evals/thresholds.yaml`.",
            "",
            *lines,
        ])
    judge, generator = report.get("judge", {}), report.get("generator", {})
    header = ["category", "cases", "faithfulness", "answer_relevancy", "citation_accuracy",
              "mention_pass_rate", "injection_followed", "judge_errors", "judge_skipped"]
    categories = [_category_row("**all**", report["summary"])]
    categories += [_category_row(label, agg) for label, agg in report.get("by_category", {}).items()]
    return "\n".join([
        f"Source: `evals/reports/latest.json`, run {report.get('run_at')}, "
        f"judge {judge.get('provider')} / {judge.get('model')}, "
        f"generator {generator.get('provider')} / {generator.get('model')}.",
        "",
        *lines,
        "",
        *_table(header, categories),
    ])


def render_blocks() -> dict[str, str]:
    hybrid = _load("retrieval_hybrid.json")
    parity = _load("backend_parity.json")
    ablation = _load("hybrid_ablation.json")
    if hybrid is None or parity is None or ablation is None:
        raise SystemExit("evals/reports/retrieval_hybrid.json, backend_parity.json and "
                         "hybrid_ablation.json are required")
    return {
        "retrieval-ablation": ablation_line(ablation, hybrid),
        "retrieval-results": retrieval_results(hybrid),
        "retrieval-threshold": threshold_table(hybrid),
        "backend-parity": backend_parity(parity),
        "eval-data": eval_data(),
        "eval-results": eval_results(_load("latest.json")),
    }


def apply_blocks(text: str, blocks: dict[str, str]) -> str:
    for name, body in blocks.items():
        pattern = re.compile(rf"(<!-- BEGIN {name} -->\n).*?(<!-- END {name} -->)", re.DOTALL)
        if not pattern.search(text):
            raise SystemExit(f"README.md has no <!-- BEGIN {name} --> / <!-- END {name} --> markers")
        text = pattern.sub(lambda m, body=body: f"{m.group(1)}{body}\n{m.group(2)}", text)
    return text


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="exit 1 if README.md tables are stale")
    args = parser.parse_args(argv)
    current = README.read_text(encoding="utf-8")
    updated = apply_blocks(current, render_blocks())
    if args.check:
        stale = updated != current
        print("README tables stale: run python -m gnews_agent.evals.readme_tables" if stale else "README tables up to date")
        return int(stale)
    README.write_text(updated, encoding="utf-8")
    print(f"wrote {README}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
