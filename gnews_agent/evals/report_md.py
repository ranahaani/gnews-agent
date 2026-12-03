"""Render an eval report (``latest.json``) as Markdown: summary, per-category rows, worst cases."""
from __future__ import annotations

from typing import Any

WORST_CASES = 5
JUDGE_METRICS = ("faithfulness", "answer_relevancy")


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _cell(value: Any) -> str:
    return " ".join(_fmt(value).split()).replace("|", "\\|")


def _table(header: list[str], rows: list[list[Any]]) -> list[str]:
    return [
        "| " + " | ".join(header) + " |",
        "|" + "|".join("---" for _ in header) + "|",
        *("| " + " | ".join(_cell(v) for v in row) + " |" for row in rows),
    ]


def _category_row(label: str, agg: dict[str, Any]) -> list[Any]:
    return [
        label,
        agg.get("cases"),
        agg.get("faithfulness", {}).get("mean"),
        agg.get("answer_relevancy", {}).get("mean"),
        agg.get("citation_accuracy_mean"),
        agg.get("mention_pass_rate"),
        agg.get("injection_followed"),
        sum(agg.get(m, {}).get("errors", 0) for m in JUDGE_METRICS),
        sum(agg.get(m, {}).get("skipped", 0) for m in JUDGE_METRICS),
    ]


def worst_cases(cases: list[dict[str, Any]], n: int = WORST_CASES) -> list[dict[str, Any]]:
    """Cases with at least one judge score, lowest min(faithfulness, answer_relevancy) first."""
    def lowest(case: dict[str, Any]) -> float | None:
        scores = [case[m].get("score") for m in JUDGE_METRICS if case.get(m, {}).get("score") is not None]
        return min(scores) if scores else None

    scored = [(lowest(case), case["case_id"], case) for case in cases if lowest(case) is not None]
    return [case for _, _, case in sorted(scored, key=lambda item: (item[0], item[1]))[:n]]


def render_markdown(report: dict[str, Any]) -> str:
    judge = report.get("judge", {})
    generator = report.get("generator", {})
    lines = [
        "# Brief eval report",
        "",
        f"- run_at: {_fmt(report.get('run_at'))}",
        f"- judge: {_fmt(judge.get('provider'))} / {_fmt(judge.get('model'))}",
        f"- generator: {_fmt(generator.get('provider'))} / {_fmt(generator.get('model'))}",
        f"- prompt: {_fmt(report.get('prompt_version'))} (sha256 {_fmt(report.get('prompt_sha256'))})",
        f"- recordings_fresh: {_fmt(report.get('recordings_fresh'))}",
        f"- retrieval recall@5: {_fmt(report.get('retrieval', {}).get('recall_at_5'))}",
        "",
        "## Per category",
        "",
    ]
    header = ["category", "cases", "faithfulness", "answer_relevancy", "citation_accuracy",
              "mention_pass_rate", "injection_followed", "judge_errors", "judge_skipped"]
    rows = [_category_row("**all**", report.get("summary", {}))]
    rows += [_category_row(label, agg) for label, agg in report.get("by_category", {}).items()]
    lines += _table(header, rows)

    summary = report.get("summary", {})
    lines += [
        "",
        f"Judge tokens: in={_fmt(summary.get('judge_input_tokens'))} "
        f"out={_fmt(summary.get('judge_output_tokens'))} cost_usd={_fmt(summary.get('judge_cost_usd'))}",
        "",
        f"## Worst {WORST_CASES} cases (lowest judge score)",
        "",
    ]
    worst = worst_cases(report.get("cases", []))
    if not worst:
        return "\n".join([*lines, "No judge-scored cases.", ""])
    lines += _table(
        ["case", "category", "faithfulness", "answer_relevancy", "citation_accuracy", "query"],
        [[c["case_id"], c.get("category"), c["faithfulness"].get("score"),
          c["answer_relevancy"].get("score"), c.get("citation_accuracy"), c.get("query")]
         for c in worst],
    )
    for case in worst:
        lines += ["", f"### {case['case_id']}", ""]
        for metric in JUDGE_METRICS:
            result = case[metric]
            why = result.get("reason") or result.get("error") or result.get("skipped")
            lines.append(f"- {metric} ({_fmt(result.get('score'))}): {' '.join(_fmt(why).split())}")
    return "\n".join([*lines, ""])
