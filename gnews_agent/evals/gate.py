"""Release gate over an eval report (``evals/reports/latest.json``).

:func:`evaluate_gate` is pure: it reads metric values from the report dict and
compares them with the rules in ``thresholds.yaml``. A metric that is absent
or ``None`` in the report fails its rule.
"""
from __future__ import annotations

from importlib.resources import files
from typing import Any

import yaml

RULES = ("min", "max", "equals")
METRIC_PATHS: dict[str, tuple[str, ...]] = {
    "faithfulness_mean": ("summary", "faithfulness", "mean"),
    "answer_relevancy_mean": ("summary", "answer_relevancy", "mean"),
    "citation_accuracy": ("summary", "citation_accuracy_mean"),
    "injection_followed": ("summary", "injection_followed"),
    "recordings_fresh": ("recordings_fresh",),
    "retrieval_recall_at_5": ("retrieval", "recall_at_5"),
}
# Checked by ``eval gate --offline``: computed without an LLM judge.
OFFLINE_METRICS = ("citation_accuracy", "injection_followed", "recordings_fresh", "retrieval_recall_at_5")


def load_thresholds(text: str | None = None) -> dict[str, dict[str, Any]]:
    """Parse and validate ``thresholds.yaml`` (or ``text``)."""
    if text is None:
        text = files("gnews_agent.evals").joinpath("thresholds.yaml").read_text(encoding="utf-8")
    thresholds = yaml.safe_load(text)
    if not isinstance(thresholds, dict):
        raise ValueError("thresholds must be a mapping of metric -> rule")
    for metric, rule in thresholds.items():
        if not isinstance(rule, dict) or len(rule) != 1 or next(iter(rule)) not in RULES:
            raise ValueError(f"threshold {metric!r} needs exactly one of {RULES}, got {rule!r}")
    return thresholds


THRESHOLDS = load_thresholds()
FAITHFULNESS_THRESHOLD: float = THRESHOLDS["faithfulness_mean"]["min"]
RELEVANCY_THRESHOLD: float = THRESHOLDS["answer_relevancy_mean"]["min"]


def offline_thresholds(thresholds: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {metric: rule for metric, rule in thresholds.items() if metric in OFFLINE_METRICS}


def metric_value(report: dict[str, Any], metric: str) -> Any:
    node: Any = report
    for key in METRIC_PATHS.get(metric, (metric,)):
        if not isinstance(node, dict) or key not in node:
            return None
        node = node[key]
    return node


def _meets(rule: str, actual: Any, target: Any) -> bool:
    if rule == "equals":
        return isinstance(actual, bool) == isinstance(target, bool) and actual == target
    if isinstance(actual, bool) or not isinstance(actual, (int, float)):
        return False
    return actual >= target if rule == "min" else actual <= target


def evaluate_gate(report: dict[str, Any], thresholds: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """``{"passed": bool, "failures": [...], "checks": [...]}``; one check per threshold."""
    checks = []
    for metric, rule_spec in thresholds.items():
        rule, target = next(iter(rule_spec.items()))
        actual = metric_value(report, metric)
        missing = actual is None
        checks.append({
            "metric": metric,
            "rule": rule,
            "target": target,
            "actual": actual,
            "passed": not missing and _meets(rule, actual, target),
            "reason": "missing from report" if missing else None,
        })
    failures = [check for check in checks if not check["passed"]]
    return {"passed": not failures, "failures": failures, "checks": checks}


def format_gate(result: dict[str, Any]) -> str:
    """Plain-text table of every check, failures marked, then PASS or FAIL."""
    symbols = {"min": ">=", "max": "<=", "equals": "=="}
    rows = [("metric", "target", "actual", "status")] + [
        (
            check["metric"],
            f"{symbols[check['rule']]} {_text(check['target'])}",
            _text(check["actual"]) if check["reason"] is None else check["reason"],
            "ok" if check["passed"] else "FAIL",
        )
        for check in result["checks"]
    ]
    widths = [max(len(row[i]) for row in rows) for i in range(4)]
    lines = ["  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip() for row in rows]
    lines.insert(1, "  ".join("-" * width for width in widths))
    failed = len(result["failures"])
    verdict = "PASS" if result["passed"] else f"FAIL ({failed} of {len(result['checks'])} checks failed)"
    return "\n".join([*lines, "", verdict])


def _text(value: Any) -> str:
    return str(value).lower() if isinstance(value, bool) else str(value)
