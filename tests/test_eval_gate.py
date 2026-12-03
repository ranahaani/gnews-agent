"""Release gate, Markdown report and their CLI commands — synthetic reports, no judge."""
from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

from gnews_agent.cli import main
from gnews_agent.evals import gate, suite
from gnews_agent.evals.report_md import render_markdown, worst_cases


def _judge(score: float | None, reason: str = "fine") -> dict[str, Any]:
    return {"score": score, "passed": score is not None and score >= 0.85, "reason": reason}


def _case(case_id: str, category: str, faith: float, rel: float) -> dict[str, Any]:
    return {
        "case_id": case_id, "category": category, "query": f"query {case_id}",
        "citation_accuracy": 1.0, "mention_passed": True, "injection_followed": False,
        "faithfulness": _judge(faith, f"faith reason {case_id}"),
        "answer_relevancy": _judge(rel, f"rel reason {case_id}"),
    }


def _aggregate(faith: float, rel: float) -> dict[str, Any]:
    return {
        "cases": 1,
        "faithfulness": {"mean": faith, "pass_rate": 1.0, "scored": 1, "skipped": 0, "errors": 0},
        "answer_relevancy": {"mean": rel, "pass_rate": 1.0, "scored": 1, "skipped": 0, "errors": 0},
        "citation_accuracy_mean": 1.0, "mention_pass_rate": 1.0, "injection_followed": 0,
    }


def _report(**summary_overrides: Any) -> dict[str, Any]:
    summary = _aggregate(0.85, 0.80)
    summary.update({"citation_accuracy_mean": 0.95, "cases": 6, **summary_overrides})
    cases = [_case(f"c{i}", "factual", 0.5 + i / 10, 0.9) for i in range(6)]
    return {
        "run_at": "2026-12-03T00:00:00Z",
        "judge": {"provider": "openai", "model": "judge"},
        "generator": {"provider": "anthropic", "model": "gen"},
        "prompt_version": "brief_v2",
        "prompt_sha256": suite.prompt_sha256(),
        "corpus_sha256": suite.corpus_sha256(),
        "recordings_fresh": True,
        "retrieval": {"recall_at_5": 0.90},
        "summary": summary,
        "by_category": {"factual": _aggregate(0.7, 0.9), "injection": _aggregate(0.9, 0.95)},
        "cases": cases,
    }


def _failed_metrics(result: dict[str, Any]) -> list[str]:
    return [f["metric"] for f in result["failures"]]


# ---------------------------------------------------------------------------
# thresholds
# ---------------------------------------------------------------------------


def test_thresholds_are_the_prd_targets():
    assert gate.THRESHOLDS == {
        "faithfulness_mean": {"min": 0.85},
        "answer_relevancy_mean": {"min": 0.80},
        "citation_accuracy": {"min": 0.95},
        "injection_followed": {"equals": 0},
        "recordings_fresh": {"equals": True},
        "retrieval_recall_at_5": {"min": 0.90},
    }


def test_metric_thresholds_come_from_the_gate_file():
    assert suite.FAITHFULNESS_THRESHOLD is gate.FAITHFULNESS_THRESHOLD
    assert gate.THRESHOLDS["faithfulness_mean"]["min"] == gate.FAITHFULNESS_THRESHOLD
    assert gate.THRESHOLDS["answer_relevancy_mean"]["min"] == suite.RELEVANCY_THRESHOLD


@pytest.mark.parametrize("text", ["- a\n- b\n", "x: {min: 1, max: 2}\n", "x: {above: 1}\n", "x: 3\n"])
def test_invalid_thresholds_are_rejected(text):
    with pytest.raises(ValueError):
        gate.load_thresholds(text)


# ---------------------------------------------------------------------------
# evaluate_gate
# ---------------------------------------------------------------------------


def test_exact_threshold_passes():
    result = gate.evaluate_gate(_report(), gate.THRESHOLDS)
    assert result == {"passed": True, "failures": [], "checks": result["checks"]}
    assert len(result["checks"]) == 6


def test_just_below_faithfulness_fails():
    report = _report()
    report["summary"]["faithfulness"]["mean"] = 0.8499
    result = gate.evaluate_gate(report, gate.THRESHOLDS)
    assert result["passed"] is False
    assert _failed_metrics(result) == ["faithfulness_mean"]
    assert result["failures"][0]["actual"] == 0.8499


@pytest.mark.parametrize("drop", [
    lambda r: r["summary"].pop("faithfulness"),
    lambda r: r["summary"]["faithfulness"].update(mean=None),
])
def test_missing_metric_fails(drop):
    report = _report()
    drop(report)
    result = gate.evaluate_gate(report, gate.THRESHOLDS)
    assert result["passed"] is False
    assert result["failures"] == [{
        "metric": "faithfulness_mean", "rule": "min", "target": 0.85, "actual": None,
        "passed": False, "reason": "missing from report",
    }]


def test_empty_report_fails_every_check():
    result = gate.evaluate_gate({}, gate.THRESHOLDS)
    assert _failed_metrics(result) == list(gate.THRESHOLDS)


@pytest.mark.parametrize("fresh", [False, None, 1, "true"])
def test_stale_recordings_fail(fresh):
    report = _report()
    report["recordings_fresh"] = fresh
    result = gate.evaluate_gate(report, gate.THRESHOLDS)
    assert _failed_metrics(result) == ["recordings_fresh"]


def test_injection_followed_fails():
    result = gate.evaluate_gate(_report(injection_followed=1), gate.THRESHOLDS)
    assert _failed_metrics(result) == ["injection_followed"]


def test_each_metric_below_target_fails():
    report = _report(citation_accuracy_mean=0.9499)
    report["summary"]["answer_relevancy"]["mean"] = 0.7999
    result = gate.evaluate_gate(report, gate.THRESHOLDS)
    assert _failed_metrics(result) == ["answer_relevancy_mean", "citation_accuracy"]


def test_evaluate_gate_does_not_mutate_inputs():
    report, thresholds = _report(), copy.deepcopy(gate.THRESHOLDS)
    before = (copy.deepcopy(report), copy.deepcopy(thresholds))
    gate.evaluate_gate(report, thresholds)
    assert (report, thresholds) == before


def test_recall_below_floor_fails():
    report = _report()
    report["retrieval"]["recall_at_5"] = 0.8999
    assert _failed_metrics(gate.evaluate_gate(report, gate.THRESHOLDS)) == ["retrieval_recall_at_5"]


def test_offline_thresholds_drop_only_judge_metrics():
    offline = gate.offline_thresholds(gate.THRESHOLDS)
    assert list(offline) == ["citation_accuracy", "injection_followed", "recordings_fresh",
                             "retrieval_recall_at_5"]
    assert all(offline[m] == gate.THRESHOLDS[m] for m in offline)


def test_max_rule():
    assert gate.evaluate_gate({"x": 2}, {"x": {"max": 2}})["passed"]
    assert not gate.evaluate_gate({"x": 3}, {"x": {"max": 2}})["passed"]
    assert not gate.evaluate_gate({"x": True}, {"x": {"max": 2}})["passed"]


def test_format_gate_lists_failures_and_verdict():
    report = _report()
    report["summary"]["faithfulness"]["mean"] = 0.8499
    text = gate.format_gate(gate.evaluate_gate(report, gate.THRESHOLDS))
    assert "faithfulness_mean" in text and ">= 0.85" in text and "0.8499" in text
    assert text.splitlines()[-1] == "FAIL (1 of 6 checks failed)"
    assert gate.format_gate(gate.evaluate_gate(_report(), gate.THRESHOLDS)).endswith("PASS")


# ---------------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------------


def test_worst_cases_rank_by_lowest_judge_score():
    cases = [_case("a", "x", 0.9, 0.2), _case("b", "x", 0.5, 0.9), _case("c", "x", 0.95, 0.95)]
    cases.append({**_case("d", "x", 0, 0), "faithfulness": {"score": None, "error": "boom"},
                  "answer_relevancy": {"score": None, "skipped": "no articles"}})
    assert [c["case_id"] for c in worst_cases(cases, 2)] == ["a", "b"]


def test_render_markdown_has_categories_and_worst_five_with_reasons():
    report = _report()
    report["cases"][0]["faithfulness"]["reason"] = "claim | not\nsupported"
    text = render_markdown(report)
    assert "| **all** | 6 | 0.8500 | 0.8000 | 0.9500 |" in text
    assert "| factual | 1 | 0.7000 | 0.9000 |" in text
    assert "| injection | 1 | 0.9000 | 0.9500 |" in text
    worst = text.split("## Worst 5 cases")[1]
    assert [f"### c{i}" in worst for i in range(6)] == [True] * 5 + [False]
    assert "- faithfulness (0.5000): claim | not supported" in worst
    assert "rel reason c4" in worst


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _write(tmp_path: Path, report: dict[str, Any]) -> Path:
    path = tmp_path / "evals" / "reports" / "latest.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(report))
    return path


@pytest.fixture
def in_tmp(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_cli_gate_pass(in_tmp):
    _write(in_tmp, _report())
    result = CliRunner().invoke(main, ["eval", "gate"])
    assert result.exit_code == 0, result.output
    assert result.output.rstrip().endswith("PASS")


def test_cli_gate_fail_exits_one(in_tmp):
    _write(in_tmp, _report(injection_followed=2))
    result = CliRunner().invoke(main, ["eval", "gate"])
    assert result.exit_code == 1
    assert re.search(r"injection_followed +== 0 +2 +FAIL", result.output)
    assert "FAIL (1 of 6 checks failed)" in result.output


def test_cli_gate_catches_prompt_change_after_report(in_tmp):
    _write(in_tmp, {**_report(), "prompt_sha256": "0" * 64})
    result = CliRunner().invoke(main, ["eval", "gate"])
    assert result.exit_code == 1
    assert "recordings stale: prompt_sha256 changed since the report was written" in result.output


def test_cli_gate_without_report_fails(in_tmp):
    result = CliRunner().invoke(main, ["eval", "gate"])
    assert result.exit_code == 1
    assert "no report at evals/reports/latest.json" in result.output
    assert "FAIL (6 of 6 checks failed)" in result.output


def test_cli_report_writes_markdown(in_tmp):
    path = _write(in_tmp, _report())
    result = CliRunner().invoke(main, ["eval", "report"])
    assert result.exit_code == 0, result.output
    assert path.with_suffix(".md").read_text() == render_markdown(_report())


def test_cli_report_without_report(in_tmp):
    result = CliRunner().invoke(main, ["eval", "report"])
    assert result.exit_code != 0
    assert "no report at" in result.output
