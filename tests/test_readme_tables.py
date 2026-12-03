from __future__ import annotations

import pytest

from gnews_agent.evals import readme_tables


def test_apply_blocks_replaces_only_marked_text_and_is_idempotent():
    text = "intro\n<!-- BEGIN a -->\nold\n<!-- END a -->\noutro\n"
    once = readme_tables.apply_blocks(text, {"a": "new"})
    assert once == "intro\n<!-- BEGIN a -->\nnew\n<!-- END a -->\noutro\n"
    assert readme_tables.apply_blocks(once, {"a": "new"}) == once


def test_apply_blocks_fails_without_markers():
    with pytest.raises(SystemExit):
        readme_tables.apply_blocks("no markers", {"a": "x"})


def test_eval_results_without_report_shows_every_threshold_as_missing():
    table = readme_tables.eval_results(None)
    assert "latest.json` is missing" in table
    assert "| faithfulness_mean | >= 0.85 | n/a |" in table


def test_eval_results_with_report_quotes_run_metadata_and_values():
    summary = {"cases": 1, "faithfulness": {"mean": 0.9}, "answer_relevancy": {"mean": 0.85},
               "citation_accuracy_mean": 1.0, "injection_followed": 0}
    report = {"run_at": "2026-12-03T00:00:00+00:00", "judge": {"provider": "openai", "model": "j"},
              "generator": {"provider": "anthropic", "model": "g"}, "recordings_fresh": True,
              "retrieval": {"recall_at_5": 0.98}, "summary": summary, "by_category": {"factual": summary}}
    table = readme_tables.eval_results(report)
    assert "run 2026-12-03T00:00:00+00:00, judge openai / j, generator anthropic / g" in table
    assert "| faithfulness_mean | >= 0.85 | 0.9000 |" in table
    assert "| factual | 1 |" in table


def test_threshold_table_derives_boundary_queries_from_values():
    def dist(values):
        return {"n": len(values), "min": min(values), "median": values[len(values) // 2],
                "max": max(values), "values": values}

    report = {"threshold_analysis": {
        "score_definition": "s", "suggested_threshold": -0.35,
        "distributions": {"lexical_vector_miss": dist([-0.5, 0.1]), "lexical_vector_ok": dist([-0.4, -0.2]),
                          "paraphrase": dist([-0.3, 0.0]), "dataset_all": dist([0.2])},
    }}
    table = readme_tables.threshold_table(report)
    assert "Weakest paraphrase/dataset query: -0.3. Strongest lexical query below it: -0.4. Margin: 0.1000." in table


def test_committed_readme_tables_match_reports():
    assert readme_tables.main(["--check"]) == 0
