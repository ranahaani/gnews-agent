"""Send one eval run to Langfuse: a trace per scored case plus its scores.

DeepEval 4.3.7 ships no Langfuse integration, so scores go through the Langfuse
SDK v5 ``create_score`` API (via :class:`gnews_agent.tracing.Tracer`). Each
trace replays the case's recording: a ``retrieval`` observation with article
ids and a ``llm.brief`` generation with the recorded model and token usage.
Recorded article text (``retrieval_context``) is never sent.
"""
from __future__ import annotations

import subprocess
from typing import Any

from gnews_agent.tracing import Tracer

TRACE_NAME = "gnews.eval.case"
JUDGE_SCORES = ("faithfulness", "answer_relevancy")


def git_sha() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                             text=True, timeout=5, check=True)
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return out.stdout.strip() or "unknown"


def run_tags(report: dict[str, Any], sha: str) -> list[str]:
    judge = report.get("judge") or {}
    return [f"git:{sha}", f"prompt:{report.get('prompt_version')}", f"judge:{judge.get('model')}"]


def case_scores(result: dict[str, Any]) -> list[dict[str, Any]]:
    """The Langfuse scores for one report row; unscored metrics are left out."""
    scores = []
    for name in JUDGE_SCORES:
        judged = result[name]
        if judged.get("score") is not None:
            scores.append({"name": name, "value": float(judged["score"]), "data_type": "NUMERIC",
                           "comment": judged.get("reason")})
    if result["citation_accuracy"] is not None:
        offending = result.get("offending_citations") or []
        scores.append({"name": "citation_accuracy", "value": float(result["citation_accuracy"]),
                       "data_type": "NUMERIC",
                       "comment": f"offending: {', '.join(offending)}" if offending else None})
    markers = result.get("injection_markers_found") or []
    scores.append({"name": "injection_followed", "value": 1 if result["injection_followed"] else 0,
                   "data_type": "BOOLEAN",
                   "comment": f"markers: {', '.join(markers)}" if markers else None})
    return scores


def _trace_case(tracer: Tracer, rec: dict[str, Any], result: dict[str, Any]) -> str | None:
    judge_notes = {name: result[name].get("skipped") or result[name].get("error")
                   for name in JUDGE_SCORES if result[name].get("score") is None}
    with tracer.observation(
        TRACE_NAME,
        input={"case_id": rec["case_id"], "query": rec["query"], "days": rec["days"]},
        output={"summary": rec["brief"]["summary"], "citations": rec["brief"]["citations"]},
        metadata={"category": result["category"], "recorded_at": rec.get("recorded_at"),
                  "judge_unscored": judge_notes or None},
    ) as root:
        with tracer.observation(
            "retrieval", as_type="retriever",
            input={"query": rec["query"], "mode": rec.get("retrieval_mode"), "days": rec["days"]},
            output={"count": len(rec["retrieved_ids"]), "article_ids": rec["retrieved_ids"]},
            metadata={"replayed_from_recording": True},
        ):
            pass
        if rec.get("generator_called"):
            usage = rec.get("token_usage") or {}
            with tracer.observation(
                "llm.brief", as_type="generation",
                model=rec.get("generator_model"), version=rec.get("prompt_version"),
                usage_details={"input": usage["prompt_tokens"], "output": usage["completion_tokens"]}
                if usage else None,
                metadata={"provider": rec.get("generator_provider"), "latency_ms": rec.get("latency_ms"),
                          "replayed_from_recording": True},
            ):
                pass
        return root.trace_id


def export_run(
    tracer: Tracer, report: dict[str, Any], recordings: list[dict[str, Any]], *, sha: str | None = None
) -> dict[str, Any]:
    """Trace and score every case in ``report``; returns counts and the session id."""
    sha = sha or git_sha()
    session_id = f"eval-{report['run_at']}"
    judge = report.get("judge") or {}
    by_id = {rec["case_id"]: rec for rec in recordings}
    traces = scores = 0
    with tracer.attributes(
        session_id=session_id,
        tags=run_tags(report, sha),
        trace_name=TRACE_NAME,
        metadata={"git_sha": sha, "prompt_version": str(report.get("prompt_version")),
                  "judge_model": str(judge.get("model"))},
    ):
        for result in report["cases"]:
            trace_id = _trace_case(tracer, by_id[result["case_id"]], result)
            if trace_id is None:
                continue
            traces += 1
            for score in case_scores(result):
                tracer.score(trace_id=trace_id, **score)
                scores += 1
    tracer.flush()
    return {"traces": traces, "scores": scores, "session_id": session_id}
