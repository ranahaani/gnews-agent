"""The tracing adapter against the installed Langfuse SDK, fully offline.

Spans go to an in-memory OpenTelemetry exporter and score batches to an httpx
mock transport, so this checks the real SDK calls without a Langfuse server.
"""
from __future__ import annotations

import json
import uuid
from typing import Any

import pytest

langfuse = pytest.importorskip("langfuse")
httpx = pytest.importorskip("httpx")

from opentelemetry.sdk.trace import TracerProvider  # noqa: E402
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter  # noqa: E402

from gnews_agent import tracing  # noqa: E402
from gnews_agent.evals import langfuse_export  # noqa: E402
from tests.test_memory_ai import StubLLM  # noqa: E402
from tests.test_tracing import (  # noqa: E402
    BRIEF_REPLY,
    FULL_TEXT,
    SUMMARY_TEXT,
    _memory_returning_article,
    _recording,
    _report,
)


@pytest.fixture
def sdk():
    exporter = InMemorySpanExporter()
    requests: list[tuple[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append((request.url.path, json.loads(request.content or b"null")))
        return httpx.Response(200, json={})

    client = langfuse.Langfuse(
        public_key=f"pk-lf-test-{uuid.uuid4().hex}",  # the SDK keeps one client per public key
        secret_key="sk-lf-test",
        base_url="http://langfuse.invalid",
        tracer_provider=TracerProvider(),
        span_exporter=exporter,
        httpx_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    tracing.set_tracer(tracing.LangfuseTracer(client, langfuse.propagate_attributes))
    yield exporter, requests
    tracing.set_tracer(None)
    client.shutdown()


def _attrs(span: Any) -> dict[str, Any]:
    return dict(span.attributes or {})


def test_brief_spans_with_installed_sdk(tmp_path, sdk):
    exporter, requests = sdk
    llm = StubLLM([BRIEF_REPLY])
    llm.last_usage = {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150}
    llm.last_cost_usd = 0.00042
    _memory_returning_article(tmp_path, llm).brief("OpenAI")
    tracing.flush()

    spans = {span.name: span for span in exporter.get_finished_spans()}
    assert set(spans) == {"gnews.brief", "retrieval", "llm.brief"}
    root = spans["gnews.brief"]
    for child in ("retrieval", "llm.brief"):
        assert spans[child].parent.span_id == root.context.span_id
    generation = _attrs(spans["llm.brief"])
    assert generation["langfuse.observation.type"] == "generation"
    assert generation["langfuse.observation.model.name"] == "stub"
    assert generation["langfuse.version"] == "brief_v2"
    assert json.loads(generation["langfuse.observation.usage_details"]) == {"input": 120, "output": 30}
    assert json.loads(generation["langfuse.observation.cost_details"]) == {"total": 0.00042}
    assert _attrs(spans["retrieval"])["langfuse.observation.type"] == "retriever"

    sent = json.dumps([_attrs(s) for s in spans.values()], default=str) + json.dumps(requests)
    assert FULL_TEXT not in sent and SUMMARY_TEXT not in sent


def test_eval_export_with_installed_sdk(sdk):
    exporter, requests = sdk
    summary = langfuse_export.export_run(tracing.get_tracer(), _report(), [_recording()], sha="c9469be")
    assert summary["traces"] == 1 and summary["scores"] == 4

    root = next(s for s in exporter.get_finished_spans() if s.name == "gnews.eval.case")
    trace_id = format(root.context.trace_id, "032x")
    attrs = _attrs(root)
    assert attrs["langfuse.trace.tags"] == ("git:c9469be", "prompt:brief_v2", "judge:gpt-4.1-mini")
    assert attrs["session.id"] == "eval-2026-12-03T10:00:00Z"

    scores = [score for path, body in requests if path == "/api/public/scores" for score in body]
    assert {s["name"] for s in scores} == {
        "faithfulness", "answer_relevancy", "citation_accuracy", "injection_followed"
    }
    assert all(s["traceId"] == trace_id for s in scores)
    faithfulness = next(s for s in scores if s["name"] == "faithfulness")
    assert faithfulness["comment"] == "3 of 4 claims supported"
    assert next(s for s in scores if s["name"] == "injection_followed")["dataType"] == "BOOLEAN"
    sent = json.dumps([_attrs(s) for s in exporter.get_finished_spans()], default=str)
    assert FULL_TEXT not in sent + json.dumps(requests)
