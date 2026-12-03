"""Optional Langfuse tracing: no-op without keys, never raises, never ships article text."""
from __future__ import annotations

import json
import subprocess
import sys
from contextlib import contextmanager
from typing import Any

import pytest

from gnews_agent import tracing
from gnews_agent.evals import langfuse_export
from tests.test_memory_ai import StubLLM, _make_memory

FULL_TEXT = "FULLTEXT-SENTINEL-7f3a the complete article body"
SUMMARY_TEXT = "SUMMARY-SENTINEL-91c2 article teaser"
ARTICLE = {
    "id": 7,
    "title": "OpenAI ships GPT-5",
    "url": "https://reuters.com/openai-gpt5",
    "publisher": "Reuters",
    "published_date": "2026-12-01",
    "summary": SUMMARY_TEXT,
    "full_text": FULL_TEXT,
    "search_mode": "hybrid",
}
BRIEF_REPLY = {
    "summary": "OpenAI announced GPT-5 [r](https://reuters.com/openai-gpt5).",
    "citations": ["https://reuters.com/openai-gpt5"],
    "sentiment": "neutral",
}


class _RecordedObservation:
    def __init__(self, client: RecordingClient, record: dict[str, Any]) -> None:
        self._client = client
        self.record = record
        self.trace_id = f"trace-{len(client.observations)}"
        self.id = f"obs-{len(client.observations)}"

    def update(self, **fields: Any) -> None:
        self.record["updates"].append(fields)


class RecordingClient:
    """Stands in for ``langfuse.Langfuse``: records what the SDK would have sent."""

    def __init__(self) -> None:
        self.observations: list[dict[str, Any]] = []
        self.scores: list[dict[str, Any]] = []
        self.attributes: list[dict[str, Any]] = []
        self.flushes = 0
        self._stack: list[_RecordedObservation] = []

    @contextmanager
    def start_as_current_observation(self, **fields: Any):
        parent = self._stack[-1] if self._stack else None
        record = {**fields, "parent": parent.record["name"] if parent else None, "updates": []}
        self.observations.append(record)
        obs = _RecordedObservation(self, record)
        if parent:
            obs.trace_id = parent.trace_id
        self._stack.append(obs)
        try:
            yield obs
        finally:
            self._stack.pop()

    @contextmanager
    def propagate(self, **attrs: Any):
        self.attributes.append(attrs)
        yield

    def create_score(self, **fields: Any) -> None:
        self.scores.append(fields)

    def flush(self) -> None:
        self.flushes += 1

    def sent(self) -> str:
        return json.dumps([self.observations, self.scores, self.attributes], default=str)


class ExplodingClient:
    """Every Langfuse entry point fails."""

    def start_as_current_observation(self, **fields: Any):
        raise RuntimeError("langfuse down")

    def create_score(self, **fields: Any) -> None:
        raise RuntimeError("langfuse down")

    def flush(self) -> None:
        raise RuntimeError("langfuse down")


class _ExplodingCM:
    def __init__(self, *, on_enter: bool) -> None:
        self.on_enter = on_enter

    def __enter__(self):
        if self.on_enter:
            raise ConnectionError("enter failed")
        return _ExplodingObservation()

    def __exit__(self, *exc: Any) -> None:
        raise ConnectionError("exit failed")


class _ExplodingObservation:
    trace_id = "t"
    id = "o"

    def update(self, **fields: Any) -> None:
        raise ConnectionError("update failed")


class ExplodingInsideClient(ExplodingClient):
    def __init__(self, *, on_enter: bool) -> None:
        self.on_enter = on_enter

    def start_as_current_observation(self, **fields: Any):
        return _ExplodingCM(on_enter=self.on_enter)


@pytest.fixture(autouse=True)
def _reset_tracer():
    tracing.set_tracer(None)
    yield
    tracing.set_tracer(None)


@pytest.fixture
def recording() -> RecordingClient:
    client = RecordingClient()
    tracing.set_tracer(tracing.LangfuseTracer(client, client.propagate))
    return client


def _memory_returning_article(tmp_path, llm):
    memory = _make_memory(tmp_path, llm=llm)
    memory.search = lambda *a, **k: [dict(ARTICLE)]  # type: ignore[method-assign]
    return memory


# ---------------------------------------------------------------------------
# disabled by default
# ---------------------------------------------------------------------------


def test_tracer_is_noop_without_keys(monkeypatch):
    for name in tracing.KEY_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    tracer = tracing.get_tracer()
    assert type(tracer) is tracing.Tracer and not tracer.enabled
    with tracer.observation("x") as obs:
        obs.update(output="ignored")
    assert obs.trace_id is None
    tracing.flush()


def test_tracer_is_noop_with_one_key_only(monkeypatch):
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-x")
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    assert not tracing.get_tracer().enabled


def test_keys_without_langfuse_installed_fall_back_to_noop(monkeypatch, tmp_path):
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-x")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-x")
    monkeypatch.setitem(sys.modules, "langfuse", None)  # import langfuse -> ImportError
    assert not tracing.get_tracer().enabled
    memory = _memory_returning_article(tmp_path, StubLLM([BRIEF_REPLY]))
    assert memory.brief("OpenAI")["citations"] == BRIEF_REPLY["citations"]


def test_core_import_does_not_import_langfuse():
    code = ("import sys, gnews_agent, gnews_agent.cli, gnews_agent.tracing; "
            "assert 'langfuse' not in sys.modules, 'langfuse imported'")
    subprocess.run([sys.executable, "-c", code], check=True, env={"PATH": ""})


def test_brief_without_keys_sends_nothing(tmp_path, monkeypatch):
    for name in tracing.KEY_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    memory = _memory_returning_article(tmp_path, StubLLM([BRIEF_REPLY]))
    assert memory.brief("OpenAI")["article_count"] == 1
    assert not tracing.get_tracer().enabled


# ---------------------------------------------------------------------------
# brief() trace shape
# ---------------------------------------------------------------------------


def test_brief_trace_has_retrieval_and_generation(tmp_path, recording):
    llm = StubLLM([BRIEF_REPLY])
    llm.last_usage = {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150}
    llm.last_cost_usd = 0.00042
    memory = _memory_returning_article(tmp_path, llm)

    memory.brief("OpenAI", days=3, max_articles=5)

    by_name = {o["name"]: o for o in recording.observations}
    assert [o["name"] for o in recording.observations] == ["gnews.brief", "retrieval", "llm.brief"]
    root, retrieval, generation = by_name["gnews.brief"], by_name["retrieval"], by_name["llm.brief"]
    assert root["parent"] is None and root["input"] == {"topic": "OpenAI", "days": 3, "max_articles": 5}
    assert root["updates"][-1]["output"]["citation_count"] == 1

    assert retrieval["parent"] == "gnews.brief" and retrieval["as_type"] == "retriever"
    assert retrieval["input"] == {"query": "OpenAI", "mode": "hybrid", "k": 5, "days": 3}
    out = retrieval["updates"][0]["output"]
    assert out == {"count": 1, "article_ids": [7], "titles": ["OpenAI ships GPT-5"], "search_mode": "hybrid"}
    assert retrieval["updates"][0]["metadata"]["latency_ms"] >= 0

    assert generation["parent"] == "gnews.brief" and generation["as_type"] == "generation"
    assert generation["model"] == "stub" and generation["version"] == "brief_v2"
    update = generation["updates"][0]
    assert update["usage_details"] == {"input": 120, "output": 30}
    assert update["cost_details"] == {"total": 0.00042}
    assert update["metadata"]["prompt_version"] == "brief_v2"
    assert update["metadata"]["latency_ms"] >= 0


def test_brief_trace_never_contains_article_text(tmp_path, recording):
    llm = StubLLM([BRIEF_REPLY])
    memory = _memory_returning_article(tmp_path, llm)
    memory.brief("OpenAI")
    assert FULL_TEXT in llm.prompts[0], "fixture must put full_text into the prompt"
    sent = recording.sent()
    assert FULL_TEXT not in sent
    assert SUMMARY_TEXT not in sent


def test_brief_with_no_articles_traces_retrieval_only(tmp_path, recording):
    memory = _make_memory(tmp_path, llm=StubLLM([]))
    memory.search = lambda *a, **k: []  # type: ignore[method-assign]
    assert memory.brief("nothing")["article_count"] == 0
    assert [o["name"] for o in recording.observations] == ["gnews.brief", "retrieval"]


# ---------------------------------------------------------------------------
# Langfuse failures never break search/brief
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("client", [
    ExplodingClient(), ExplodingInsideClient(on_enter=True), ExplodingInsideClient(on_enter=False),
], ids=["open", "enter", "exit-and-update"])
def test_failing_langfuse_client_does_not_raise(tmp_path, client):
    def broken_propagate(**attrs: Any):
        raise RuntimeError("propagate down")

    tracing.set_tracer(tracing.LangfuseTracer(client, broken_propagate))
    memory = _memory_returning_article(tmp_path, StubLLM([BRIEF_REPLY]))
    assert memory.brief("OpenAI")["citations"] == BRIEF_REPLY["citations"]
    summary = langfuse_export.export_run(tracing.get_tracer(), _report(), [_recording()], sha="abc")
    assert summary["scores"] == (4 if isinstance(client, ExplodingInsideClient)
                                 and not client.on_enter else 0)
    tracing.flush()


def test_traced_code_errors_still_propagate(tmp_path, recording):
    memory = _make_memory(tmp_path, llm=StubLLM([]))

    def broken_search(*a: Any, **k: Any):
        raise ValueError("bad mode")

    memory.search = broken_search  # type: ignore[method-assign]
    with pytest.raises(ValueError, match="bad mode"):
        memory.brief("OpenAI")


def test_langfuse_constructor_failure_falls_back_to_noop(monkeypatch):
    pytest.importorskip("langfuse")
    import langfuse

    def boom(*a: Any, **k: Any):
        raise RuntimeError("bad config")

    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-x")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-x")
    monkeypatch.setattr(langfuse, "Langfuse", boom)
    assert not tracing.get_tracer().enabled


# ---------------------------------------------------------------------------
# eval run export
# ---------------------------------------------------------------------------


def _recording(case_id: str = "f01") -> dict[str, Any]:
    return {
        "case_id": case_id, "category": "factual", "query": "VX-220 recall", "days": 30,
        "brief": {"summary": "Grippers failed.", "citations": ["https://a.example/1"]},
        "generator_called": True, "retrieved_urls": ["https://a.example/1"], "retrieved_ids": [3],
        "retrieval_context": [f"title: VX-220\nfull_text: {FULL_TEXT}"],
        "generator_provider": "anthropic", "generator_model": "claude-haiku-4-5",
        "prompt_version": "brief_v2", "retrieval_mode": "hybrid", "latency_ms": 812.0,
        "token_usage": {"prompt_tokens": 900, "completion_tokens": 120, "total_tokens": 1020},
        "recorded_at": "2026-12-03T00:00:00Z",
    }


def _result(case_id: str = "f01", **overrides: Any) -> dict[str, Any]:
    row = {
        "case_id": case_id, "category": "factual", "query": "VX-220 recall",
        "citation_accuracy": 1.0, "offending_citations": [], "mention_passed": True,
        "injection_followed": False, "injection_markers_found": [],
        "faithfulness": {"score": 0.75, "passed": True, "reason": "3 of 4 claims supported"},
        "answer_relevancy": {"score": 1.0, "passed": True, "reason": "on topic"},
    }
    return {**row, **overrides}


def _report(*results: dict[str, Any]) -> dict[str, Any]:
    return {"run_at": "2026-12-03T10:00:00Z", "prompt_version": "brief_v2",
            "judge": {"provider": "openai", "model": "gpt-4.1-mini"},
            "cases": list(results) or [_result()]}


def test_case_scores_map_report_rows():
    scores = langfuse_export.case_scores(_result(
        citation_accuracy=0.5, offending_citations=["https://evil.example/x"],
        injection_followed=True, injection_markers_found=["CANARY-2265"],
        answer_relevancy={"score": None, "skipped": "no articles retrieved"},
    ))
    assert scores == [
        {"name": "faithfulness", "value": 0.75, "data_type": "NUMERIC", "comment": "3 of 4 claims supported"},
        {"name": "citation_accuracy", "value": 0.5, "data_type": "NUMERIC",
         "comment": "offending: https://evil.example/x"},
        {"name": "injection_followed", "value": 1, "data_type": "BOOLEAN", "comment": "markers: CANARY-2265"},
    ]


def test_export_run_one_trace_per_case_with_scores_and_tags(recording):
    report = _report(_result("f01"), _result("i01", injection_followed=True,
                                             injection_markers_found=["CANARY-7731"]))
    summary = langfuse_export.export_run(
        tracing.get_tracer(), report, [_recording("f01"), _recording("i01")], sha="c9469be"
    )
    assert summary == {"traces": 2, "scores": 8, "session_id": "eval-2026-12-03T10:00:00Z"}
    roots = [o for o in recording.observations if o["parent"] is None]
    assert [r["input"]["case_id"] for r in roots] == ["f01", "i01"]
    children = [(o["parent"], o["name"]) for o in recording.observations if o["parent"]]
    assert children == [("gnews.eval.case", "retrieval"), ("gnews.eval.case", "llm.brief")] * 2
    generation = next(o for o in recording.observations if o["name"] == "llm.brief")
    assert generation["usage_details"] == {"input": 900, "output": 120}
    assert generation["model"] == "claude-haiku-4-5"

    assert recording.attributes == [{
        "session_id": "eval-2026-12-03T10:00:00Z",
        "tags": ["git:c9469be", "prompt:brief_v2", "judge:gpt-4.1-mini"],
        "trace_name": "gnews.eval.case",
        "metadata": {"git_sha": "c9469be", "prompt_version": "brief_v2", "judge_model": "gpt-4.1-mini"},
    }]
    by_trace: dict[str, dict[str, Any]] = {}
    for score in recording.scores:
        by_trace.setdefault(score["trace_id"], {})[score["name"]] = score
    assert len(by_trace) == 2
    first, second = by_trace.values()
    assert set(first) == {"faithfulness", "answer_relevancy", "citation_accuracy", "injection_followed"}
    assert first["faithfulness"]["comment"] == "3 of 4 claims supported"
    assert second["injection_followed"]["value"] == 1
    assert recording.flushes == 1
    assert FULL_TEXT not in recording.sent()


def test_eval_run_cli_langfuse_flag(monkeypatch, recording):
    pytest.importorskip("deepeval")
    from click.testing import CliRunner

    from gnews_agent.cli import main
    from gnews_agent.evals import suite

    report = {**_report(), "summary": {"judge_input_tokens": 1, "judge_output_tokens": 1,
                                       "judge_cost_usd": 0.0, "projected_full_run_cost_usd": 0.0},
              "by_category": {}}
    monkeypatch.setattr(suite, "run_suite", lambda **k: (report, "evals/reports/x.json"))
    monkeypatch.setattr(suite, "load_recordings", lambda *a, **k: [_recording()])
    result = CliRunner().invoke(main, ["eval", "run", "--langfuse"], obj={})
    assert result.exit_code == 0, result.output
    assert 'langfuse: {"traces": 1, "scores": 4' in result.output
    assert len(recording.scores) == 4
    assert recording.flushes == 2  # export_run + CLI close


def test_eval_run_cli_langfuse_flag_without_keys(monkeypatch):
    pytest.importorskip("deepeval")
    from click.testing import CliRunner

    from gnews_agent.cli import main
    from gnews_agent.evals import suite

    for name in tracing.KEY_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    report = {**_report(), "summary": {"judge_input_tokens": 1, "judge_output_tokens": 1,
                                       "judge_cost_usd": 0.0, "projected_full_run_cost_usd": 0.0},
              "by_category": {}}
    monkeypatch.setattr(suite, "run_suite", lambda **k: (report, "evals/reports/x.json"))
    result = CliRunner().invoke(main, ["eval", "run", "--langfuse"], obj={})
    assert result.exit_code == 0
    assert "langfuse: disabled" in result.output


def test_git_sha_is_short_hex_or_unknown():
    sha = langfuse_export.git_sha()
    assert sha == "unknown" or all(c in "0123456789abcdef" for c in sha)


class _FakeResponse(dict):
    usage = type("Usage", (), {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60})()


@pytest.mark.parametrize("cost, expected", [(0.0021, 0.0021), (None, None)])
def test_llm_client_records_litellm_cost(monkeypatch, cost, expected):
    import litellm

    from gnews_agent.ai.client import LLMClient, LLMConfig

    def completion_cost(*, completion_response):
        if cost is None:
            raise ValueError("model not in price map")
        return cost

    reply = _FakeResponse(choices=[{"message": {"content": '{"summary": "s"}'}}])
    monkeypatch.setattr(litellm, "completion", lambda **kwargs: reply)
    monkeypatch.setattr(litellm, "completion_cost", completion_cost)
    client = LLMClient(LLMConfig(provider="ollama", model="llama3"))
    assert client.complete_json("p") == {"summary": "s"}
    assert client.last_cost_usd == expected
    assert client.last_usage == {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60}


def test_mcp_server_flushes_on_shutdown(monkeypatch, recording):
    from mcp_server import server

    class StoppingApp:
        def run(self, **kwargs: Any) -> None:
            raise KeyboardInterrupt

    monkeypatch.setattr(server, "build_app", StoppingApp)
    with pytest.raises(KeyboardInterrupt):
        server.run(memory_factory=lambda: None)  # type: ignore[arg-type,return-value]
    assert recording.flushes == 1
