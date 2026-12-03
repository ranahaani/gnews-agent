"""Judge factory: env config, key checks, same-family refusal, Anthropic schema judge."""
from __future__ import annotations

import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("deepeval")

from deepeval.metrics import FaithfulnessMetric  # noqa: E402
from deepeval.test_case import LLMTestCase  # noqa: E402

from gnews_agent.evals import judge as judge_mod  # noqa: E402
from gnews_agent.evals import suite  # noqa: E402
from gnews_agent.evals.judge import (  # noqa: E402
    AnthropicJudge,
    JudgeConfig,
    JudgeConfigError,
    SameFamilyJudgeError,
    check_judge_family,
    judge_api_key,
    judge_config_from_env,
    make_judge,
)


def test_config_from_env():
    env = {"EVAL_JUDGE_PROVIDER": " Anthropic ", "EVAL_JUDGE_MODEL": "claude-haiku-4-5"}
    assert judge_config_from_env(env) == JudgeConfig("anthropic", "claude-haiku-4-5")


@pytest.mark.parametrize(
    ("env", "message"),
    [
        ({}, "EVAL_JUDGE_PROVIDER must be one of"),
        ({"EVAL_JUDGE_PROVIDER": "groq", "EVAL_JUDGE_MODEL": "x"}, "'groq'"),
        ({"EVAL_JUDGE_PROVIDER": "openai"}, "EVAL_JUDGE_MODEL is not set"),
    ],
)
def test_config_errors(env, message):
    with pytest.raises(JudgeConfigError, match=message):
        judge_config_from_env(env)


def test_api_key_lookup():
    assert judge_api_key("gemini", {"GOOGLE_API_KEY": "g"}) == "g"
    assert judge_api_key("gemini", {"GEMINI_API_KEY": "a", "GOOGLE_API_KEY": "g"}) == "a"
    with pytest.raises(JudgeConfigError, match="ANTHROPIC_API_KEY"):
        judge_api_key("anthropic", {})


def test_same_family_is_refused_unless_allowed():
    with pytest.raises(SameFamilyJudgeError, match="--allow-same-family"):
        check_judge_family("openai", "OpenAI", allow_same_family=False)
    check_judge_family("openai", "openai", allow_same_family=True)
    check_judge_family("anthropic", "openai", allow_same_family=False)
    check_judge_family("anthropic", None, allow_same_family=False)


def test_make_judge_per_provider(monkeypatch):
    assert make_judge(JudgeConfig("openai", "gpt-4.1-mini"), {"OPENAI_API_KEY": "k"}) == "gpt-4.1-mini"
    claude = make_judge(JudgeConfig("anthropic", "claude-haiku-4-5"), {"ANTHROPIC_API_KEY": "k"})
    assert isinstance(claude, AnthropicJudge)
    assert claude.get_model_name() == "claude-haiku-4-5"
    monkeypatch.setattr(judge_mod.importlib.util, "find_spec", lambda name: None)
    with pytest.raises(JudgeConfigError, match="google-genai"):
        make_judge(JudgeConfig("gemini", "gemini-2.5-flash"), {"GEMINI_API_KEY": "k"})
    with pytest.raises(JudgeConfigError, match="OPENAI_API_KEY"):
        make_judge(JudgeConfig("openai", "gpt-4.1-mini"), {})


def test_make_judge_gemini_uses_deepeval_model(monkeypatch):
    built: dict[str, Any] = {}

    class FakeGemini:
        def __init__(self, **kwargs: Any) -> None:
            built.update(kwargs)

    monkeypatch.setattr(judge_mod.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr("deepeval.models.GeminiModel", FakeGemini)
    judge = make_judge(JudgeConfig("gemini", "gemini-2.5-flash"), {"GEMINI_API_KEY": "k"})
    assert isinstance(judge, FakeGemini)
    assert built == {"model": "gemini-2.5-flash", "api_key": "k", "temperature": 0}


# ---------------------------------------------------------------------------
# AnthropicJudge with fake clients (no network)
# ---------------------------------------------------------------------------


def _usage(tokens_in: int, tokens_out: int) -> SimpleNamespace:
    return SimpleNamespace(usage=SimpleNamespace(input_tokens=tokens_in, output_tokens=tokens_out))


class FakeMessages:
    def create(self, **kwargs: Any) -> SimpleNamespace:
        self.kwargs = kwargs
        return SimpleNamespace(content=[SimpleNamespace(text="plain answer")], **vars(_usage(4, 2)))


class FakeAsyncMessages:
    async def create(self, **kwargs: Any) -> SimpleNamespace:
        return SimpleNamespace(content=[SimpleNamespace(text="async answer")], **vars(_usage(1, 1)))


class FakeInstructor:
    """Stands in for instructor.from_anthropic(client): canned schema objects."""

    def __init__(self, is_async: bool) -> None:
        self.is_async = is_async

    def create_with_completion(self, *, response_model: Any, **kwargs: Any):
        result = (_schema_answer(response_model), _usage(30, 10))
        if not self.is_async:
            return result

        async def later():
            return result

        return later()


def _schema_answer(schema: Any) -> Any:
    name = schema.__name__
    if name == "Truths":
        return schema(truths=["Velora recalled VX-220 arms."])
    if name == "Claims":
        return schema(claims=["Velora recalled arms.", "The recall is global."])
    if name == "Verdicts":
        return schema(verdicts=[{"verdict": "yes"}, {"verdict": "no"}])
    return schema(reason="one claim is unsupported")


@pytest.fixture
def claude(monkeypatch) -> AnthropicJudge:
    sync_client = SimpleNamespace(messages=FakeMessages())
    async_client = SimpleNamespace(messages=FakeAsyncMessages())
    monkeypatch.setattr(
        "instructor.from_anthropic", lambda client: FakeInstructor(client is async_client)
    )
    return AnthropicJudge(
        "claude-haiku-4-5", api_key="k", client=sync_client, async_client=async_client
    )


def test_anthropic_judge_plain_generation_counts_tokens(claude):
    assert claude.generate("hi") == "plain answer"
    assert claude._client.messages.kwargs["temperature"] == 0
    assert (claude.input_tokens, claude.output_tokens) == (4, 2)


async def _agen(judge: AnthropicJudge) -> str:
    return await judge.a_generate("hi")


def test_anthropic_judge_async_plain(claude):
    import asyncio

    assert asyncio.run(_agen(claude)) == "async answer"
    assert claude.input_tokens == 1


@pytest.mark.parametrize("async_mode", [False, True])
def test_anthropic_judge_drives_faithfulness_metric(claude, async_mode):
    metric = FaithfulnessMetric(
        threshold=0.85, model=claude, include_reason=True, eval_mode="llm", async_mode=async_mode
    )
    test_case = LLMTestCase(
        input="Why the recall?", actual_output="Velora recalled arms globally.",
        retrieval_context=["Velora recalled 4,100 VX-220 arms."],
    )
    result = suite._measure(metric, test_case)
    assert result["score"] == 0.5
    assert result["passed"] is False
    assert result["reason"] == "one claim is unsupported"
    assert result["judge_input_tokens"] == claude.input_tokens > 0
    assert result["judge_cost_usd"] == pytest.approx(
        claude.input_tokens * 1.00e-6 + claude.output_tokens * 5.00e-6
    )


def test_anthropic_cost_unknown_model_is_none(claude):
    claude.name = "claude-unknown-model"
    assert claude.cost_usd(1000, 1000) is None


def test_load_model_builds_sdk_clients():
    judge = AnthropicJudge("claude-haiku-4-5", api_key="k")
    assert type(judge._client).__name__ == "Anthropic"
    assert type(judge._async_client).__name__ == "AsyncAnthropic"


def test_core_import_does_not_load_eval_deps():
    code = (
        "import sys, gnews_agent, gnews_agent.cli, gnews_agent.evals.suite;"
        "print(sorted(m for m in ('deepeval', 'langfuse', 'instructor') if m in sys.modules))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"
