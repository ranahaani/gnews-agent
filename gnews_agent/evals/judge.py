"""LLM-judge factory for the DeepEval suite (``gnews-agent[evals]`` only).

``EVAL_JUDGE_PROVIDER`` picks the judge family and ``EVAL_JUDGE_MODEL`` the
model:

* ``openai``: the model name string, which DeepEval turns into its native
  ``OpenAIModel`` (cost and tokens tracked by DeepEval).
* ``gemini``: DeepEval's native ``GeminiModel`` (needs ``google-genai``).
* ``anthropic``: :class:`AnthropicJudge`, a ``DeepEvalBaseLLM`` that honours
  the ``schema`` argument through instructor, as FaithfulnessMetric requires.

A judge from the same provider as the brief generator is refused unless the
caller opts in: judges score their own family's output higher.
"""
from __future__ import annotations

import importlib.util
import os
from dataclasses import dataclass
from typing import Any

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "1")

from deepeval.models import DeepEvalBaseLLM  # noqa: E402
from deepeval.models.llms.constants import ANTHROPIC_MODELS_DATA  # noqa: E402
from pydantic import BaseModel  # noqa: E402

PROVIDER_ENV = "EVAL_JUDGE_PROVIDER"
MODEL_ENV = "EVAL_JUDGE_MODEL"
KEY_ENVS: dict[str, tuple[str, ...]] = {
    "openai": ("OPENAI_API_KEY",),
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "anthropic": ("ANTHROPIC_API_KEY",),
}
JUDGE_MAX_TOKENS = 4096


class JudgeConfigError(RuntimeError):
    """The judge cannot be built: bad provider, missing model, key or dependency."""


class SameFamilyJudgeError(JudgeConfigError):
    """The judge and the brief generator come from the same provider."""


@dataclass(frozen=True)
class JudgeConfig:
    provider: str
    model: str


def judge_config_from_env(env: dict[str, str] | None = None) -> JudgeConfig:
    env = dict(os.environ) if env is None else env
    provider = (env.get(PROVIDER_ENV) or "").strip().lower()
    model = (env.get(MODEL_ENV) or "").strip()
    if provider not in KEY_ENVS:
        raise JudgeConfigError(
            f"{PROVIDER_ENV} must be one of {sorted(KEY_ENVS)}, got {provider or '(unset)'!r}"
        )
    if not model:
        raise JudgeConfigError(f"{MODEL_ENV} is not set (e.g. the judge model name)")
    return JudgeConfig(provider=provider, model=model)


def judge_api_key(provider: str, env: dict[str, str] | None = None) -> str:
    env = dict(os.environ) if env is None else env
    names = KEY_ENVS[provider]
    for name in names:
        if env.get(name):
            return env[name]
    raise JudgeConfigError(
        f"judge provider {provider!r} needs {' or '.join(names)} in the environment or .env"
    )


def check_judge_family(
    judge_provider: str, generator_provider: str | None, *, allow_same_family: bool
) -> None:
    if allow_same_family or not generator_provider:
        return
    if judge_provider == generator_provider.strip().lower():
        raise SameFamilyJudgeError(
            f"judge provider {judge_provider!r} equals the brief generator provider; judges "
            "favour their own family. Pick another EVAL_JUDGE_PROVIDER or pass --allow-same-family."
        )


def make_judge(config: JudgeConfig, env: dict[str, str] | None = None) -> str | DeepEvalBaseLLM:
    """Return what DeepEval metrics accept as ``model=`` for ``config``."""
    api_key = judge_api_key(config.provider, env)
    if config.provider == "openai":
        return config.model
    if config.provider == "gemini":
        if importlib.util.find_spec("google.genai") is None:
            raise JudgeConfigError("gemini judge needs google-genai: pip install google-genai")
        from deepeval.models import GeminiModel

        return GeminiModel(model=config.model, api_key=api_key, temperature=0)
    return AnthropicJudge(config.model, api_key=api_key)


class AnthropicJudge(DeepEvalBaseLLM):
    """Claude judge; ``generate(prompt, schema=...)`` returns a ``schema`` instance.

    Token usage accumulates on ``input_tokens`` / ``output_tokens`` because
    DeepEval does not track usage for custom models. ``cost_usd`` prices it
    with DeepEval's Anthropic price table and is ``None`` for unknown models.
    """

    def __init__(self, model: str, *, api_key: str, client: Any = None, async_client: Any = None):
        self._api_key = api_key
        self._client = client
        self._async_client = async_client
        self.input_tokens = 0
        self.output_tokens = 0
        super().__init__(model)

    def load_model(self) -> Any:
        if self._client is None or self._async_client is None:
            import anthropic

            self._client = self._client or anthropic.Anthropic(api_key=self._api_key)
            self._async_client = self._async_client or anthropic.AsyncAnthropic(
                api_key=self._api_key
            )
        return self._client

    def get_model_name(self) -> str:
        return self.name

    def generate(self, prompt: str, schema: type[BaseModel] | None = None) -> Any:
        import instructor

        messages = [{"role": "user", "content": prompt}]
        if schema is None:
            response = self._client.messages.create(**self._request(messages))
            self._add_usage(response)
            return _message_text(response)
        client = instructor.from_anthropic(self._client)
        result, raw = client.create_with_completion(
            response_model=schema, **self._request(messages)
        )
        self._add_usage(raw)
        return result

    async def a_generate(self, prompt: str, schema: type[BaseModel] | None = None) -> Any:
        import instructor

        messages = [{"role": "user", "content": prompt}]
        if schema is None:
            response = await self._async_client.messages.create(**self._request(messages))
            self._add_usage(response)
            return _message_text(response)
        client = instructor.from_anthropic(self._async_client)
        result, raw = await client.create_with_completion(
            response_model=schema, **self._request(messages)
        )
        self._add_usage(raw)
        return result

    def cost_usd(self, input_tokens: int, output_tokens: int) -> float | None:
        data = ANTHROPIC_MODELS_DATA.get(self.name)
        if not data.input_price or not data.output_price:
            return None
        return input_tokens * data.input_price + output_tokens * data.output_price

    def _request(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        return {
            "model": self.name,
            "max_tokens": JUDGE_MAX_TOKENS,
            "temperature": 0,
            "messages": messages,
        }

    def _add_usage(self, response: Any) -> None:
        usage = getattr(response, "usage", None)
        self.input_tokens += int(getattr(usage, "input_tokens", 0) or 0)
        self.output_tokens += int(getattr(usage, "output_tokens", 0) or 0)


def _message_text(response: Any) -> str:
    return "".join(
        getattr(block, "text", "") for block in getattr(response, "content", []) or []
    )
