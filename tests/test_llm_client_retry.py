"""LLM client retry-delay helper — parses provider rate-limit hints."""
from __future__ import annotations

from gnews_agent.ai.client import _retry_delay


def test_groq_rate_limit_message_extracts_wait_plus_pad():
    err = Exception(
        "litellm.RateLimitError: GroqException - "
        '{"error":{"message":"Rate limit reached. Please try again in 45.8s",'
        '"type":"tokens","code":"rate_limit_exceeded"}}'
    )
    delay = _retry_delay(err)
    # 45.8 + 2.0 padding
    assert delay == 47.8


def test_rate_limit_without_explicit_seconds_uses_conservative_default():
    err = Exception("Rate limit exceeded for tokens per minute")
    assert _retry_delay(err) == 30.0


def test_non_rate_limit_returns_short_delay():
    err = Exception("malformed JSON response")
    assert _retry_delay(err) == 1.0


def test_complete_json_sums_token_usage_across_retries(monkeypatch):
    from types import SimpleNamespace

    import litellm

    from gnews_agent.ai.client import LLMClient, LLMConfig

    class Response(dict):
        usage = SimpleNamespace(prompt_tokens=10, completion_tokens=4, total_tokens=14)

    bodies = iter(["not json", '{"summary": "ok"}'])

    def fake_completion(**kwargs):
        return Response(choices=[{"message": {"content": next(bodies)}}])

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(litellm, "completion", fake_completion)
    monkeypatch.setattr("gnews_agent.ai.client.time.sleep", lambda s: None)
    client = LLMClient(LLMConfig(provider="openai", model="m"))
    assert client.complete_json("prompt") == {"summary": "ok"}
    assert client.last_usage == {"prompt_tokens": 20, "completion_tokens": 8, "total_tokens": 28}
