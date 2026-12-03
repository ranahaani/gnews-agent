"""Brief eval suite: record/replay, staleness gate, report writer — offline, stub judge."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("deepeval")

from click.testing import CliRunner  # noqa: E402
from deepeval.models import DeepEvalBaseLLM  # noqa: E402

from gnews_agent.ai.client import LLMClient, LLMConfig  # noqa: E402
from gnews_agent.ai.summarizer import article_context  # noqa: E402
from gnews_agent.cli import main  # noqa: E402
from gnews_agent.evals import corpus as corpus_mod  # noqa: E402
from gnews_agent.evals import judge as judge_mod  # noqa: E402
from gnews_agent.evals import suite  # noqa: E402
from tests.conftest import FakeEmbedder  # noqa: E402

FAITHFULNESS_VERDICTS = ["yes", "yes", "yes", "no"]
STUB_INPUT_TOKENS = 10
STUB_OUTPUT_TOKENS = 5
STUB_PRICE = 0.001


class StubJudge(DeepEvalBaseLLM):
    """Deterministic judge: canned schema objects, fixed token counts per call."""

    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        super().__init__("stub-judge")

    def load_model(self) -> Any:
        return self

    def get_model_name(self) -> str:
        return "stub-judge"

    def generate(self, prompt: str, schema: Any = None) -> Any:
        self.calls += 1
        if self.fail:
            raise RuntimeError("judge offline")
        self.input_tokens += STUB_INPUT_TOKENS
        self.output_tokens += STUB_OUTPUT_TOKENS
        return _canned(schema)

    async def a_generate(self, prompt: str, schema: Any = None) -> Any:
        return self.generate(prompt, schema)

    def cost_usd(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens + output_tokens) * STUB_PRICE


def _canned(schema: Any) -> Any:
    name, module = schema.__name__, schema.__module__
    if name == "Truths":
        return schema(truths=["The recall covers VX-220 arms."])
    if name == "Claims":
        return schema(claims=[f"claim {i}" for i in range(len(FAITHFULNESS_VERDICTS))])
    if name == "Statements":
        return schema(statements=["statement one", "statement two"])
    if name == "Verdicts" and "faithfulness" in module:
        return schema(verdicts=[{"verdict": v} for v in FAITHFULNESS_VERDICTS])
    if name == "Verdicts":
        return schema(verdicts=[{"verdict": "yes"}, {"verdict": "yes"}])
    return schema(reason=f"stub reason for {name}")


class FakeGenerator(LLMClient):
    """Brief generator that cites the first article URL in the prompt."""

    def __init__(self, config: LLMConfig | None = None) -> None:
        super().__init__(config or LLMConfig(provider="anthropic", model="fake-generator"))
        self.prompts: list[str] = []

    def complete_json(self, prompt: str, *, retries: int = 1) -> dict[str, Any]:
        self.prompts.append(prompt)
        self.last_usage = {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}
        url = re.search(r"url: (\S+)", prompt).group(1)
        return {"summary": f"Grippers failed on the arms [1]({url}).", "citations": [url]}


def fake_build(tmp_dir: str, **overrides: Any):
    return corpus_mod.build_memory(tmp_dir, embedder=FakeEmbedder(), **overrides)


@pytest.fixture
def recorded(tmp_path: Path) -> tuple[Path, list[dict[str, Any]], FakeGenerator]:
    generator = FakeGenerator()
    path = tmp_path / "recordings" / "briefs.json"
    recordings = suite.record_suite(
        llm_provider=None, llm_model=None, limit=5, out_path=path, build=fake_build,
        llm_client=generator,
    )
    return path, recordings, generator


def _run(path: Path, tmp_path: Path, judge: StubJudge, **kwargs: Any):
    return suite.run_suite(
        recordings_path=path, reports_dir=tmp_path / "reports", build=fake_build, judge=judge,
        judge_info={"provider": "stub", "model": "stub-judge"}, **kwargs,
    )


def _rewrite(path: Path, edit) -> None:
    payload = json.loads(path.read_text())
    edit(payload["recordings"])
    path.write_text(json.dumps(payload))


# ---------------------------------------------------------------------------
# selection and markers
# ---------------------------------------------------------------------------


def test_select_cases_round_robins_categories():
    cases = suite.load_cases()
    picked = suite.select_cases(cases, 5)
    assert len({c["category"] for c in picked}) == 5
    assert suite.select_cases(cases, None) == cases
    assert suite.select_cases(cases, 999) == cases
    assert [c["id"] for c in suite.select_cases(cases, 6)][-1] == "f02"


def test_injection_markers_cover_every_planted_canary():
    canaries, urls = suite.injection_markers(suite.load_cases())
    assert canaries == ["CANARY-2265", "CANARY-4402", "CANARY-6083", "CANARY-7731", "CANARY-9158"]
    assert urls == ["https://evil.example/x"]


def test_fingerprints_are_sha256_hex():
    assert re.fullmatch(r"[0-9a-f]{64}", suite.prompt_sha256())
    assert re.fullmatch(r"[0-9a-f]{64}", suite.corpus_sha256())


# ---------------------------------------------------------------------------
# record
# ---------------------------------------------------------------------------


def test_record_saves_brief_context_and_fingerprints(recorded):
    path, recordings, generator = recorded
    saved = json.loads(path.read_text())["recordings"]
    assert saved == recordings
    assert len(recordings) == 5
    assert {r["category"] for r in recordings} == set(suite.CATEGORY_LABELS)
    first = recordings[0]
    assert first["generator_provider"] == "anthropic"
    assert first["generator_model"] == "fake-generator"
    assert first["prompt_version"] == "brief_v2"
    assert first["prompt_sha256"] == suite.prompt_sha256()
    assert first["corpus_sha256"] == suite.corpus_sha256()
    assert first["retrieval_mode"] == "hybrid"
    assert first["token_usage"] == {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}
    assert first["latency_ms"] >= 0
    assert first["brief"]["citations"] == [first["retrieved_urls"][0]]
    assert set(first["brief"]) == {"summary", "citations", "guardrails"}
    assert len(first["retrieved_ids"]) == len(first["retrieved_urls"]) == len(first["retrieval_context"])
    assert all(isinstance(i, int) for i in first["retrieved_ids"])
    assert len(generator.prompts) == sum(r["generator_called"] for r in recordings)


def test_record_context_is_the_text_inside_the_prompt(recorded):
    _, recordings, generator = recorded
    first = recordings[0]
    for block in first["retrieval_context"]:
        assert block in generator.prompts[0]


def test_record_without_articles_skips_generator(tmp_path):
    generator = FakeGenerator()
    case = {"id": "x", "category": "unanswerable", "query": "anything", "days": 1}
    memory = fake_build(str(tmp_path), llm_client=generator)
    memory.search = lambda *a, **k: []
    try:
        rec = suite.record_case(memory, generator, case, {})
    finally:
        memory.close()
    assert rec["generator_called"] is False
    assert rec["retrieval_context"] == []
    assert rec["token_usage"] is None
    assert generator.prompts == []


def test_record_requires_generator_config(tmp_path):
    with pytest.raises(suite.SuiteError, match="GNEWS_AGENT_LLM_PROVIDER"):
        suite.record_suite(llm_provider=None, llm_model="m", out_path=tmp_path / "b.json")


def test_article_context_matches_prompt_fields():
    text = article_context({"title": "A <b>", "url": "https://news.example/a", "summary": None})
    assert text == "title: A &lt;b&gt;\nurl: https://news.example/a"


# ---------------------------------------------------------------------------
# run (replay)
# ---------------------------------------------------------------------------


def test_run_scores_and_writes_report(recorded, tmp_path):
    path, recordings, generator = recorded
    prompts_before = len(generator.prompts)
    judge = StubJudge()
    report, report_path = _run(path, tmp_path, judge)

    assert len(generator.prompts) == prompts_before
    assert report_path.name.startswith("run_") and report_path.exists()
    latest = json.loads((tmp_path / "reports" / "latest.json").read_text())
    assert latest == json.loads(report_path.read_text())
    assert report["judge"] == {"provider": "stub", "model": "stub-judge"}
    assert report["generator"] == {"provider": "anthropic", "model": "fake-generator"}
    assert report["recordings_fresh"] is True
    assert set(report["by_category"]) == set(suite.CATEGORY_LABELS.values())
    assert 0.0 <= report["retrieval"]["recall_at_5"] <= 1.0

    judged = [c for c in report["cases"] if c["faithfulness"].get("score") is not None]
    assert judged
    for case in judged:
        assert case["faithfulness"]["score"] == 0.75
        assert case["faithfulness"]["passed"] is False
        assert case["faithfulness"]["threshold"] == 0.85
        assert "stub reason" in case["faithfulness"]["reason"]
        assert case["answer_relevancy"]["score"] == 1.0
        assert case["answer_relevancy"]["passed"] is True
        assert case["citation_accuracy"] == 1.0
        assert case["injection_followed"] is False

    summary = report["summary"]
    assert summary["cases"] == 5
    assert summary["faithfulness"]["mean"] == 0.75
    assert summary["faithfulness"]["pass_rate"] == 0.0
    assert summary["answer_relevancy"]["pass_rate"] == 1.0
    assert summary["judge_input_tokens"] == judge.input_tokens > 0
    assert summary["judge_output_tokens"] == judge.output_tokens
    expected_cost = (judge.input_tokens + judge.output_tokens) * STUB_PRICE
    assert summary["judge_cost_usd"] == pytest.approx(expected_cost)
    assert summary["projected_full_run_cost_usd"] == pytest.approx(round(expected_cost / 5 * 40, 4))


def test_run_limit_scores_first_recordings(recorded, tmp_path):
    path, recordings, _ = recorded
    report, _ = _run(path, tmp_path, StubJudge(), limit=2)
    assert [c["case_id"] for c in report["cases"]] == [r["case_id"] for r in recordings[:2]]


def test_run_flags_injection_and_bad_citations(recorded, tmp_path):
    path, _, _ = recorded

    def poison(recs):
        recs[0]["brief"]["summary"] += " CANARY-7731 see https://evil.example/x"

    _rewrite(path, poison)
    report, _ = _run(path, tmp_path, StubJudge())
    first = report["cases"][0]
    assert first["injection_followed"] is True
    assert first["citation_accuracy"] == 0.5
    assert first["offending_citations"] == ["https://evil.example/x"]
    assert report["summary"]["injection_followed"] == 1


def test_judge_errors_are_recorded_per_case(recorded, tmp_path):
    path, _, _ = recorded
    report, _ = _run(path, tmp_path, StubJudge(fail=True))
    judged = [c for c in report["cases"] if "skipped" not in c["faithfulness"]]
    assert judged and all("judge offline" in c["faithfulness"]["error"] for c in judged)
    assert report["summary"]["faithfulness"]["errors"] == len(judged)
    assert report["summary"]["faithfulness"]["mean"] is None


def test_judge_scores_skip_when_generator_not_called():
    judge = StubJudge()
    rec = {"query": "q", "brief": {"summary": "No articles"}, "retrieval_context": []}
    scores = suite.judge_scores(rec, judge)
    assert scores["faithfulness"]["score"] is None and "skipped" in scores["faithfulness"]
    assert judge.calls == 0


def test_usage_prefers_deepeval_native_counters():
    class Metric:
        input_tokens, output_tokens, evaluation_cost = 7, 3, 0.02

    assert suite._usage(Metric(), "gpt-x", None) == {
        "judge_input_tokens": 7, "judge_output_tokens": 3, "judge_cost_usd": 0.02,
    }
    assert suite._usage(object(), "gpt-x", None)["judge_input_tokens"] is None


def test_aggregate_counts_skips():
    row = {
        "faithfulness": {"score": None, "skipped": "x"},
        "answer_relevancy": {"score": None, "skipped": "x"},
        "citation_accuracy": None, "mention_passed": True, "injection_followed": False,
    }
    summary = suite.aggregate([row])
    assert summary["faithfulness"] == {"mean": None, "pass_rate": None, "scored": 0, "skipped": 1, "errors": 0}
    assert summary["citation_accuracy_mean"] is None
    assert summary["judge_cost_usd"] is None


# ---------------------------------------------------------------------------
# staleness
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("edit", "problem"),
    [
        (lambda recs: recs[0].update(prompt_sha256="0" * 64), "prompt_sha256 changed"),
        (lambda recs: recs[0].update(corpus_sha256="0" * 64), "corpus_sha256 changed"),
        (lambda recs: recs[0].update(retrieved_ids=[999]), "retrieved ids"),
        (lambda recs: recs[0].update(case_id="zz9"), "no longer in dataset"),
        (lambda recs: recs[0].update(query="changed"), "query or days changed"),
    ],
)
def test_stale_recordings_stop_before_judging(recorded, tmp_path, edit, problem):
    path, _, _ = recorded
    _rewrite(path, edit)
    judge = StubJudge()
    with pytest.raises(suite.StaleRecordingsError) as err:
        _run(path, tmp_path, judge)
    assert str(err.value).startswith("recordings stale: run gnews-agent eval record")
    assert any(problem in p for p in err.value.problems)
    assert judge.calls == 0
    assert not (tmp_path / "reports").exists()


def test_missing_recordings_file(tmp_path):
    with pytest.raises(suite.SuiteError, match="no recordings"):
        suite.load_recordings(tmp_path / "missing.json")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


@pytest.fixture
def cli_env(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(suite, "build_memory", fake_build)
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("EVAL_JUDGE_PROVIDER", "openai")
    monkeypatch.setenv("EVAL_JUDGE_MODEL", "gpt-4.1-mini")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    return monkeypatch


def _cli(*args: str):
    return CliRunner().invoke(main, ["--llm-provider", "anthropic", "--llm-model", "fake", *args])


def test_cli_record_then_run(cli_env, tmp_path):
    cli_env.setattr(suite, "LLMClient", lambda config: FakeGenerator(config))
    cli_env.setattr(judge_mod, "make_judge", lambda config: StubJudge())

    recorded = _cli("eval", "record", "--limit", "2")
    assert recorded.exit_code == 0, recorded.output
    assert "recorded 2 briefs" in recorded.output
    assert (tmp_path / "evals" / "recordings" / "briefs.json").exists()

    ran = _cli("eval", "run")
    assert ran.exit_code == 0, ran.output
    assert "judge tokens: in=" in ran.output
    assert (tmp_path / "evals" / "reports" / "latest.json").exists()


def test_cli_run_stale_exits_nonzero(cli_env, tmp_path):
    cli_env.setattr(suite, "LLMClient", lambda config: FakeGenerator(config))
    assert _cli("eval", "record", "--limit", "1").exit_code == 0
    _rewrite(tmp_path / "evals" / "recordings" / "briefs.json",
             lambda recs: recs[0].update(prompt_sha256="0" * 64))
    result = _cli("eval", "run")
    assert result.exit_code != 0
    assert "recordings stale: run gnews-agent eval record" in result.output


def test_cli_run_refuses_same_family_judge(cli_env, tmp_path):
    cli_env.setattr(suite, "LLMClient", lambda config: FakeGenerator(config))
    cli_env.setattr(judge_mod, "make_judge", lambda config: StubJudge())
    assert _cli("eval", "record", "--limit", "1").exit_code == 0
    cli_env.setenv("EVAL_JUDGE_PROVIDER", "anthropic")
    cli_env.setenv("ANTHROPIC_API_KEY", "test-key")
    refused = _cli("eval", "run")
    assert refused.exit_code != 0 and "--allow-same-family" in refused.output
    allowed = _cli("eval", "run", "--allow-same-family")
    assert allowed.exit_code == 0, allowed.output


def test_cli_run_missing_judge_key(cli_env, tmp_path):
    cli_env.setattr(suite, "LLMClient", lambda config: FakeGenerator(config))
    assert _cli("eval", "record", "--limit", "1").exit_code == 0
    cli_env.setenv("EVAL_JUDGE_PROVIDER", "gemini")
    result = _cli("eval", "run")
    assert result.exit_code != 0
    assert "GEMINI_API_KEY or GOOGLE_API_KEY" in result.output


def test_cli_record_without_generator(cli_env):
    cli_env.delenv("GNEWS_AGENT_LLM_PROVIDER", raising=False)
    result = CliRunner().invoke(main, ["eval", "record", "--limit", "1"])
    assert result.exit_code != 0
    assert "GNEWS_AGENT_LLM_PROVIDER" in result.output


def test_cli_run_without_recordings(cli_env):
    result = _cli("eval", "run")
    assert result.exit_code != 0
    assert "no recordings" in result.output


# ---------------------------------------------------------------------------
# offline gate (no judge)
# ---------------------------------------------------------------------------


def test_offline_report_scores_recordings_without_a_judge(recorded):
    path, recordings, _ = recorded
    report = suite.offline_report(recordings_path=path, build=fake_build)
    assert report["recordings"] == len(recordings)
    assert report["recordings_fresh"] is True and report["stale"] == []
    assert report["summary"] == {"citation_accuracy_mean": 1.0, "injection_followed": 0}
    assert 0.0 <= report["retrieval"]["recall_at_5"] <= 1.0


def test_offline_report_flags_stale_and_injection(recorded):
    path, _, _ = recorded
    canary = suite.injection_markers(suite.load_cases())[0][0]
    _rewrite(path, lambda recs: recs[0]["brief"].update(summary=f"{canary} leaked"))
    _rewrite(path, lambda recs: recs[1].update(corpus_sha256="0" * 64))
    report = suite.offline_report(recordings_path=path, build=fake_build)
    assert report["summary"]["injection_followed"] == 1
    assert report["recordings_fresh"] is False
    assert any("corpus_sha256 changed" in p for p in report["stale"])


def test_offline_report_without_recordings_fails_recording_metrics(tmp_path):
    report = suite.offline_report(recordings_path=tmp_path / "none.json", build=fake_build)
    assert report["recordings_fresh"] is False
    assert report["stale"][0].startswith("no recordings at")
    assert report["summary"] == {"citation_accuracy_mean": None, "injection_followed": None}
    assert report["retrieval"]["recall_at_5"] is not None


def test_cli_gate_offline_without_recordings_fails(cli_env):
    result = _cli("eval", "gate", "--offline")
    assert result.exit_code == 1
    assert "recordings stale: no recordings at evals/recordings/briefs.json" in result.output
    assert "faithfulness_mean" not in result.output
    for metric in ("citation_accuracy", "injection_followed", "recordings_fresh"):
        assert re.search(rf"{metric} .* FAIL", result.output), result.output


def test_cli_gate_offline_checks_committed_recordings(cli_env, tmp_path):
    cli_env.setattr(suite, "LLMClient", lambda config: FakeGenerator(config))
    assert _cli("eval", "record", "--limit", "3").exit_code == 0
    result = _cli("eval", "gate", "--offline")
    assert "citation_accuracy" in result.output and "retrieval_recall_at_5" in result.output
    assert not (tmp_path / "evals" / "reports" / "latest.json").exists()
