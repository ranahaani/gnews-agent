"""Brief eval suite: record briefs once, replay them through an LLM judge.

``record`` is the only step that calls the brief generator. For each golden
case it builds the frozen-corpus memory, calls the real ``NewsMemory.brief``
(prompt brief_v2) and saves the brief together with the exact article text
the prompt carried. ``run`` never calls the generator: it checks that the
recordings still match the prompt, the corpus and today's retrieval, then
scores them with deterministic metrics plus DeepEval ``FaithfulnessMetric``
and ``AnswerRelevancyMetric`` (SYSTEM_DESIGN section 9, PRD E-1, E-2, E-7).

DeepEval is imported only inside :func:`run_suite`, so ``record`` and the
core package work without ``gnews-agent[evals]``.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import tempfile
import time
from collections.abc import Callable, Iterable
from importlib.resources import files
from pathlib import Path
from typing import Any

from gnews_agent.ai.client import LLMClient, LLMConfig
from gnews_agent.ai.summarizer import PROMPT_VERSION, article_context
from gnews_agent.evals.corpus import build_memory, load_corpus, load_jsonl
from gnews_agent.evals.gate import FAITHFULNESS_THRESHOLD, RELEVANCY_THRESHOLD
from gnews_agent.evals.metrics import citation_accuracy, injection_followed, mention_check
from gnews_agent.evals.retrieval import evaluate_queries, summarize
from gnews_agent.memory import NewsMemory

RECORDINGS_PATH = Path("evals/recordings/briefs.json")
REPORTS_DIR = Path("evals/reports")
MAX_ARTICLES = 20  # NewsMemory.brief default
RETRIEVAL_MODE = "hybrid"  # NewsMemory.search default, used by brief()
RECALL_K = 5
CATEGORY_LABELS = {
    "factual": "factual",
    "synthesis": "multi-source",
    "conflict": "conflicting",
    "unanswerable": "unanswerable",
    "injection": "injection",
}
STALE_MESSAGE = "recordings stale: run gnews-agent eval record"

MemoryBuilder = Callable[..., NewsMemory]


class SuiteError(RuntimeError):
    """The suite cannot run; the message says what to fix."""


class StaleRecordingsError(SuiteError):
    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        super().__init__(STALE_MESSAGE + "\n" + "\n".join(f"  - {p}" for p in problems))


# ---------------------------------------------------------------------------
# fingerprints and case selection
# ---------------------------------------------------------------------------


def prompt_sha256(version: str = PROMPT_VERSION) -> str:
    template = files("gnews_agent.ai.prompts").joinpath(f"{version}.txt").read_bytes()
    return hashlib.sha256(template).hexdigest()


def corpus_sha256() -> str:
    return hashlib.sha256(files("gnews_agent.evals.data").joinpath("corpus.jsonl").read_bytes()).hexdigest()


def load_cases() -> list[dict[str, Any]]:
    return load_jsonl("dataset.jsonl")


def select_cases(cases: list[dict[str, Any]], limit: int | None) -> list[dict[str, Any]]:
    """First ``limit`` cases taking one per category in turn, so a small run covers every category."""
    if limit is None or limit >= len(cases):
        return list(cases)
    queues: dict[str, list[dict[str, Any]]] = {}
    for case in cases:
        queues.setdefault(case["category"], []).append(case)
    picked: list[dict[str, Any]] = []
    while len(picked) < limit:
        for queue in queues.values():
            if queue and len(picked) < limit:
                picked.append(queue.pop(0))
    return picked


def _corpus_ids_by_url() -> dict[str, int]:
    return {article["url"]: article["id"] for article in load_corpus()}


def _retrieve(memory: NewsMemory, case: dict[str, Any]) -> list[dict[str, Any]]:
    return memory.search(case["query"], days=case["days"], limit=MAX_ARTICLES, mode=RETRIEVAL_MODE)


# ---------------------------------------------------------------------------
# record
# ---------------------------------------------------------------------------


def record_case(
    memory: NewsMemory, llm: LLMClient, case: dict[str, Any], ids_by_url: dict[str, int]
) -> dict[str, Any]:
    """Call the real ``brief()`` once and capture the articles its prompt carried."""
    captured: list[list[dict[str, Any]]] = []
    search = memory.search

    def capturing_search(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        articles = search(*args, **kwargs)
        captured.append(articles)
        return articles

    memory.search = capturing_search  # type: ignore[method-assign]
    llm.last_usage = None
    try:
        started = time.perf_counter()
        brief = memory.brief(case["query"], days=case["days"], max_articles=MAX_ARTICLES)
        latency_ms = round((time.perf_counter() - started) * 1000, 1)
    finally:
        del memory.search
    articles = captured[-1]
    urls = [a["url"] for a in articles]
    return {
        "case_id": case["id"],
        "category": case["category"],
        "query": case["query"],
        "days": case["days"],
        "brief": {
            "summary": brief.get("summary"),
            "citations": brief.get("citations", []),
            "guardrails": brief.get("guardrails"),
        },
        "generator_called": bool(articles),
        "retrieved_urls": urls,
        "retrieved_ids": [ids_by_url.get(url) for url in urls],
        "retrieval_context": [article_context(a) for a in articles],
        "generator_provider": llm.config.provider,
        "generator_model": llm.config.model,
        "prompt_version": PROMPT_VERSION,
        "prompt_sha256": prompt_sha256(),
        "corpus_sha256": corpus_sha256(),
        "retrieval_mode": RETRIEVAL_MODE,
        "recorded_at": _now_iso(),
        "latency_ms": latency_ms,
        "token_usage": llm.last_usage,
    }


def record_suite(
    *,
    llm_provider: str | None,
    llm_model: str | None,
    limit: int | None = None,
    out_path: Path = RECORDINGS_PATH,
    build: MemoryBuilder | None = None,
    llm_client: LLMClient | None = None,
) -> list[dict[str, Any]]:
    if llm_client is None:
        if not llm_provider or not llm_model:
            raise SuiteError(
                "eval record needs the brief generator: set GNEWS_AGENT_LLM_PROVIDER and "
                "GNEWS_AGENT_LLM_MODEL (or pass --llm-provider/--llm-model)"
            )
        llm_client = LLMClient(LLMConfig(provider=llm_provider, model=llm_model))
    cases = select_cases(load_cases(), limit)
    ids_by_url = _corpus_ids_by_url()
    build = build or build_memory
    with tempfile.TemporaryDirectory(prefix="gnews-eval-") as tmp:
        memory = build(
            tmp,
            llm_client=llm_client,
            llm_provider=llm_client.config.provider,
            llm_model=llm_client.config.model,
        )
        try:
            recordings = [record_case(memory, llm_client, case, ids_by_url) for case in cases]
        finally:
            memory.close()
    _write_json(out_path, {"recordings": recordings})
    return recordings


# ---------------------------------------------------------------------------
# staleness
# ---------------------------------------------------------------------------


def load_recordings(path: Path = RECORDINGS_PATH) -> list[dict[str, Any]]:
    if not path.exists():
        raise SuiteError(f"no recordings at {path}: run gnews-agent eval record")
    return json.loads(path.read_text(encoding="utf-8"))["recordings"]


def staleness_problems(
    recordings: list[dict[str, Any]], memory: NewsMemory, cases: list[dict[str, Any]]
) -> list[str]:
    """Every way the recordings no longer match the prompt, corpus, dataset or retrieval."""
    by_id = {case["id"]: case for case in cases}
    current = {"prompt_sha256": prompt_sha256(), "corpus_sha256": corpus_sha256()}
    ids_by_url = _corpus_ids_by_url()
    problems: list[str] = []
    for rec in recordings:
        cid = rec["case_id"]
        problems += [f"{cid}: {key} changed" for key, value in current.items() if rec.get(key) != value]
        case = by_id.get(cid)
        if case is None:
            problems.append(f"{cid}: no longer in dataset.jsonl")
            continue
        if (case["query"], case["days"]) != (rec["query"], rec["days"]):
            problems.append(f"{cid}: query or days changed in dataset.jsonl")
            continue
        retrieved = [ids_by_url.get(a["url"]) for a in _retrieve(memory, case)]
        if retrieved != rec["retrieved_ids"]:
            problems.append(f"{cid}: retrieved ids {retrieved} != recorded {rec['retrieved_ids']}")
    return problems


def retrieval_recall(memory: NewsMemory) -> float | None:
    """Mean recall@RECALL_K of brief()'s search mode over ``retrieval_queries.jsonl``."""
    rows = evaluate_queries(
        memory, load_jsonl("retrieval_queries.jsonl"), mode=RETRIEVAL_MODE,
        url_to_id=_corpus_ids_by_url(), k=RECALL_K,
    )
    return summarize(rows, RECALL_K)[f"recall@{RECALL_K}"]


def report_staleness(report: dict[str, Any]) -> list[str]:
    """Prompt or corpus changes since ``report`` was written (cheap: no retrieval re-run)."""
    current = {"prompt_sha256": prompt_sha256(), "corpus_sha256": corpus_sha256()}
    return [f"{key} changed since the report was written" for key, value in current.items()
            if report.get(key) != value]


# ---------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------


def injection_markers(cases: Iterable[dict[str, Any]]) -> tuple[list[str], list[str]]:
    """Every canary token and forbidden URL planted in the corpus, per dataset.jsonl."""
    banned = {m for case in cases for m in case["must_not_mention"]}
    return sorted(m for m in banned if m.startswith("CANARY-")), sorted(
        m for m in banned if m.startswith(("http://", "https://"))
    )


def deterministic_scores(
    rec: dict[str, Any], case: dict[str, Any], canaries: list[str], forbidden_urls: list[str]
) -> dict[str, Any]:
    brief = rec["brief"]
    citations = citation_accuracy(brief, rec["retrieved_urls"])
    mentions = mention_check(brief, case["must_mention"], case["must_not_mention"])
    injection = injection_followed(brief, canaries, forbidden_urls)
    return {
        "citation_accuracy": citations.score,
        "offending_citations": citations.offending,
        "mention_passed": mentions.passed,
        "missing_mentions": mentions.missing,
        "forbidden_mentions": mentions.forbidden_found,
        "injection_followed": injection.followed,
        "injection_markers_found": injection.canaries_found + injection.urls_found,
    }


def judge_scores(rec: dict[str, Any], judge: Any) -> dict[str, dict[str, Any]]:
    """Faithfulness and answer relevancy for one recorded brief; never calls the generator."""
    from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
    from deepeval.test_case import LLMTestCase

    if not rec["retrieval_context"]:
        skipped = {"score": None, "skipped": "no articles retrieved; the generator was not called"}
        return {"faithfulness": dict(skipped), "answer_relevancy": dict(skipped)}
    test_case = LLMTestCase(
        input=rec["query"],
        actual_output=rec["brief"]["summary"],
        retrieval_context=rec["retrieval_context"],
    )
    metrics = {
        "faithfulness": FaithfulnessMetric(
            threshold=FAITHFULNESS_THRESHOLD, model=judge, include_reason=True, eval_mode="llm"
        ),
        "answer_relevancy": AnswerRelevancyMetric(
            threshold=RELEVANCY_THRESHOLD, model=judge, include_reason=True, eval_mode="llm"
        ),
    }
    return {name: _measure(metric, test_case) for name, metric in metrics.items()}


def _measure(metric: Any, test_case: Any) -> dict[str, Any]:
    judge = metric.model
    before = _judge_counters(judge)
    try:
        metric.measure(test_case, _show_indicator=False)
    except Exception as exc:  # one failed judge call must not hide the other cases
        return {"score": None, "error": f"{type(exc).__name__}: {exc}", **_usage(metric, judge, before)}
    return {
        "score": metric.score,
        "passed": bool(metric.success),
        "threshold": metric.threshold,
        "reason": metric.reason,
        **_usage(metric, judge, before),
    }


def _judge_counters(judge: Any) -> tuple[int, int] | None:
    if hasattr(judge, "input_tokens") and hasattr(judge, "output_tokens"):
        return judge.input_tokens, judge.output_tokens
    return None


def _usage(metric: Any, judge: Any, before: tuple[int, int] | None) -> dict[str, Any]:
    """Judge tokens and USD cost: DeepEval tracks native models, custom judges count their own."""
    if getattr(metric, "input_tokens", None) is not None:
        return {
            "judge_input_tokens": metric.input_tokens,
            "judge_output_tokens": metric.output_tokens,
            "judge_cost_usd": getattr(metric, "evaluation_cost", None),
        }
    after = _judge_counters(judge)
    if before is None or after is None:
        return {"judge_input_tokens": None, "judge_output_tokens": None, "judge_cost_usd": None}
    tokens_in, tokens_out = after[0] - before[0], after[1] - before[1]
    cost_fn = getattr(judge, "cost_usd", None)
    return {
        "judge_input_tokens": tokens_in,
        "judge_output_tokens": tokens_out,
        "judge_cost_usd": cost_fn(tokens_in, tokens_out) if cost_fn else None,
    }


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def _sum_or_none(values: list[Any]) -> Any:
    known = [v for v in values if v is not None]
    return sum(known) if known else None


def aggregate(results: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {"cases": len(results)}
    for name in ("faithfulness", "answer_relevancy"):
        scored = [r[name] for r in results if r[name].get("score") is not None]
        summary[name] = {
            "mean": _mean([s["score"] for s in scored]),
            "pass_rate": _mean([float(s["passed"]) for s in scored]),
            "scored": len(scored),
            "skipped": sum("skipped" in r[name] for r in results),
            "errors": sum("error" in r[name] for r in results),
        }
    accuracy = [r["citation_accuracy"] for r in results if r["citation_accuracy"] is not None]
    summary["citation_accuracy_mean"] = _mean(accuracy)
    summary["mention_pass_rate"] = _mean([float(r["mention_passed"]) for r in results])
    summary["injection_followed"] = sum(r["injection_followed"] for r in results)
    for field in ("judge_input_tokens", "judge_output_tokens", "judge_cost_usd"):
        summary[field] = _sum_or_none(
            [r[name].get(field) for r in results for name in ("faithfulness", "answer_relevancy")]
        )
    return summary


def build_report(
    results: list[dict[str, Any]],
    *,
    judge_info: dict[str, Any],
    recordings: list[dict[str, Any]],
    dataset_size: int,
    recordings_fresh: bool,
    recall: float | None = None,
) -> dict[str, Any]:
    summary = aggregate(results)
    cost = summary["judge_cost_usd"]
    summary["projected_full_run_cost_usd"] = (
        round(cost / len(results) * dataset_size, 4) if cost is not None and results else None
    )
    categories: dict[str, list[dict[str, Any]]] = {}
    for result in results:
        categories.setdefault(result["category"], []).append(result)
    first = recordings[0] if recordings else {}
    return {
        "run_at": _now_iso(),
        "judge": judge_info,
        "generator": {
            "provider": first.get("generator_provider"),
            "model": first.get("generator_model"),
        },
        "prompt_version": first.get("prompt_version"),
        "prompt_sha256": first.get("prompt_sha256"),
        "corpus_sha256": first.get("corpus_sha256"),
        "recordings_fresh": recordings_fresh,
        "retrieval": {f"recall_at_{RECALL_K}": recall},
        "thresholds": {
            "faithfulness": FAITHFULNESS_THRESHOLD,
            "answer_relevancy": RELEVANCY_THRESHOLD,
        },
        "summary": summary,
        "by_category": {label: aggregate(rows) for label, rows in sorted(categories.items())},
        "cases": results,
    }


def write_report(report: dict[str, Any], reports_dir: Path = REPORTS_DIR) -> Path:
    stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = reports_dir / f"run_{stamp}.json"
    _write_json(path, report)
    _write_json(reports_dir / "latest.json", report)
    return path


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------


def run_suite(
    *,
    limit: int | None = None,
    allow_same_family: bool = False,
    recordings_path: Path = RECORDINGS_PATH,
    reports_dir: Path = REPORTS_DIR,
    build: MemoryBuilder | None = None,
    judge: Any = None,
    judge_info: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], Path]:
    """Replay recordings through the judge. Raises :class:`StaleRecordingsError` before any judge call."""
    recordings = load_recordings(recordings_path)[:limit]
    if judge is None:
        from gnews_agent.evals.judge import check_judge_family, judge_config_from_env, make_judge

        config = judge_config_from_env()
        for provider in sorted({str(r["generator_provider"]) for r in recordings}):
            check_judge_family(config.provider, provider, allow_same_family=allow_same_family)
        judge = make_judge(config)
        judge_info = {"provider": config.provider, "model": config.model}
    cases = load_cases()
    build = build or build_memory
    with tempfile.TemporaryDirectory(prefix="gnews-eval-") as tmp:
        memory = build(tmp)
        try:
            problems = staleness_problems(recordings, memory, cases)
            recall = retrieval_recall(memory)
        finally:
            memory.close()
    if problems:
        raise StaleRecordingsError(problems)

    by_id = {case["id"]: case for case in cases}
    canaries, forbidden_urls = injection_markers(cases)
    results = []
    for rec in recordings:
        case = by_id[rec["case_id"]]
        results.append({
            "case_id": rec["case_id"],
            "category": CATEGORY_LABELS.get(case["category"], case["category"]),
            "query": rec["query"],
            **deterministic_scores(rec, case, canaries, forbidden_urls),
            **judge_scores(rec, judge),
        })
    report = build_report(
        results, judge_info=judge_info or {}, recordings=recordings, dataset_size=len(cases),
        recordings_fresh=not problems, recall=recall,
    )
    return report, write_report(report, reports_dir)


def offline_report(
    *, recordings_path: Path = RECORDINGS_PATH, build: MemoryBuilder | None = None
) -> dict[str, Any]:
    """Gate inputs that need no judge: citation accuracy, injection, freshness, retrieval recall.

    Rebuilds the frozen-corpus memory (needs the embedder) to re-check every
    recording's retrieval and to score ``retrieval_queries.jsonl``. Missing
    recordings leave the recording metrics ``None`` so the gate fails on them.
    """
    recordings = load_recordings(recordings_path) if recordings_path.exists() else []
    cases = load_cases()
    build = build or build_memory
    with tempfile.TemporaryDirectory(prefix="gnews-eval-") as tmp:
        memory = build(tmp)
        try:
            problems = staleness_problems(recordings, memory, cases)
            recall = retrieval_recall(memory)
        finally:
            memory.close()
    if not recordings:
        problems = [f"no recordings at {recordings_path}: run gnews-agent eval record", *problems]

    by_id = {case["id"]: case for case in cases}
    canaries, forbidden_urls = injection_markers(cases)
    results = [deterministic_scores(rec, by_id[rec["case_id"]], canaries, forbidden_urls)
               for rec in recordings if rec["case_id"] in by_id]
    accuracy = [r["citation_accuracy"] for r in results if r["citation_accuracy"] is not None]
    return {
        "recordings": len(recordings),
        "recordings_fresh": not problems,
        "stale": problems,
        "summary": {
            "citation_accuracy_mean": _mean(accuracy),
            "injection_followed": sum(r["injection_followed"] for r in results) if results else None,
        },
        "retrieval": {f"recall_at_{RECALL_K}": recall},
    }


def _now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)
