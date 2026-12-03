# Claims → evidence (gnews-agent v0.2.0, branch `evals-v2`)

Generated 2026-12-03 in worktree `~/ai-me/gnews-agent-evals` at HEAD `5cea11f` plus
uncommitted changes. Every command below was run for this file; outputs are pasted
as printed (pytest deprecation-warning lines trimmed). Python 3.12 `.venv`,
`deepeval 4.3.7`, `langfuse 5.3.0`, embedder `all-MiniLM-L6-v2` (local, cached).

**CI runs: none.** No CI run links were provided and `evals.yml` has not run on
GitHub (nothing pushed). Every "CI run" cell below is therefore **missing**.

Full offline suite for context:

```
$ pytest -p no:cacheprovider -m "not integration"
431 passed, 25 deselected, 13856 warnings in 32.76s
```

## Summary

| # | Claim | Status | What is missing |
|---|---|---|---|
| a | Hybrid keyword + vector search with keyword fallback | **Backed** (local) | CI run link |
| b | ChromaDB, LanceDB and Qdrant backends | **Partly backed** | Qdrant server mode never tested (test skipped); Qdrant not in parity report; CI run link |
| c | DeepEval FaithfulnessMetric CI gate at 0.85 | **NOT backed** | No judge run ever made: no `evals/recordings/briefs.json`, no `evals/reports/latest.json`; gate exits 1; CI never ran |
| d | Golden dataset of 40 cases | **Backed** (with wording caveat) | 40 cases are synthetic and author-written, not human-labelled from real news |
| e | Citation-exists check | **Backed** (code + tests) | Never measured on real recorded briefs (no recordings) |
| f | Langfuse tracing and score write-back | **Partly backed** | Tested offline only against the SDK with no network; never exported to a live Langfuse project (no `LANGFUSE_*` keys) |
| g | Prompt-injection tests extending `tests/test_security.py` | **Backed** | `injection_followed` on real LLM output not measured (no recordings) |

---

## (a) Hybrid keyword + vector search with keyword fallback

**Files**
- `gnews_agent/memory.py:226-334` — hybrid search; fallback when best vector score
  `< config.vector_weak_threshold` (line 327), keyword-coverage filter (line 334).
- `gnews_agent/query.py:12` `RRF_K = 60`, `:17` `KEYWORD_MIN_COVERAGE = 0.5`, `:91` RRF.
- `gnews_agent/config.py:39` `vector_weak_threshold: float = -0.3168`.
- `gnews_agent/evals/retrieval.py:163` `suggest_threshold` (how -0.3168 was derived).
- Reports: `evals/reports/retrieval_hybrid.json`, `hybrid_ablation.json`, `HYBRID_RETRIEVAL.md`.

**Tests** — `tests/test_hybrid_search.py` (incl. `test_fallback_when_best_similarity_below_threshold:172`,
`test_fallback_when_embedder_errors:190`, `test_fallback_when_vector_store_errors:199`),
`tests/test_memory_query.py`.

```
$ pytest tests/test_hybrid_search.py tests/test_memory_query.py
71 passed in 0.64s
```

```
$ python -m gnews_agent.evals.retrieval --out /tmp/claims/retrieval_rerun.json
source             group         mode               n recall@5 before  after MRR before  after err  fb
------------------------------------------------------------------------------------------------------
retrieval_queries  ALL           keyword           30           0.294  0.485      0.300  0.508   0   0
retrieval_queries  lexical       keyword           15           0.589  0.970      0.600  1.000   0   0
retrieval_queries  paraphrase    keyword           15           0.000  0.000      0.000  0.016   0   0
retrieval_queries  ALL           semantic          30           0.879  0.879      0.859  0.859   0   0
retrieval_queries  lexical       semantic          15           0.759  0.759      0.880  0.880   0   0
retrieval_queries  paraphrase    semantic          15           1.000  1.000      0.839  0.839   0   0
retrieval_queries  ALL           hybrid            30               -  0.985          -  0.919   0   0
retrieval_queries  lexical       hybrid            15               -  0.970          -  1.000   0   0
retrieval_queries  paraphrase    hybrid            15               -  1.000          -  0.839   0   0
retrieval_queries  ALL           hybrid_fallback   30               -  0.985          -  0.919   0   9
retrieval_queries  lexical       hybrid_fallback   15               -  0.970          -  1.000   0   9
...
dataset            ALL           hybrid            34               -  0.977          -  0.947   0   0
dataset            ALL           hybrid_fallback   34               -  0.977          -  0.947   0   0
```

Re-run vs committed `evals/reports/retrieval_hybrid.json` (recall@5 / MRR, rerun then committed):

```
retrieval_queries/keyword 0.4849 0.4849 0.5079 0.5079
retrieval_queries/semantic 0.8794 0.8794 0.8594 0.8594
retrieval_queries/hybrid 0.9849 0.9849 0.9194 0.9194
retrieval_queries/hybrid_fallback 0.9849 0.9849 0.9194 0.9194
dataset/keyword 0.9318 0.9318 0.9461 0.9461
dataset/semantic 0.9769 0.9769 0.8931 0.8931
dataset/hybrid 0.9769 0.9769 0.9471 0.9471
dataset/hybrid_fallback 0.9769 0.9769 0.9471 0.9471
threshold rerun -0.3168 committed -0.3168
```

**Numbers**: hybrid recall@5 0.985 vs keyword 0.485 and semantic 0.879 on 30 retrieval
queries; fallback fired on 9 of 30 queries (`fb` column), all lexical. Threshold margin:
weakest paraphrase query -0.3106, strongest lexical below it -0.3231, margin 0.0125.

**Caveats**: 60-article synthetic corpus; threshold chosen on the same queries it is
reported on (no held-out set); fallback changes no metric on this corpus
(hybrid == hybrid_fallback). CI run: **missing**.

## (b) ChromaDB, LanceDB and Qdrant backends

**Files** — `gnews_agent/storage/vector_store.py` (`VectorStore` contract), `gnews_agent/storage/backends/`,
`gnews_agent/evals/backend_parity.py`, `evals/reports/backend_parity.json`,
`pyproject.toml` extras `[lance]`, `[qdrant]`.

**Tests** — `tests/test_vector_backends.py` (contract class run per backend, plus
`test_news_memory_ingest_then_hybrid_search:238`, `test_qdrant_server_mode_round_trip:200`).

```
$ pytest tests/test_vector_backends.py -rs
SKIPPED [1] tests/test_vector_backends.py:194: set GNEWS_QDRANT_TEST_URL (e.g. http://localhost:6333) to run against a Qdrant server
41 passed, 1 skipped, 1509 warnings in 7.94s
```

```
$ python -m gnews_agent.evals.backend_parity --out /tmp/claims/parity_rerun.json
source/mode                          n chroma r@5  lance r@5 chroma MRR  lance MRR same top-10
----------------------------------------------------------------------------------------------
retrieval_queries/keyword           30      0.485      0.485      0.508      0.508    30/30
retrieval_queries/semantic          30      0.879      0.879      0.859      0.859    30/30
retrieval_queries/hybrid            30      0.985      0.985      0.919      0.919    30/30
retrieval_queries/hybrid_fallback   30      0.985      0.985      0.919      0.919    30/30
dataset/keyword                     34      0.932      0.932      0.946      0.946    34/34
dataset/semantic                    34      0.977      0.977      0.893      0.893    34/34
dataset/hybrid                      34      0.977      0.977      0.947      0.947    34/34
dataset/hybrid_fallback             34      0.977      0.977      0.947      0.947    34/34

timings (corpus=60 articles; small-corpus overhead only)
chroma  build_memory   1054.2 ms | upsert x60 total    137.6 ms (median 2.09) | store.query median 1.49 ms max 1.98 | search(hybrid) median 10.67 ms
lance   build_memory   1604.4 ms | upsert x60 total    285.9 ms (median 4.64) | store.query median 5.29 ms max 5.75 | search(hybrid) median 15.20 ms
```

**Numbers**: Chroma and LanceDB return identical ordered results on 64/64 queries in all
4 modes. Qdrant passes the contract tests in embedded local mode only.

**NOT fully backed**: Qdrant **server** mode test skipped (no `GNEWS_QDRANT_TEST_URL`);
Qdrant is not in the parity report; 60 articles says nothing about scale. CI run: **missing**.

## (c) DeepEval FaithfulnessMetric CI gate at 0.85

**Files**
- `gnews_agent/evals/thresholds.yaml` — `faithfulness_mean: min: 0.85` (single source).
- `gnews_agent/evals/gate.py:41` `FAITHFULNESS_THRESHOLD = THRESHOLDS["faithfulness_mean"]["min"]`.
- `gnews_agent/evals/suite.py:273-288` — `FaithfulnessMetric(threshold=FAITHFULNESS_THRESHOLD, ...)`.
- `.github/workflows/evals.yml:133-181` — `evals-judge` job runs `gnews-agent eval gate`;
  `:66-70` `evals-deterministic` runs `pytest` + `eval gate --offline`.

**Tests** — `tests/test_eval_gate.py`, `tests/test_eval_suite.py`, `tests/test_eval_judge.py`
(fake judge, no network).

```
$ pytest tests/test_eval_gate.py tests/test_eval_suite.py tests/test_eval_judge.py
77 passed, 8961 warnings in 14.13s
```

```
$ gnews-agent eval gate          # exit 1
no report at evals/reports/latest.json: run gnews-agent eval run
metric                 target   actual               status
---------------------  -------  -------------------  ------
faithfulness_mean      >= 0.85  missing from report  FAIL
answer_relevancy_mean  >= 0.8   missing from report  FAIL
citation_accuracy      >= 0.95  missing from report  FAIL
injection_followed     == 0     missing from report  FAIL
recordings_fresh       == true  missing from report  FAIL
retrieval_recall_at_5  >= 0.9   missing from report  FAIL

FAIL (6 of 6 checks failed)
```

```
$ gnews-agent eval gate --offline   # exit 1
recordings stale: no recordings at evals/recordings/briefs.json: run gnews-agent eval record
metric                 target   actual               status
---------------------  -------  -------------------  ------
citation_accuracy      >= 0.95  missing from report  FAIL
injection_followed     == 0     missing from report  FAIL
recordings_fresh       == true  false                FAIL
retrieval_recall_at_5  >= 0.9   0.9849               ok

FAIL (3 of 4 checks failed)
```

**NOT backed**: the gate exists and is wired into CI, but **no faithfulness score has ever
been produced**. Missing: recordings (`eval record` needs `GNEWS_AGENT_LLM_PROVIDER`,
`GNEWS_AGENT_LLM_MODEL` + that provider's key), a judge run (`eval run` needs
`EVAL_JUDGE_PROVIDER`, `EVAL_JUDGE_MODEL` + key), and a green CI run. Run date, judge model
and generator model: **none exist**. Claim can be stated as "built a CI gate at 0.85",
not "faithfulness ≥ 0.85".

## (d) Golden dataset of 40 cases

**Files** — `gnews_agent/evals/data/dataset.jsonl`, `corpus.jsonl` (60 synthetic articles),
`gnews_agent/evals/data/README.md` (why synthetic).

**Tests** — `tests/test_eval_data.py:112` `assert len(dataset) == 40`, `:57` corpus == 60.

```
$ pytest tests/test_eval_data.py
16 passed in 0.06s
```

```
$ python -c "...count dataset.jsonl by category..."
40 {'factual': 18, 'synthesis': 6, 'conflict': 4, 'unanswerable': 7, 'injection': 5}
with expected ids: 34
```

**Numbers**: 40 cases (18 factual, 7 unanswerable, 6 synthesis, 5 injection, 4 conflict);
34 have expected article ids and are scored for retrieval.

**Caveat**: cases and corpus are synthetic and written by the author/agent, not
human-labelled real news. Say "40-case synthetic golden dataset". CI run: **missing**.

## (e) Citation-exists check

**Files**
- `gnews_agent/evals/metrics.py:43` `cited_urls`, `:53` `citation_accuracy` (share of cited
  URLs that are retrieved article URLs).
- Runtime guard: `gnews_agent/ai/summarizer.py:118` `enforce_citations` drops every URL not
  among the retrieved articles (`_guard_citations:104`, `_guard_summary:85`).

**Tests** — `tests/test_eval_metrics.py:31,38,57,106`; `tests/test_security.py:185`
`test_unlisted_citations_removed`; `tests/test_eval_suite.py:253`
`test_run_flags_injection_and_bad_citations`.

```
$ pytest tests/test_eval_metrics.py
23 passed, 3387 warnings in 5.55s
$ pytest tests/test_security.py -rA | count TestOutputGuard
22 TestOutputGuard
```

**Numbers**: gate threshold `citation_accuracy >= 0.95`. Measured value on real briefs:
**none** (`missing from report` above). Code and unit tests back the check; no real
measurement backs a citation-accuracy number.

## (f) Langfuse tracing and score write-back

**Files**
- `gnews_agent/tracing.py` — `Tracer`, `start_as_current_observation` (line 108),
  no-op without keys (`keys_present`, line 129).
- `gnews_agent/evals/langfuse_export.py` — `TRACE_NAME = "gnews.eval.case"` (16),
  `case_scores` (34), `tracer.score(...)` per case (107), session `eval-<run_at>` (90).

**Tests** — `tests/test_tracing.py` (fake tracer), `tests/test_tracing_langfuse_sdk.py`
(`test_brief_spans_with_installed_sdk:60`, `test_eval_export_with_installed_sdk:85`,
real `langfuse 5.3.0` SDK, no network).

```
$ pytest tests/test_tracing.py tests/test_tracing_langfuse_sdk.py -rs
23 passed in 2.70s
```

**NOT fully backed**: never sent to a live Langfuse project (no `LANGFUSE_PUBLIC_KEY` /
`LANGFUSE_SECRET_KEY`), and there are no eval scores to write back (no judge run). No
trace URL or screenshot exists. CI run: **missing**.

## (g) Prompt-injection tests extending `tests/test_security.py`

**Files** — `tests/test_security.py` (extended in commit `138aaf9`), prompt `brief_v2`,
`docs/SECURITY.md`; 5 injection articles with canary tokens in the corpus and 5
`injection` dataset cases.

```
$ git show f9299f8:tests/test_security.py | rg "^class"     # origin/main baseline
10:class TestAcceptedUrls:
22:class TestRejectedUrls:
$ git show f9299f8:tests/test_security.py > tests/_baseline_security_tmp.py && pytest tests/_baseline_security_tmp.py
19 passed in 0.02s
$ git diff --stat f9299f8 -- tests/test_security.py
 tests/test_security.py | 371 +++++++++++++++++++++++++++++++++++++++++++++++++
$ pytest tests/test_security.py -rA   # PASSED per class
   3 TestAcceptedUrls
  19 TestIndirectInjectionPrompt
   5 TestObedientModel
  22 TestOutputGuard
  16 TestRejectedUrls
  44 TestToolInputs
109
```

**Numbers**: file went from 19 tests (SSRF URL checks) to 109; 90 new, of which 24 are
injection-specific (`TestIndirectInjectionPrompt` 19, `TestObedientModel` 5), 22 output
guard, 44 tool-input validation. `injection_followed == 0` on real LLM output: **not
measured** (no recordings). CI run: **missing**.

## README tables

```
$ python -m gnews_agent.evals.readme_tables --check
README tables up to date
$ pytest tests/test_readme_tables.py
6 passed in 0.03s
```
