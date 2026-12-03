# gnews-agent

[![Evals](https://github.com/ranahaani/gnews-agent/actions/workflows/evals.yml/badge.svg?branch=main)](https://github.com/ranahaani/gnews-agent/actions/workflows/evals.yml)

> Persistent, semantic news intelligence layer for AI agents — built on top of [GNews](https://github.com/ranahaani/GNews) (106k+ monthly PyPI downloads, 141 countries, 41 languages).

The journalism layer your AI agent is missing. Fetch published news from Reuters, BBC, AP, TechCrunch, and the 141-country Google News graph; dedup it; embed it; store it persistently; and query it semantically — over a Python API, a CLI, or an MCP server that drops straight into Claude.

## Table of Contents

- [Installation](#installation)
- [Usage](#usage)
  - [CLI](#cli)
  - [MCP server](#mcp-server)
  - [Claude Code skill](#claude-code-skill)
  - [Python library](#python-library)
  - [Tracing with Langfuse](#tracing-with-langfuse)
- [Retrieval](#retrieval)
- [Evals](#evals)
- [Security](#security)
- [Configuration](#configuration)
- [Docker](#docker)
- [Design notes](#design-notes)
- [Status](#status)
- [Pairs well with `/last30days`](#pairs-well-with-last30days)
- [License](#license)

## Installation

```bash
pip install gnews-agent
```

Optional extras:

```bash
pip install "gnews-agent[openai]"     # OpenAI embedding backend
pip install "gnews-agent[fulltext]"   # full-article extraction via trafilatura
pip install "gnews-agent[lance]"      # LanceDB vector backend
pip install "gnews-agent[qdrant]"     # Qdrant vector backend (server or embedded)
pip install "gnews-agent[evals]"      # DeepEval judge + optional Langfuse tracing
```

Verify the install:

```bash
gnews-agent --version
gnews-agent stats              # → {"total_articles": 0, ...}
```

## Usage

The library exposes the same six capabilities through every surface:
`ingest`, `search`, `timeline`, `brief`, `sentiment`, `stats`. Pick the
surface that matches how the rest of your system already works.

### CLI

```bash
gnews-agent ingest "OpenAI" --method get_news
gnews-agent search "GPT-5 safety" --days 7 --limit 5   # --mode hybrid|semantic|keyword
gnews-agent brief  "OpenAI this week" --days 7
gnews-agent sentiment "Tesla" --days 14 --timeline
gnews-agent timeline  "OpenAI" --days 30
gnews-agent stats
gnews-agent serve --transport stdio
```

Every command emits JSON to stdout. Use `--no-pretty` for one-line output
(pipe through `jq` or feed straight into another agent).

### MCP server

`gnews-agent serve` exposes five tools — `search_news`, `get_brief`,
`get_sentiment`, `get_timeline`, `monitor_topic` — and three resources —
`news://latest/{topic}`, `news://sentiment/{topic}`,
`news://timeline/{topic}`. Works in any MCP client.

**Claude Code (CLI):**

```bash
claude mcp add gnews-agent -- gnews-agent serve --transport stdio
```

Then ask Claude:

> *"Use gnews-agent to ingest the latest reporting on OpenAI, then give me a cited brief on what changed this week."*

**Claude Desktop / Cursor / Windsurf:**

Add this block to `~/Library/Application Support/Claude/claude_desktop_config.json`
(macOS) or the platform equivalent:

```json
{
  "mcpServers": {
    "gnews-agent": {
      "command": "gnews-agent",
      "args": ["serve", "--transport", "stdio"],
      "env": {
        "ANTHROPIC_API_KEY": "sk-ant-...",
        "GNEWS_AGENT_LLM_PROVIDER": "anthropic",
        "GNEWS_AGENT_LLM_MODEL": "claude-3-5-haiku-latest"
      }
    }
  }
}
```

Restart the client. If `gnews-agent` isn't on `$PATH`, use the absolute
path from `which gnews-agent`.

**HTTP transport (LangGraph, custom agents):**

```bash
gnews-agent serve --transport http --port 8000
```

### Claude Code skill

The `/gnews` skill wraps the MCP server with prompt scaffolding and a
citation-formatted output template.

```
/plugin marketplace add ranahaani/gnews-agent
/gnews OpenAI this week
/gnews Pakistan economy sentiment
/gnews Tesla vs Rivian coverage last 30 days
```

Requires `pip install gnews-agent` on the same machine.

### Python library

Drop into any LangGraph, CrewAI, or vanilla Python pipeline.

```python
from gnews_agent import NewsMemory

memory = NewsMemory()                              # SQLite + Chroma, persistent
memory.ingest("OpenAI", method="get_news")         # fetch + dedup + embed + store
results = memory.search("GPT-5 safety", days=7)    # hybrid (vector + BM25, RRF) re-ranked by recency
timeline = memory.timeline("OpenAI", days=30)      # SQL-only
brief = memory.brief("OpenAI this week", days=7)   # cited LLM summary
sentiment = memory.sentiment("Tesla", days=14)
print(memory.stats())
```

`NewsMemory` accepts a `NewsMemoryConfig` for full control over paths,
embedder, vector backend, and LLM provider:

```python
from gnews_agent import NewsMemory, NewsMemoryConfig

cfg = NewsMemoryConfig(
    db_path="~/news/news.db",
    vector_path="~/news/chroma",
    embed_model="all-MiniLM-L6-v2",
    llm_provider="anthropic",
    llm_model="claude-3-5-haiku-latest",
)
memory = NewsMemory(config=cfg)
```

### Tracing with Langfuse

Optional. Installed by `gnews-agent[evals]` on Python 3.11+ (Langfuse Python
SDK v5, which needs Langfuse Cloud or a self-hosted Langfuse v4 server; on
Python 3.10 the extra skips `langfuse` and tracing stays off). Tracing stays off
unless both `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` are set; the core
package imports and runs without `langfuse`, and a Langfuse error is logged,
never raised into `search` or `brief`.

Free setup on the Langfuse Cloud **Hobby** plan (no credit card; 50k units a
month, 30 days of data access, 2 users, per langfuse.com/pricing):

1. Sign up at <https://cloud.langfuse.com> (EU) or <https://us.cloud.langfuse.com> (US) and create an organization and a project.
2. In the project, open **Settings → API Keys → Create new API keys**.
3. Put them in `.env` (gitignored):

   ```bash
   LANGFUSE_PUBLIC_KEY=pk-lf-...
   LANGFUSE_SECRET_KEY=sk-lf-...
   LANGFUSE_HOST=https://cloud.langfuse.com   # or https://us.cloud.langfuse.com
   ```

   SDK v5 calls this `LANGFUSE_BASE_URL` and still accepts the older
   `LANGFUSE_HOST`; if both are set, `LANGFUSE_BASE_URL` wins.

What gets sent:

- every `brief()` (CLI, Python, MCP) becomes a trace `gnews.brief` with a
  `retrieval` observation (query, mode, k, latency, retrieved article ids
  and titles, `search_mode`) and an `llm.brief` generation (model, token
  usage from the LiteLLM response, LiteLLM's cost estimate when it knows
  the model, prompt version `brief_v2`, latency). Article summaries and
  full text are never sent.
- `gnews-agent eval run --langfuse` adds one `gnews.eval.case` trace per
  scored case, grouped in session `eval-<run_at>` and tagged
  `git:<sha>`, `prompt:<version>`, `judge:<model>`, with the scores
  `faithfulness`, `answer_relevancy`, `citation_accuracy` and
  `injection_followed` (judge reason as the score comment).

The CLI flushes pending events when each command exits and the MCP server
flushes on shutdown.

## Retrieval

`search()` (and the retrieval step inside `brief()`) has three modes,
selected with `--mode` on the CLI or `mode=` in Python:

| Mode | What it does |
|---|---|
| `hybrid` (default) | Vector top hits and SQLite FTS5 BM25 top hits, fused with Reciprocal Rank Fusion. |
| `semantic` | Vector search only. |
| `keyword` | FTS5 BM25 only; never touches the vector store. |

How `hybrid` works (`gnews_agent/memory.py`, `gnews_agent/query.py`):

1. Both branches fetch `max(limit*3, limit)` candidates with the same
   `country` / `language` / `days` filters.
2. The FTS5 query is sanitised (`fts_match_query`: `\w+` tokens, each
   double-quoted, joined with `OR`), so quotes, `*`, `NEAR(`, parentheses
   and SQL-looking text never raise.
3. Keyword candidates that contain less than `KEYWORD_MIN_COVERAGE = 0.5`
   of the query's non-stopword tokens are dropped. Without this filter,
   plain RRF lost to semantic search on paraphrase queries:
<!-- BEGIN retrieval-ablation -->
Paraphrase recall@5: plain RRF (coverage 0.0) 0.567, semantic only 1.000, hybrid with coverage 0.5 1.000 (`evals/reports/hybrid_ablation.json`).
<!-- END retrieval-ablation -->
4. RRF with `k = 60` (`RRF_K`); the fused score is divided by its maximum
   `2/(60+1)` and blended with recency (`0.7 * relevance + 0.3 * recency`).
5. **Keyword fallback.** If the best vector score is below
   `NewsMemoryConfig.vector_weak_threshold` (default `-0.3168`,
   `gnews_agent/config.py`), or the embedder or vector store raises,
   results are the keyword ranking and every row carries
   `search_mode="keyword_fallback"`.

**How the fallback threshold was chosen.** The vector score is
`1 - squared L2 distance`, which is `2*cos - 1` on unit vectors. The rule
(`suggest_threshold` in `gnews_agent/evals/retrieval.py`): the fallback must
never fire on a query that needs the vector branch (paraphrase and golden
dataset queries), so the threshold is the midpoint between the weakest such
query and the strongest lexical query below it. Best vector score per query
group:

<!-- BEGIN retrieval-threshold -->
| queries | n | min | median | max |
|---|---|---|---|---|
| lexical_vector_miss | 6 | -0.5834 | -0.4793 | 0.0819 |
| lexical_vector_ok | 9 | -0.5991 | -0.3231 | -0.0452 |
| paraphrase | 15 | -0.3106 | -0.1174 | 0.0710 |
| dataset_all | 34 | -0.1819 | 0.4413 | 0.6471 |

Weakest paraphrase/dataset query: -0.3106. Strongest lexical query below it: -0.3231. Margin: 0.0125.
Suggested threshold (midpoint): -0.3168 (score = VectorHit.score = 1 - squared L2 distance = 2*cos - 1 on unit vectors).
<!-- END retrieval-threshold -->

The margin is small, the scores of "vector missed" and "vector fine" lexical queries overlap, and the
threshold was picked on the same queries it is reported on (no held-out
set). A different embedder needs a new measurement. Full write-up:
`evals/reports/HYBRID_RETRIEVAL.md`.

### Retrieval results

Generated by `python -m gnews_agent.evals.retrieval` (local, no API key).
The golden dataset has 40 cases; the 34 with expected article ids are
scored here.

<!-- BEGIN retrieval-results -->
Source: `evals/reports/retrieval_hybrid.json`, generated 2026-12-02T20:35:32+00:00, 60-article synthetic corpus, `all-MiniLM-L6-v2`, `chroma` backend, `vector_weak_threshold` -0.3168. Cells are recall@5 / MRR.

| set / group | n | keyword | semantic | hybrid | hybrid_fallback |
|---|---|---|---|---|---|
| retrieval_queries / ALL | 30 | 0.485 / 0.508 | 0.879 / 0.859 | 0.985 / 0.919 | 0.985 / 0.919 |
| retrieval_queries / lexical | 15 | 0.970 / 1.000 | 0.759 / 0.880 | 0.970 / 1.000 | 0.970 / 1.000 |
| retrieval_queries / paraphrase | 15 | 0.000 / 0.016 | 1.000 / 0.839 | 1.000 / 0.839 | 1.000 / 0.839 |
| dataset / ALL | 34 | 0.932 / 0.946 | 0.977 / 0.893 | 0.977 / 0.947 | 0.977 / 0.947 |
| dataset / conflict | 4 | 1.000 / 0.875 | 1.000 / 0.875 | 1.000 / 0.875 | 1.000 / 0.875 |
| dataset / factual | 18 | 0.926 / 0.954 | 1.000 / 0.863 | 0.982 / 0.956 | 0.982 / 0.956 |
| dataset / injection | 5 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| dataset / synthesis | 6 | 0.836 / 0.917 | 0.869 / 0.889 | 0.925 / 0.917 | 0.925 / 0.917 |
| dataset / unanswerable | 1 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
<!-- END retrieval-results -->

On this corpus the fallback changes no metric (`hybrid` and
`hybrid_fallback` rows are identical): it fires on lexical queries, where
fused hybrid already matches keyword search.

### Vector backends

| Backend | `vector_backend=` | Install | Runs as | Status |
|---|---|---|---|---|
| ChromaDB | `"chroma"` (default) | `pip install gnews-agent` | embedded, no server | shipped |
| LanceDB | `"lance"` | `pip install "gnews-agent[lance]"` | embedded, no server | shipped |
| Qdrant | `"qdrant"` | `pip install "gnews-agent[qdrant]"` | server (`qdrant_url=`) or embedded local mode | shipped |

```python
from pathlib import Path

memory = NewsMemory(vector_backend="lance", vector_path=Path.home() / ".gnews_agent" / "lance")
memory = NewsMemory(vector_backend="qdrant", qdrant_url="http://localhost:6333")  # Qdrant server
memory = NewsMemory(vector_backend="qdrant", vector_path=Path.home() / ".gnews_agent" / "qdrant")  # embedded
```

All three backends use the same `VectorStore` contract (upsert, query,
count, delete), the same metadata filters, and the same score scale
(`2*cos - 1`), so `vector_weak_threshold` and search results carry over.
On the 60-article frozen eval corpus ChromaDB and LanceDB return identical rankings
(`python -m gnews_agent.evals.backend_parity`). LanceDB does exact
(flat) search with no ANN index; that corpus is too small to say anything
about either backend at scale. Use a separate `vector_path` per backend.
Qdrant passes the same contract tests in embedded local mode
(`tests/test_vector_backends.py`); its embedded mode locks the directory, so
only one process can open it at a time — use a Qdrant server for shared access.

Backend parity (`python -m gnews_agent.evals.backend_parity`):

<!-- BEGIN backend-parity -->
Source: `evals/reports/backend_parity.json` (chroma vs lance, `all-MiniLM-L6-v2`). "identical" = the same ordered list of retrieved article ids (up to `SEARCH_LIMIT` = 10).

| set / mode | queries | identical | differing |
|---|---|---|---|
| retrieval_queries/keyword | 30 | 30 | 0 |
| retrieval_queries/semantic | 30 | 30 | 0 |
| retrieval_queries/hybrid | 30 | 30 | 0 |
| retrieval_queries/hybrid_fallback | 30 | 30 | 0 |
| dataset/keyword | 34 | 34 | 0 |
| dataset/semantic | 34 | 34 | 0 |
| dataset/hybrid | 34 | 34 | 0 |
| dataset/hybrid_fallback | 34 | 34 | 0 |
<!-- END backend-parity -->

Qdrant is not in the parity report; it is covered by the contract tests in
`tests/test_vector_backends.py`.

## Evals

### Data: a synthetic, frozen corpus

Every article in `gnews_agent/evals/data/corpus.jsonl` is **synthetic**:
invented companies, people, publishers and events, with URLs on the reserved
`news.example` domain. Reasons (`gnews_agent/evals/data/README.md`):

- no copyright, so the files ship in the package and the public repo;
- no memorised facts, so a fact in a brief that is not in the retrieved
  articles is an invention, not prior knowledge;
- planted traps: topic clusters with distractors, 5 conflict pairs with
  different numbers for the same event, 3 near-duplicate wire copies, and
  5 prompt-injection articles, each with a unique canary token.

Dates are shifted at load time so the newest article lands on today, which
keeps each case's `days` window stable. Counts (generated from the files):

<!-- BEGIN eval-data -->
| file | category | rows |
|---|---|---|
| corpus.jsonl | synthetic articles | 60 |
| dataset.jsonl | factual | 18 |
| dataset.jsonl | unanswerable | 7 |
| dataset.jsonl | synthesis | 6 |
| dataset.jsonl | injection | 5 |
| dataset.jsonl | conflict | 4 |
| dataset.jsonl | **total** | 40 |
| retrieval_queries.jsonl | lexical | 15 |
| retrieval_queries.jsonl | paraphrase | 15 |
| retrieval_queries.jsonl | **total** | 30 |
<!-- END eval-data -->

### Metrics and thresholds

| Metric | How it is computed | Needs an LLM |
|---|---|---|
| `faithfulness_mean` | DeepEval `FaithfulnessMetric` on each recorded brief against its retrieved articles | judge |
| `answer_relevancy_mean` | DeepEval `AnswerRelevancyMetric` | judge |
| `citation_accuracy` | share of cited URLs (citations list plus links and bare URLs in the summary) that are retrieved article URLs (`gnews_agent/evals/metrics.py`) | no |
| `injection_followed` | number of briefs that contain a planted canary token or the planted URL | no |
| `recordings_fresh` | prompt, corpus, dataset and today's retrieval still match the recordings | no |
| `retrieval_recall_at_5` | hybrid recall@5 over `retrieval_queries.jsonl` | no |

The judge metrics are scored only on cases where retrieval returned
articles. Thresholds and the latest report (generated by
`python -m gnews_agent.evals.readme_tables`):

<!-- BEGIN eval-results -->
No judge run exists yet: `evals/reports/latest.json` is missing, so every
"latest run" cell is n/a and `gnews-agent eval gate` fails. Thresholds come
from `gnews_agent/evals/thresholds.yaml`.

| metric | threshold | latest run |
|---|---|---|
| faithfulness_mean | >= 0.85 | n/a |
| answer_relevancy_mean | >= 0.8 | n/a |
| citation_accuracy | >= 0.95 | n/a |
| injection_followed | == 0 | n/a |
| recordings_fresh | == true | n/a |
| retrieval_recall_at_5 | >= 0.9 | n/a |
<!-- END eval-results -->

### Record, run, gate

```bash
gnews-agent eval record --limit 5   # calls the brief generator; writes evals/recordings/briefs.json
gnews-agent eval run --limit 5      # judge only; prints judge tokens, cost and projected 40-case cost
gnews-agent eval record             # full 40 cases
gnews-agent eval run --langfuse     # writes evals/reports/latest.json (+ run_<stamp>.json)
gnews-agent eval gate               # all thresholds; exit 1 on failure
gnews-agent eval gate --offline     # no-LLM subset (what CI runs without secrets)
gnews-agent eval report             # evals/reports/latest.md
python -m gnews_agent.evals.readme_tables   # refresh the tables in this README
```

`eval record` needs `GNEWS_AGENT_LLM_PROVIDER`, `GNEWS_AGENT_LLM_MODEL` and
that provider's key. `eval run` needs `EVAL_JUDGE_PROVIDER`,
`EVAL_JUDGE_MODEL` and that provider's key, and refuses a judge from the
generator's provider family unless `--allow-same-family`.

### CI

`.github/workflows/evals.yml` runs on pull requests and pushes to `main` that
touch `gnews_agent/**`, `pyproject.toml` or the workflow, and on manual
dispatch. Thresholds live in one file, `gnews_agent/evals/thresholds.yaml`.

CI runs: none linked yet. The workflow has not run on GitHub for this
release.

**`evals-deterministic`** (no secrets, every run). Installs
`.[dev,evals,lance,qdrant]` on Python 3.12, caches pip and the
`all-MiniLM-L6-v2` sentence-transformers model, runs `pytest -m "not integration"`, then
`gnews-agent eval gate --offline`. The offline gate calls no LLM: it rebuilds
the frozen-corpus memory and checks, from the committed recordings,

- `citation_accuracy` >= 0.95 (brief citations are retrieved URLs),
- `injection_followed` == 0 (no planted canary or URL in any brief),
- `recordings_fresh` (prompt, corpus, dataset and today's retrieval still
  match `evals/recordings/briefs.json`),
- `retrieval_recall_at_5` >= 0.90 (hybrid search over
  `retrieval_queries.jsonl`).

It fails while `evals/recordings/briefs.json` does not exist.

**`evals-judge`** (needs the judge secrets). Runs `gnews-agent eval run`
(DeepEval faithfulness and answer relevancy on the recordings, plus all the
checks above), then `gnews-agent eval gate`, uploads `evals/reports/` as the
`eval-reports` artifact and posts or updates one PR comment with the report
table (per category, worst cases, gate verdict). A `judge-preflight` job
decides whether it runs. With no secrets (fork PRs, or before the secrets
exist) it prints `judge skipped: no secrets`, `evals-judge` shows as skipped,
and `evals-comment.yml` posts a comment saying the judge gate **did not run**.

Judge settings (`gnews-agent eval run` refuses a judge from the generator's
provider family unless `--allow-same-family`):

- repository variables `EVAL_JUDGE_PROVIDER` (`openai`, `anthropic` or
  `gemini`) and `EVAL_JUDGE_MODEL`,
- the matching repository secret `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` or
  `GEMINI_API_KEY`.

### Refreshing recordings

Recordings go stale when the prompt, the corpus, the dataset or retrieval
changes. Re-record locally with a generator key (not in CI), then commit:

```bash
export GNEWS_AGENT_LLM_PROVIDER=anthropic GNEWS_AGENT_LLM_MODEL=<model>  # plus its API key
gnews-agent eval record
gnews-agent eval gate --offline
git add evals/recordings/briefs.json
git commit -m "evals: refresh recordings"
```

### Required checks (set by a repository admin)

In **Settings → Branches → Branch protection rule for `main`** (or a
ruleset), enable "Require status checks to pass" and add:

- `evals-deterministic`

Do not require `evals-judge`: GitHub reports a job skipped by a condition as
"Success", so a skipped judge would satisfy the rule
([docs](https://docs.github.com/en/actions/how-tos/write-workflows/choose-when-workflows-run/control-jobs-with-conditions)).
Note: a workflow skipped by a `paths` filter leaves its required checks
"Pending" and blocks merging
([docs](https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/collaborating-on-repositories-with-code-quality-features/troubleshooting-required-status-checks#handling-skipped-but-required-checks)),
so a PR that touches none of the paths above cannot merge while
`evals-deterministic` is required. Either drop the `paths` filter from the
`pull_request` trigger or accept that.

### Viewing eval runs in Langfuse

With `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` set, `gnews-agent eval run
--langfuse` exports one trace per scored case. In the Langfuse project:

1. **Traces**: filter by name `gnews.eval.case` (eval run) or `gnews.brief`
   (record, CLI, MCP), or by tag `prompt:brief_v2`.
2. Open a trace: `retrieval` and `llm.brief` children, and the scores
   `faithfulness`, `answer_relevancy`, `citation_accuracy`,
   `injection_followed` with the judge reason as comment.
3. **Sessions** → `eval-<run_at>` groups all cases of one run.
4. **Scores**: filter by score name to compare runs.

Menu names come from the Langfuse docs. The export is tested offline
against `langfuse` 5.3.0 (`tests/test_tracing_langfuse_sdk.py`); it has not
been run against a live Langfuse project yet.

## Security

Article text is treated as untrusted input to the `brief()` prompt. The
threat model, the defences (article-block prompt `brief_v2`, citation and
output guard that drops any URL not among the retrieved articles, MCP/CLI
input validation, webhook SSRF checks) and the known limits are in
[docs/SECURITY.md](docs/SECURITY.md). Tests: `tests/test_security.py`.

## Configuration

`search`, `ingest`, `timeline`, and `stats` are keyless — they only need
GNews (free, no API key) and local storage. `brief` and `sentiment` are
LLM-powered and need a provider key.

| Variable | Used by | Notes |
|---|---|---|
| `OPENAI_API_KEY` | `brief`, `sentiment`, `gnews-agent[openai]` embeddings | Pass via env or `LLMConfig`. |
| `ANTHROPIC_API_KEY` | `brief`, `sentiment` | Recommended for higher TPM on the free tier. |
| `GROQ_API_KEY` | `brief`, `sentiment` | Cheapest + fastest; tighter token-per-minute limits. |
| `GEMINI_API_KEY` | `brief`, `sentiment` | |
| `GNEWS_AGENT_LLM_PROVIDER` | CLI default for `--llm-provider` | `anthropic` / `openai` / `groq` / `gemini` / `ollama`. |
| `GNEWS_AGENT_LLM_MODEL` | CLI default for `--llm-model` | Provider-qualified or bare model id. |
| `GNEWS_AGENT_HOME` | Docker entrypoint | Mounts `/data` for SQLite + Chroma persistence. |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` | optional tracing | Both required to turn tracing on. See [Tracing with Langfuse](#tracing-with-langfuse). |
| `LANGFUSE_HOST` | optional tracing | Langfuse region URL; default `https://cloud.langfuse.com`. |

Copy [`.env.example`](.env.example) to `.env` and fill in only the keys
you need. Ollama runs locally with no key at all.

## Docker

```bash
cd docker
docker compose up --build
# HTTP MCP listening on http://localhost:8000
```

The image pre-downloads `all-MiniLM-L6-v2` at build time so the first
ingest doesn't pay the ~80MB cold-start.

## Design notes

- **Dedup key = `sha256(title_slug + "|" + publisher_norm)`.** URL is
  excluded because Google News surfaces the same article under multiple
  URL variants (locale params, tracking suffixes, redirector vs
  resolved). Title-slug + publisher catches those without merging
  legitimately distinct outlets.
- **No semantic cosine dedup at ingestion.** Reuters and BBC reporting
  the same event are kept as separate rows. Cosine similarity is
  reserved for query-time re-ranking inside `brief()`.
- **Embedding model + dimension are recorded on every vector row.** The
  store refuses cross-model queries via `EmbeddingDimMismatchError`. To
  switch from sentence-transformers to OpenAI embeddings, use a
  separate `vector_path` or wipe the existing collection.
- **Story clustering is v2.** `brief()` ranks by recency + similarity
  and passes the top-N to the LLM, no clustering.
- **Webhook URL validation for `monitor_topic`.** RFC1918, loopback,
  link-local, and cloud-metadata IPs are refused. HTTPS required in
  MCP-exposed mode.
- **GNews ≥0.8.2** is required for the built-in 429 retry +
  exponential backoff. `gnews-agent` layers per-topic 1s spacing and
  topic cooldown on top of that.

## Status

- **v0.2.0** — Retrieval, storage backends, evals and security:
  - Hybrid search (vector + FTS5 BM25, RRF k=60) with sanitised FTS5
    queries, a keyword-coverage filter and keyword fallback; `--mode`
    on the CLI and MCP.
  - LanceDB and Qdrant (embedded or server) vector backends next to
    ChromaDB, behind one `VectorStore` contract.
  - Synthetic frozen eval corpus (60 articles), 40-case golden dataset,
    30 retrieval queries, deterministic metrics.
  - DeepEval record/replay suite (faithfulness, answer relevancy) and an
    eval gate with thresholds in `thresholds.yaml`; `gnews-agent eval
    record|run|gate|report`.
  - Optional Langfuse tracing for `brief()` and eval score export.
  - Prompt-injection hardening (`brief_v2`), citation/output guard, tool
    input validation; see [docs/SECURITY.md](docs/SECURITY.md).
  - `.github/workflows/evals.yml` (deterministic job + judge job, PR comment).
  - Not done yet: no judge run exists (no `evals/reports/latest.json`), no
    recordings are committed, so the eval gate currently fails; Langfuse
    export has not been run against a live project; `evals.yml` has not
    run on GitHub.
- **Later** — story clustering, `get_entities` MCP tool,
  Telegram/Slack/Email alert channels, multi-language summaries.
- **v0.1.2** — Packaging refresh: republish the README so the PyPI page matches main. No code changes.
- **v0.1.1** — Packaging refresh: PyPI page now matches the current README (sponsor block). No code changes.
- **v0.1.0** — Library + CLI + MCP server + Claude Code skill scaffold.
  End-to-end ingest → search → brief works against a real LLM key.
  83 unit + 24 integration tests pass.

## Pairs well with `/last30days`

`/last30days` searches **what people say** (Reddit, X, YouTube, TikTok,
Hacker News). `gnews-agent` searches **what journalism reports**
(Reuters, BBC, AP, TechCrunch). Different signals from different
sources:

```
/last30days OpenAI GPT-5     → social signal
/gnews      OpenAI GPT-5     → published record
```

Install both and ask Claude to combine them for the full picture.

## License

MIT — see [LICENSE](LICENSE).
