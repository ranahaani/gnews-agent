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
- [Evals](#evals)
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
On the 60-article frozen eval corpus both return identical rankings
(`python -m gnews_agent.evals.backend_parity`). LanceDB does exact
(flat) search with no ANN index; that corpus is too small to say anything
about either backend at scale. Use a separate `vector_path` per backend.
Qdrant passes the same contract tests in embedded local mode
(`tests/test_vector_backends.py`); its embedded mode locks the directory, so
only one process can open it at a time — use a Qdrant server for shared access.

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

## Evals

`.github/workflows/evals.yml` runs on pull requests and pushes to `main` that
touch `gnews_agent/**`, `pyproject.toml` or the workflow, and on manual
dispatch. Thresholds live in one file, `gnews_agent/evals/thresholds.yaml`.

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

- **v0.1.2** — Packaging refresh: republish the README so the PyPI page matches main. No code changes.
- **v0.1.1** — Packaging refresh: PyPI page now matches the current README (sponsor block). No code changes.
- **v0.1.0** — Library + CLI + MCP server + Claude Code skill scaffold.
  End-to-end ingest → search → brief works against a real LLM key.
  83 unit + 24 integration tests pass.
- **v2 deferred** — DeepEval `FaithfulnessMetric`, Langfuse tracing,
  CI eval gate, story clustering, `get_entities` MCP tool,
  Telegram/Slack/Email alert channels, Qdrant backend,
  multi-language summaries.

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
