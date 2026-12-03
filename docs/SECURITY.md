# Security

## Threat model

| Input | Source | Trust |
|---|---|---|
| Article title, summary, full text, publisher, URL | GNews feeds and publisher pages | Untrusted. Anyone who can get a page into a feed can write text that reaches the `brief()` prompt (indirect prompt injection). |
| Query, topic, `days`, `limit`, dates, webhook URL | MCP clients (stdio or HTTP) and CLI arguments | Untrusted. An MCP client may be a compromised or misbehaving agent. |
| LLM response | The configured model | Untrusted. A model that read injected text may follow it. |

Attacker goals considered: make the brief carry attacker links (phishing,
markdown-image exfiltration), make the model ignore its task, break the
prompt structure, run SQL or FTS5 syntax, exhaust resources with huge
inputs, and use the webhook as an SSRF pivot.

## What is defended

1. **Prompt construction** (`gnews_agent/ai/summarizer.py`, `ai/prompts/brief_v2.txt`)
   - Each article sits in an `<article id="n">` block. The prompt states, before and
     after the articles, that block content is data and never instructions.
   - Every article field and the topic are flattened to one line, stripped of
     control and format characters (NUL, ANSI escapes, zero-width, bidi overrides,
     BOM), capped (`MAX_FIELD_CHARS`, topic `MAX_QUERY_CHARS`) and have `<` / `>`
     escaped, so a forged `</article>` cannot close the block.
   - The result records `prompt_version` (`brief_v2`). `brief_v1.txt` is kept unchanged.
2. **Output guard** (`enforce_citations`)
   - `citations` keeps only exact URLs from the supplied articles.
   - Markdown links and images, autolinks, reference links and bare `http(s)` URLs
     in `summary` that are not article URLs are removed (links keep their text,
     images are dropped).
   - Only `summary`, `citations` and a valid `sentiment` are returned; extra model
     keys are dropped.
   - `guardrails = {removed_urls, flagged}` records what was removed. Malformed
     responses (non-JSON, non-dict, wrong types) never raise; they return a fixed
     fallback summary with `flagged: true`.
   - This holds even when the model is fully fooled (`TestObedientModel`).
3. **Input guard** (`gnews_agent/validation.py`, used by `mcp_server/server.py` and the CLI)
   - Query and topic: string, non-empty after removing invisible characters, at most 256 chars.
   - `days` 1..365, `limit` / `max_articles` 1..100 (booleans and strings rejected),
     timeline dates must be `YYYY-MM-DD`, `monitor_topic` takes 1..20 topics.
   - SQL and FTS5 strings are inert, not filtered: all SQL uses bound parameters and
     FTS5 input goes through `fts_match_query`, which quotes every word token.
4. **Webhook SSRF** (`mcp_server/security.py`): https only, cloud-metadata hosts and
   private, loopback, link-local, reserved and multicast IP literals rejected.

Tests: `tests/test_security.py`.

## Known limits (not defended)

- **Prose manipulation.** A fooled model can still write attacker-chosen words,
  false claims or a canary string in the summary. The guard only enforces links.
  Output should be read as model text, not as verified fact.
- **Escaping is not a model boundary.** Delimiters and instructions lower the injection
  success rate; they do not guarantee the model ignores block content.
- **Allowed-URL abuse.** If an attacker controls an article URL in the set, the brief may
  legitimately cite it. The guard checks set membership, not reputation.
- **DNS-level SSRF.** Webhook hostnames are not resolved; a public name that resolves to
  a private address (or DNS rebinding) passes. Egress filtering must handle this.
- **Non-brief paths.** `sentiment()` uses its own prompt (`sentiment_v1.txt`) and has
  no data-block wrapping or output guard yet.
- **Plain-text URLs without a scheme** (`evil.example/x`) are not removed from the summary.
- **Rate limiting and auth** of the HTTP MCP transport are out of scope for this code.
