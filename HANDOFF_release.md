# HANDOFF — v0.2.0 README / claims (evals-v2)

Not committed, not tagged, not published.

## Blocked / needs you

1. CI run links: none were given in the prompt, and evals.yml has never run on GitHub.
   README says "CI runs: none linked yet". Paste links into README `### CI` and
   CLAIMS_EVIDENCE.md once runs exist.
2. Judge run (claim c) — needs, in env or .env:
   - record: `GNEWS_AGENT_LLM_PROVIDER`, `GNEWS_AGENT_LLM_MODEL` + `OPENAI_API_KEY` |
     `ANTHROPIC_API_KEY` | `GROQ_API_KEY` (current OPENAI_API_KEY returns 401)
   - judge: `EVAL_JUDGE_PROVIDER`, `EVAL_JUDGE_MODEL` + that provider's key (different family)
   Then: `gnews-agent eval record --limit 5 && gnews-agent eval run --limit 5` (cost check,
   abort full run if projection > 2 USD), full record/run, `gnews-agent eval gate`,
   `python -m gnews_agent.evals.readme_tables` (fills the eval-results table with run date,
   judge and generator model from latest.json).
3. Langfuse (claim f): `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` (+ `LANGFUSE_HOST` if not cloud),
   then `gnews-agent eval run --langfuse`.
4. Qdrant server test (claim b): `GNEWS_QDRANT_TEST_URL=http://localhost:6333`.

## Note
`.gitignore` has `*.md` with only `!README.md`: CLAIMS_EVIDENCE.md and this file are ignored.
Use `git add -f CLAIMS_EVIDENCE.md` if you want it committed. `uv.lock` (untracked, not mine)
already says gnews-agent 0.2.0.
