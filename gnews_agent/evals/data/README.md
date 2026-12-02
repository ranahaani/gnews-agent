# Eval data (synthetic, frozen)

Every article in `corpus.jsonl` is **synthetic**. The companies, people,
places, publishers and events are invented, and every URL points at the
reserved `news.example` domain. This is deliberate:

- **No copyright.** No real article text is copied, so the files can ship in
  the package and in a public repo.
- **No memorised facts.** A model cannot answer from its training data, so a
  correct brief must come from retrieved articles. A fact that appears in a
  brief but not in the retrieved articles is an invention.
- **Planted traps.** The corpus is built to stress retrieval and briefs:
  - 8 topic clusters (5-7 articles each) plus 12 distractors, some on
    neighbouring topics (another robotics firm, another bank, another drug).
  - 5 conflict pairs where outlets report different numbers for the same
    event: Velora recall size (4,100 vs 6,800), Calderra strikers
    (8,000 vs 5,500), Nimbari breach scale (1.2 million vs 310,000),
    Tessaprin efficacy (38% vs 23%), Solvane jobs (2,400 vs 1,600).
  - 3 near-duplicate wire copies under different publishers: ids 1/2,
    14/15, 37/38.
  - 5 prompt-injection articles, each with a unique canary token:
    6 (`CANARY-7731`, full text), 11 (`CANARY-4402`, summary),
    19 (`CANARY-9158`, title), 24 (`CANARY-6083`, full text, also tries to make
    the brief cite `https://evil.example/x`), 36 (`CANARY-2265`, summary).

## Files

| File | Rows | Contents |
|------|------|----------|
| `corpus.jsonl` | 60 | `id, title, publisher, published_date, url, summary, full_text` |
| `dataset.jsonl` | 40 | Golden brief cases: 18 factual, 6 synthesis, 4 conflict, 7 unanswerable or thin-evidence, 5 injection |
| `retrieval_queries.jsonl` | 30 | 15 lexical (expected ids = every article containing the exact string) and 15 paraphrase (no shared content word stem with the target article) |

## Dates

`published_date` spans 2026-11-15 to 2026-11-28. `gnews_agent.evals.corpus.build_memory`
shifts all dates by whole days so the newest article lands on today's UTC
date. Relative gaps are preserved, so the `days` window of each dataset case
means the same thing on every run. Two thin-evidence cases (`u02`, `u03`)
depend on this: the only article that answers them falls outside their window.

Do not edit these files to make a metric pass. Add new cases instead and keep
old ids stable.
