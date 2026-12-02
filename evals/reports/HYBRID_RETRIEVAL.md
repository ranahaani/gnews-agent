# Hybrid retrieval (G2): method, threshold choice, results

All numbers below come from two commands run on the frozen 60-article corpus
with `all-MiniLM-L6-v2` + Chroma (local, no API key):

```
python -m gnews_agent.evals.retrieval        # -> evals/reports/retrieval_hybrid.json
python -m gnews_agent.evals.hybrid_ablation  # -> evals/reports/hybrid_ablation.json
```

## What `search(mode="hybrid")` does

1. Vector branch: top `max(limit*3, limit)` vector hits, `country`/`language`
   pushed into the vector `where`, `days` applied after hydration.
2. Keyword branch: FTS5 BM25 top `max(limit*3, limit)` with the same filters in SQL.
   The query is sanitised (`fts_match_query`: `\w+` tokens, each double-quoted,
   joined with `OR`), so quotes, `*`, `NEAR(`, parentheses, column filters and
   SQL-looking text never raise.
3. Keyword candidates containing less than `KEYWORD_MIN_COVERAGE = 0.5` of the
   query's non-stopword tokens (Lucene English stop set) are dropped.
4. Reciprocal Rank Fusion (k=60) over the two rankings; the fused score is
   divided by the best possible value `2/(60+1)` and then goes through the
   existing recency blend (`0.7 * relevance + 0.3 * recency`).
5. Weak-vector fallback: when the best vector score is below
   `NewsMemoryConfig.vector_weak_threshold`, or the embedder or vector store
   raises, results are the keyword ranking with `search_mode="keyword_fallback"`.

`semantic=True/False` still works (aliases for `mode="semantic"/"keyword"`);
keyword mode does not touch the vector store and still tags `search_mode="keyword"`.

## Why plain RRF lost to semantic on paraphrases (root cause)

The first version did steps 1, 2, 4 and 5 only. Hybrid scored recall@5 0.567 /
MRR 0.343 on the paraphrase group, against 1.000 / 0.839 for semantic.

Measured with `hybrid_ablation` (means per query; candidate window 30 per branch):

| group | FTS candidates | also in vector top-30 | kept by coverage filter |
|---|---|---|---|
| retrieval lexical | 4.07 | 3.20 | 3.33 |
| retrieval paraphrase | 19.67 | 10.27 | 0 |
| dataset factual | 30 | 18.78 | 4.17 |

A paraphrase query shares almost no content words with its target, so the OR
query matches unrelated articles on common words ("the", "of", "community",
"daily"). On a 60-article corpus the 30-wide windows overlap heavily, and every
article present in both lists collects two RRF terms. The correct article,
often vector rank 1 but absent from the keyword list, gets `1/61 = 0.0164`,
less than an unrelated article at rank 5 in both lists (`2/65 = 0.0308`).

Ruled out by measurement. These three come from an ad-hoc diagnostic script that
reimplemented the fusion and is not in the repo; the committed ablation does not
reproduce them:
- Recency blend and normalisation: removing the blend or switching to min-max
  normalisation gave the same paraphrase numbers (0.567 / 0.343).
- RRF weighting: a vector weight of 2 gave paraphrase 0.600 / 0.405.
- Stopwords alone in the MATCH query gave 0.600 / 0.405.

## Coverage filter (minimum-should-match) sweep

`hybrid_ablation` sweeps `KEYWORD_MIN_COVERAGE` through the real
`NewsMemory.search(mode="hybrid")` with the fallback disabled. 0.0 is plain RRF.

| coverage | retrieval ALL R@5 / MRR | lexical | paraphrase | dataset ALL |
|---|---|---|---|---|
| 0.0 | 0.768 / 0.671 | 0.970 / 1.000 | 0.567 / 0.343 | 0.967 / 0.927 |
| 0.25 | 0.985 / 0.892 | 0.970 / 1.000 | 1.000 / 0.783 | 0.967 / 0.927 |
| 0.34 | 0.985 / 0.919 | 0.970 / 1.000 | 1.000 / 0.839 | 0.967 / 0.927 |
| **0.5** | **0.985 / 0.919** | **0.970 / 1.000** | **1.000 / 0.839** | **0.977 / 0.947** |
| 0.67 | 0.985 / 0.919 | 0.970 / 1.000 | 1.000 / 0.839 | 0.967 / 0.922 |
| 0.75 | 0.985 / 0.919 | 0.970 / 1.000 | 1.000 / 0.839 | 0.967 / 0.878 |
| 1.0 | 0.985 / 0.919 | 0.970 / 1.000 | 1.000 / 0.839 | 0.977 / 0.893 |

Retrieval results are flat from 0.34 to 1.0. 0.5 sits in the middle of that range
and is also the best value on the dataset.
**Caveat:** 0.5 was picked on these same eval sets. There is no held-out set, so
these are in-sample numbers.

## Weak-vector threshold

`VectorHit.score` from Chroma is `1 - squared L2 distance`. The collection uses
Chroma's default L2 space, so for unit vectors that is `2*cos - 1` (range
[-1, 1]), not cosine. The old code comment said "cosine distance" and is fixed.

Best vector score per query (`threshold_analysis` in `retrieval_hybrid.json`):

| group | n | min | median | max |
|---|---|---|---|---|
| lexical, vector misses (semantic R@5 < keyword R@5: lex03, 06, 07, 09, 13, 15) | 6 | -0.5834 | -0.4793 | 0.0819 |
| lexical, vector fine | 9 | -0.5991 | -0.3231 | -0.0452 |
| paraphrase | 15 | **-0.3106** | -0.1174 | 0.0710 |
| dataset (all) | 34 | -0.1819 | 0.4413 | 0.6471 |

Rule (`suggest_threshold`): the fallback must never fire on a query that needs
the vector branch (paraphrase and dataset queries). Take the weakest such query
(-0.3106) and the strongest lexical query below it (-0.3231), and use their
midpoint: **-0.3168**. The scores overlap, so no threshold separates "vector
missed" from "vector fine". 2 of the 6 vector-miss lexical queries (-0.2566,
0.0819) score above every paraphrase floor and can never trigger the fallback.

Outcome: the fallback fires on 9 of 15 lexical queries and on 0 paraphrase or
dataset queries. **It changes no metric** (hybrid and hybrid_fallback are
identical in every row) because, with the coverage filter, fused hybrid already
matches keyword on lexical queries. The margin to the nearest paraphrase query
is 0.0062. That is thin, and a different embedder needs a new measurement.

## Results (after)

| set / group | keyword | semantic | hybrid | hybrid + fallback |
|---|---|---|---|---|
| retrieval ALL | 0.485 / 0.508 | 0.879 / 0.859 | 0.985 / 0.919 | 0.985 / 0.919 |
| retrieval lexical | 0.970 / 1.000 | 0.759 / 0.880 | 0.970 / 1.000 | 0.970 / 1.000 |
| retrieval paraphrase | 0.000 / 0.016 | 1.000 / 0.839 | 1.000 / 0.839 | 1.000 / 0.839 |
| dataset ALL | 0.932 / 0.946 | 0.977 / 0.893 | 0.977 / 0.947 | 0.977 / 0.947 |

(recall@5 / MRR.) Compared with `retrieval_baseline.json`, the keyword rows went
from 0.294 / 0.300 (retrieval, 8 FTS syntax errors) and 0.000 / 0.000 (dataset,
34 errors) to the numbers above. All of that gain comes from query sanitisation.

What the data does and does not show:
- Hybrid is not better than semantic on paraphrases. It ties exactly, because
  the coverage filter removes every keyword candidate there, so hybrid reduces
  to the vector ranking.
- Hybrid is not better than keyword on lexical queries. It ties at 0.970 / 1.000.
- Hybrid is the only mode that is best or tied-best on every group. On dataset
  MRR it ties keyword (0.947 vs 0.946) and beats semantic (0.893).
- The synthesis group (6 queries) is where hybrid is better than either branch
  alone: R@5 0.925 vs 0.869 semantic and 0.836 keyword.
