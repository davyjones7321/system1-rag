# Jev Tournament Rerank Experiment (BEIR SciFact)

## Setup
- **Dataset:** BEIR SciFact (`test` split, 5,183 corpus docs), 50 queries sampled with `seed=42`.
- **Candidate generation (shared across all arms):** `BAAI/bge-small-en-v1.5`, top 300 per query (`candidate recall@300 = 1.0000`).
- **Arm A (Embeddings only):** Top-300 ranked by cosine similarity.
- **Arm B (Cross-Encoder):** `cross-encoder/ms-marco-MiniLM-L-6-v2` (`max_length=512`, `batch_size=32`, CPU `threads=8`) at depth 300, plus depth 100 (`B_cross_encoder_top100`).
- **Arm C (Jev Tournament):** `jev-1.13.0`, `GROUP_SIZE=10`, `THRESHOLD=0.5`, `PER_GROUP_CAP=3`, `FINAL_MAX=10`, `MAX_ROUNDS=3`, `seed=42`, `concurrency=8`, `max_jev_calls_per_query=100`.

## API Verification (`docs.typesafe.ai` vs Prompt)
- Official docs (`docs.typesafe.ai`) state `POST /v1/systemone` has **no hard limit on the number of questions** per request (only 64k tokens per request and 32k tokens per question).
- Live probe (`probe_jev.py`) against `jev-1.13.0` succeeded with **10, 15, 25, and 50** `noul` questions in a single request.

## Results (50 Queries)

```text
Queries: 50 | Candidate recall@300 (ceiling): 1.0000
Arm                        Recall@5  Recall@10    nDCG@10     Prec@5   Latency(s/q)
A_embeddings_only            0.6993     0.7760     0.6692     0.1600          0.037
B_cross_encoder              0.6853     0.7720     0.6578     0.1560         73.420
B_cross_encoder_top100       0.7053     0.8120     0.6725     0.1600         24.473
C_jev_tournament             0.8620     0.8620     0.7846     0.1960          5.292
```

### Jev Tournament Metrics
- **Calls per query:** `31.30` (total `1,565`; `160` cached from prior 5-query smoke test)
- **Results returned per query:** mean `4.34`, median `4.0`
- **Uncached latency per query:** `5.292 s/q` wall-clock (`n=45` uncached queries, `concurrency=8`), `36.880 s/q` sum of individual API call latencies
- **Input tokens per query:** `132,712.1` (total `6,635,605`)
- **Estimated cost per query:** `$0.005574` (`$0.2787` total at `$0.042 / 1M` input tokens)
- **Fallback events:** `3` total (`0.06` per query)
- **Call cap hits:** `0`

### Relevant Chunks Dropped Per Round
- **Round 1:** `5/59` dropped (`8.5%`), queries with >=1 drop: `4/50`
- **Round 2:** `4/18` dropped (`22.2%`), queries with >=1 drop: `3/15`
- **Round 3:** `1/3` dropped (`33.3%`), queries with >=1 drop: `1/4`

### Per-Query Rounds Reached & Survivors
- 1 round: 35 queries (survivors ranged from 1 to 10)
- 2 rounds: 11 queries (e.g., `[17, 5]`, `[18, 6]`, `[29, 9]`)
- 3 rounds: 4 queries (`qid=239`: `[66, 21, 6]`, `qid=185`: `[82, 25, 9]`, `qid=870`: `[50, 14, 6]`, `qid=975`: `[81, 24, 9]`)
(Full per-query list is in `results.json` under `jev_stats.per_query_rounds`.)

## Arm B Diagnosis Summary
`cross-encoder/ms-marco-MiniLM-L-6-v2` (trained on MS MARCO web search) relies on surface lexical overlap and scored lower than `BAAI/bge-small-en-v1.5` at depth 300 on scientific claim paraphrasing (e.g. `qid=239`, `doc_id=14079881` dropped from `embed_rank=2` to `ce_rank=116`). Restricting Arm B to depth 100 (`B_cross_encoder_top100`) improved Recall@10 to `0.8120` and nDCG@10 to `0.6725` by pruning false positives from ranks 101–300, though Jev still outperformed both (`Recall@10=0.8620`, `nDCG@10=0.7846`, `Prec@5=0.1960`).

## Unit Tests
`pytest -v`: 7 passed in 0.21s (`test_tournament.py`, fake scorer, no network).
