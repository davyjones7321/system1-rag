# 100-Query Production RAG Benchmark Report (RGB: Traditional Cross-Encoder vs. RAG-Jev)

* **Dataset:** `data/rgb_100/` (`100` queries sampled with `seed=42` from RGB `en_refine.json`: `70` answerable + `30` unanswerable negative-rejection; `2,423` pooled passages).
* **Shared Stage-1:** `HybridIndex` (`BAAI/bge-small-en-v1.5` + Okapi BM25 via RRF, `top_n=40`, `avg_latency=183.2 ms/q`, `Recall@40=0.9774`).
* **Arm A (Traditional RAG):** `cross-encoder/ms-marco-MiniLM-L-6-v2` (top-8) → `gemini-3.5-flash-lite`.
* **Arm B (RAG-Jev, Uncached):** `jev-1.13.0` (`threshold=0.85`, 1-round parallel, `use_cache=False`) → `gemini-3.5-flash-lite`.

---

## Reading 1: Retrieval & Reranking (Zero LLM Calls)

| Metric | Stage-1 Hybrid (`top-40`) | Arm A: Cross-Encoder (`MiniLM`) | Arm B: Jev (`jev-1.13.0`, Uncached) | Delta (Jev vs. CE) |
| :--- | :---: | :---: | :---: | :--- |
| **Recall@5** | — | `0.4752` | **`0.5845`** | **+10.93 pts** |
| **Recall@8** | `0.5694` | `0.6766` | **`0.7434`** | **+6.68 pts** |
| **nDCG@8** | — | `0.8166` | **`0.9102`** | **+9.36 pts** |
| **Precision@5** | — | `0.7543` | **`0.9086`** | **+15.43 pts** |
| **Rerank Latency** | `183.2 ms/q` | `7,693.0 ms/q` (`7.69s`) | **`1,457.4 ms/q` (`1.46s`)** | **5.3x faster** |
| **Pre-LLM Gate (Unanswerable)** | — | `0.0%` (no gate) | **`73.3%` (`22/30` blocked)** | Saves 22 LLM calls |
| **False Refusal (Answerable)** | — | `0.0%` | **`0.0%` (`0/70`)** | Zero good queries lost |
| **Jev Cost (100 queries)** | — | — | `\$0.0443` (`400` calls, `1.05M` tokens) | `\$0.00044/query` |

---

## Reading 2: Final Answer Quality (`gemini-3.5-flash-lite`)

| Metric | Arm A: Cross-Encoder → LLM | Arm B: Jev Gate → LLM | Delta (Jev vs. CE) |
| :--- | :---: | :---: | :--- |
| **Answerable Accuracy (`70` queries)** | `0.9714` (`68/70`) | `0.9571` (`67/70`) | Comparable (`-1` query) |
| **Answerable Token F1** | `0.2377` | **`0.2378`** | Tied |
| **Negative Rejection (`30` unanswerable)** | `0.4000` (`12/30`) | **`0.7333` (`22/30`)** | **+33.3 pts** *(vs. ~45% RGB paper ceiling)* |
| **Hallucination Rate (Unanswerable)** | `0.6000` (`18/30`) | **`0.2667` (`8/30`)** | **2.25x fewer hallucinations** |
| **LLM Calls Executed** | `100` (`0` skipped) | **`78` (`22` skipped)** | **22% LLM cost saved** |
| **Avg LLM Latency (when called)** | `2,628.4 ms/q` | **`2,334.2 ms/q`** | Faster due to cleaner context |

---

## Raw Artifacts
* Reading 1 Summary: [rgb100_reading1_retrieval.json](rgb100_reading1_retrieval.json)
* Reading 2 Summary: [rgb100_reading2_answers.json](rgb100_reading2_answers.json)
