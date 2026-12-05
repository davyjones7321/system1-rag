---
title: System-1 RAG (Jev + LLM)
emoji: ⚡
colorFrom: blue
colorTo: indigo
sdk: gradio
app_file: app.py
pinned: false
---

# RAG-Jev: System 1 Retrieval + System 2 Generation

An open-source, drop-in RAG pipeline that replaces traditional cross-encoder rerankers and noisy LLM filtering with **TypeSafe's System 1 model (Jev)** as a fast, calibrated gatekeeper, followed by your choice of **System 2 LLM** (`OpenAI`, `Gemini`, `Anthropic`, or any OpenAI-compatible endpoint).

Clone the repo, drop two API keys into `.env`, point to your local documents or vector database (`Qdrant` / `Chroma`), and start answering questions.

---

## Architecture

1. **Stage 1 (Retriever):** Local hybrid search (Okapi BM25 + dense embeddings via RRF) or external Vector DB (`Qdrant` / `Chroma`), with fail-closed ACL pre-filtering.
2. **Stage 2 (Jev Parallel Gate):** Evaluates top-$N$ candidates in **1 parallel wave** (`~0.1–1.4s`), filtering out irrelevant or unsafe chunks and **short-circuiting** before the LLM if nothing clears the confidence bar.
3. **Stage 3 (System 2 LLM):** Generates a grounded, cited (`[1]`, `[2]`) answer from only the verified chunks.

*(For a full deep-dive with diagrams, see [GUIDE.md](GUIDE.md).)*

---

## 60-Second Quickstart

### 1. Clone & Install
```bash
git clone https://github.com/davyjones7321/system1-rag.git
cd system1-rag
pip install -e ".[docs]"
cp .env.example .env
```

### 2. Add Your Two Keys in `.env`
```env
TYPESAFE_API_KEY=your_typesafe_api_key_here
LLM_PROVIDER=gemini
LLM_MODEL=gemini-3.5-flash-lite
GEMINI_API_KEY=your_gemini_api_key_here
```

### 3. Point to Local Docs or a Vector DB
* **Option A — Local folder (`.txt`, `.md`, `.pdf`, `.docx`, `.jsonl`):**
  ```env
  VECTOR_DB_PROVIDER=local
  RAG_DATA_DIR=./your_docs
  RAG_INDEX_DIR=./your_index
  ```
  Start the FastAPI server (builds and persists the index once at startup):
  ```bash
  uvicorn rag.api:app --host 0.0.0.0 --port 8000
  ```

* **Option B — External Vector DB (`Qdrant` or `Chroma`):**
  ```env
  VECTOR_DB_PROVIDER=qdrant
  QDRANT_URL=http://localhost:6333
  QDRANT_COLLECTION=rag_chunks
  ```
  Then start `uvicorn rag.api:app --port 8000` and query `POST /query`:
  ```bash
  curl -X POST http://localhost:8000/query \
    -H "Content-Type: application/json" \
    -d '{"query": "What is our refund policy?", "user_acls": ["public"]}'
  ```

* **CLI (Single Query):**
  ```bash
  rag-jev --data ./your_docs --query "Your question" --provider gemini --model gemini-3.5-flash-lite
  ```

---

## Measured Benchmarks

### 1. 200-Query GPU Reranker Showdown (RGB, Uncached)
`200` unseen RGB queries (`140` answerable + `60` unanswerable, `4,823` pooled passages) on Kaggle T4 GPU (`cuda`, `fp16` for `BAAI/bge-reranker-v2-m3`):

| Metric | `BAAI/bge-reranker-v2-m3` (T4 GPU) | Jev (`jev-1.13.0`, `threshold=0.85`, No GPU) |
| :--- | :---: | :---: |
| **Precision@5** | `0.8743` | **`0.8743`** *(tie)* |
| **Recall@5** | `0.6114` | **`0.6089`** |
| **nDCG@8** | `0.8983` | **`0.8847`** |
| **Latency (per query)** | `489.7 ms` | **`98.6 ms`** *(5.0x faster)* |
| **Pre-LLM Rejection (Unanswerable)** | `0.0%` | **`70.0%` (`42/60` blocked)** |
| **False Refusals (Answerable)** | `0.0%` | **`0.0%` (`0/140`)** |

### 2. 100-Query End-to-End QA (RGB + `gemini-3.5-flash-lite`)
Full comparison in [eval/BENCHMARK_100_REPORT.md](eval/BENCHMARK_100_REPORT.md):
* **Answerable Accuracy (`70` queries):** `95.7%` (`67/70`) vs. `97.1%` (`68/70`) for Cross-Encoder.
* **Negative Rejection (`30` unanswerable):** **`73.3%` (`22/30`)** vs. `40.0%` (`12/30`) for Cross-Encoder (**2.25x fewer hallucinations**, **22% LLM calls skipped**).

### 3. Additional Benchmarks
* **BEIR SciFact (50 queries, Retrieval):** 1-round parallel Jev (`top-40`) hit **`nDCG@10 = 0.7583`** at **`0.882 s/q`** vs. `ms-marco-MiniLM-L-6-v2` (`0.6725` at `24.473 s/q` — **27.7x faster**).
* **FRAMES (13 multi-hop queries, Uncached, `--include-clue --final-max 12`):** **`90.4%` `Recall@12`**, `0%` false refusals, **`53.8%` (`7/13`)** end-to-end with `gemini-3.5-flash-lite`.

---

## Project Layout

* `rag/` — Core pipeline (`models.py`, `ingest.py`, `retriever.py`, `vector_store.py`, `jev_client.py`, `jev_reranker.py`, `generator.py`, `multihop.py`, `pipeline.py`, `api.py`)
* `eval/` — End-to-end evaluation & benchmark scripts (`e2e_eval.py`, `benchmark_100.py`, `kaggle_200_rerank.py`, `prepare_frames.py`)
* `tests/` — Unit & integration test suite (`pytest -v`)
