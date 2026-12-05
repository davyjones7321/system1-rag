# The Complete Guide to Production RAG (Traditional vs. System 1 + System 2 with Jev)

This guide explains **everything** about how a production Retrieval-Augmented Generation (RAG) system works from raw text to final answer—first **without Jev (traditional RAG)**, and then **with Jev (System 1 + System 2 RAG)** as built in this repository.

---

## 1. Why RAG Exists (The Open-Book Exam Analogy)

A Large Language Model (LLM) like Gemini, GPT-4, or Claude is like a smart student taking a **closed-book exam**:
* It only knows what was in its training data (stale cutoff date).
* It knows **nothing** about your private company PDFs, database records, or internal policies.
* If you ask it a question about your private data, it will either refuse or **hallucinate** (confidently invent a plausible-sounding lie).

**RAG turns the closed-book exam into an open-book exam.**
Instead of asking the LLM to memorize your data, a search engine finds the exact relevant paragraphs from your documents first, hands them to the LLM, and says: *"Answer the user's question using ONLY these paragraphs, and cite where each fact came from."*

---

## 2. How Traditional Production RAG Works (Without Jev)

A production RAG system is not one script—it is **two separate pipelines**:
1. **The Offline Pipeline (Ingestion & Indexing):** Runs in the background whenever documents are added or updated.
2. **The Online Pipeline (Query & Generation):** Runs in real time when a user asks a question (typically with a `1–3 second` latency budget).

```mermaid
flowchart TB
    subgraph Offline["1. Offline Ingestion Pipeline"]
        D["Raw Docs (PDF, DOCX, MD, DB)"] --> P["Parser & Cleaner"]
        P --> C["Chunker (300-word windows + overlap)"]
        C --> M["Attach Metadata & ACL Tags"]
        M --> E["Embedding Model (Dense Vectors)"]
        M --> B["BM25 Tokenizer (Sparse Keywords)"]
        E --> VDB["Vector DB / Index"]
        B --> KDB["Keyword Index"]
    end

    subgraph Online["2. Online Query Pipeline (Traditional RAG)"]
        Q["User Query"] --> HS["Pre-Filtered Hybrid Search (BM25 + Vector + ACLs)"]
        VDB --> HS
        KDB --> HS
        HS -->|"Top 50-100 Candidates"| CE["Cross-Encoder Reranker (Slow, Pairwise)"]
        CE -->|"Top 5-10 Chunks"| CA["Context Assembly + Prompt"]
        CA --> LLM["System-2 LLM (Generates Cited Prose)"]
        LLM --> A["Final Answer + Citations"]
    end
```

### Step-by-Step: Traditional RAG (No Jev)

#### A. Offline (Preparing Your Knowledge Base)
1. **Parsing:** Extract clean text from messy files (PDF pages, Word paragraphs and tables, Markdown, JSON).
2. **Chunking:** An LLM cannot read a 200-page PDF on every question. You split documents into small pieces (**chunks**, e.g., `300` words) with a small **overlap** (`50` words) so sentences or ideas split across a boundary aren't lost.
   * *Note:* Chunking is pure text-splitting logic—it does **not** use an AI model.
3. **Dual Representation (Why One Search Method Isn't Enough):**
   * **Dense Embeddings (Meaning Search):** An embedding model (like `BAAI/bge-small-en-v1.5`) converts each chunk into a list of numbers (e.g., 384 floats). Texts with similar *meaning* sit close together in vector space—so `"cardiac arrest"` matches `"heart attack"` even though they share zero words.
   * **Sparse / BM25 (Exact Keyword Search):** Embeddings are bad at exact IDs, part numbers, names, or error codes (e.g., `ERR_502_TIMEOUT` or `QID-239`). BM25 counts exact word matches and rarity (IDF).
4. **Metadata & Access Control Lists (ACLs):** Every chunk is tagged with who is allowed to read it (e.g., `public` vs. `hr_admin` vs. `engineering`).

#### B. Online (Answering a User Question)
1. **ACL Pre-Filtering:** Before scoring anything, filter out chunks the user isn't allowed to see. **Never** retrieve unauthorized chunks and hope the LLM ignores them.
2. **Hybrid Search + Reciprocal Rank Fusion (RRF):** Run Vector Search and BM25 in parallel. Combine their rankings using RRF:
   $$\text{RRF}(d) = \frac{1}{k + \text{rank}_{\text{BM25}}(d)} + \frac{1}{k + \text{rank}_{\text{vector}}(d)}$$
   This gives you the **top 40–100 candidate chunks** in `~20–50ms`.
3. **Cross-Encoder Reranking (Traditional Stage 2):**
   * *Why Stage 1 isn't enough:* Embedding models compress an entire 300-word chunk into one vector before ever seeing the query. That loses fine-grained detail.
   * *How a Cross-Encoder works:* A model like `cross-encoder/ms-marco-MiniLM-L-6-v2` reads `[Query + Chunk]` **together** for every candidate, one pair at a time, and outputs a relevance score.
   * *The problem in production:* Cross-encoders are **slow on CPU** (`24.4s` for 100 docs in our SciFact test) and struggle with paraphrasing or complex reasoning.
4. **Generation (System 2 LLM):** Stuff the top `5–10` reranked chunks into a prompt, instruct the LLM to answer *only* from those chunks, and stream the answer back.
   * *The problem in production:* If **none** of the retrieved chunks actually contain the answer, traditional LLMs often get tricked by on-topic "distractor" chunks and **hallucinate an answer anyway** (in the RGB paper, even top LLMs failed negative rejection >55% of the time).

---

## 3. How System 1 + System 2 RAG Works (With Jev)

In **RAG-Jev**, we replace the slow Cross-Encoder and blind LLM context-stuffing with **Jev** (TypeSafe AI's System 1 model).

### What Is a "System 1" Model vs. a "System 2" Model?
* **System 1 (Jev):** Does **not** write sentences, stories, or code. It takes a `state` (the query + chunks) and typed `questions` (`noul` = 0–1 probability, `choice` = categorical pick, `score` = rubric) and returns **calibrated, structured decisions** in parallel.
* **System 2 (LLM — Gemini, GPT, Claude):** Generates natural-language prose, explains, summarizes, and formats citations.

```mermaid
flowchart LR
    U["User Query"] --> S1["Stage 1: Hybrid Search (BM25 + Dense + ACL Pre-Filter)"]
    S1 -->|"Top 40-50 Chunks (~50ms)"| J["Stage 2: Jev 1-Round Parallel Wave (4-5 calls x 10 chunks)"]
    J -->|"Calibrated noul scores (~1.0s)"| G{"Confidence Gate"}
    G -->|"0 chunks >= threshold"| SC["Short-Circuit: Deterministic 'Not Found' (LLM Skipped!)"]
    G -->|"1..FINAL_MAX chunks pass"| LLM["Stage 3: System 2 LLM (Grounded + Cited Answer)"]
    J -.->|"Timeout / Error"| FB["Fallback: Top-k Stage-1 Chunks"]
    FB --> LLM
```

### What Jev Changes in Practice
1. **1-Round Parallel Fan-Out (`~1.0s`):** Instead of scoring 100 chunks sequentially on CPU (`24.4s`), we split the top 40–50 chunks into groups of 10 and fire **all 4–5 Jev requests at the exact same time**. Total wait time is ~1 second.
2. **Pre-LLM Confidence Gate (`short_circuit`):** If zero chunks pass `jev_threshold`, we **do not call the LLM at all**. You save money, save rate-limit quota, and eliminate hallucinations on missing information.
3. **Multi-Axis Filtering in One Call:** Alongside relevance (`q_i`), Jev can check safety/PII/prompt-injection (`s_i`) and multi-hop clues (`c_i`) in the **same** API call.
4. **Clean, Minimal Context for the LLM:** Instead of forcing `FINAL_MAX` noisy chunks into the LLM, Jev passes only the chunks that actually cleared the bar (e.g., 3–5 chunks on single-hop queries).

---

## 4. From Raw Text to Final Answer: Mapped to This Repo

Here is the exact journey of data through the files in this codebase:

```mermaid
sequenceDiagram
    participant User
    participant API as rag/api.py or rag/pipeline.py
    participant Ret as rag/retriever.py or rag/vector_store.py
    participant Jev as rag/jev_client.py + rag/jev_reranker.py
    participant LLM as rag/generator.py

    User->>API: POST /query {"query": "...", "user_acls": ["eng"]}
    API->>Ret: search(query, top_n=40, user_acls={"eng"})
    Ret-->>API: Top 40 ScoredChunks (BM25 + Dense RRF, ACL-filtered)
    API->>Jev: rerank_and_gate(query, candidates, scorer, config)
    Note over Jev: Fires 4 parallel HTTP calls (10 chunks each) to /v1/systemone
    Jev-->>API: GateResult (pass | short_circuit | fallback)
    alt Gate == short_circuit
        API-->>User: "No supporting information found in the knowledge base."
    else Gate == pass or fallback
        API->>LLM: generate_answer(query, gate.chunks, config)
        LLM-->>API: Grounded answer with [1], [2] citations
        API-->>User: QueryResponse JSON (answer, citations, latency, gate_decision)
    end
```

### Every Module and Its Exact Job

| File | Role in the Pipeline |
| :--- | :--- |
| [rag/models.py](rag/models.py) | Core typed data shapes: `Chunk`, `ScoredChunk`, `GateDecision`, `GateResult`, `RagResponse`, `PipelineConfig`. |
| [rag/ingest.py](rag/ingest.py) | Loads `.txt`, `.md`, `.pdf`, `.docx`, `.jsonl` and splits text into overlapping word-window `Chunk`s. |
| [rag/retriever.py](rag/retriever.py) | Built-in `HybridIndex` (Okapi BM25 + dense cosine similarity + RRF + ACL pre-filtering + atomic `save`/`load`). |
| [rag/vector_store.py](rag/vector_store.py) | Pluggable `Retriever` protocol + `QdrantRetriever` (REST) and `ChromaRetriever` adapters. |
| [rag/jev_client.py](rag/jev_client.py) | Calls TypeSafe `POST /v1/systemone` with optional disk caching, `429`/`529` backoff, and `direct` / `clue` / `safety` `noul` questions. |
| [rag/jev_reranker.py](rag/jev_reranker.py) | Runs 1-round parallel Jev scoring, enforces timeouts, filters unsafe/low-scoring chunks, and outputs `pass`, `short_circuit`, or `fallback`. |
| [rag/generator.py](rag/generator.py) | Provider-agnostic System-2 LLM caller (`openai`, `gemini`, `anthropic`) with `429` retry and strict `[1]..[k]` citation prompting. |
| [rag/multihop.py](rag/multihop.py) | Optional Pattern 2 (query decomposition) and Pattern 3 (iterative Hop-2 follow-up search). |
| [rag/pipeline.py](rag/pipeline.py) | Orchestrates Stage 1 → Stage 2 → Stage 3 (`run_query`) and provides the CLI (`rag-jev`). |
| [rag/api.py](rag/api.py) | FastAPI HTTP server (`GET /health`, `POST /query`) loading the index once at startup and offloading queries to worker threads. |
| [eval/e2e_eval.py](eval/e2e_eval.py) | Separate evaluation harness recording per-stage latencies, token costs, `Recall@k`, abstention accuracy, and answer quality. |

---

## 5. Models Used & What Each One Does

| Component | Model / Algorithm | Runs Where | Why It's Used |
| :--- | :--- | :--- | :--- |
| **Chunker** | Word-window (`300` words, `50` overlap) | Local Python | Predictable chunk sizes so Jev batches stay well below the `32k` per-question / `64k` per-request token limits. |
| **Keyword Search** | Okapi BM25 | Local Python/NumPy | Exact-match lexical search for names, IDs, dates, and rare terms. |
| **Embedding Model** | `BAAI/bge-small-en-v1.5` | Local CPU/GPU | Fast `384`-dim semantic vectors for Stage-1 meaning search. |
| **Traditional Reranker** *(replaced)* | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Local CPU | Pairwise relevance scoring; accurate on MS MARCO web text, slow on CPU (`24.4s` for 100 docs). |
| **System 1 Gatekeeper** | `jev-1.13.0` (TypeSafe AI) | TypeSafe Cloud API | Calibrated `noul` probabilities (`0.0–1.0`) in 1 parallel wave (`~1.0s`). |
| **System 2 Verbalizer** | `gemini-3.5-flash-lite` / `gpt-4o-mini` / `claude` | LLM Cloud API | Synthesizes fluent, cited answers from Jev's surviving chunks. |

---

## 6. What Our Benchmarks Proved (Real Numbers From This Repo)

### A. Retrieval & Reranking — BEIR SciFact (50 Queries)
* **Embeddings only (`bge-small`):** `nDCG@10 = 0.6692` (`0.037 s/q`)
* **Cross-Encoder (`ms-marco-MiniLM`, Top-100):** `nDCG@10 = 0.6725` (`24.473 s/q`)
* **Jev 1-Round Parallel (Top-40):** **`nDCG@10 = 0.7583`** (**`0.882 s/q`**, `4` calls/q, `\$0.000724/q`)
  → **+8.6 `nDCG@10` points higher** and **27.7x faster** than the cross-encoder.
* **Jev 3-Round Tournament (Top-300, archived in `tourment/`):** `nDCG@10 = 0.7846` (`5.292 s/q`, `31.3` calls/q, `\$0.005574/q`)
  → Tournament gains `+0.026` `nDCG@10` at **6x higher latency** and **7.7x higher cost**, making 1-round parallel the clear winner for online RAG.

### B. Single-Hop QA + Distractors — RGB (40 Queries: 30 Answerable, 10 Unanswerable)
* **Stage-1 `Recall@40`:** `0.9938` (`50 ms/q`)
* **Answerable Accuracy (`gemini-3.5-flash-lite`):** **`96.7%` (`29/30`)** substring match even with `1,006` pooled distractor passages.
* **Negative Rejection (Abstention):** Tightening Jev's question from *"relevant"* (`0.5`) to *"directly contains the specific answer"* (`0.85`) raised `abstention_accuracy` from `0.750` → **`0.825`** (`0%` false refusals on answerable queries) and skipped `3/10` unanswerable LLM calls before Gemini ran.

### C. Multi-Hop Detective QA — FRAMES (Uncached, `gemini-3.5-flash-lite`)
* **Lesson 1 (Direct-Only Question Too Strict for Multi-Hop):** Asking `"Does chunk i directly contain the specific answer?"` dropped `Recall@8` to `25.5%` and caused `44.4%` false refusals, because no single Wikipedia article holds the whole multi-hop answer.
* **Lesson 2 (Pattern 1 — Dual Direct + Clue Scoring, `--include-clue --final-max 12`):** Adding a second `noul` question (`"Does chunk i provide a relevant clue, entity, or partial fact..."`) in the **same** 1-round wave lifted uncached `Recall@12` to **`90.4%`**, cut false refusals to **`0.0%`**, and raised end-to-end accuracy from `11.1%` (`2/18`) → **`53.8%` (`7/13`)** at **`1.12s`** Jev latency.
* **Lesson 3 (Thinking Models vs. Interactive Latency):** Testing `gemini-3.8-flash` hit `30.0s` `ReadTimeout` on `11/13` queries—proving that slow thinking models belong in offline batch jobs, not real-time online RAG.

---

## 7. What Full Enterprise Scale Adds Beyond This Open-Source Core

This repo gives you the complete, production-structured core. When scaling to tens of thousands of users or millions of documents, teams typically add:
1. **Change Data Capture (CDC) / Sync Workers:** Webhooks from Notion, Google Drive, or S3 to upsert/delete changed chunks automatically instead of rebuilding indexes.
2. **Distributed Cache (Redis):** Replacing local disk `jev_cache/` so multiple API replicas share cached Jev decisions.
3. **SSE Token Streaming:** Streaming System-2 LLM tokens to the browser as they arrive so perceived latency drops under `1.5s`.
4. **Production Observability:** Shipping `eval/e2e_eval.py`-style traces (`stage1_ms`, `jev_ms`, `gate_decision`, `llm_ms`, user feedback) to OpenTelemetry, Langfuse, or Arize Phoenix.
