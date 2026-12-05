"""Self-contained Kaggle GPU benchmark: BAAI/bge-reranker-v2-m3 vs. Jev (200 RGB queries, no LLM).

Usage in a Kaggle GPU Notebook (with T4/P100 GPU enabled):
1. Upload `data/rgb_200/corpus/corpus.jsonl` and `data/rgb_200/queries.jsonl` as a Kaggle Dataset
   (or clone this repo).
2. Add `TYPESAFE_API_KEY` to Kaggle Secrets (Add-ons -> Secrets).
3. Run:
   !pip install -q sentence-transformers
   !python kaggle_200_rerank.py --corpus /kaggle/input/rgb-200/corpus.jsonl --queries /kaggle/input/rgb-200/queries.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import requests
import torch
from sentence_transformers import CrossEncoder, SentenceTransformer

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        tokenized = [_tokenize(d) for d in docs]
        self.n = len(tokenized)
        self.lens = np.array([len(t) for t in tokenized], dtype=np.float64)
        self.avgdl = float(self.lens.mean()) if self.n else 1.0
        self.tf = [Counter(t) for t in tokenized]
        df: Counter[str] = Counter()
        for c in self.tf:
            df.update(c.keys())
        self.idf = {t: math.log((self.n - f + 0.5) / (f + 0.5) + 1.0) for t, f in df.items()}

    def score(self, query: str) -> np.ndarray:
        q_toks = _tokenize(query)
        scores = np.zeros(self.n, dtype=np.float64)
        for idx, counts in enumerate(self.tf):
            dl = self.lens[idx]
            s = 0.0
            for t in q_toks:
                f = counts.get(t, 0)
                if f:
                    s += self.idf.get(t, 0.0) * (f * (self.k1 + 1.0)) / (
                        f + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl)
                    )
            scores[idx] = s
        return scores


def _get_typesafe_key() -> str:
    key = os.environ.get("TYPESAFE_API_KEY")
    if key:
        return key
    try:
        from kaggle_secrets import UserSecretsClient

        key = UserSecretsClient().get_secret("TYPESAFE_API_KEY")
        if key:
            return key
    except Exception:
        pass
    raise RuntimeError("Set TYPESAFE_API_KEY in environment or Kaggle Secrets.")


def _jev_score_group(
    session: requests.Session,
    api_key: str,
    query: str,
    texts: list[str],
    model: str = "jev-1.13.0",
) -> tuple[list[float], int]:
    numbered = "\n\n".join(f"[{i}] {t}" for i, t in enumerate(texts, start=1))
    payload = {
        "model": model,
        "state": f"Query: {query}\n\nChunks:\n{numbered}",
        "questions": {
            f"q_{i}": {
                "type": "noul",
                "instructions": f"Does chunk {i} directly contain the specific answer to the query?",
            }
            for i in range(1, len(texts) + 1)
        },
    }
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    for attempt in range(5):
        resp = session.post(
            "https://api.typesafe.ai/v1/systemone",
            headers=headers,
            json=payload,
            timeout=30.0,
        )
        if resp.status_code == 200:
            data = resp.json()
            scores = [float(data["answers"][f"q_{i}"]["noul"]) for i in range(1, len(texts) + 1)]
            tokens = int(data.get("usage", {}).get("input_tokens", 0))
            return scores, tokens
        if resp.status_code in (429, 529, 500, 502, 503, 504):
            time.sleep(float(resp.headers.get("Retry-After") or (2**attempt)))
            continue
        raise RuntimeError(f"Jev HTTP {resp.status_code}: {resp.text[:300]}")
    raise RuntimeError("Jev exhausted retries.")


def recall_at_k(ranked_ids: list[str], gold: set[str], k: int) -> float:
    return len(gold & set(ranked_ids[:k])) / len(gold) if gold else 0.0


def precision_at_k(ranked_ids: list[str], gold: set[str], k: int) -> float:
    return sum(1 for d in ranked_ids[:k] if d in gold) / k if k > 0 else 0.0


def ndcg_at_k(ranked_ids: list[str], gold: set[str], k: int) -> float:
    if not gold:
        return 0.0
    seen: set[str] = set()
    dcg = 0.0
    for i, did in enumerate(ranked_ids[:k]):
        if did in gold and did not in seen:
            seen.add(did)
            dcg += 1.0 / math.log2(i + 2)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(gold), k)))
    return dcg / idcg if idcg > 0 else 0.0


def mean(xs: list[float]) -> float:
    return round(sum(xs) / len(xs), 4) if xs else 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, default=Path("data/rgb_200/corpus/corpus.jsonl"))
    parser.add_argument("--queries", type=Path, default=Path("data/rgb_200/queries.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("rgb200_sota_summary.json"))
    parser.add_argument("--threshold", type=float, default=0.85)
    args = parser.parse_args()

    api_key = _get_typesafe_key()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    corpus = [json.loads(l) for l in args.corpus.open("r", encoding="utf-8") if l.strip()]
    queries = [json.loads(l) for l in args.queries.open("r", encoding="utf-8") if l.strip()]
    doc_ids = [d["_id"] for d in corpus]
    doc_texts = [d["text"] for d in corpus]

    print(f"Indexing {len(doc_texts)} passages (BM25 + bge-small-en-v1.5)...")
    bm25 = BM25(doc_texts)
    embedder = SentenceTransformer("BAAI/bge-small-en-v1.5", device=device)
    doc_embs = embedder.encode(doc_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    q_embs = embedder.encode([q["query"] for q in queries], batch_size=32, normalize_embeddings=True, show_progress_bar=False)

    print("Loading BAAI/bge-reranker-v2-m3...")
    model_kwargs = {"torch_dtype": torch.float16} if device == "cuda" else {}
    bge_reranker = CrossEncoder("BAAI/bge-reranker-v2-m3", device=device, max_length=512, model_kwargs=model_kwargs)
    session = requests.Session()

    bge_lat, jev_lat = [], []
    bge_rec5, bge_rec8, bge_ndcg8, bge_prec5 = [], [], [], []
    jev_rec5, jev_rec8, jev_ndcg8, jev_prec5 = [], [], [], []
    jev_tokens = 0
    ans_sc, unans_sc, unans_total = 0, 0, 0

    for idx, q in enumerate(queries):
        q_text = q["query"]
        gold = set(q.get("gold_doc_ids") or [])
        answerable = bool(q["answerable"])

        # Stage-1 Hybrid RRF (top-40)
        b_scores = bm25.score(q_text)
        d_scores = doc_embs @ q_embs[idx]
        rrf = np.zeros(len(doc_ids), dtype=np.float64)
        for r, i in enumerate(np.argsort(-b_scores), start=1):
            rrf[i] += 1.0 / (60 + r)
        for r, i in enumerate(np.argsort(-d_scores), start=1):
            rrf[i] += 1.0 / (60 + r)
        top40 = np.argsort(-rrf)[:40]
        cands = [(doc_ids[int(i)], doc_texts[int(i)]) for i in top40]

        # Arm A: BAAI/bge-reranker-v2-m3
        t0 = time.perf_counter()
        bge_scores = bge_reranker.predict([(q_text, t) for _, t in cands], batch_size=32, show_progress_bar=False)
        bge_lat.append((time.perf_counter() - t0) * 1000.0)
        bge_top8 = [cands[i][0] for i in np.argsort(-np.asarray(bge_scores))[:8]]

        # Arm B: Jev 1-Round Parallel (uncached)
        t1 = time.perf_counter()
        groups = [cands[i : i + 10] for i in range(0, len(cands), 10)]
        with ThreadPoolExecutor(max_workers=4) as ex:
            res = list(ex.map(lambda g: _jev_score_group(session, api_key, q_text, [t for _, t in g]), groups))
        jev_lat.append((time.perf_counter() - t1) * 1000.0)

        scored_jev: list[tuple[str, float]] = []
        for g, (sc_list, toks) in zip(groups, res):
            jev_tokens += toks
            for (did, _), sc in zip(g, sc_list):
                if sc >= args.threshold:
                    scored_jev.append((did, sc))
        scored_jev.sort(key=lambda x: x[1], reverse=True)
        jev_top8 = [did for did, _ in scored_jev[:8]]

        if answerable:
            if not jev_top8:
                ans_sc += 1
            bge_rec5.append(recall_at_k(bge_top8, gold, 5))
            bge_rec8.append(recall_at_k(bge_top8, gold, 8))
            bge_ndcg8.append(ndcg_at_k(bge_top8, gold, 8))
            bge_prec5.append(precision_at_k(bge_top8, gold, 5))

            jev_rec5.append(recall_at_k(jev_top8, gold, 5))
            jev_rec8.append(recall_at_k(jev_top8, gold, 8))
            jev_ndcg8.append(ndcg_at_k(jev_top8, gold, 8))
            jev_prec5.append(precision_at_k(jev_top8, gold, 5))
        else:
            unans_total += 1
            if not jev_top8:
                unans_sc += 1

    summary: dict[str, Any] = {
        "queries": len(queries),
        "device": device,
        "bge_reranker_v2_m3": {
            "avg_latency_ms": mean(bge_lat),
            "recall_at_5": mean(bge_rec5),
            "recall_at_8": mean(bge_rec8),
            "ndcg_at_8": mean(bge_ndcg8),
            "precision_at_5": mean(bge_prec5),
        },
        "jev_1round_uncached": {
            "threshold": args.threshold,
            "avg_latency_ms": mean(jev_lat),
            "total_input_tokens": jev_tokens,
            "cost_usd": round(jev_tokens * 0.042 / 1_000_000, 6),
            "false_refusal_rate_answerable": round(ans_sc / max(1, len(bge_rec8)), 4),
            "pre_llm_rejection_rate_unanswerable": round(unans_sc / max(1, unans_total), 4),
            "recall_at_5": mean(jev_rec5),
            "recall_at_8": mean(jev_rec8),
            "ndcg_at_8": mean(jev_ndcg8),
            "precision_at_5": mean(jev_prec5),
        },
    }
    args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
