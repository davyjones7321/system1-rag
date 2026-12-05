"""Benchmark Stage-1 Hybrid + 1-Round Parallel Jev Gate on BEIR SciFact (50 queries)."""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
from beir.datasets.data_loader import GenericDataLoader
from sentence_transformers import SentenceTransformer

from rag.jev_client import JevClient
from rag.jev_reranker import rerank_and_gate
from rag.models import Chunk, PipelineConfig
from rag.retriever import HybridIndex


def recall_at_k(ranked_ids: list[str], rels: dict[str, int], k: int) -> float:
    relevant = {doc_id for doc_id, score in rels.items() if score > 0}
    if not relevant:
        return 0.0
    hits = sum(1 for doc_id in ranked_ids[:k] if doc_id in relevant)
    return hits / len(relevant)


def precision_at_k(ranked_ids: list[str], rels: dict[str, int], k: int) -> float:
    if k <= 0:
        return 0.0
    relevant = {doc_id for doc_id, score in rels.items() if score > 0}
    hits = sum(1 for doc_id in ranked_ids[:k] if doc_id in relevant)
    return hits / k


def ndcg_at_k(ranked_ids: list[str], rels: dict[str, int], k: int) -> float:
    dcg = 0.0
    for i, doc_id in enumerate(ranked_ids[:k]):
        rel = rels.get(doc_id, 0)
        if rel > 0:
            dcg += rel / math.log2(i + 2)
    ideal_rels = sorted((r for r in rels.values() if r > 0), reverse=True)[:k]
    idcg = sum(rel / math.log2(i + 2) for i, rel in enumerate(ideal_rels))
    return dcg / idcg if idcg > 0 else 0.0


def format_doc(doc: dict[str, str]) -> str:
    title = (doc.get("title") or "").strip()
    text = (doc.get("text") or "").strip()
    return f"{title}\n{text}".strip() if title else text


def main() -> None:
    cfg = PipelineConfig(
        stage1_top_n=40,
        jev_group_size=10,
        jev_threshold=0.5,
        jev_final_max=10,
        jev_concurrency=8,
        jev_timeout_sec=30.0,
    )

    dataset_path = Path("data") / "scifact"
    corpus, queries, qrels = GenericDataLoader(data_folder=str(dataset_path)).load(split="test")

    valid_qids = sorted(qid for qid, rels in qrels.items() if any(r > 0 for r in rels.values()))
    sampled_qids = random.Random(42).sample(valid_qids, min(50, len(valid_qids)))

    doc_ids = list(corpus.keys())
    doc_texts = [format_doc(corpus[did]) for did in doc_ids]
    chunks = [
        Chunk(chunk_id=did, doc_id=did, text=txt, source="scifact")
        for did, txt in zip(doc_ids, doc_texts)
    ]

    embedder = SentenceTransformer(cfg.embed_model)
    emb_cache = Path("data") / "scifact_corpus_embs.npz"
    cached = np.load(emb_cache, allow_pickle=False)
    assert cached["doc_ids"].tolist() == doc_ids
    corpus_embs = np.asarray(cached["embeddings"], dtype=np.float32)

    # Inject precomputed corpus embeddings so startup is instant, and encode queries live.
    doc_idx_map = {did: i for i, did in enumerate(doc_ids)}

    def fast_embed(texts: list[str]) -> np.ndarray:
        if len(texts) == len(doc_texts) and texts[0] == doc_texts[0]:
            return corpus_embs
        vecs = embedder.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vecs, dtype=np.float32)

    index = HybridIndex(chunks, embed_fn=fast_embed)
    client = JevClient(
        model=cfg.jev_model,
        api_url=cfg.jev_api_url,
        cache_dir=cfg.jev_cache_dir,
        timeout=cfg.jev_timeout_sec,
    )

    s1_metrics: dict[str, list[float]] = {"recall@5": [], "recall@10": [], "ndcg@10": [], "precision@5": [], "cand_recall@40": []}
    jev_metrics: dict[str, list[float]] = {"recall@5": [], "recall@10": [], "ndcg@10": [], "precision@5": []}
    s1_latencies_ms: list[float] = []
    jev_latencies_ms: list[float] = []
    jev_calls_list: list[int] = []
    jev_tokens_list: list[int] = []
    decisions: dict[str, int] = {"pass": 0, "short_circuit": 0, "fallback": 0}
    returned_counts: list[int] = []

    for qid in sampled_qids:
        q_text = queries[qid]
        rels = qrels[qid]

        t0 = time.perf_counter()
        cands = index.search(q_text, top_n=cfg.stage1_top_n, rrf_k=cfg.rrf_k)
        s1_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        s1_ids = [c.chunk.doc_id for c in cands]
        s1_metrics["cand_recall@40"].append(recall_at_k(s1_ids, rels, cfg.stage1_top_n))
        s1_metrics["recall@5"].append(recall_at_k(s1_ids, rels, 5))
        s1_metrics["recall@10"].append(recall_at_k(s1_ids, rels, 10))
        s1_metrics["ndcg@10"].append(ndcg_at_k(s1_ids, rels, 10))
        s1_metrics["precision@5"].append(precision_at_k(s1_ids, rels, 5))

        gate = rerank_and_gate(q_text, cands, client.score_group, cfg)
        decisions[gate.decision] += 1
        jev_latencies_ms.append(gate.latency_ms)
        jev_calls_list.append(gate.jev_calls)
        jev_tokens_list.append(gate.input_tokens)
        returned_counts.append(len(gate.chunks))

        jev_ids = [c.chunk.doc_id for c in gate.chunks]
        jev_metrics["recall@5"].append(recall_at_k(jev_ids, rels, 5))
        jev_metrics["recall@10"].append(recall_at_k(jev_ids, rels, 10))
        jev_metrics["ndcg@10"].append(ndcg_at_k(jev_ids, rels, 10))
        jev_metrics["precision@5"].append(precision_at_k(jev_ids, rels, 5))

    def avg(xs: list[float]) -> float:
        return sum(xs) / len(xs) if xs else 0.0

    summary: dict[str, Any] = {
        "queries": len(sampled_qids),
        "stage1_top_n": cfg.stage1_top_n,
        "candidate_recall_at_40": avg(s1_metrics["cand_recall@40"]),
        "stage1_hybrid": {
            "recall@5": avg(s1_metrics["recall@5"]),
            "recall@10": avg(s1_metrics["recall@10"]),
            "ndcg@10": avg(s1_metrics["ndcg@10"]),
            "precision@5": avg(s1_metrics["precision@5"]),
            "latency_s_per_q": avg(s1_latencies_ms) / 1000.0,
        },
        "jev_1round_parallel": {
            "recall@5": avg(jev_metrics["recall@5"]),
            "recall@10": avg(jev_metrics["recall@10"]),
            "ndcg@10": avg(jev_metrics["ndcg@10"]),
            "precision@5": avg(jev_metrics["precision@5"]),
            "latency_s_per_q": avg(jev_latencies_ms) / 1000.0,
            "calls_per_q": avg(jev_calls_list),
            "tokens_per_q": avg(jev_tokens_list),
            "cost_per_q_usd": avg(jev_tokens_list) * 0.042 / 1_000_000,
            "mean_returned": avg(returned_counts),
            "decisions": decisions,
        },
    }
    Path("results_parallel.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Queries: {len(sampled_qids)} | Stage-1 Candidate Recall@40: {summary['candidate_recall_at_40']:.4f}")
    print(f"{'Arm':<26} {'Recall@5':>9} {'Recall@10':>10} {'nDCG@10':>9} {'Prec@5':>8} {'Latency(s/q)':>13}")
    s1 = summary["stage1_hybrid"]
    j1 = summary["jev_1round_parallel"]
    print(f"{'Stage1_Hybrid_RRF':<26} {s1['recall@5']:>9.4f} {s1['recall@10']:>10.4f} {s1['ndcg@10']:>9.4f} {s1['precision@5']:>8.4f} {s1['latency_s_per_q']:>13.3f}")
    print(f"{'Jev_1Round_Parallel_Top40':<26} {j1['recall@5']:>9.4f} {j1['recall@10']:>10.4f} {j1['ndcg@10']:>9.4f} {j1['precision@5']:>8.4f} {j1['latency_s_per_q']:>13.3f}")
    print(f"\nJev Stats: calls/q={j1['calls_per_q']:.2f} | tokens/q={j1['tokens_per_q']:.1f} | cost/q=${j1['cost_per_q_usd']:.6f} | mean_returned={j1['mean_returned']:.2f} | decisions={decisions}")


if __name__ == "__main__":
    main()
