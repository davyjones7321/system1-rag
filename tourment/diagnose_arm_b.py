"""Diagnose Arm B (CrossEncoder) on one SciFact query."""

from __future__ import annotations

import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import CrossEncoder, SentenceTransformer

from config import DEFAULT_CONFIG
from eval_scifact import format_doc, get_corpus_embeddings, load_scifact


def main() -> None:
    cfg = DEFAULT_CONFIG
    corpus, queries, qrels = load_scifact()
    valid_qids = sorted(
        qid for qid, rels in qrels.items() if any(r > 0 for r in rels.values())
    )
    sampled_qids = random.Random(cfg.query_sample_seed).sample(
        valid_qids, min(cfg.num_queries, len(valid_qids))
    )

    doc_ids = list(corpus.keys())
    doc_texts = [format_doc(corpus[did]) for did in doc_ids]

    embedder = SentenceTransformer(cfg.embed_model)
    doc_embs = get_corpus_embeddings(
        doc_ids, doc_texts, embedder, Path("data") / "scifact_corpus_embs.npz"
    )

    # Pick the first sampled query (or check all 5 smoke queries to see where Arm B failed)
    for q_idx in range(5):
        qid = sampled_qids[q_idx]
        query = queries[qid]
        rels = qrels[qid]
        relevant_ids = {d for d, r in rels.items() if r > 0}

        q_emb = embedder.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0]
        scores = doc_embs @ q_emb
        top_indices = np.argpartition(scores, -cfg.top_k_candidates)[-cfg.top_k_candidates :]
        top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]
        cand_ids = [doc_ids[i] for i in top_indices]
        cand_texts = [doc_texts[i] for i in top_indices]
        cand_embed_scores = [float(scores[i]) for i in top_indices]

        if q_idx == 0:
            ce = CrossEncoder(cfg.cross_encoder_model)
            batch_size = 64
            print(f"=== Arm B Diagnosis on Query 0 (qid={qid}) ===")
            print(f"Query: {query}")
            print(f"Relevant docs: {relevant_ids}")
            print(f"model_name: {cfg.cross_encoder_model}")
            print(f"max_seq_length: {ce.max_seq_length}")
            print(f"batch_size: {batch_size}")
            print(f"device: {ce.device}")
            print(f"torch_threads: {torch.get_num_threads()} (os.cpu_count={os.cpu_count()})")

            pairs = [(query, t) for t in cand_texts]
            print(f"Sample pair[0] query={pairs[0][0]!r}, doc_preview={pairs[0][1][:120]!r}")
            token_lens = [len(ce.tokenizer.encode(q, d, truncation=False)) for q, d in pairs]
            print(
                f"Pair token lengths: min={min(token_lens)}, median={int(np.median(token_lens))}, "
                f"p95={int(np.percentile(token_lens, 95))}, max={max(token_lens)}"
            )

            t0 = time.perf_counter()
            ce_scores = ce.predict(pairs, batch_size=batch_size, show_progress_bar=False)
            dt = time.perf_counter() - t0
            print(f"Predict latency (default): {dt:.3f}s")

            order = np.argsort(ce_scores)[::-1]
            print("\nTop 5 CrossEncoder candidates:")
            for rank, idx in enumerate(order[:5], start=1):
                did = cand_ids[idx]
                is_rel = did in relevant_ids
                print(
                    f"  rank={rank} doc_id={did} ce_score={ce_scores[idx]:.4f} "
                    f"embed_score={cand_embed_scores[idx]:.4f} rel={is_rel} "
                    f"text={cand_texts[idx][:100]!r}"
                )

            print("\nRelevant doc ranks:")
            for rdid in relevant_ids:
                e_rank = cand_ids.index(rdid) + 1 if rdid in cand_ids else None
                ce_rank = (
                    [cand_ids[i] for i in order].index(rdid) + 1
                    if rdid in cand_ids
                    else None
                )
                ce_sc = ce_scores[cand_ids.index(rdid)] if rdid in cand_ids else None
                print(f"  doc_id={rdid}: embed_rank={e_rank}, ce_rank={ce_rank}, ce_score={ce_sc}")
        else:
            # Also print quick rank comparison for queries 1..4
            ce_scores = ce.predict([(query, t) for t in cand_texts], batch_size=64, show_progress_bar=False)
            order = np.argsort(ce_scores)[::-1]
            for rdid in relevant_ids:
                e_rank = cand_ids.index(rdid) + 1 if rdid in cand_ids else None
                ce_rank = [cand_ids[i] for i in order].index(rdid) + 1 if rdid in cand_ids else None
                print(f"Query {q_idx} (qid={qid}) rel={rdid}: embed_rank={e_rank}, ce_rank={ce_rank}")


if __name__ == "__main__":
    main()
