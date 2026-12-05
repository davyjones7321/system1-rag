"""Evaluate Embeddings vs Cross-Encoder vs Jev Tournament on BEIR SciFact."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from beir import util
from beir.datasets.data_loader import GenericDataLoader
from sentence_transformers import CrossEncoder, SentenceTransformer

from config import CONFIGS, DEFAULT_CONFIG, Config
from jev_client import JevClient
from tournament import Candidate, run_tournament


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


def load_scifact(data_dir: str = "data") -> tuple[dict[str, dict], dict[str, str], dict[str, dict[str, int]]]:
    dataset_path = Path(data_dir) / "scifact"
    if not dataset_path.exists():
        url = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
        util.download_and_unzip(url, data_dir)
    corpus, queries, qrels = GenericDataLoader(data_folder=str(dataset_path)).load(split="test")
    return corpus, queries, qrels


def format_doc(doc: dict[str, str]) -> str:
    title = (doc.get("title") or "").strip()
    text = (doc.get("text") or "").strip()
    if title and text:
        return f"{title}\n{text}"
    return title or text


def get_corpus_embeddings(
    doc_ids: list[str],
    doc_texts: list[str],
    embedder: SentenceTransformer,
    cache_path: Path,
) -> np.ndarray:
    if cache_path.exists():
        data = np.load(cache_path, allow_pickle=False)
        cached_ids = data["doc_ids"].tolist()
        if cached_ids == doc_ids:
            print(f"Loaded cached corpus embeddings from {cache_path}")
            return data["embeddings"]
    print(f"Embedding {len(doc_ids)} corpus docs and caching to {cache_path}...")
    doc_embs = embedder.encode(
        doc_texts,
        batch_size=64,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, doc_ids=np.array(doc_ids), embeddings=doc_embs)
    return doc_embs


def main() -> None:
    parser = argparse.ArgumentParser(description="BEIR SciFact Jev tournament eval")
    parser.add_argument("--limit", type=int, default=None, help="Override number of queries (e.g. 5 for smoke test)")
    parser.add_argument("--config", type=str, default="default", choices=sorted(CONFIGS.keys()), help="Config preset")
    parser.add_argument("--out", type=str, default="results.json", help="Output JSON path")
    args = parser.parse_args()

    cfg: Config = CONFIGS[args.config]
    num_queries = args.limit if args.limit is not None else cfg.num_queries

    print(f"Loading BEIR SciFact (sampling {num_queries} queries with seed={cfg.query_sample_seed}, config={args.config}, GROUP_SIZE={cfg.GROUP_SIZE})...")
    corpus, queries, qrels = load_scifact()

    valid_qids = sorted(
        qid for qid, rels in qrels.items() if any(r > 0 for r in rels.values())
    )
    sampled_qids = random.Random(cfg.query_sample_seed).sample(
        valid_qids, min(cfg.num_queries, len(valid_qids))
    )[:num_queries]

    doc_ids = list(corpus.keys())
    doc_texts = [format_doc(corpus[did]) for did in doc_ids]

    # Step 1: Embed corpus and queries
    embedder = SentenceTransformer(cfg.embed_model)
    doc_embs = get_corpus_embeddings(
        doc_ids, doc_texts, embedder, Path("data") / "scifact_corpus_embs.npz"
    )
    query_texts = [queries[qid] for qid in sampled_qids]
    query_embs = embedder.encode(
        query_texts,
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    )

    # Top-300 candidate generation
    candidates_by_qid: dict[str, list[Candidate]] = {}
    cand_recalls_300: list[float] = []
    arm_a_metrics = {"recall@5": [], "recall@10": [], "ndcg@10": [], "precision@5": []}
    arm_a_latencies: list[float] = []

    for idx, qid in enumerate(sampled_qids):
        t0 = time.perf_counter()
        scores = doc_embs @ query_embs[idx]
        top_indices = np.argpartition(scores, -cfg.top_k_candidates)[-cfg.top_k_candidates :]
        top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]
        cands = [
            Candidate(
                doc_id=doc_ids[i],
                text=doc_texts[i],
                embed_score=float(scores[i]),
            )
            for i in top_indices
        ]
        arm_a_latencies.append(time.perf_counter() - t0)
        candidates_by_qid[qid] = cands

        ranked_ids = [c.doc_id for c in cands]
        rels = qrels[qid]
        cand_recalls_300.append(recall_at_k(ranked_ids, rels, cfg.top_k_candidates))
        arm_a_metrics["recall@5"].append(recall_at_k(ranked_ids, rels, 5))
        arm_a_metrics["recall@10"].append(recall_at_k(ranked_ids, rels, 10))
        arm_a_metrics["ndcg@10"].append(ndcg_at_k(ranked_ids, rels, 10))
        arm_a_metrics["precision@5"].append(precision_at_k(ranked_ids, rels, 5))

    # Step 2: Arm B - Cross-encoder reranker (cached to disk)
    torch.set_num_threads(os.cpu_count() or 4)
    ce_cache_path = Path("data") / "scifact_ce_scores.json"
    if ce_cache_path.exists():
        with ce_cache_path.open("r", encoding="utf-8") as f:
            ce_cache: dict[str, dict[str, Any]] = json.load(f)
    else:
        ce_cache = {}

    cross_encoder: CrossEncoder | None = None
    arm_b_metrics = {"recall@5": [], "recall@10": [], "ndcg@10": [], "precision@5": []}
    arm_b100_metrics = {"recall@5": [], "recall@10": [], "ndcg@10": [], "precision@5": []}
    arm_b_latencies: list[float] = []

    for qid in sampled_qids:
        cands = candidates_by_qid[qid]
        cache_key = f"{cfg.cross_encoder_model}:{qid}"
        if cache_key in ce_cache and len(ce_cache[cache_key]["scores"]) == len(cands):
            ce_scores = np.array(ce_cache[cache_key]["scores"], dtype=float)
            dt = float(ce_cache[cache_key]["latency_sec"])
        else:
            if cross_encoder is None:
                print(
                    f"Running Arm B (CrossEncoder: {cfg.cross_encoder_model}, threads={torch.get_num_threads()})..."
                )
                cross_encoder = CrossEncoder(cfg.cross_encoder_model, max_length=512)
            t0 = time.perf_counter()
            pairs = [(queries[qid], c.text) for c in cands]
            ce_scores = np.array(
                cross_encoder.predict(pairs, batch_size=32, show_progress_bar=False),
                dtype=float,
            )
            dt = time.perf_counter() - t0
            ce_cache[cache_key] = {"scores": ce_scores.tolist(), "latency_sec": dt}
            ce_cache_path.parent.mkdir(parents=True, exist_ok=True)
            with ce_cache_path.open("w", encoding="utf-8") as f:
                json.dump(ce_cache, f)

        arm_b_latencies.append(dt)
        order = np.argsort(ce_scores)[::-1]
        ranked_ids = [cands[i].doc_id for i in order]

        rels = qrels[qid]
        arm_b_metrics["recall@5"].append(recall_at_k(ranked_ids, rels, 5))
        arm_b_metrics["recall@10"].append(recall_at_k(ranked_ids, rels, 10))
        arm_b_metrics["ndcg@10"].append(ndcg_at_k(ranked_ids, rels, 10))
        arm_b_metrics["precision@5"].append(precision_at_k(ranked_ids, rels, 5))

        # Arm B at rerank depth 100 (top 100 embedding candidates, same scores)
        order_100 = np.argsort(ce_scores[:100])[::-1]
        ranked_ids_100 = [cands[i].doc_id for i in order_100]
        arm_b100_metrics["recall@5"].append(recall_at_k(ranked_ids_100, rels, 5))
        arm_b100_metrics["recall@10"].append(recall_at_k(ranked_ids_100, rels, 10))
        arm_b100_metrics["ndcg@10"].append(ndcg_at_k(ranked_ids_100, rels, 10))
        arm_b100_metrics["precision@5"].append(precision_at_k(ranked_ids_100, rels, 5))

    # Step 3: Arm C - Jev tournament
    print(f"Running Arm C (Jev tournament: model={cfg.model})...")
    client = JevClient(
        model=cfg.model,
        api_url=cfg.api_url,
        cache_dir=cfg.cache_dir,
    )
    arm_c_metrics = {"recall@5": [], "recall@10": [], "ndcg@10": [], "precision@5": []}
    arm_c_wall_latencies: list[float] = []
    arm_c_uncached_wall_latencies: list[float] = []
    arm_c_uncached_call_sum_latencies: list[float] = []
    jev_results_counts: list[int] = []
    jev_calls_list: list[int] = []
    input_tokens_list: list[int] = []
    cached_calls_total = 0
    fallback_events_total = 0
    call_cap_hits = 0

    round_rel_entered: dict[int, int] = defaultdict(int)
    round_rel_dropped: dict[int, int] = defaultdict(int)
    round_queries_with_drop: dict[int, int] = defaultdict(int)
    round_queries_count: dict[int, int] = defaultdict(int)
    per_query_rounds: list[dict[str, Any]] = []

    for qid in sampled_qids:
        t0 = time.perf_counter()
        cands = candidates_by_qid[qid]
        res = run_tournament(queries[qid], cands, client.score_group, cfg)
        wall_dt = time.perf_counter() - t0
        arm_c_wall_latencies.append(wall_dt)
        if res.cached_calls == 0:
            arm_c_uncached_wall_latencies.append(wall_dt)
        if len(res.uncached_call_latencies) == res.jev_calls and res.jev_calls > 0:
            arm_c_uncached_call_sum_latencies.append(sum(res.uncached_call_latencies))
        jev_results_counts.append(len(res.ranked))

        per_query_rounds.append(
            {
                "qid": qid,
                "rounds_reached": len(res.rounds),
                "survivors_per_round": [r.num_survivors for r in res.rounds],
            }
        )

        ranked_ids = [c.doc_id for c in res.ranked]
        rels = qrels[qid]
        relevant_set = {doc_id for doc_id, r in rels.items() if r > 0}

        arm_c_metrics["recall@5"].append(recall_at_k(ranked_ids, rels, 5))
        arm_c_metrics["recall@10"].append(recall_at_k(ranked_ids, rels, 10))
        arm_c_metrics["ndcg@10"].append(ndcg_at_k(ranked_ids, rels, 10))
        arm_c_metrics["precision@5"].append(precision_at_k(ranked_ids, rels, 5))

        jev_calls_list.append(res.jev_calls)
        input_tokens_list.append(res.input_tokens)
        cached_calls_total += res.cached_calls
        fallback_events_total += res.fallback_events
        if res.call_cap_hit:
            call_cap_hits += 1

        # Track relevant chunks dropped per round
        current_rel = {c.doc_id for c in cands if c.doc_id in relevant_set}
        for rstat in res.rounds:
            rnum = rstat.round_num
            round_queries_count[rnum] += 1
            survivor_set = set(rstat.survivor_ids)
            dropped_rel = current_rel - survivor_set
            round_rel_entered[rnum] += len(current_rel)
            round_rel_dropped[rnum] += len(dropped_rel)
            if dropped_rel:
                round_queries_with_drop[rnum] += 1
            current_rel = current_rel & survivor_set

    def _mean(xs: list[float | int]) -> float:
        return float(sum(xs) / len(xs)) if xs else 0.0

    mean_input_tokens = _mean(input_tokens_list)
    est_cost_per_query = (mean_input_tokens / 1_000_000.0) * cfg.price_per_million_input_tokens
    total_cost = (sum(input_tokens_list) / 1_000_000.0) * cfg.price_per_million_input_tokens

    round_drop_stats = {}
    for rnum in sorted(round_queries_count):
        entered = round_rel_entered[rnum]
        dropped = round_rel_dropped[rnum]
        round_drop_stats[str(rnum)] = {
            "queries_reaching_round": round_queries_count[rnum],
            "relevant_entered": entered,
            "relevant_dropped": dropped,
            "relevant_drop_rate": (dropped / entered) if entered else 0.0,
            "queries_with_relevant_drop": round_queries_with_drop[rnum],
        }

    summary: dict[str, Any] = {
        "num_queries": len(sampled_qids),
        "candidate_recall@300": _mean(cand_recalls_300),
        "arms": {
            "A_embeddings_only": {
                "recall@5": _mean(arm_a_metrics["recall@5"]),
                "recall@10": _mean(arm_a_metrics["recall@10"]),
                "ndcg@10": _mean(arm_a_metrics["ndcg@10"]),
                "precision@5": _mean(arm_a_metrics["precision@5"]),
                "latency_sec_per_query": _mean(arm_a_latencies),
            },
            "B_cross_encoder": {
                "recall@5": _mean(arm_b_metrics["recall@5"]),
                "recall@10": _mean(arm_b_metrics["recall@10"]),
                "ndcg@10": _mean(arm_b_metrics["ndcg@10"]),
                "precision@5": _mean(arm_b_metrics["precision@5"]),
                "latency_sec_per_query": _mean(arm_b_latencies),
            },
            "B_cross_encoder_top100": {
                "recall@5": _mean(arm_b100_metrics["recall@5"]),
                "recall@10": _mean(arm_b100_metrics["recall@10"]),
                "ndcg@10": _mean(arm_b100_metrics["ndcg@10"]),
                "precision@5": _mean(arm_b100_metrics["precision@5"]),
                "latency_sec_per_query": _mean(arm_b_latencies) / 3.0,
            },
            "C_jev_tournament": {
                "recall@5": _mean(arm_c_metrics["recall@5"]),
                "recall@10": _mean(arm_c_metrics["recall@10"]),
                "ndcg@10": _mean(arm_c_metrics["ndcg@10"]),
                "precision@5": _mean(arm_c_metrics["precision@5"]),
                "latency_sec_per_query": (
                    _mean(arm_c_uncached_wall_latencies)
                    if arm_c_uncached_wall_latencies
                    else _mean(arm_c_wall_latencies)
                ),
            },
        },
        "jev_stats": {
            "mean_calls_per_query": _mean(jev_calls_list),
            "total_calls": sum(jev_calls_list),
            "cached_calls": cached_calls_total,
            "uncached_wall_latency_sec_per_query": _mean(arm_c_uncached_wall_latencies),
            "uncached_wall_latency_queries": len(arm_c_uncached_wall_latencies),
            "uncached_call_sum_latency_sec_per_query": _mean(arm_c_uncached_call_sum_latencies),
            "uncached_call_sum_queries": len(arm_c_uncached_call_sum_latencies),
            "mean_results_per_query": _mean(jev_results_counts),
            "median_results_per_query": float(np.median(jev_results_counts)) if jev_results_counts else 0.0,
            "mean_input_tokens_per_query": mean_input_tokens,
            "total_input_tokens": sum(input_tokens_list),
            "estimated_cost_per_query_usd": est_cost_per_query,
            "total_estimated_cost_usd": total_cost,
            "fallback_events_total": fallback_events_total,
            "fallback_events_per_query": fallback_events_total / len(sampled_qids),
            "call_cap_hits": call_cap_hits,
            "round_relevant_drops": round_drop_stats,
            "per_query_rounds": per_query_rounds,
        },
    }

    out_path = Path(args.out)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== RESULTS ===")
    print(f"Queries: {summary['num_queries']} | Candidate recall@300 (ceiling): {summary['candidate_recall@300']:.4f}")
    print(f"{'Arm':<24} {'Recall@5':>10} {'Recall@10':>10} {'nDCG@10':>10} {'Prec@5':>10} {'Latency(s/q)':>14}")
    for arm_name, m in summary["arms"].items():
        print(
            f"{arm_name:<24} {m['recall@5']:>10.4f} {m['recall@10']:>10.4f} "
            f"{m['ndcg@10']:>10.4f} {m['precision@5']:>10.4f} {m['latency_sec_per_query']:>14.3f}"
        )
    js = summary["jev_stats"]
    print(
        f"\nJev stats: calls/q={js['mean_calls_per_query']:.2f} (total={js['total_calls']}, cached={js['cached_calls']}), "
        f"results/q mean={js['mean_results_per_query']:.2f} median={js['median_results_per_query']:.1f}, "
        f"uncached_wall={js['uncached_wall_latency_sec_per_query']:.3f}s/q (n={js['uncached_wall_latency_queries']}), "
        f"uncached_call_sum={js['uncached_call_sum_latency_sec_per_query']:.3f}s/q (n={js['uncached_call_sum_queries']}), "
        f"input_tokens/q={js['mean_input_tokens_per_query']:.1f}, "
        f"est_cost/q=${js['estimated_cost_per_query_usd']:.6f}, "
        f"fallbacks={js['fallback_events_total']}, call_cap_hits={js['call_cap_hits']}"
    )
    print("Relevant chunks dropped per round:")
    for rnum, rinfo in js["round_relevant_drops"].items():
        print(
            f"  Round {rnum}: {rinfo['relevant_dropped']}/{rinfo['relevant_entered']} dropped "
            f"({rinfo['relevant_drop_rate']*100:.1f}%), "
            f"queries with >=1 drop: {rinfo['queries_with_relevant_drop']}/{rinfo['queries_reaching_round']}"
        )
    print("Per-query rounds & survivors:")
    for pq in js["per_query_rounds"]:
        print(f"  qid={pq['qid']}: rounds={pq['rounds_reached']}, survivors={pq['survivors_per_round']}")
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
