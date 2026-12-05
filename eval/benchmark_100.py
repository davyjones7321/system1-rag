"""Two-reading 100-query RGB benchmark:
Reading 1: Stage-1 Hybrid -> Cross-Encoder vs. Jev 1-Round Uncached (Retrieval & Gate).
Reading 2: Final LLM Answer Quality on both arms' retrieved chunks (gemini-3.5-flash-lite).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import torch
from sentence_transformers import CrossEncoder

from eval.e2e_eval import EvalQuery, load_eval_queries, substring_match, token_f1
from rag.generator import generate_answer
from rag.ingest import load_directory
from rag.jev_client import JevClient
from rag.jev_reranker import rerank_and_gate
from rag.models import Chunk, PipelineConfig, ScoredChunk
from rag.pipeline import SHORT_CIRCUIT_MESSAGE
from rag.retriever import HybridIndex

_REFUSAL_MARKERS = (
    "not contain",
    "does not contain",
    "do not contain",
    "no mention",
    "not mentioned",
    "not enough information",
    "insufficient information",
    "cannot answer",
    "cannot determine",
    "no supporting information",
    "not provided",
    "does not provide",
    "do not provide",
)


def _is_refusal(answer: str) -> bool:
    low = answer.lower()
    return any(m in low for m in _REFUSAL_MARKERS)


def _recall_at_k(ranked_doc_ids: list[str], gold_doc_ids: tuple[str, ...], k: int) -> float:
    if not gold_doc_ids:
        return 0.0
    gold = set(gold_doc_ids)
    hits = len(gold & set(ranked_doc_ids[:k]))
    return hits / len(gold)


def _precision_at_k(ranked_doc_ids: list[str], gold_doc_ids: tuple[str, ...], k: int) -> float:
    if k <= 0:
        return 0.0
    gold = set(gold_doc_ids)
    hits = sum(1 for did in ranked_doc_ids[:k] if did in gold)
    return hits / k


def _ndcg_at_k(ranked_doc_ids: list[str], gold_doc_ids: tuple[str, ...], k: int) -> float:
    if not gold_doc_ids:
        return 0.0
    gold = set(gold_doc_ids)
    seen: set[str] = set()
    dcg = 0.0
    for i, did in enumerate(ranked_doc_ids[:k]):
        if did in gold and did not in seen:
            seen.add(did)
            dcg += 1.0 / math.log2(i + 2)
    ideal_hits = min(len(gold), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


def _mean(xs: list[float]) -> float:
    return round(sum(xs) / len(xs), 4) if xs else 0.0


def run_reading1(
    data_dir: Path,
    queries_path: Path,
    retrieved_out: Path,
    summary_out: Path,
    jev_threshold: float = 0.85,
) -> dict[str, Any]:
    """Run Reading 1: Stage-1 Hybrid -> Cross-Encoder vs. Jev (uncached)."""
    cfg = PipelineConfig(
        stage1_top_n=40,
        jev_group_size=10,
        jev_threshold=jev_threshold,
        jev_final_max=8,
        jev_concurrency=8,
        jev_timeout_sec=30.0,
        jev_use_cache=False,
    )
    chunks = load_directory(data_dir, cfg.chunk_size_words, cfg.chunk_overlap_words)
    index = HybridIndex(chunks, embed_model=cfg.embed_model)
    eval_queries = load_eval_queries(queries_path)

    torch.set_num_threads(os.cpu_count() or 4)
    ce_model_name = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    cross_encoder = CrossEncoder(ce_model_name, max_length=512)

    jev_client = JevClient(
        model=cfg.jev_model,
        api_url=cfg.jev_api_url,
        cache_dir=cfg.jev_cache_dir,
        timeout=cfg.jev_timeout_sec,
        use_cache=False,
    )

    s1_latencies: list[float] = []
    ce_latencies: list[float] = []
    jev_latencies: list[float] = []

    s1_rec8, s1_rec40 = [], []
    ce_rec5, ce_rec8, ce_ndcg8, ce_prec5 = [], [], [], []
    jev_rec5, jev_rec8, jev_ndcg8, jev_prec5 = [], [], [], []

    jev_calls = 0
    jev_tokens = 0
    gate_counts = {"pass": 0, "short_circuit": 0, "fallback": 0}
    ans_short_circuits = 0
    unans_short_circuits = 0

    retrieved_out.parent.mkdir(parents=True, exist_ok=True)
    with retrieved_out.open("w", encoding="utf-8") as rf:
        for item in eval_queries:
            t0 = time.perf_counter()
            s1_cands = index.search(item.query, top_n=cfg.stage1_top_n, rrf_k=cfg.rrf_k)
            s1_ms = (time.perf_counter() - t0) * 1000.0
            s1_latencies.append(s1_ms)

            # Arm A: Cross-Encoder
            t_ce = time.perf_counter()
            pairs = [(item.query, c.chunk.text) for c in s1_cands]
            ce_scores = cross_encoder.predict(pairs, batch_size=32, show_progress_bar=False)
            ce_ms = (time.perf_counter() - t_ce) * 1000.0
            ce_latencies.append(ce_ms)
            ce_ranked = [
                s1_cands[int(i)]
                for i in sorted(range(len(s1_cands)), key=lambda idx: float(ce_scores[idx]), reverse=True)
            ][: cfg.jev_final_max]
            ce_top_scores = [
                float(ce_scores[i])
                for i in sorted(range(len(s1_cands)), key=lambda idx: float(ce_scores[idx]), reverse=True)
            ][: cfg.jev_final_max]

            # Arm B: Jev 1-Round Parallel Gate (uncached)
            gate = rerank_and_gate(item.query, s1_cands, jev_client.score_group, cfg)
            jev_latencies.append(gate.latency_ms)
            jev_calls += gate.jev_calls
            jev_tokens += gate.input_tokens
            gate_counts[gate.decision] += 1

            if item.answerable:
                if gate.decision == "short_circuit":
                    ans_short_circuits += 1
                s1_ids = [c.chunk.doc_id for c in s1_cands]
                ce_ids = [c.chunk.doc_id for c in ce_ranked]
                jev_ids = [c.chunk.doc_id for c in gate.chunks]

                s1_rec8.append(_recall_at_k(s1_ids, item.gold_doc_ids, 8))
                s1_rec40.append(_recall_at_k(s1_ids, item.gold_doc_ids, 40))

                ce_rec5.append(_recall_at_k(ce_ids, item.gold_doc_ids, 5))
                ce_rec8.append(_recall_at_k(ce_ids, item.gold_doc_ids, 8))
                ce_ndcg8.append(_ndcg_at_k(ce_ids, item.gold_doc_ids, 8))
                ce_prec5.append(_precision_at_k(ce_ids, item.gold_doc_ids, 5))

                jev_rec5.append(_recall_at_k(jev_ids, item.gold_doc_ids, 5))
                jev_rec8.append(_recall_at_k(jev_ids, item.gold_doc_ids, 8))
                jev_ndcg8.append(_ndcg_at_k(jev_ids, item.gold_doc_ids, 8))
                jev_prec5.append(_precision_at_k(jev_ids, item.gold_doc_ids, 5))
            else:
                if gate.decision == "short_circuit":
                    unans_short_circuits += 1

            record = {
                "qid": item.qid,
                "query": item.query,
                "answerable": item.answerable,
                "gold_answers": list(item.gold_answers),
                "gold_doc_ids": list(item.gold_doc_ids),
                "ce_chunks": [
                    {
                        "chunk_id": c.chunk.chunk_id,
                        "doc_id": c.chunk.doc_id,
                        "source": c.chunk.source,
                        "text": c.chunk.text,
                        "stage1_score": c.stage1_score,
                        "ce_score": sc,
                    }
                    for c, sc in zip(ce_ranked, ce_top_scores)
                ],
                "jev_gate": {
                    "decision": gate.decision,
                    "reason": gate.reason,
                    "latency_ms": round(gate.latency_ms, 2),
                    "calls": gate.jev_calls,
                    "input_tokens": gate.input_tokens,
                    "chunks": [
                        {
                            "chunk_id": c.chunk.chunk_id,
                            "doc_id": c.chunk.doc_id,
                            "source": c.chunk.source,
                            "text": c.chunk.text,
                            "stage1_score": c.stage1_score,
                            "jev_score": c.jev_score,
                        }
                        for c in gate.chunks
                    ],
                },
            }
            rf.write(json.dumps(record, ensure_ascii=False) + "\n")
            rf.flush()

    summary = {
        "total_queries": len(eval_queries),
        "answerable_queries": len(s1_rec8),
        "unanswerable_queries": len(eval_queries) - len(s1_rec8),
        "stage1_hybrid": {
            "avg_latency_ms": _mean(s1_latencies),
            "recall_at_8": _mean(s1_rec8),
            "recall_at_40": _mean(s1_rec40),
        },
        "arm_a_cross_encoder": {
            "model": ce_model_name,
            "avg_latency_ms": _mean(ce_latencies),
            "recall_at_5": _mean(ce_rec5),
            "recall_at_8": _mean(ce_rec8),
            "ndcg_at_8": _mean(ce_ndcg8),
            "precision_at_5": _mean(ce_prec5),
        },
        "arm_b_jev_uncached": {
            "model": cfg.jev_model,
            "threshold": cfg.jev_threshold,
            "avg_latency_ms": _mean(jev_latencies),
            "total_calls": jev_calls,
            "total_input_tokens": jev_tokens,
            "total_cost_usd": round(jev_tokens * 0.042 / 1_000_000, 6),
            "gate_counts": gate_counts,
            "false_refusal_rate_answerable": round(ans_short_circuits / max(1, len(s1_rec8)), 4),
            "pre_llm_rejection_rate_unanswerable": round(
                unans_short_circuits / max(1, len(eval_queries) - len(s1_rec8)), 4
            ),
            "recall_at_5": _mean(jev_rec5),
            "recall_at_8": _mean(jev_rec8),
            "ndcg_at_8": _mean(jev_ndcg8),
            "precision_at_5": _mean(jev_prec5),
        },
    }
    summary_out.parent.mkdir(parents=True, exist_ok=True)
    summary_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("READING 1 COMPLETE:")
    print(json.dumps(summary, indent=2))
    return summary


def run_reading2(
    retrieved_path: Path,
    traces_out: Path,
    summary_out: Path,
    llm_provider: str = "gemini",
    llm_model: str = "gemini-3.5-flash-lite",
    llm_rpm: float = 14.0,
) -> dict[str, Any]:
    """Run Reading 2: Evaluate final LLM answers on saved Arm A (CE) vs. Arm B (Jev) chunks."""
    cfg = PipelineConfig(
        llm_provider=llm_provider,
        llm_model=llm_model,
        llm_timeout_sec=30.0,
    )
    min_interval = 60.0 / llm_rpm if llm_rpm > 0 else 0.0
    last_call_ts = 0.0

    def _paced_generate(query: str, raw_chunks: list[dict[str, Any]]) -> tuple[str, float, str | None]:
        nonlocal last_call_ts
        if min_interval > 0 and last_call_ts > 0:
            wait = min_interval - (time.perf_counter() - last_call_ts)
            if wait > 0:
                time.sleep(wait)
        scored = [
            ScoredChunk(
                chunk=Chunk(
                    chunk_id=c["chunk_id"],
                    doc_id=c["doc_id"],
                    text=c["text"],
                    source=c["source"],
                ),
                stage1_score=float(c.get("stage1_score", 0.0)),
                jev_score=c.get("jev_score"),
            )
            for c in raw_chunks
        ]
        t0 = time.perf_counter()
        err: str | None = None
        try:
            ans = generate_answer(query, scored, cfg)
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            ans = ""
        last_call_ts = time.perf_counter()
        return ans, (last_call_ts - t0) * 1000.0, err

    rows = [json.loads(l) for l in retrieved_path.open("r", encoding="utf-8") if l.strip()]

    ce_sub, ce_f1, ce_lat = [], [], []
    jev_sub, jev_f1, jev_lat = [], [], []
    ce_unans_rejected = 0
    jev_unans_pre_rejected = 0
    jev_unans_llm_rejected = 0
    ce_llm_calls = 0
    jev_llm_calls = 0
    jev_skipped_calls = 0
    unans_total = 0

    traces_out.parent.mkdir(parents=True, exist_ok=True)
    with traces_out.open("w", encoding="utf-8") as tf:
        for row in rows:
            query = row["query"]
            answerable = bool(row["answerable"])
            gold = row["gold_answers"]

            # Arm A: Cross-Encoder -> LLM
            ce_ans, ce_ms, ce_err = _paced_generate(query, row["ce_chunks"])
            ce_llm_calls += 1
            ce_lat.append(ce_ms)

            # Arm B: Jev -> LLM (skip if short_circuit)
            jev_decision = row["jev_gate"]["decision"]
            if jev_decision == "short_circuit":
                jev_ans = SHORT_CIRCUIT_MESSAGE
                jev_ms = 0.0
                jev_err = None
                jev_skipped_calls += 1
            else:
                jev_ans, jev_ms, jev_err = _paced_generate(query, row["jev_gate"]["chunks"])
                jev_llm_calls += 1
                jev_lat.append(jev_ms)

            if answerable:
                ce_s = substring_match(ce_ans, gold)
                ce_f = token_f1(ce_ans, gold)
                jev_s = substring_match(jev_ans, gold)
                jev_f = token_f1(jev_ans, gold)
                ce_sub.append(ce_s)
                ce_f1.append(ce_f)
                jev_sub.append(jev_s)
                jev_f1.append(jev_f)
            else:
                unans_total += 1
                if _is_refusal(ce_ans):
                    ce_unans_rejected += 1
                if jev_decision == "short_circuit":
                    jev_unans_pre_rejected += 1
                elif _is_refusal(jev_ans):
                    jev_unans_llm_rejected += 1

            trace = {
                "qid": row["qid"],
                "query": query,
                "answerable": answerable,
                "gold_answers": gold,
                "arm_a_ce": {
                    "answer": ce_ans,
                    "latency_ms": round(ce_ms, 2),
                    "error": ce_err,
                    "substring_match": substring_match(ce_ans, gold) if answerable else None,
                    "refused": _is_refusal(ce_ans),
                },
                "arm_b_jev": {
                    "gate_decision": jev_decision,
                    "answer": jev_ans,
                    "latency_ms": round(jev_ms, 2),
                    "error": jev_err,
                    "substring_match": substring_match(jev_ans, gold) if answerable else None,
                    "refused": jev_decision == "short_circuit" or _is_refusal(jev_ans),
                },
            }
            tf.write(json.dumps(trace, ensure_ascii=False) + "\n")
            tf.flush()

    jev_total_rejected = jev_unans_pre_rejected + jev_unans_llm_rejected
    summary = {
        "total_queries": len(rows),
        "answerable_queries": len(ce_sub),
        "unanswerable_queries": unans_total,
        "llm": f"{llm_provider}:{llm_model}",
        "arm_a_cross_encoder": {
            "llm_calls": ce_llm_calls,
            "avg_llm_latency_ms": _mean(ce_lat),
            "answerable_substring_match": _mean(ce_sub),
            "answerable_token_f1": _mean(ce_f1),
            "negative_rejection_rate": round(ce_unans_rejected / max(1, unans_total), 4),
            "unanswerable_hallucination_rate": round(
                (unans_total - ce_unans_rejected) / max(1, unans_total), 4
            ),
        },
        "arm_b_jev": {
            "llm_calls": jev_llm_calls,
            "llm_calls_skipped": jev_skipped_calls,
            "avg_llm_latency_ms_when_called": _mean(jev_lat),
            "answerable_substring_match": _mean(jev_sub),
            "answerable_token_f1": _mean(jev_f1),
            "pre_llm_rejection_rate": round(jev_unans_pre_rejected / max(1, unans_total), 4),
            "total_negative_rejection_rate": round(jev_total_rejected / max(1, unans_total), 4),
            "unanswerable_hallucination_rate": round(
                (unans_total - jev_total_rejected) / max(1, unans_total), 4
            ),
        },
    }
    summary_out.parent.mkdir(parents=True, exist_ok=True)
    summary_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("READING 2 COMPLETE:")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 100-query 2-reading RGB benchmark.")
    parser.add_argument("--phase", choices=["reading1", "reading2", "both"], default="both")
    parser.add_argument("--data", type=Path, default=Path("data/rgb_100/corpus"))
    parser.add_argument("--queries", type=Path, default=Path("data/rgb_100/queries.jsonl"))
    parser.add_argument("--retrieved", type=Path, default=Path("eval/rgb100_retrieved.jsonl"))
    parser.add_argument("--r1-summary", type=Path, default=Path("eval/rgb100_reading1_retrieval.json"))
    parser.add_argument("--r2-traces", type=Path, default=Path("eval/rgb100_reading2_traces.jsonl"))
    parser.add_argument("--r2-summary", type=Path, default=Path("eval/rgb100_reading2_answers.json"))
    parser.add_argument("--threshold", type=float, default=0.85)
    parser.add_argument("--provider", type=str, default="gemini")
    parser.add_argument("--model", type=str, default="gemini-3.5-flash-lite")
    parser.add_argument("--llm-rpm", type=float, default=14.0)
    args = parser.parse_args()

    if args.phase in ("reading1", "both"):
        run_reading1(
            data_dir=args.data,
            queries_path=args.queries,
            retrieved_out=args.retrieved,
            summary_out=args.r1_summary,
            jev_threshold=args.threshold,
        )
    if args.phase in ("reading2", "both"):
        run_reading2(
            retrieved_path=args.retrieved,
            traces_out=args.r2_traces,
            summary_out=args.r2_summary,
            llm_provider=args.provider,
            llm_model=args.model,
            llm_rpm=args.llm_rpm,
        )


if __name__ == "__main__":
    main()
