"""End-to-end online RAG pipeline orchestrator and CLI."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Callable, Sequence

from rag.generator import generate_answer
from rag.ingest import load_directory
from rag.jev_client import JevClient
from rag.jev_reranker import ScorerFn, rerank_and_gate
from rag.models import GateResult, PipelineConfig, RagResponse, ScoredChunk
from rag.multihop import (
    RawLLMCallFn,
    decompose_query,
    extract_followup_query,
    merge_gate_results,
    merge_stage1_candidates,
)
from rag.retriever import HybridIndex
from rag.vector_store import Retriever

GeneratorFn = Callable[[str, Sequence[ScoredChunk], PipelineConfig], str]

SHORT_CIRCUIT_MESSAGE = "No supporting information found in the knowledge base."


def retrieve_with_gate(
    query: str,
    index: Retriever,
    config: PipelineConfig,
    scorer: ScorerFn,
    user_acls: set[str] | None = None,
    raw_llm_fn: RawLLMCallFn | None = None,
) -> tuple[list[ScoredChunk], GateResult, float]:
    """Run Stage-1 search + Jev gate, with optional Pattern 2 & 3 multi-hop retrieval."""
    t_s1 = time.perf_counter()
    if config.enable_multihop:
        sub_queries = decompose_query(query, config, raw_llm_fn=raw_llm_fn)
        per_q_n = max(10, config.stage1_top_n // len(sub_queries))
        lists = [
            index.search(query=sq, top_n=per_q_n, user_acls=user_acls, rrf_k=config.rrf_k)
            for sq in sub_queries
        ]
        stage1_candidates = merge_stage1_candidates(lists, top_n=config.stage1_top_n)
    else:
        stage1_candidates = index.search(
            query=query,
            top_n=config.stage1_top_n,
            user_acls=user_acls,
            rrf_k=config.rrf_k,
        )
    s1_ms = (time.perf_counter() - t_s1) * 1000.0

    gate = rerank_and_gate(
        query=query,
        candidates=stage1_candidates,
        scorer=scorer,
        config=config,
    )

    if (
        config.enable_multihop
        and config.multihop_max_hops >= 2
        and gate.decision != "short_circuit"
    ):
        followup = extract_followup_query(query, gate.chunks, config, raw_llm_fn=raw_llm_fn)
        if followup:
            seen_ids = {c.chunk.chunk_id for c in gate.chunks}
            hop2_raw = index.search(
                query=followup,
                top_n=config.stage1_top_n,
                user_acls=user_acls,
                rrf_k=config.rrf_k,
            )
            hop2_cands = [c for c in hop2_raw if c.chunk.chunk_id not in seen_ids]
            if hop2_cands:
                gate2 = rerank_and_gate(
                    query=followup,
                    candidates=hop2_cands,
                    scorer=scorer,
                    config=config,
                )
                gate = merge_gate_results(gate, gate2, final_max=config.jev_final_max)

    return stage1_candidates, gate, s1_ms


def run_query(
    query: str,
    index: Retriever,
    config: PipelineConfig,
    scorer: ScorerFn | None = None,
    generator_fn: GeneratorFn | None = None,
    user_acls: set[str] | None = None,
    raw_llm_fn: RawLLMCallFn | None = None,
) -> RagResponse:
    """Execute Stage-1 hybrid search -> Stage-2 Jev parallel gate -> System-2 LLM."""
    t0 = time.perf_counter()

    if scorer is None:
        client = JevClient(
            model=config.jev_model,
            api_url=config.jev_api_url,
            cache_dir=config.jev_cache_dir,
            timeout=config.jev_timeout_sec,
            use_cache=config.jev_use_cache,
            include_clue=config.jev_include_clue,
            clue_weight=config.jev_clue_weight,
        )
        scorer = client.score_group

    _, gate, _ = retrieve_with_gate(
        query=query,
        index=index,
        config=config,
        scorer=scorer,
        user_acls=user_acls,
        raw_llm_fn=raw_llm_fn,
    )

    if gate.decision == "short_circuit":
        return RagResponse(
            answer=SHORT_CIRCUIT_MESSAGE,
            citations=(),
            gate=gate,
            llm_model=None,
            total_latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    gen = generator_fn or generate_answer
    answer = gen(query, gate.chunks, config)
    return RagResponse(
        answer=answer,
        citations=gate.chunks,
        gate=gate,
        llm_model=f"{config.llm_provider}:{config.llm_model}",
        total_latency_ms=(time.perf_counter() - t0) * 1000.0,
    )


def main() -> None:
    from dotenv import load_dotenv

    load_dotenv()
    parser = argparse.ArgumentParser(description="Run System-1 (Jev) + System-2 (LLM) RAG query.")
    parser.add_argument("--data", type=Path, required=True, help="Path to corpus file or directory.")
    parser.add_argument("--query", type=str, required=True, help="User query.")
    parser.add_argument("--provider", type=str, default="openai", help="LLM provider: openai|gemini|anthropic.")
    parser.add_argument("--model", type=str, default="gpt-4o-mini", help="LLM model name.")
    parser.add_argument("--threshold", type=float, default=0.5, help="Jev relevance threshold.")
    parser.add_argument("--top-n", type=int, default=40, help="Stage-1 candidate count.")
    parser.add_argument("--multihop", action="store_true", help="Enable Pattern 2+3 multi-hop retrieval.")
    args = parser.parse_args()

    config = PipelineConfig(
        stage1_top_n=args.top_n,
        jev_threshold=args.threshold,
        llm_provider=args.provider,
        llm_model=args.model,
        enable_multihop=args.multihop,
        jev_include_clue=args.multihop,
    )
    chunks = load_directory(args.data, config.chunk_size_words, config.chunk_overlap_words)
    index = HybridIndex(chunks, embed_model=config.embed_model)
    resp = run_query(args.query, index, config)

    print(f"Gate: {resp.gate.decision} ({resp.gate.reason}) | Citations: {len(resp.citations)} | {resp.total_latency_ms:.1f}ms")
    print(f"\nAnswer:\n{resp.answer}")


if __name__ == "__main__":
    main()
