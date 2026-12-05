"""Stage-2 1-round parallel Jev reranker, confidence gate, and fallback."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from typing import Any, Callable

from rag.models import GateResult, PipelineConfig, ScoredChunk

ScorerFn = Callable[
    [str, list[str], bool],
    tuple[list[tuple[float, bool]], dict[str, Any]],
]


def _batch_candidates(items: list[ScoredChunk], size: int) -> list[list[ScoredChunk]]:
    return [items[i : i + size] for i in range(0, len(items), size)]


def rerank_and_gate(
    query: str,
    candidates: list[ScoredChunk],
    scorer: ScorerFn,
    config: PipelineConfig,
) -> GateResult:
    """Run 1-round parallel Jev scoring and gate candidates before System-2 LLM."""
    t0 = time.perf_counter()
    if not candidates:
        return GateResult(
            decision="short_circuit",
            chunks=(),
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            reason="no_stage1_candidates",
        )

    groups = _batch_candidates(candidates, config.jev_group_size)
    max_workers = max(1, min(config.jev_concurrency, len(groups)))

    try:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [
                executor.submit(
                    scorer,
                    query,
                    [c.chunk.text for c in group],
                    config.enable_safety_check,
                )
                for group in groups
            ]
            group_results = [
                fut.result(timeout=config.jev_timeout_sec)
                for fut in futures
            ]
    except (FuturesTimeoutError, Exception) as exc:
        fallback_chunks = tuple(candidates[: config.jev_final_max])
        return GateResult(
            decision="fallback",
            chunks=fallback_chunks,
            jev_calls=len(groups),
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            reason=f"jev_error_or_timeout: {type(exc).__name__}: {exc}",
        )

    total_tokens = 0
    scored: list[ScoredChunk] = []
    for group, (pair_scores, meta) in zip(groups, group_results):
        if len(pair_scores) != len(group):
            raise ValueError(
                f"Scorer returned {len(pair_scores)} items for group of {len(group)}"
            )
        total_tokens += int(meta.get("input_tokens", 0))
        for cand, (rel_score, safe) in zip(group, pair_scores):
            if not safe or rel_score < config.jev_threshold:
                continue
            scored.append(
                ScoredChunk(
                    chunk=cand.chunk,
                    stage1_score=cand.stage1_score,
                    jev_score=float(rel_score),
                    safe=safe,
                )
            )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if not scored:
        return GateResult(
            decision="short_circuit",
            chunks=(),
            jev_calls=len(groups),
            input_tokens=total_tokens,
            latency_ms=elapsed_ms,
            reason="all_chunks_below_threshold_or_unsafe",
        )

    scored.sort(key=lambda c: c.jev_score or 0.0, reverse=True)
    return GateResult(
        decision="pass",
        chunks=tuple(scored[: config.jev_final_max]),
        jev_calls=len(groups),
        input_tokens=total_tokens,
        latency_ms=elapsed_ms,
        reason="ok",
    )
