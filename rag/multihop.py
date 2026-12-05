"""Pattern 2 (Query Decomposition) and Pattern 3 (Iterative Follow-Up Hop) helpers."""

from __future__ import annotations

import json
import re
from typing import Callable, Sequence

from rag.generator import call_llm_text
from rag.models import GateResult, PipelineConfig, ScoredChunk

RawLLMCallFn = Callable[[str, str, PipelineConfig], str]

_JSON_ARRAY_RE = re.compile(r"\[.*?\]", re.DOTALL)


def decompose_query(
    query: str,
    config: PipelineConfig,
    raw_llm_fn: RawLLMCallFn | None = None,
) -> list[str]:
    """Split a complex multi-hop query into 1-3 focused search sub-queries."""
    llm = raw_llm_fn or call_llm_text
    system_prompt = (
        "Break the user's question into 1 to 3 short, independent search sub-queries "
        "needed to find all supporting facts. Return ONLY a JSON array of strings."
    )
    try:
        raw = llm(system_prompt, f"Question: {query}", config)
        match = _JSON_ARRAY_RE.search(raw)
        parsed = json.loads(match.group(0) if match else raw)
        if isinstance(parsed, list):
            cleaned = [str(q).strip() for q in parsed if str(q).strip()]
            if cleaned:
                return cleaned[:3]
    except Exception:
        pass
    return [query]


def extract_followup_query(
    query: str,
    chunks: Sequence[ScoredChunk],
    config: PipelineConfig,
    raw_llm_fn: RawLLMCallFn | None = None,
) -> str | None:
    """Ask if a critical bridge fact is still missing; return a follow-up search query or None."""
    llm = raw_llm_fn or call_llm_text
    system_prompt = (
        "You are checking whether the retrieved chunks contain ALL facts needed to answer the question. "
        "If a bridge entity or missing fact is still needed, reply with ONLY a short search query for that "
        "missing fact. If enough information is already present, reply with ONLY: DONE"
    )
    context = "\n\n".join(
        f"[{i}] {c.chunk.text[:600]}" for i, c in enumerate(chunks, start=1)
    )
    user_prompt = f"Question: {query}\n\nRetrieved chunks:\n{context}"
    try:
        raw = llm(system_prompt, user_prompt, config).strip().strip('"').strip("'")
    except Exception:
        return None
    if not raw or raw.upper().startswith("DONE"):
        return None
    return raw[:300]


def merge_stage1_candidates(
    candidate_lists: Sequence[Sequence[ScoredChunk]],
    top_n: int,
) -> list[ScoredChunk]:
    """Deduplicate Stage-1 candidates by chunk_id, keeping highest stage1_score."""
    best: dict[str, ScoredChunk] = {}
    for cands in candidate_lists:
        for sc in cands:
            cid = sc.chunk.chunk_id
            if cid not in best or sc.stage1_score > best[cid].stage1_score:
                best[cid] = sc
    merged = sorted(best.values(), key=lambda c: c.stage1_score, reverse=True)
    return merged[:top_n]


def merge_gate_results(
    first: GateResult,
    second: GateResult,
    final_max: int,
) -> GateResult:
    """Merge Round-1 and Hop-2 Jev gate results without losing existing chunks."""
    best: dict[str, ScoredChunk] = {}
    for sc in (*first.chunks, *second.chunks):
        cid = sc.chunk.chunk_id
        prev = best.get(cid)
        if prev is None or (sc.jev_score or 0.0) > (prev.jev_score or 0.0):
            best[cid] = sc

    merged_chunks = sorted(
        best.values(),
        key=lambda c: (c.jev_score if c.jev_score is not None else c.stage1_score),
        reverse=True,
    )[:final_max]

    decision = "pass" if merged_chunks else first.decision
    return GateResult(
        decision=decision,
        chunks=tuple(merged_chunks),
        jev_calls=first.jev_calls + second.jev_calls,
        input_tokens=first.input_tokens + second.input_tokens,
        latency_ms=first.latency_ms + second.latency_ms,
        reason=f"{first.reason}+hop2:{second.reason}",
    )
