"""Core domain models and configuration for the System-1 / System-2 RAG pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

GateDecision = Literal["pass", "short_circuit", "fallback"]


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    source: str
    acl_tags: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ScoredChunk:
    chunk: Chunk
    stage1_score: float
    jev_score: float | None = None
    safe: bool = True


@dataclass(frozen=True)
class GateResult:
    decision: GateDecision
    chunks: tuple[ScoredChunk, ...]
    jev_calls: int = 0
    input_tokens: int = 0
    latency_ms: float = 0.0
    reason: str = ""


@dataclass(frozen=True)
class RagResponse:
    answer: str
    citations: tuple[ScoredChunk, ...]
    gate: GateResult
    llm_model: str | None = None
    total_latency_ms: float = 0.0


@dataclass(frozen=True)
class PipelineConfig:
    # Stage-1 hybrid retrieval
    stage1_top_n: int = 40
    chunk_size_words: int = 300
    chunk_overlap_words: int = 50
    embed_model: str = "BAAI/bge-small-en-v1.5"
    rrf_k: int = 60

    # Stage-2 Jev 1-round parallel wave & confidence gate
    jev_model: str = "jev-1.13.0"
    jev_api_url: str = "https://api.typesafe.ai/v1/systemone"
    jev_group_size: int = 10
    jev_threshold: float = 0.5
    jev_final_max: int = 8
    jev_concurrency: int = 8
    jev_timeout_sec: float = 5.0
    enable_safety_check: bool = False
    jev_include_clue: bool = False
    jev_clue_weight: float = 0.85
    jev_use_cache: bool = True
    jev_cache_dir: str = "jev_cache"

    # System-2 LLM verbalizer & optional multi-hop
    llm_provider: str = "openai"
    llm_model: str = "gpt-4o-mini"
    llm_timeout_sec: float = 30.0
    llm_max_tokens: int = 1024
    llm_temperature: float = 0.1
    enable_multihop: bool = False
    multihop_max_hops: int = 2
