"""Tests for Pattern 2 (query decomposition) and Pattern 3 (iterative hop-2 retrieval)."""

from __future__ import annotations

import numpy as np

from rag.models import Chunk, PipelineConfig
from rag.pipeline import run_query
from rag.retriever import HybridIndex


def _fake_embed(texts: list[str]) -> np.ndarray:
    vecs = np.zeros((len(texts), 16), dtype=np.float32)
    for row_idx, text in enumerate(texts):
        for word in text.lower().split():
            vecs[row_idx, hash(word) % 16] += 1.0
    return vecs


def test_multihop_decomposition_and_iterative_hop2() -> None:
    chunks = [
        Chunk(chunk_id="c_ship", doc_id="d1", text="The USS Maine was named after the state of Maine.", source="ship.txt"),
        Chunk(chunk_id="c_state", doc_id="d2", text="Maine was admitted to the Union in 1820.", source="maine.txt"),
        Chunk(chunk_id="c_fl", doc_id="d3", text="Elizabeth Monroe was First Lady of the United States in 1820.", source="monroe.txt"),
        Chunk(chunk_id="c_noise", doc_id="d4", text="Unrelated maritime weather report.", source="noise.txt"),
    ]
    index = HybridIndex(chunks, embed_fn=_fake_embed)
    config = PipelineConfig(
        stage1_top_n=4,
        jev_threshold=0.5,
        jev_final_max=4,
        enable_multihop=True,
        multihop_max_hops=2,
    )

    def fake_raw_llm(system_prompt: str, user_prompt: str, cfg) -> str:
        if "Break the user's question" in system_prompt:
            return '["USS Maine named after state", "state admitted year"]'
        # Pattern 3 gap check sees c_ship + c_state, asks for 1820 First Lady
        return "First Lady of the United States in 1820"

    def fake_scorer(query: str, texts: list[str], safety: bool):
        out = []
        for t in texts:
            if query == "First Lady of the United States in 1820" and "Elizabeth Monroe" in t:
                out.append((0.95, True))
            elif query != "First Lady of the United States in 1820" and ("USS Maine" in t or "Maine was admitted" in t):
                out.append((0.9, True))
            else:
                out.append((0.1, True))
        return out, {"input_tokens": 50}

    def fake_gen(query: str, chunks_in, cfg) -> str:
        ids = {c.chunk.chunk_id for c in chunks_in}
        assert {"c_ship", "c_state", "c_fl"} <= ids
        return "Elizabeth Monroe [3]."

    resp = run_query(
        query="Who was First Lady when the state USS Maine is named after joined the US?",
        index=index,
        config=config,
        scorer=fake_scorer,
        generator_fn=fake_gen,
        raw_llm_fn=fake_raw_llm,
    )

    assert resp.gate.decision == "pass"
    assert "hop2:ok" in resp.gate.reason
    assert resp.answer == "Elizabeth Monroe [3]."


def test_multihop_skips_hop2_when_done() -> None:
    chunks = [
        Chunk(chunk_id="c1", doc_id="d1", text="Paris is the capital of France.", source="geo.txt"),
    ]
    index = HybridIndex(chunks, embed_fn=_fake_embed)
    config = PipelineConfig(stage1_top_n=2, jev_threshold=0.5, enable_multihop=True)

    def fake_raw_llm(system_prompt: str, user_prompt: str, cfg) -> str:
        if "Break the user's question" in system_prompt:
            return '["capital of France"]'
        return "DONE"

    resp = run_query(
        query="What is the capital of France?",
        index=index,
        config=config,
        scorer=lambda q, t, s: ([(0.95, True) for _ in t], {"input_tokens": 20}),
        generator_fn=lambda q, c, cfg: "Paris [1].",
        raw_llm_fn=fake_raw_llm,
    )

    assert resp.gate.decision == "pass"
    assert resp.gate.jev_calls == 1  # No Hop-2 Jev call when DONE
    assert resp.answer == "Paris [1]."
