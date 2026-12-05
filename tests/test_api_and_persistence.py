"""Tests for HybridIndex disk persistence and the FastAPI HTTP service."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from rag.api import create_app
from rag.generator import LLMGenerationError
from rag.models import Chunk, PipelineConfig
from rag.retriever import HybridIndex


def _fake_embed(texts: list[str]) -> np.ndarray:
    vecs = np.zeros((len(texts), 16), dtype=np.float32)
    for row_idx, text in enumerate(texts):
        for word in text.lower().split():
            vecs[row_idx, hash(word) % 16] += 1.0
    return vecs


def test_hybrid_index_save_and_load_preserves_search(tmp_path: Path) -> None:
    chunks = [
        Chunk(chunk_id="c1", doc_id="d1", text="FastAPI serves Python HTTP APIs.", source="api.md"),
        Chunk(chunk_id="c2", doc_id="d2", text="Secret payroll numbers.", source="hr.md", acl_tags=("hr",)),
    ]
    index = HybridIndex(chunks, embed_fn=_fake_embed)
    index_dir = tmp_path / "idx"
    index.save(index_dir)

    embed_calls = 0

    def query_only_embed(texts: list[str]) -> np.ndarray:
        nonlocal embed_calls
        embed_calls += 1
        assert len(texts) == 1  # Corpus must NOT be re-embedded on load
        return _fake_embed(texts)

    loaded = HybridIndex.load(index_dir, embed_fn=query_only_embed)
    assert len(loaded.chunks) == 2

    res = loaded.search("FastAPI HTTP", top_n=5, user_acls=set())
    assert embed_calls == 1
    assert [r.chunk.chunk_id for r in res] == ["c1"]


def test_hybrid_index_empty_save_load_and_missing_error(tmp_path: Path) -> None:
    empty = HybridIndex([])
    empty_dir = tmp_path / "empty_idx"
    empty.save(empty_dir)
    loaded = HybridIndex.load(empty_dir)
    assert loaded.chunks == []

    with pytest.raises(FileNotFoundError):
        HybridIndex.load(tmp_path / "does_not_exist")


def test_fastapi_health_query_acls_and_validation() -> None:
    chunks = [
        Chunk(chunk_id="c1", doc_id="d1", text="Jev uses System One noul primitives.", source="jev.md"),
        Chunk(chunk_id="c2", doc_id="d2", text="Confidential HR salary table.", source="hr.md", acl_tags=("hr",)),
    ]
    index = HybridIndex(chunks, embed_fn=_fake_embed)

    def fake_scorer(query: str, texts: list[str], safety: bool):
        return [(0.95, True) for _ in texts], {"input_tokens": 50}

    def fake_llm(query: str, chunks_in, cfg) -> str:
        return "Answered [1]."

    app = create_app(
        index=index,
        config=PipelineConfig(stage1_top_n=2, jev_threshold=0.5),
        scorer=fake_scorer,
        generator_fn=fake_llm,
    )

    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json() == {"status": "ok", "index_loaded": True, "num_chunks": 2}

        # Omitting user_acls must fail-closed to public-only chunks
        pub = client.post("/query", json={"query": "HR salary"})
        assert pub.status_code == 200
        assert [c["chunk_id"] for c in pub.json()["citations"]] == ["c1"]

        # Providing matching ACL grants access to restricted chunk
        hr = client.post("/query", json={"query": "HR salary", "user_acls": ["hr"]})
        assert hr.status_code == 200
        assert "c2" in [c["chunk_id"] for c in hr.json()["citations"]]

        # Whitespace-only query must fail validation
        assert client.post("/query", json={"query": "   "}).status_code == 422


def test_fastapi_upstream_error_returns_502_and_uninitialized_503() -> None:
    chunks = [Chunk(chunk_id="c1", doc_id="d1", text="Hello world.", source="a.txt")]
    index = HybridIndex(chunks, embed_fn=_fake_embed)

    def failing_llm(query: str, chunks_in, cfg) -> str:
        raise LLMGenerationError("missing key")

    app = create_app(
        index=index,
        config=PipelineConfig(stage1_top_n=1, jev_threshold=0.5),
        scorer=lambda q, t, s: ([(0.9, True) for _ in t], {"input_tokens": 10}),
        generator_fn=failing_llm,
    )
    with TestClient(app) as client:
        assert client.post("/query", json={"query": "hello"}).status_code == 502
        app.state.index = None
        assert client.post("/query", json={"query": "hello"}).status_code == 503
