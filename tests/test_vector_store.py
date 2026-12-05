"""Tests for pluggable Retriever protocol, QdrantRetriever, ChromaRetriever, and build_retriever."""

from __future__ import annotations

import sys
import types

import numpy as np
import pytest
from fastapi.testclient import TestClient

from rag.api import create_app
from rag.models import PipelineConfig
from rag.vector_store import ChromaRetriever, QdrantRetriever, Retriever, RetrieverError, build_retriever


def _fake_embed(texts: list[str]) -> np.ndarray:
    return np.ones((len(texts), 4), dtype=np.float32)


def test_qdrant_retriever_search_acl_and_error(monkeypatch: pytest.MonkeyPatch) -> None:
    captured_payloads: list[dict] = []
    captured_headers: list[dict] = []

    class _FakeResp:
        status_code = 200

        def json(self):
            return {
                "result": [
                    {
                        "id": "pt1",
                        "score": 0.91,
                        "payload": {
                            "chunk_id": "c1",
                            "doc_id": "d1",
                            "text": "Qdrant stores vector embeddings.",
                            "source": "qdrant.md",
                            "acl_tags": ["eng"],
                        },
                    }
                ]
            }

    def fake_post(self, url, headers=None, json=None, timeout=None):
        captured_headers.append(headers)
        captured_payloads.append(json)
        return _FakeResp()

    monkeypatch.setattr("rag.vector_store.requests.Session.post", fake_post)

    retriever = QdrantRetriever(
        url="http://localhost:6333",
        collection="docs",
        api_key="q-secret",
        embed_fn=_fake_embed,
    )
    assert isinstance(retriever, Retriever)

    results = retriever.search("What is Qdrant?", top_n=5, user_acls={"eng"})
    assert len(results) == 1
    assert results[0].chunk.chunk_id == "c1"
    assert results[0].stage1_score == pytest.approx(0.91)
    assert captured_headers[0]["api-key"] == "q-secret"
    assert captured_payloads[0]["limit"] == 5
    assert captured_payloads[0]["filter"] == {
        "should": [
            {"key": "is_public", "match": {"value": True}},
            {"key": "acl_tags", "match": {"any": ["eng"]}},
        ]
    }

    # Verify FastAPI works seamlessly with an external Retriever (num_chunks=None)
    app = create_app(
        index=retriever,
        config=PipelineConfig(stage1_top_n=5, jev_threshold=0.5),
        scorer=lambda q, t, s: ([(0.95, True) for _ in t], {"input_tokens": 30}),
        generator_fn=lambda q, c, cfg: "Qdrant stores vectors [1].",
    )
    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json() == {"status": "ok", "index_loaded": True, "num_chunks": None}
        q = client.post("/query", json={"query": "What is Qdrant?", "user_acls": ["eng"]})
        assert q.status_code == 200
        assert q.json()["answer"] == "Qdrant stores vectors [1]."

    class _ErrResp:
        status_code = 500
        text = "internal error"

    monkeypatch.setattr("rag.vector_store.requests.Session.post", lambda *a, **kw: _ErrResp())
    with pytest.raises(RetrieverError, match="HTTP 500"):
        retriever.search("fail", top_n=3)


def test_chroma_retriever_where_prefilter_and_empty_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    captured_queries: list[dict] = []

    class _FakeCollection:
        def __init__(self, count_val: int) -> None:
            self._count = count_val

        def count(self) -> int:
            return self._count

        def query(self, **kwargs):
            captured_queries.append(kwargs)
            return {
                "ids": [["c1"]],
                "documents": [["Chroma stores embeddings."]],
                "metadatas": [[{"doc_id": "d1", "source": "chroma.md", "is_public": True}]],
                "distances": [[0.2]],
            }

    class _FakeClient:
        def get_or_create_collection(self, name: str):
            return _FakeCollection(count_val=1)

    fake_mod = types.SimpleNamespace(
        Client=lambda: _FakeClient(),
        PersistentClient=lambda path: _FakeClient(),
        HttpClient=lambda host, port: _FakeClient(),
    )
    monkeypatch.setitem(sys.modules, "chromadb", fake_mod)

    cr = ChromaRetriever(collection="docs", embed_fn=_fake_embed)
    res = cr.search("test", top_n=10, user_acls=set())
    assert len(res) == 1
    assert captured_queries[0]["n_results"] == 1  # clamped to count=1
    assert captured_queries[0]["where"] == {"is_public": True}

    cr._collection = _FakeCollection(count_val=0)
    assert cr.search("test", top_n=10) == []


def test_build_retriever_selects_providers_and_rejects_invalid(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VECTOR_DB_PROVIDER", "qdrant")
    monkeypatch.setenv("QDRANT_URL", "http://qdrant.internal:6333")
    monkeypatch.setenv("QDRANT_COLLECTION", "prod_docs")
    r = build_retriever(PipelineConfig())
    assert isinstance(r, QdrantRetriever)
    assert r.url == "http://qdrant.internal:6333"
    assert r.collection == "prod_docs"

    monkeypatch.setenv("VECTOR_DB_PROVIDER", "qdarnt")
    with pytest.raises(ValueError, match="Unsupported VECTOR_DB_PROVIDER"):
        build_retriever(PipelineConfig())
