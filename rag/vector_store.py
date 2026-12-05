"""Pluggable Retriever protocol and external Vector DB adapters (Qdrant, Chroma)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np
import requests

from rag.models import Chunk, PipelineConfig, ScoredChunk
from rag.retriever import EmbedFn, HybridIndex, _default_embed_fn


class RetrieverError(RuntimeError):
    """Raised when an external Vector DB retriever fails."""


@runtime_checkable
class Retriever(Protocol):
    """Minimal interface any local or external vector DB retriever must implement."""

    @property
    def num_chunks(self) -> int | None:
        ...

    def search(
        self,
        query: str,
        top_n: int = 40,
        user_acls: set[str] | None = None,
        rrf_k: int = 60,
    ) -> list[ScoredChunk]:
        ...


def _encode_normalized(embed_fn: EmbedFn, query: str) -> np.ndarray:
    q_vec = np.asarray(embed_fn([query])[0], dtype=np.float32)
    norm = float(np.linalg.norm(q_vec))
    return q_vec / norm if norm > 0 else q_vec


class QdrantRetriever:
    """Qdrant REST API retriever (zero extra client dependency)."""

    def __init__(
        self,
        url: str,
        collection: str,
        api_key: str | None = None,
        embed_fn: EmbedFn | None = None,
        embed_model: str = "BAAI/bge-small-en-v1.5",
        timeout: float = 10.0,
    ) -> None:
        self.url = url.rstrip("/")
        self.collection = collection
        self.api_key = api_key
        self.embed_model = embed_model
        self._embed_fn_override = embed_fn
        self._lazy_embed_fn: EmbedFn | None = None
        self.timeout = timeout
        self._session = requests.Session()

    @property
    def num_chunks(self) -> int | None:
        return None

    def _get_embed_fn(self) -> EmbedFn:
        if self._embed_fn_override is not None:
            return self._embed_fn_override
        if self._lazy_embed_fn is None:
            self._lazy_embed_fn = _default_embed_fn(self.embed_model)
        return self._lazy_embed_fn

    def search(
        self,
        query: str,
        top_n: int = 40,
        user_acls: set[str] | None = None,
        rrf_k: int = 60,
    ) -> list[ScoredChunk]:
        if top_n <= 0:
            return []
        q_vec = _encode_normalized(self._get_embed_fn(), query)

        payload: dict[str, Any] = {
            "vector": q_vec.tolist(),
            "limit": top_n,
            "with_payload": True,
        }
        if user_acls is not None:
            # Fail-closed: require is_public=True or a matching ACL tag
            should_clauses: list[dict[str, Any]] = [
                {"key": "is_public", "match": {"value": True}},
            ]
            if user_acls:
                should_clauses.append(
                    {"key": "acl_tags", "match": {"any": sorted(user_acls)}}
                )
            payload["filter"] = {"should": should_clauses}

        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.api_key:
            headers["api-key"] = self.api_key

        try:
            resp = self._session.post(
                f"{self.url}/collections/{self.collection}/points/search",
                headers=headers,
                json=payload,
                timeout=self.timeout,
            )
        except requests.RequestException as exc:
            raise RetrieverError(f"Qdrant connection error: {exc}") from exc

        if resp.status_code != 200:
            raise RetrieverError(
                f"Qdrant search failed (HTTP {resp.status_code}): {resp.text[:300]}"
            )

        out: list[ScoredChunk] = []
        for hit in resp.json().get("result", []):
            pl = hit.get("payload") or {}
            text = str(pl.get("text") or "")
            if not text:
                continue
            chunk = Chunk(
                chunk_id=str(pl.get("chunk_id") or hit.get("id")),
                doc_id=str(pl.get("doc_id") or hit.get("id")),
                text=text,
                source=str(pl.get("source") or f"qdrant:{self.collection}"),
                acl_tags=tuple(str(t) for t in (pl.get("acl_tags") or ())),
                metadata={
                    k: v
                    for k, v in pl.items()
                    if k not in {"chunk_id", "doc_id", "text", "source", "acl_tags"}
                },
            )
            out.append(ScoredChunk(chunk=chunk, stage1_score=float(hit.get("score", 0.0))))
        return out


class ChromaRetriever:
    """ChromaDB retriever (requires optional `chromadb` package)."""

    def __init__(
        self,
        collection: str,
        persist_dir: str | None = None,
        host: str | None = None,
        port: int = 8000,
        embed_fn: EmbedFn | None = None,
        embed_model: str = "BAAI/bge-small-en-v1.5",
    ) -> None:
        try:
            import chromadb
        except ImportError as exc:
            raise ImportError(
                "ChromaRetriever requires `chromadb`. Install with: pip install 'rag-jev[chroma]'"
            ) from exc

        if host:
            client = chromadb.HttpClient(host=host, port=port)
        elif persist_dir:
            client = chromadb.PersistentClient(path=persist_dir)
        else:
            client = chromadb.Client()

        self._collection = client.get_or_create_collection(name=collection)
        self.collection_name = collection
        self.embed_model = embed_model
        self._embed_fn_override = embed_fn
        self._lazy_embed_fn: EmbedFn | None = None

    @property
    def num_chunks(self) -> int | None:
        return self._collection.count()

    def _get_embed_fn(self) -> EmbedFn:
        if self._embed_fn_override is not None:
            return self._embed_fn_override
        if self._lazy_embed_fn is None:
            self._lazy_embed_fn = _default_embed_fn(self.embed_model)
        return self._lazy_embed_fn

    def search(
        self,
        query: str,
        top_n: int = 40,
        user_acls: set[str] | None = None,
        rrf_k: int = 60,
    ) -> list[ScoredChunk]:
        if top_n <= 0:
            return []
        count = self._collection.count()
        if count == 0:
            return []

        q_vec = _encode_normalized(self._get_embed_fn(), query).tolist()
        query_kwargs: dict[str, Any] = {
            "query_embeddings": [q_vec],
            "n_results": min(top_n, count),
            "include": ["documents", "metadatas", "distances"],
        }
        if user_acls is not None:
            if user_acls:
                query_kwargs["where"] = {
                    "$or": [
                        {"is_public": True},
                        {"acl_tags": {"$in": sorted(user_acls)}},
                    ]
                }
            else:
                query_kwargs["where"] = {"is_public": True}

        try:
            res = self._collection.query(**query_kwargs)
        except Exception as exc:
            raise RetrieverError(f"Chroma query failed: {exc}") from exc

        ids = (res.get("ids") or [[]])[0]
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]

        out: list[ScoredChunk] = []
        for cid, text, meta, dist in zip(ids, docs, metas, dists):
            meta_dict = dict(meta or {})
            raw_acls = meta_dict.get("acl_tags") or ()
            if isinstance(raw_acls, str):
                acl_tags = tuple(t.strip() for t in raw_acls.split(",") if t.strip())
            else:
                acl_tags = tuple(str(t) for t in raw_acls)
            chunk = Chunk(
                chunk_id=str(cid),
                doc_id=str(meta_dict.get("doc_id") or cid),
                text=str(text or ""),
                source=str(meta_dict.get("source") or f"chroma:{self.collection_name}"),
                acl_tags=acl_tags,
                metadata=meta_dict,
            )
            out.append(ScoredChunk(chunk=chunk, stage1_score=1.0 / (1.0 + float(dist))))
        return out


def build_retriever(
    config: PipelineConfig,
    data_dir: Path | None = None,
    index_dir: Path | None = None,
) -> Retriever:
    """Create a Retriever from VECTOR_DB_PROVIDER (local | qdrant | chroma)."""
    provider = os.environ.get("VECTOR_DB_PROVIDER", "local").strip().lower()
    if provider == "qdrant":
        url = os.environ.get("QDRANT_URL", "http://localhost:6333")
        collection = os.environ.get("QDRANT_COLLECTION", "rag_chunks")
        api_key = os.environ.get("QDRANT_API_KEY")
        return QdrantRetriever(
            url=url,
            collection=collection,
            api_key=api_key,
            embed_model=config.embed_model,
        )
    if provider == "chroma":
        collection = os.environ.get("CHROMA_COLLECTION", "rag_chunks")
        persist_dir = os.environ.get("CHROMA_PERSIST_DIR")
        host = os.environ.get("CHROMA_HOST")
        port = int(os.environ.get("CHROMA_PORT") or "8000")
        return ChromaRetriever(
            collection=collection,
            persist_dir=persist_dir,
            host=host,
            port=port,
            embed_model=config.embed_model,
        )
    if provider != "local":
        raise ValueError(
            f"Unsupported VECTOR_DB_PROVIDER '{provider}'. Expected 'local', 'qdrant', or 'chroma'."
        )

    from rag.ingest import load_directory

    if (
        index_dir is not None
        and (index_dir / "chunks.jsonl").exists()
        and (index_dir / "embeddings.npz").exists()
    ):
        return HybridIndex.load(index_dir, embed_model=config.embed_model)
    if data_dir is not None and data_dir.exists():
        chunks = load_directory(data_dir, config.chunk_size_words, config.chunk_overlap_words)
        index = HybridIndex(chunks, embed_model=config.embed_model)
        if index_dir is not None:
            index.save(index_dir)
        return index
    return HybridIndex([], embed_model=config.embed_model)
