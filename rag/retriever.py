"""Stage-1 hybrid retrieval: Okapi BM25 + Dense Embeddings + ACL pre-filter + RRF."""

from __future__ import annotations

import json
import math
import os
import re
from collections import Counter
from pathlib import Path
from typing import Callable

import numpy as np

from rag.models import Chunk, ScoredChunk

EmbedFn = Callable[[list[str]], np.ndarray]

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class _BM25Scorer:
    """Lightweight Okapi BM25 index over tokenized documents."""

    def __init__(self, tokenized_docs: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.num_docs = len(tokenized_docs)
        self.doc_lens = np.array([len(doc) for doc in tokenized_docs], dtype=np.float64)
        self.avgdl = float(self.doc_lens.mean()) if self.num_docs > 0 else 1.0
        self.tf: list[Counter[str]] = [Counter(doc) for doc in tokenized_docs]

        df: Counter[str] = Counter()
        for counts in self.tf:
            df.update(counts.keys())

        self.idf: dict[str, float] = {
            term: math.log((self.num_docs - freq + 0.5) / (freq + 0.5) + 1.0)
            for term, freq in df.items()
        }

    def score_subset(self, query_tokens: list[str], indices: list[int]) -> np.ndarray:
        scores = np.zeros(len(indices), dtype=np.float64)
        if not query_tokens or not indices:
            return scores

        avgdl = self.avgdl if self.avgdl > 0 else 1.0
        for pos, doc_idx in enumerate(indices):
            counts = self.tf[doc_idx]
            dl = self.doc_lens[doc_idx]
            total = 0.0
            for term in query_tokens:
                freq = counts.get(term, 0)
                if freq == 0:
                    continue
                idf = self.idf.get(term, 0.0)
                denom = freq + self.k1 * (1.0 - self.b + self.b * dl / avgdl)
                total += idf * (freq * (self.k1 + 1.0)) / denom
            scores[pos] = total
        return scores


def _default_embed_fn(model_name: str) -> EmbedFn:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)

    def _encode(texts: list[str]) -> np.ndarray:
        vecs = model.encode(
            texts,
            batch_size=64,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vecs, dtype=np.float32)

    return _encode


class HybridIndex:
    """In-memory Stage-1 hybrid index combining BM25 and dense cosine similarity."""

    def __init__(
        self,
        chunks: list[Chunk],
        embed_fn: EmbedFn | None = None,
        embed_model: str = "BAAI/bge-small-en-v1.5",
        _precomputed_embeddings: np.ndarray | None = None,
    ) -> None:
        self.chunks = list(chunks)
        self.embed_model = embed_model
        self._embed_fn_override = embed_fn
        self._lazy_embed_fn: EmbedFn | None = None
        tokenized = [_tokenize(c.text) for c in self.chunks]
        self._bm25 = _BM25Scorer(tokenized)
        if _precomputed_embeddings is not None:
            if len(_precomputed_embeddings) != len(self.chunks):
                raise ValueError("Precomputed embeddings length does not match chunks.")
            self._embeddings = np.asarray(_precomputed_embeddings, dtype=np.float32)
        elif self.chunks:
            raw_vecs = self._get_embed_fn()([c.text for c in self.chunks])
            norms = np.linalg.norm(raw_vecs, axis=1, keepdims=True)
            norms = np.where(norms == 0, 1.0, norms)
            self._embeddings = np.asarray(raw_vecs / norms, dtype=np.float32)
        else:
            self._embeddings = np.zeros((0, 1), dtype=np.float32)

    @property
    def num_chunks(self) -> int:
        return len(self.chunks)

    def _get_embed_fn(self) -> EmbedFn:
        if self._embed_fn_override is not None:
            return self._embed_fn_override
        if self._lazy_embed_fn is None:
            self._lazy_embed_fn = _default_embed_fn(self.embed_model)
        return self._lazy_embed_fn

    def save(self, directory: Path) -> None:
        """Atomically persist chunks, embeddings, and manifest metadata to disk."""
        directory.mkdir(parents=True, exist_ok=True)
        chunks_tmp = directory / "chunks.jsonl.tmp"
        chunks_path = directory / "chunks.jsonl"
        with chunks_tmp.open("w", encoding="utf-8") as f:
            for c in self.chunks:
                f.write(
                    json.dumps(
                        {
                            "chunk_id": c.chunk_id,
                            "doc_id": c.doc_id,
                            "text": c.text,
                            "source": c.source,
                            "acl_tags": list(c.acl_tags),
                            "metadata": c.metadata,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        os.replace(chunks_tmp, chunks_path)

        embs_tmp = directory / "embeddings.tmp.npz"
        embs_path = directory / "embeddings.npz"
        np.savez(embs_tmp, embeddings=self._embeddings)
        os.replace(embs_tmp, embs_path)

        meta_tmp = directory / "meta.json.tmp"
        meta_path = directory / "meta.json"
        meta_tmp.write_text(
            json.dumps({"embed_model": self.embed_model, "num_chunks": len(self.chunks)}),
            encoding="utf-8",
        )
        os.replace(meta_tmp, meta_path)

    @classmethod
    def load(
        cls,
        directory: Path,
        embed_fn: EmbedFn | None = None,
        embed_model: str | None = None,
    ) -> HybridIndex:
        """Load persisted chunks and embeddings without re-embedding the corpus."""
        chunks_path = directory / "chunks.jsonl"
        embs_path = directory / "embeddings.npz"
        meta_path = directory / "meta.json"
        if not chunks_path.exists() or not embs_path.exists():
            raise FileNotFoundError(f"Persisted index not found in {directory}")

        saved_model = "BAAI/bge-small-en-v1.5"
        if meta_path.exists():
            saved_model = json.loads(meta_path.read_text(encoding="utf-8")).get("embed_model", saved_model)
        resolved_model = embed_model or saved_model
        if embed_model is not None and meta_path.exists() and embed_model != saved_model:
            raise ValueError(
                f"Persisted index embed_model '{saved_model}' does not match '{embed_model}'."
            )

        chunks: list[Chunk] = []
        with chunks_path.open("r", encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()
                if not line:
                    continue
                row = json.loads(line)
                chunks.append(
                    Chunk(
                        chunk_id=row["chunk_id"],
                        doc_id=row["doc_id"],
                        text=row["text"],
                        source=row["source"],
                        acl_tags=tuple(row.get("acl_tags") or ()),
                        metadata=dict(row.get("metadata") or {}),
                    )
                )
        with np.load(embs_path, allow_pickle=False) as npz:
            embeddings = npz["embeddings"]
        return cls(
            chunks=chunks,
            embed_fn=embed_fn,
            embed_model=resolved_model,
            _precomputed_embeddings=embeddings,
        )

    def _eligible_indices(self, user_acls: set[str] | None) -> list[int]:
        if user_acls is None:
            return list(range(len(self.chunks)))
        return [
            idx
            for idx, chunk in enumerate(self.chunks)
            if not chunk.acl_tags or bool(set(chunk.acl_tags) & user_acls)
        ]

    def search(
        self,
        query: str,
        top_n: int = 40,
        user_acls: set[str] | None = None,
        rrf_k: int = 60,
    ) -> list[ScoredChunk]:
        """Pre-filter by ACLs, then fuse BM25 and dense ranks with RRF."""
        eligible = self._eligible_indices(user_acls)
        if not eligible or top_n <= 0:
            return []

        bm25_scores = self._bm25.score_subset(_tokenize(query), eligible)

        q_vec = self._get_embed_fn()([query])[0]
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm > 0:
            q_vec = q_vec / q_norm
        dense_scores = self._embeddings[eligible] @ q_vec

        bm25_order = np.argsort(-bm25_scores)
        dense_order = np.argsort(-dense_scores)

        rrf_scores = np.zeros(len(eligible), dtype=np.float64)
        for rank, pos in enumerate(bm25_order, start=1):
            rrf_scores[pos] += 1.0 / (rrf_k + rank)
        for rank, pos in enumerate(dense_order, start=1):
            rrf_scores[pos] += 1.0 / (rrf_k + rank)

        top_positions = np.argsort(-rrf_scores)[:top_n]
        return [
            ScoredChunk(
                chunk=self.chunks[eligible[int(pos)]],
                stage1_score=float(rrf_scores[int(pos)]),
            )
            for pos in top_positions
        ]
