"""FastAPI HTTP service for the System-1 (Jev) + System-2 (LLM) RAG pipeline."""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, HTTPException
from dotenv import load_dotenv
from pydantic import BaseModel, Field, StringConstraints
from starlette.concurrency import run_in_threadpool

from rag.generator import LLMGenerationError
from rag.jev_client import JevAPIError
from rag.jev_reranker import ScorerFn
from rag.models import GateDecision, PipelineConfig
from rag.pipeline import GeneratorFn, run_query
from rag.vector_store import Retriever, RetrieverError, build_retriever

logger = logging.getLogger(__name__)


class QueryRequest(BaseModel):
    query: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1, max_length=4096),
    ] = Field(..., description="Non-empty user query text.")
    user_acls: list[str] = Field(
        default_factory=list,
        description="ACL tags for the requesting user; defaults to [] (public chunks only).",
    )


class CitationOut(BaseModel):
    chunk_id: str
    doc_id: str
    source: str
    text: str
    stage1_score: float
    jev_score: float | None = None


class QueryResponse(BaseModel):
    answer: str
    gate_decision: GateDecision
    gate_reason: str
    jev_calls: int
    jev_input_tokens: int
    citations: list[CitationOut]
    llm_model: str | None = None
    total_latency_ms: float


def create_app(
    index: Retriever | None = None,
    config: PipelineConfig | None = None,
    scorer: ScorerFn | None = None,
    generator_fn: GeneratorFn | None = None,
    data_dir: Path | None = None,
    index_dir: Path | None = None,
) -> FastAPI:
    """Create a FastAPI app with a preloaded or lifespan-loaded Retriever."""
    load_dotenv()
    cfg = config or PipelineConfig(
        llm_provider=os.environ.get("LLM_PROVIDER", "gemini"),
        llm_model=os.environ.get("LLM_MODEL", "gemini-3.5-flash-lite"),
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if getattr(app.state, "index", None) is None:
            resolved_data = data_dir or (
                Path(os.environ["RAG_DATA_DIR"]) if os.environ.get("RAG_DATA_DIR") else None
            )
            resolved_idx = index_dir or (
                Path(os.environ["RAG_INDEX_DIR"]) if os.environ.get("RAG_INDEX_DIR") else None
            )
            app.state.index = await run_in_threadpool(
                build_retriever, cfg, resolved_data, resolved_idx
            )
        yield

    app = FastAPI(title="System-1 / System-2 RAG API", version="0.1.0", lifespan=lifespan)
    app.state.index = index
    app.state.config = cfg
    app.state.scorer = scorer
    app.state.generator_fn = generator_fn

    @app.get("/health")
    def health() -> dict[str, Any]:
        idx: Retriever | None = getattr(app.state, "index", None)
        return {
            "status": "ok",
            "index_loaded": idx is not None,
            "num_chunks": idx.num_chunks if idx is not None else 0,
        }

    @app.post("/query", response_model=QueryResponse)
    async def query_endpoint(req: QueryRequest) -> QueryResponse:
        idx: Retriever | None = getattr(app.state, "index", None)
        if idx is None:
            raise HTTPException(status_code=503, detail="Index not initialized.")
        try:
            resp = await run_in_threadpool(
                run_query,
                req.query,
                idx,
                app.state.config,
                app.state.scorer,
                app.state.generator_fn,
                set(req.user_acls),
            )
        except (JevAPIError, LLMGenerationError, RetrieverError) as exc:
            logger.exception("Upstream RAG provider failure")
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        return QueryResponse(
            answer=resp.answer,
            gate_decision=resp.gate.decision,
            gate_reason=resp.gate.reason,
            jev_calls=resp.gate.jev_calls,
            jev_input_tokens=resp.gate.input_tokens,
            citations=[
                CitationOut(
                    chunk_id=c.chunk.chunk_id,
                    doc_id=c.chunk.doc_id,
                    source=c.chunk.source,
                    text=c.chunk.text,
                    stage1_score=c.stage1_score,
                    jev_score=c.jev_score,
                )
                for c in resp.citations
            ],
            llm_model=resp.llm_model,
            total_latency_ms=resp.total_latency_ms,
        )

    return app


app = create_app()
