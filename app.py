"""Gradio Hugging Face Space UI for System-1 (Jev) + System-2 (LLM) RAG."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import gradio as gr
import numpy as np

try:
    import spaces

    _gpu_decorator = spaces.GPU
except ImportError:

    def _gpu_decorator(fn):
        return fn


from rag.generator import generate_answer
from rag.ingest import chunk_text, load_directory
from rag.jev_client import JevClient
from rag.models import PipelineConfig
from rag.pipeline import SHORT_CIRCUIT_MESSAGE, retrieve_with_gate
from rag.retriever import HybridIndex


@_gpu_decorator
def _embed_texts(texts: list[str]) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("BAAI/bge-small-en-v1.5")
    vecs = model.encode(
        texts,
        batch_size=64,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return np.asarray(vecs, dtype=np.float32)


@lru_cache(maxsize=4)
def _build_cached_index(file_key: tuple[str, ...], pasted_text: str) -> HybridIndex:
    chunks = []
    for file_path in file_key:
        chunks.extend(load_directory(Path(file_path)))
    if pasted_text.strip():
        chunks.extend(chunk_text(pasted_text.strip(), doc_id="pasted_notes", source="user_input"))
    if not chunks:
        raise gr.Error("Upload at least one document (.txt, .md, .pdf, .docx, .jsonl) or paste text.")
    return HybridIndex(chunks, embed_fn=_embed_texts)


def _build_index_from_inputs(files: list[str] | None, pasted_text: str) -> HybridIndex:
    file_key = tuple(sorted(files)) if files else ()
    return _build_cached_index(file_key, pasted_text.strip())


def run_rag_demo(
    files: list[str] | None,
    pasted_text: str,
    query: str,
    typesafe_key: str,
    llm_provider: str,
    llm_model: str,
    llm_key: str,
    threshold: float,
    include_clue: bool,
    final_max: int,
) -> tuple[str, str, list[list[Any]]]:
    if not query.strip():
        raise gr.Error("Enter a question.")

    ts_key = typesafe_key.strip() or os.environ.get("TYPESAFE_API_KEY", "")
    if not ts_key:
        raise gr.Error("Provide a TYPESAFE_API_KEY (or set it in Space Secrets).")

    env_key_map = {
        "gemini": "GEMINI_API_KEY",
        "openai": "OPENAI_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
    }
    resolved_llm_key = llm_key.strip() or os.environ.get(env_key_map[llm_provider], "")

    index = _build_index_from_inputs(files, pasted_text)
    config = PipelineConfig(
        jev_threshold=threshold,
        jev_include_clue=include_clue,
        jev_final_max=int(final_max),
        jev_use_cache=False,
        llm_provider=llm_provider,
        llm_model=llm_model.strip(),
    )
    client = JevClient(
        model=config.jev_model,
        api_key=ts_key,
        use_cache=False,
        include_clue=config.jev_include_clue,
        clue_weight=config.jev_clue_weight,
        timeout=30.0,
    )

    _, gate, s1_ms = retrieve_with_gate(
        query=query.strip(),
        index=index,
        config=config,
        scorer=client.score_group,
    )

    if gate.decision == "short_circuit":
        answer = SHORT_CIRCUIT_MESSAGE
    else:
        if not resolved_llm_key:
            raise gr.Error(f"Provide an API key for {llm_provider} (or set {env_key_map[llm_provider]}).")
        answer = generate_answer(query.strip(), gate.chunks, config, api_key=resolved_llm_key)

    gate_summary = (
        f"**Decision:** `{gate.decision}` (`{gate.reason}`) | "
        f"**Stage-1:** `{s1_ms:.1f} ms` | "
        f"**Jev:** `{gate.latency_ms:.1f} ms` ({gate.jev_calls} calls, {gate.input_tokens} tokens) | "
        f"**Chunks Passed:** `{len(gate.chunks)}`"
    )
    rows = [
        [
            i,
            c.chunk.chunk_id,
            round(c.jev_score, 4) if c.jev_score is not None else None,
            round(c.stage1_score, 5),
            c.chunk.source,
            c.chunk.text[:220] + ("..." if len(c.chunk.text) > 220 else ""),
        ]
        for i, c in enumerate(gate.chunks, start=1)
    ]
    return answer, gate_summary, rows


with gr.Blocks(title="System-1 RAG (Jev + LLM)") as demo:
    gr.Markdown(
        "# System-1 RAG (Jev Gatekeeper + LLM)\n"
        "Upload documents (`.txt`, `.md`, `.pdf`, `.docx`, `.jsonl`) or paste text, "
        "add your **TypeSafe** and **LLM** API keys, and watch Jev filter and gate chunks before generation."
    )
    with gr.Row():
        with gr.Column(scale=1):
            files_in = gr.File(
                label="Upload Documents",
                file_count="multiple",
                file_types=[".txt", ".md", ".pdf", ".docx", ".jsonl"],
            )
            pasted_in = gr.Textbox(label="Or Paste Reference Text", lines=5, placeholder="Paste text here...")
            ts_key_in = gr.Textbox(label="TYPESAFE_API_KEY", type="password", placeholder="Optional if set in Space Secrets")
            provider_in = gr.Dropdown(["gemini", "openai", "anthropic"], value="gemini", label="LLM Provider")
            model_in = gr.Textbox(value="gemini-3.5-flash-lite", label="LLM Model")
            llm_key_in = gr.Textbox(label="LLM API Key", type="password", placeholder="Optional if set in Space Secrets")
            threshold_in = gr.Slider(0.0, 0.99, value=0.85, step=0.05, label="Jev Confidence Threshold")
            clue_in = gr.Checkbox(value=False, label="Enable Multi-Hop Clue Scoring (--include-clue)")
            final_max_in = gr.Slider(1, 15, value=8, step=1, label="Max Chunks to LLM")

        with gr.Column(scale=2):
            query_in = gr.Textbox(label="Question", placeholder="Ask a question about your documents...")
            run_btn = gr.Button("Run System-1 RAG", variant="primary")
            answer_out = gr.Markdown(label="Answer")
            gate_out = gr.Markdown(label="Gate Telemetry")
            chunks_out = gr.Dataframe(
                headers=["#", "Chunk ID", "Jev Score", "Stage-1 RRF", "Source", "Preview"],
                label="Jev-Verified Chunks",
            )

    run_btn.click(
        fn=run_rag_demo,
        inputs=[
            files_in,
            pasted_in,
            query_in,
            ts_key_in,
            provider_in,
            model_in,
            llm_key_in,
            threshold_in,
            clue_in,
            final_max_in,
        ],
        outputs=[answer_out, gate_out, chunks_out],
    )

if __name__ == "__main__":
    demo.launch()
