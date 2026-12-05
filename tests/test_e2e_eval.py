"""Tests for the end-to-end evaluation harness and trace recording."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from eval.e2e_eval import load_eval_queries, run_evaluation
from rag.models import Chunk, PipelineConfig
from rag.retriever import HybridIndex


def _fake_embed(texts: list[str]) -> np.ndarray:
    vecs = np.zeros((len(texts), 16), dtype=np.float32)
    for row_idx, text in enumerate(texts):
        for word in text.lower().split():
            vecs[row_idx, hash(word) % 16] += 1.0
    return vecs


def test_e2e_eval_records_full_traces_and_summary(tmp_path: Path) -> None:
    chunks = [
        Chunk(chunk_id="c1", doc_id="d1", text="Paris is the capital of France.", source="geo.txt"),
        Chunk(chunk_id="c2", doc_id="d2", text="Jev returns calibrated noul scores.", source="ai.txt"),
    ]
    index = HybridIndex(chunks, embed_fn=_fake_embed)

    q_file = tmp_path / "queries.jsonl"
    q_file.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "qid": "q1",
                        "query": "What is the capital of France?",
                        "gold_answers": ["Paris"],
                        "gold_doc_ids": ["d1"],
                        "answerable": True,
                    }
                ),
                json.dumps(
                    {
                        "qid": "q2",
                        "query": "Who won the 2099 World Cup?",
                        "gold_answers": [],
                        "gold_doc_ids": [],
                        "answerable": False,
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    eval_queries = load_eval_queries(q_file)
    assert len(eval_queries) == 2

    def fake_scorer(query: str, texts: list[str], safety: bool):
        if "capital of France" in query:
            return [(0.95 if "Paris" in t else 0.1, True) for t in texts], {"input_tokens": 100}
        return [(0.1, True) for _ in texts], {"input_tokens": 80}

    def fake_llm(query: str, chunks_in, cfg) -> str:
        return "The capital of France is Paris [1]."

    traces_path = tmp_path / "traces.jsonl"
    summary_path = tmp_path / "summary.json"
    summary = run_evaluation(
        eval_queries=eval_queries,
        index=index,
        config=PipelineConfig(stage1_top_n=2, jev_threshold=0.5),
        scorer=fake_scorer,
        generator_fn=fake_llm,
        traces_out=traces_path,
        summary_out=summary_path,
    )

    assert summary["total_queries"] == 2
    assert summary["jev_gate"]["gate_counts"] == {"pass": 1, "short_circuit": 1, "fallback": 0}
    assert summary["jev_gate"]["abstention_accuracy"] == 1.0
    assert summary["llm"]["calls"] == 1
    assert summary["llm"]["skipped_calls"] == 1
    assert summary["answer_quality"]["avg_substring_match"] == 1.0

    lines = [json.loads(line) for line in traces_path.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 2
    assert lines[0]["llm"]["citation_indices"] == [1]
    assert lines[1]["jev_gate"]["decision"] == "short_circuit"
    assert lines[1]["llm"]["called"] is False
    assert summary_path.exists()
