"""Separate end-to-end RAG evaluation harness recording full per-stage traces and aggregate metrics."""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from rag.generator import generate_answer
from rag.ingest import load_directory
from rag.jev_client import JevClient
from rag.jev_reranker import ScorerFn
from rag.models import PipelineConfig, ScoredChunk
from rag.pipeline import SHORT_CIRCUIT_MESSAGE, retrieve_with_gate
from rag.retriever import HybridIndex

GeneratorFn = Callable[[str, Sequence[ScoredChunk], PipelineConfig], str]

_WORD_RE = re.compile(r"[a-z0-9]+")
_CITATION_RE = re.compile(r"\[(\d+)\]")


@dataclass(frozen=True)
class EvalQuery:
    qid: str
    query: str
    gold_answers: tuple[str, ...] = ()
    gold_doc_ids: tuple[str, ...] = ()
    answerable: bool = True


def _normalize_tokens(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def token_f1(prediction: str, gold_answers: Sequence[str]) -> float:
    if not gold_answers:
        return 0.0
    pred_tokens = _normalize_tokens(prediction)
    if not pred_tokens:
        return 0.0
    pred_counts = Counter(pred_tokens)
    best = 0.0
    for gold in gold_answers:
        gold_tokens = _normalize_tokens(gold)
        if not gold_tokens:
            continue
        gold_counts = Counter(gold_tokens)
        common = sum((pred_counts & gold_counts).values())
        if common == 0:
            continue
        prec = common / len(pred_tokens)
        rec = common / len(gold_tokens)
        best = max(best, 2 * prec * rec / (prec + rec))
    return best


def exact_match(prediction: str, gold_answers: Sequence[str]) -> float:
    if not gold_answers:
        return 0.0
    norm_pred = " ".join(_normalize_tokens(prediction))
    return 1.0 if any(norm_pred == " ".join(_normalize_tokens(g)) for g in gold_answers) else 0.0


def substring_match(prediction: str, gold_answers: Sequence[str]) -> float:
    if not gold_answers:
        return 0.0
    norm_pred = " ".join(_normalize_tokens(prediction))
    return (
        1.0
        if any(
            (norm_gold := " ".join(_normalize_tokens(g))) and norm_gold in norm_pred
            for g in gold_answers
        )
        else 0.0
    )


def doc_recall(retrieved_doc_ids: Sequence[str], gold_doc_ids: Sequence[str]) -> float | None:
    if not gold_doc_ids:
        return None
    gold = set(gold_doc_ids)
    hits = len(gold & set(retrieved_doc_ids))
    return hits / len(gold)


def load_eval_queries(path: Path) -> list[EvalQuery]:
    """Load QA evaluation queries from a JSONL file."""
    queries: list[EvalQuery] = []
    with path.open("r", encoding="utf-8") as f:
        for idx, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            row = json.loads(line)
            qid = str(row.get("qid") or row.get("id") or row.get("_id") or idx)
            query = str(row["query"])
            raw_ans = row.get("gold_answers") or row.get("answers") or row.get("answer") or ()
            if isinstance(raw_ans, str):
                gold_answers = (raw_ans,) if raw_ans else ()
            else:
                gold_answers = tuple(str(a) for a in raw_ans if a)
            raw_docs = row.get("gold_doc_ids") or row.get("doc_ids") or ()
            gold_doc_ids = tuple(str(d) for d in raw_docs)
            answerable = bool(row.get("answerable", bool(gold_answers)))
            queries.append(
                EvalQuery(
                    qid=qid,
                    query=query,
                    gold_answers=gold_answers,
                    gold_doc_ids=gold_doc_ids,
                    answerable=answerable,
                )
            )
    return queries


def run_evaluation(
    eval_queries: Sequence[EvalQuery],
    index: HybridIndex,
    config: PipelineConfig,
    scorer: ScorerFn | None = None,
    generator_fn: GeneratorFn | None = None,
    user_acls: set[str] | None = None,
    price_per_million_input_tokens: float = 0.042,
    llm_rpm: float | None = None,
    traces_out: Path | None = None,
    summary_out: Path | None = None,
) -> dict[str, Any]:
    """Run full pipeline evaluation and record per-query traces + aggregate summary."""
    if scorer is None:
        client = JevClient(
            model=config.jev_model,
            api_url=config.jev_api_url,
            cache_dir=config.jev_cache_dir,
            timeout=config.jev_timeout_sec,
            use_cache=config.jev_use_cache,
            include_clue=config.jev_include_clue,
            clue_weight=config.jev_clue_weight,
        )
        scorer = client.score_group
    gen = generator_fn or generate_answer

    min_llm_interval = (60.0 / llm_rpm) if (llm_rpm and llm_rpm > 0) else 0.0
    last_llm_call_ts = 0.0

    traces: list[dict[str, Any]] = []
    gate_counts: dict[str, int] = {"pass": 0, "short_circuit": 0, "fallback": 0}

    trace_fh = None
    if traces_out is not None:
        traces_out.parent.mkdir(parents=True, exist_ok=True)
        trace_fh = traces_out.open("w", encoding="utf-8")

    try:
        for item in eval_queries:
            t_total = time.perf_counter()

            # Stage 1 + Stage 2 (including optional Pattern 2 & 3 multi-hop)
            s1_cands, gate, s1_ms = retrieve_with_gate(
                query=item.query,
                index=index,
                config=config,
                scorer=scorer,
                user_acls=user_acls,
            )
            s1_doc_ids = [c.chunk.doc_id for c in s1_cands]
            gate_counts[gate.decision] += 1
            jev_cost_usd = gate.input_tokens * price_per_million_input_tokens / 1_000_000.0
            jev_doc_ids = [c.chunk.doc_id for c in gate.chunks]

            # Stage 3: System 2 LLM
            llm_called = gate.decision != "short_circuit"
            llm_ms = 0.0
            sleep_ms = 0.0
            llm_error: str | None = None
            if llm_called:
                if min_llm_interval > 0.0 and last_llm_call_ts > 0.0:
                    wait_sec = min_llm_interval - (time.perf_counter() - last_llm_call_ts)
                    if wait_sec > 0:
                        t_sleep = time.perf_counter()
                        time.sleep(wait_sec)
                        sleep_ms = (time.perf_counter() - t_sleep) * 1000.0
                t_llm = time.perf_counter()
                try:
                    answer = gen(item.query, gate.chunks, config)
                except Exception as exc:
                    llm_error = f"{type(exc).__name__}: {exc}"
                    answer = ""
                last_llm_call_ts = time.perf_counter()
                llm_ms = (last_llm_call_ts - t_llm) * 1000.0
                llm_model: str | None = f"{config.llm_provider}:{config.llm_model}"
            else:
                answer = SHORT_CIRCUIT_MESSAGE
                llm_model = None

            total_ms = max(0.0, (time.perf_counter() - t_total) * 1000.0 - sleep_ms)
            citations_used = [int(m) for m in _CITATION_RE.findall(answer)]

            # Scoring
            abstention_correct = (gate.decision == "short_circuit") == (not item.answerable)
            em = exact_match(answer, item.gold_answers) if item.answerable else 0.0
            f1 = token_f1(answer, item.gold_answers) if item.answerable else 0.0
            sub = substring_match(answer, item.gold_answers) if item.answerable else 0.0

            trace = {
                "qid": item.qid,
                "query": item.query,
                "answerable": item.answerable,
                "gold_answers": list(item.gold_answers),
                "gold_doc_ids": list(item.gold_doc_ids),
                "stage1": {
                    "latency_ms": round(s1_ms, 3),
                    "num_candidates": len(s1_cands),
                    "candidate_chunk_ids": [c.chunk.chunk_id for c in s1_cands],
                    "candidate_scores": [round(c.stage1_score, 6) for c in s1_cands],
                    "recall_at_n": doc_recall(s1_doc_ids, item.gold_doc_ids),
                },
                "jev_gate": {
                    "decision": gate.decision,
                    "reason": gate.reason,
                    "latency_ms": round(gate.latency_ms, 3),
                    "calls": gate.jev_calls,
                    "input_tokens": gate.input_tokens,
                    "cost_usd": round(jev_cost_usd, 8),
                    "surviving_chunk_ids": [c.chunk.chunk_id for c in gate.chunks],
                    "surviving_scores": [round(c.jev_score or 0.0, 4) for c in gate.chunks],
                    "recall_at_k": doc_recall(jev_doc_ids, item.gold_doc_ids),
                },
                "llm": {
                    "called": llm_called,
                    "model": llm_model,
                    "latency_ms": round(llm_ms, 3),
                    "error": llm_error,
                    "answer": answer,
                    "citation_indices": citations_used,
                },
                "scores": {
                    "abstention_correct": abstention_correct,
                    "exact_match": round(em, 4),
                    "token_f1": round(f1, 4),
                    "substring_match": round(sub, 4),
                },
                "total_latency_ms": round(total_ms, 3),
            }
            traces.append(trace)
            if trace_fh is not None:
                trace_fh.write(json.dumps(trace, ensure_ascii=False) + "\n")
                trace_fh.flush()
    finally:
        if trace_fh is not None:
            trace_fh.close()

    n = len(traces)
    def _mean(vals: list[float]) -> float:
        return round(sum(vals) / len(vals), 4) if vals else 0.0

    s1_recalls = [t["stage1"]["recall_at_n"] for t in traces if t["stage1"]["recall_at_n"] is not None]
    jev_recalls = [t["jev_gate"]["recall_at_k"] for t in traces if t["jev_gate"]["recall_at_k"] is not None]
    answerable_traces = [t for t in traces if t["answerable"]]
    unanswerable_traces = [t for t in traces if not t["answerable"]]

    summary: dict[str, Any] = {
        "total_queries": n,
        "answerable_queries": len(answerable_traces),
        "unanswerable_queries": len(unanswerable_traces),
        "config": asdict(config),
        "stage1": {
            "avg_latency_ms": _mean([t["stage1"]["latency_ms"] for t in traces]),
            "avg_recall_at_n": _mean(s1_recalls) if s1_recalls else None,
        },
        "jev_gate": {
            "gate_counts": gate_counts,
            "avg_latency_ms": _mean([t["jev_gate"]["latency_ms"] for t in traces]),
            "total_calls": sum(t["jev_gate"]["calls"] for t in traces),
            "total_input_tokens": sum(t["jev_gate"]["input_tokens"] for t in traces),
            "total_cost_usd": round(sum(t["jev_gate"]["cost_usd"] for t in traces), 6),
            "avg_recall_at_k": _mean(jev_recalls) if jev_recalls else None,
            "abstention_accuracy": _mean([1.0 if t["scores"]["abstention_correct"] else 0.0 for t in traces]),
            "false_refusal_rate": _mean([1.0 if t["jev_gate"]["decision"] == "short_circuit" else 0.0 for t in answerable_traces]) if answerable_traces else 0.0,
            "false_pass_rate": _mean([1.0 if t["jev_gate"]["decision"] != "short_circuit" else 0.0 for t in unanswerable_traces]) if unanswerable_traces else 0.0,
        },
        "llm": {
            "calls": sum(1 for t in traces if t["llm"]["called"]),
            "skipped_calls": sum(1 for t in traces if not t["llm"]["called"]),
            "avg_latency_ms_when_called": _mean([t["llm"]["latency_ms"] for t in traces if t["llm"]["called"]]),
        },
        "answer_quality": {
            "avg_exact_match": _mean([t["scores"]["exact_match"] for t in answerable_traces]),
            "avg_token_f1": _mean([t["scores"]["token_f1"] for t in answerable_traces]),
            "avg_substring_match": _mean([t["scores"]["substring_match"] for t in answerable_traces]),
        },
        "avg_total_latency_ms": _mean([t["total_latency_ms"] for t in traces]),
    }

    if summary_out is not None:
        summary_out.parent.mkdir(parents=True, exist_ok=True)
        summary_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full end-to-end RAG evaluation with trace recording.")
    parser.add_argument("--data", type=Path, required=True, help="Corpus directory or JSONL.")
    parser.add_argument("--queries", type=Path, required=True, help="Evaluation QA JSONL file.")
    parser.add_argument("--provider", type=str, default="openai", help="LLM provider: openai|gemini|anthropic.")
    parser.add_argument("--model", type=str, default="gpt-4o-mini", help="LLM model name.")
    parser.add_argument("--threshold", type=float, default=0.5, help="Jev gate threshold.")
    parser.add_argument("--top-n", type=int, default=40, help="Stage-1 candidate count.")
    parser.add_argument("--final-max", type=int, default=8, help="Max chunks passed from Jev gate to LLM.")
    parser.add_argument("--include-clue", action="store_true", help="Enable dual direct+clue noul scoring.")
    parser.add_argument("--multihop", action="store_true", help="Enable Pattern 2+3 multi-hop decomposition and hop-2 retrieval.")
    parser.add_argument("--no-jev", action="store_true", help="Baseline mode: bypass Jev and pass Stage-1 top-k directly to LLM.")
    parser.add_argument("--no-cache", action="store_true", help="Bypass Jev disk cache for live latency testing.")
    parser.add_argument("--llm-rpm", type=float, default=None, help="Optional max LLM requests per minute for pacing.")
    parser.add_argument("--traces-out", type=Path, default=Path("eval/eval_traces.jsonl"))
    parser.add_argument("--summary-out", type=Path, default=Path("eval/eval_summary.json"))
    args = parser.parse_args()

    config = PipelineConfig(
        stage1_top_n=args.top_n,
        jev_threshold=args.threshold,
        jev_final_max=args.final_max,
        llm_provider=args.provider,
        llm_model=args.model,
        jev_timeout_sec=30.0,
        jev_include_clue=args.include_clue,
        jev_use_cache=not args.no_cache,
        enable_multihop=args.multihop,
    )
    chunks = load_directory(args.data, config.chunk_size_words, config.chunk_overlap_words)
    index = HybridIndex(chunks, embed_model=config.embed_model)
    eval_queries = load_eval_queries(args.queries)

    scorer_override = None
    if args.no_jev:
        def _bypass_jev(query: str, texts: list[str], safety: bool):
            return [(1.0, True) for _ in texts], {"input_tokens": 0}
        scorer_override = _bypass_jev

    summary = run_evaluation(
        eval_queries=eval_queries,
        index=index,
        config=config,
        scorer=scorer_override,
        llm_rpm=args.llm_rpm,
        traces_out=args.traces_out,
        summary_out=args.summary_out,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
