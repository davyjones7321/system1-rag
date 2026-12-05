"""Tournament reranking logic using a group-based scorer."""

from __future__ import annotations

import random
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable

from config import Config

# Scorer signature: (query, chunk_texts) -> (scores, meta_dict)
ScorerFn = Callable[[str, list[str]], tuple[list[float], dict[str, Any]]]


@dataclass
class Candidate:
    doc_id: str
    text: str
    embed_score: float = 0.0
    last_score: float = 0.0


@dataclass
class RoundStats:
    round_num: int
    num_candidates: int
    num_groups: int
    num_survivors: int
    fallback_triggered: bool
    survivor_ids: list[str]


@dataclass
class TournamentResult:
    ranked: list[Candidate]
    jev_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_calls: int = 0
    uncached_call_latencies: list[float] = field(default_factory=list)
    fallback_events: int = 0
    call_cap_hit: bool = False
    rounds: list[RoundStats] = field(default_factory=list)


def _chunk_list(items: list[Candidate], size: int) -> list[list[Candidate]]:
    return [items[i : i + size] for i in range(0, len(items), size)]


def run_tournament(
    query: str,
    candidates: list[Candidate],
    scorer: ScorerFn,
    config: Config,
) -> TournamentResult:
    """Run seeded tournament reranking over candidate chunks."""
    if not candidates:
        return TournamentResult(ranked=[])

    # Work on shallow copies so input objects are not mutated across runs.
    pool = [
        Candidate(
            doc_id=c.doc_id,
            text=c.text,
            embed_score=c.embed_score,
            last_score=c.last_score,
        )
        for c in candidates
    ]

    rng = random.Random(config.seed)
    jev_calls = 0
    input_tokens = 0
    output_tokens = 0
    cached_calls = 0
    uncached_call_latencies: list[float] = []
    fallback_events = 0
    call_cap_hit = False
    round_stats: list[RoundStats] = []

    for round_num in range(1, config.MAX_ROUNDS + 1):
        if jev_calls >= config.max_jev_calls_per_query:
            call_cap_hit = True
            break

        rng.shuffle(pool)
        groups = _chunk_list(pool, config.GROUP_SIZE)

        remaining_budget = config.max_jev_calls_per_query - jev_calls
        if len(groups) > remaining_budget:
            groups = groups[:remaining_budget]
            call_cap_hit = True

        def _score_one(group: list[Candidate]) -> tuple[list[float], dict[str, Any]]:
            return scorer(query, [c.text for c in group])

        if config.concurrency > 1 and len(groups) > 1:
            with ThreadPoolExecutor(max_workers=config.concurrency) as executor:
                group_results = list(executor.map(_score_one, groups))
        else:
            group_results = [_score_one(g) for g in groups]

        jev_calls += len(groups)

        round_scored: list[Candidate] = []
        survivors: list[Candidate] = []

        for group, (scores, meta) in zip(groups, group_results):
            if len(scores) != len(group):
                raise ValueError(
                    f"Scorer returned {len(scores)} scores for group of {len(group)}"
                )
            input_tokens += int(meta.get("input_tokens", 0))
            output_tokens += int(meta.get("output_tokens", 0))
            if meta.get("cached", False):
                cached_calls += 1
            if meta.get("uncached_latency_sec") is not None:
                uncached_call_latencies.append(float(meta["uncached_latency_sec"]))

            for cand, score in zip(group, scores):
                cand.last_score = float(score)
                round_scored.append(cand)

            passing = [c for c in group if c.last_score >= config.THRESHOLD]
            passing.sort(key=lambda c: c.last_score, reverse=True)
            survivors.extend(passing[: config.PER_GROUP_CAP])

        fallback_triggered = False
        if not survivors and round_scored:
            fallback_triggered = True
            fallback_events += 1
            round_scored_sorted = sorted(
                round_scored, key=lambda c: c.last_score, reverse=True
            )
            survivors = round_scored_sorted[:3]

        round_stats.append(
            RoundStats(
                round_num=round_num,
                num_candidates=len(round_scored),
                num_groups=len(groups),
                num_survivors=len(survivors),
                fallback_triggered=fallback_triggered,
                survivor_ids=[c.doc_id for c in survivors],
            )
        )

        pool = survivors
        if len(pool) <= config.FINAL_MAX or call_cap_hit:
            break

    final_ranked = sorted(pool, key=lambda c: c.last_score, reverse=True)
    return TournamentResult(
        ranked=final_ranked,
        jev_calls=jev_calls,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cached_calls=cached_calls,
        uncached_call_latencies=uncached_call_latencies,
        fallback_events=fallback_events,
        call_cap_hit=call_cap_hit,
        rounds=round_stats,
    )
