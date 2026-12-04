"""Unit tests for tournament reranking logic using a fake scorer (no network)."""

from __future__ import annotations

from config import Config
from tournament import Candidate, run_tournament


def _make_candidates(n: int) -> list[Candidate]:
    return [
        Candidate(doc_id=f"doc_{i}", text=f"text_{i}", embed_score=float(n - i))
        for i in range(n)
    ]


def test_grouping_and_call_count():
    seen_group_sizes: list[int] = []

    def fake_scorer(query: str, chunks: list[str]):
        seen_group_sizes.append(len(chunks))
        return [0.9 for _ in chunks], {"input_tokens": 10, "output_tokens": 1}

    cfg = Config(
        GROUP_SIZE=10,
        THRESHOLD=0.5,
        PER_GROUP_CAP=3,
        FINAL_MAX=10,
        MAX_ROUNDS=1,
        seed=42,
        concurrency=1,
    )
    res = run_tournament("q", _make_candidates(25), fake_scorer, cfg)
    assert seen_group_sizes == [10, 10, 5]
    assert res.jev_calls == 3
    assert res.input_tokens == 30


def test_seeded_shuffle_is_reproducible():
    calls_a: list[list[str]] = []
    calls_b: list[list[str]] = []
    calls_c: list[list[str]] = []

    def make_scorer(log: list[list[str]]):
        def _scorer(query: str, chunks: list[str]):
            log.append(list(chunks))
            return [0.8 for _ in chunks], {}

        return _scorer

    cands = _make_candidates(20)
    cfg1 = Config(GROUP_SIZE=10, MAX_ROUNDS=2, seed=42, concurrency=1)
    cfg2 = Config(GROUP_SIZE=10, MAX_ROUNDS=2, seed=42, concurrency=1)
    cfg3 = Config(GROUP_SIZE=10, MAX_ROUNDS=2, seed=99, concurrency=1)

    res1 = run_tournament("q", cands, make_scorer(calls_a), cfg1)
    res2 = run_tournament("q", cands, make_scorer(calls_b), cfg2)
    run_tournament("q", cands, make_scorer(calls_c), cfg3)

    assert calls_a == calls_b
    assert [c.doc_id for c in res1.ranked] == [c.doc_id for c in res2.ranked]
    assert calls_a != calls_c


def test_threshold_filtering():
    score_map = {f"text_{i}": (0.6 if i % 2 == 0 else 0.4) for i in range(10)}

    def fake_scorer(query: str, chunks: list[str]):
        return [score_map[t] for t in chunks], {}

    cfg = Config(
        GROUP_SIZE=10,
        THRESHOLD=0.5,
        PER_GROUP_CAP=10,
        FINAL_MAX=10,
        MAX_ROUNDS=1,
        concurrency=1,
    )
    res = run_tournament("q", _make_candidates(10), fake_scorer, cfg)
    survivor_ids = {c.doc_id for c in res.ranked}
    assert survivor_ids == {f"doc_{i}" for i in range(0, 10, 2)}
    assert all(c.last_score >= 0.5 for c in res.ranked)


def test_per_group_cap_keeps_highest_scoring():
    score_map = {f"text_{i}": 0.5 + 0.04 * i for i in range(10)}

    def fake_scorer(query: str, chunks: list[str]):
        return [score_map[t] for t in chunks], {}

    cfg = Config(
        GROUP_SIZE=10,
        THRESHOLD=0.5,
        PER_GROUP_CAP=3,
        FINAL_MAX=10,
        MAX_ROUNDS=1,
        concurrency=1,
    )
    res = run_tournament("q", _make_candidates(10), fake_scorer, cfg)
    assert len(res.ranked) == 3
    assert [c.doc_id for c in res.ranked] == ["doc_9", "doc_8", "doc_7"]


def test_zero_survivor_fallback():
    score_map = {f"text_{i}": 0.05 * i for i in range(8)}  # max = 0.35 < 0.5

    def fake_scorer(query: str, chunks: list[str]):
        return [score_map[t] for t in chunks], {}

    cfg = Config(
        GROUP_SIZE=4,
        THRESHOLD=0.5,
        PER_GROUP_CAP=3,
        FINAL_MAX=10,
        MAX_ROUNDS=2,
        concurrency=1,
    )
    res = run_tournament("q", _make_candidates(8), fake_scorer, cfg)
    assert res.fallback_events == 1
    assert res.rounds[0].fallback_triggered is True
    assert len(res.ranked) == 3
    assert [c.doc_id for c in res.ranked] == ["doc_7", "doc_6", "doc_5"]


def test_stop_rule_final_max_and_max_rounds():
    # Stop early when survivors <= FINAL_MAX
    def all_pass(query: str, chunks: list[str]):
        return [0.9 for _ in chunks], {}

    cfg_early = Config(
        GROUP_SIZE=10,
        THRESHOLD=0.5,
        PER_GROUP_CAP=3,
        FINAL_MAX=10,
        MAX_ROUNDS=3,
        concurrency=1,
    )
    # 30 candidates -> 3 groups -> 3*3 = 9 survivors <= FINAL_MAX(10) -> stops after round 1
    res_early = run_tournament("q", _make_candidates(30), all_pass, cfg_early)
    assert len(res_early.rounds) == 1
    assert len(res_early.ranked) == 9

    # Stop at MAX_ROUNDS even if survivors > FINAL_MAX
    cfg_max_rounds = Config(
        GROUP_SIZE=10,
        THRESHOLD=0.5,
        PER_GROUP_CAP=8,
        FINAL_MAX=5,
        MAX_ROUNDS=2,
        concurrency=1,
    )
    # 30 -> 24 -> 24 (capped at 2 rounds)
    res_max = run_tournament("q", _make_candidates(30), all_pass, cfg_max_rounds)
    assert len(res_max.rounds) == 2
    assert len(res_max.ranked) > 5


def test_call_cap_enforced():
    calls = 0

    def fake_scorer(query: str, chunks: list[str]):
        nonlocal calls
        calls += 1
        return [0.9 for _ in chunks], {}

    cfg = Config(
        GROUP_SIZE=10,
        THRESHOLD=0.5,
        PER_GROUP_CAP=5,
        FINAL_MAX=5,
        MAX_ROUNDS=3,
        max_jev_calls_per_query=4,
        concurrency=1,
    )
    # 50 candidates = 5 groups in round 1, but cap is 4 calls
    res = run_tournament("q", _make_candidates(50), fake_scorer, cfg)
    assert calls == 4
    assert res.jev_calls == 4
    assert res.call_cap_hit is True
