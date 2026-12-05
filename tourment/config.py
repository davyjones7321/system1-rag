"""Central configuration for the Jev tournament rerank experiment."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    # Tournament parameters
    GROUP_SIZE: int = 10
    THRESHOLD: float = 0.5
    PER_GROUP_CAP: int = 3
    FINAL_MAX: int = 10
    MAX_ROUNDS: int = 3
    seed: int = 42

    # Jev API parameters
    model: str = "jev-1.13.0"
    api_url: str = "https://api.typesafe.ai/v1/systemone"
    concurrency: int = 8
    max_jev_calls_per_query: int = 100
    price_per_million_input_tokens: float = 0.042
    cache_dir: str = "jev_cache"

    # Evaluation parameters
    dataset_name: str = "scifact"
    top_k_candidates: int = 300
    num_queries: int = 50
    query_sample_seed: int = 42
    embed_model: str = "BAAI/bge-small-en-v1.5"
    cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"


DEFAULT_CONFIG = Config()
GROUP_25_CONFIG = Config(GROUP_SIZE=25)
CONFIGS = {
    "default": DEFAULT_CONFIG,
    "group_25": GROUP_25_CONFIG,
}
