"""Probe Jev API to verify schema and test maximum questions per request."""

from __future__ import annotations

from config import DEFAULT_CONFIG
from jev_client import JevAPIError, JevClient


def main() -> None:
    client = JevClient(
        model=DEFAULT_CONFIG.model,
        api_url=DEFAULT_CONFIG.api_url,
        cache_dir=DEFAULT_CONFIG.cache_dir,
    )
    query = "Does aspirin reduce the risk of heart attack?"
    for n in [10, 15, 25, 50]:
        chunks = [
            f"Study {i}: Aspirin therapy was evaluated in cardiovascular trials."
            if i % 3 == 0
            else f"Study {i}: Unrelated botany note about oak trees."
            for i in range(1, n + 1)
        ]
        try:
            scores, meta = client.score_group(query, chunks)
            print(
                f"n={n}: OK | answers={len(scores)} | "
                f"input_tokens={meta['input_tokens']} | cached={meta['cached']} | "
                f"sample_scores={scores[:3]}"
            )
        except JevAPIError as e:
            print(f"n={n}: FAILED -> {e}")
            break


if __name__ == "__main__":
    main()
