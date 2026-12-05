"""Client for TypeSafe's System One (Jev) API with disk caching and 429/529 retry."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv


class JevAPIError(RuntimeError):
    """Raised when the Jev API returns an unrecoverable error."""


class JevClient:
    def __init__(
        self,
        model: str,
        api_url: str = "https://api.typesafe.ai/v1/systemone",
        cache_dir: str | Path = "jev_cache",
        api_key: str | None = None,
        timeout: float = 60.0,
        max_retries: int = 6,
    ) -> None:
        load_dotenv()
        self.model = model
        self.api_url = api_url
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.api_key = api_key or os.environ.get("TYPESAFE_API_KEY")
        self.timeout = timeout
        self.max_retries = max_retries

    @staticmethod
    def build_payload(model: str, query: str, chunks: list[str]) -> dict[str, Any]:
        numbered = "\n\n".join(f"[{i}] {text}" for i, text in enumerate(chunks, start=1))
        state = f"Query: {query}\n\nChunks:\n{numbered}"
        questions = {
            f"q_{i}": {
                "type": "noul",
                "instructions": f"Is chunk {i} relevant to answering the query?",
            }
            for i in range(1, len(chunks) + 1)
        }
        return {
            "model": model,
            "state": state,
            "questions": questions,
        }

    @staticmethod
    def hash_payload(payload: dict[str, Any]) -> str:
        canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def _cache_path(self, request_hash: str) -> Path:
        return self.cache_dir / f"{request_hash}.json"

    def post_raw(self, payload: dict[str, Any]) -> tuple[dict[str, Any], bool, float | None]:
        """Send a raw payload to /v1/systemone, using disk cache if available."""
        request_hash = self.hash_payload(payload)
        cache_path = self._cache_path(request_hash)
        if cache_path.exists():
            with cache_path.open("r", encoding="utf-8") as f:
                cached = json.load(f)
            return cached["response"], True, cached.get("uncached_latency_sec")

        if not self.api_key:
            raise JevAPIError(
                "TYPESAFE_API_KEY is not set in environment or .env file."
            )

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        last_error: str | None = None
        for attempt in range(self.max_retries + 1):
            t0 = time.perf_counter()
            resp = requests.post(
                self.api_url,
                headers=headers,
                json=payload,
                timeout=self.timeout,
            )
            call_latency = time.perf_counter() - t0
            if resp.status_code == 200:
                data = resp.json()
                with cache_path.open("w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "request_hash": request_hash,
                            "uncached_latency_sec": call_latency,
                            "response": data,
                        },
                        f,
                        ensure_ascii=False,
                    )
                return data, False, call_latency

            if resp.status_code in (429, 529, 500, 502, 503, 504):
                retry_after = resp.headers.get("Retry-After")
                if retry_after is not None:
                    try:
                        delay = float(retry_after)
                    except ValueError:
                        delay = float(2**attempt)
                else:
                    delay = float(2**attempt)
                last_error = f"HTTP {resp.status_code}: {resp.text[:300]}"
                if attempt < self.max_retries:
                    time.sleep(max(0.1, delay))
                    continue

            raise JevAPIError(f"HTTP {resp.status_code}: {resp.text[:500]}")

        raise JevAPIError(f"Exhausted retries. Last error: {last_error}")

    def score_group(
        self, query: str, chunks: list[str]
    ) -> tuple[list[float], dict[str, Any]]:
        """Score a group of chunks for relevance to query. Returns (scores, meta)."""
        payload = self.build_payload(self.model, query, chunks)
        data, cached, uncached_latency_sec = self.post_raw(payload)
        answers = data["answers"]
        scores = [float(answers[f"q_{i}"]["noul"]) for i in range(1, len(chunks) + 1)]
        usage = data.get("usage", {})
        meta = {
            "input_tokens": int(usage.get("input_tokens", 0)),
            "output_tokens": int(usage.get("output_tokens", 0)),
            "cached": cached,
            "uncached_latency_sec": uncached_latency_sec,
        }
        return scores, meta
