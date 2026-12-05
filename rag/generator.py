"""Provider-agnostic System-2 LLM verbalizer over Jev-verified chunks."""

from __future__ import annotations

import os
import time
from typing import Any, Callable, Sequence

import requests
from dotenv import load_dotenv

from rag.models import PipelineConfig, ScoredChunk


class LLMGenerationError(RuntimeError):
    """Raised when the System-2 LLM call fails or lacks configuration."""


def build_grounded_messages(query: str, chunks: Sequence[ScoredChunk]) -> tuple[str, str]:
    """Build system and user prompts enforcing strict grounding and [1]..[k] citations."""
    system_prompt = (
        "You are a precise question-answering assistant. "
        "Answer the user's query using ONLY the numbered context chunks below. "
        "Cite supporting chunks inline as [1], [2], etc. "
        "If the provided chunks do not contain enough information, state that clearly "
        "and do not extrapolate."
    )
    context_lines = [
        f"[{idx}] (source: {sc.chunk.source})\n{sc.chunk.text}"
        for idx, sc in enumerate(chunks, start=1)
    ]
    user_prompt = f"Context:\n\n" + "\n\n".join(context_lines) + f"\n\nQuery: {query}"
    return system_prompt, user_prompt


def _post_with_retry(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout: float,
    provider_name: str,
    max_retries: int = 5,
) -> dict[str, Any]:
    """POST to an LLM endpoint with exponential backoff on 429/5xx."""
    last_err = ""
    for attempt in range(max_retries + 1):
        resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
        if resp.status_code == 200:
            return resp.json()
        if resp.status_code in (429, 500, 502, 503, 504):
            retry_after = resp.headers.get("Retry-After")
            try:
                delay = float(retry_after) if retry_after is not None else float(2 ** (attempt + 1))
            except ValueError:
                delay = float(2 ** (attempt + 1))
            last_err = f"{provider_name} HTTP {resp.status_code}: {resp.text[:400]}"
            if attempt < max_retries:
                time.sleep(max(0.5, min(delay, 60.0)))
                continue
        raise LLMGenerationError(f"{provider_name} HTTP {resp.status_code}: {resp.text[:400]}")
    raise LLMGenerationError(f"Exhausted retries. {last_err}")


def _call_openai(
    system_prompt: str,
    user_prompt: str,
    config: PipelineConfig,
    api_key: str | None,
) -> str:
    key = api_key or os.environ.get("OPENAI_API_KEY")
    if not key:
        raise LLMGenerationError("OPENAI_API_KEY is not set.")
    base_url = os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    data = _post_with_retry(
        url=f"{base_url}/chat/completions",
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        payload={
            "model": config.llm_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": config.llm_temperature,
            "max_tokens": config.llm_max_tokens,
        },
        timeout=config.llm_timeout_sec,
        provider_name="OpenAI",
    )
    return data["choices"][0]["message"]["content"].strip()


def _call_gemini(
    system_prompt: str,
    user_prompt: str,
    config: PipelineConfig,
    api_key: str | None,
) -> str:
    key = api_key or os.environ.get("GEMINI_API_KEY")
    if not key:
        raise LLMGenerationError("GEMINI_API_KEY is not set.")
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{config.llm_model}:generateContent?key={key}"
    )
    data = _post_with_retry(
        url=url,
        headers={"Content-Type": "application/json"},
        payload={
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": config.llm_temperature,
                "maxOutputTokens": config.llm_max_tokens,
            },
        },
        timeout=config.llm_timeout_sec,
        provider_name="Gemini",
    )
    return data["candidates"][0]["content"]["parts"][0]["text"].strip()


def _call_anthropic(
    system_prompt: str,
    user_prompt: str,
    config: PipelineConfig,
    api_key: str | None,
) -> str:
    key = api_key or os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        raise LLMGenerationError("ANTHROPIC_API_KEY is not set.")
    data = _post_with_retry(
        url="https://api.anthropic.com/v1/messages",
        headers={
            "x-api-key": key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        },
        payload={
            "model": config.llm_model,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
            "temperature": config.llm_temperature,
            "max_tokens": config.llm_max_tokens,
        },
        timeout=config.llm_timeout_sec,
        provider_name="Anthropic",
    )
    return data["content"][0]["text"].strip()


_PROVIDER_REGISTRY: dict[
    str, Callable[[str, str, PipelineConfig, str | None], str]
] = {
    "openai": _call_openai,
    "gemini": _call_gemini,
    "anthropic": _call_anthropic,
}


def call_llm_text(
    system_prompt: str,
    user_prompt: str,
    config: PipelineConfig,
    api_key: str | None = None,
) -> str:
    """Invoke the configured LLM provider with raw system and user prompts."""
    load_dotenv()
    provider_fn = _PROVIDER_REGISTRY.get(config.llm_provider.lower())
    if provider_fn is None:
        supported = ", ".join(sorted(_PROVIDER_REGISTRY))
        raise LLMGenerationError(
            f"Unsupported llm_provider '{config.llm_provider}'. Supported: {supported}"
        )
    return provider_fn(system_prompt, user_prompt, config, api_key)


def generate_answer(
    query: str,
    chunks: Sequence[ScoredChunk],
    config: PipelineConfig,
    api_key: str | None = None,
) -> str:
    """Generate a grounded, cited answer using the configured LLM provider."""
    system_prompt, user_prompt = build_grounded_messages(query, chunks)
    return call_llm_text(system_prompt, user_prompt, config, api_key)
