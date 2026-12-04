"""LLM client wrapper that measures tokens, latency and cost for every call."""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Protocol

from .config import ModelSpec


@dataclass
class LLMResult:
    text: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    cost: float


class LLMClient(Protocol):
    def chat(self, spec: ModelSpec, messages: list[dict], max_tokens: int = 512) -> LLMResult: ...


class GroqClient:
    """Calls models hosted on Groq (OpenAI-compatible chat API)."""

    def __init__(self, api_key: str | None = None):
        from groq import Groq

        key = api_key or os.getenv("GROQ_API_KEY")
        if not key:
            raise RuntimeError("GROQ_API_KEY is not set. Copy .env.example to .env and add your key.")
        self._client = Groq(api_key=key, max_retries=3)

    def chat(self, spec: ModelSpec, messages: list[dict], max_tokens: int = 512) -> LLMResult:
        start = time.perf_counter()
        resp = self._client.chat.completions.create(
            model=spec.name, messages=messages, temperature=0, max_tokens=max_tokens
        )
        latency_ms = (time.perf_counter() - start) * 1000
        usage = resp.usage
        in_tok = usage.prompt_tokens if usage else 0
        out_tok = usage.completion_tokens if usage else 0
        return LLMResult(
            text=resp.choices[0].message.content or "",
            model=spec.name,
            input_tokens=in_tok,
            output_tokens=out_tok,
            latency_ms=latency_ms,
            cost=spec.cost(in_tok, out_tok),
        )
