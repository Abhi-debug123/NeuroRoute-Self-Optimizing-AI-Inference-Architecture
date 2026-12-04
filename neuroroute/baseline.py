"""The fixed pipeline NeuroRoute is compared against.

Every query gets retrieval + the large model, with no routing, tools, verification or escalation.
This is a strong baseline: it never skips retrieval and always uses the best model.
"""
from __future__ import annotations

import time

from .config import Settings
from .confidence import split_confidence
from .llm import LLMClient
from .prompts import ANSWER_SYSTEM, build_answer_prompt


def run_baseline(llm: LLMClient, retriever, settings: Settings, query: str) -> dict:
    start = time.perf_counter()
    steps = []
    context: list[dict] = []
    if retriever is not None:
        t = time.perf_counter()
        context = retriever.search(query, 3)
        steps.append({"node": "baseline", "role": "retrieve", "model": "chromadb", "input_tokens": 0,
                      "output_tokens": 0, "latency_ms": round((time.perf_counter() - t) * 1000, 1), "cost": 0.0})

    messages = [
        {"role": "system", "content": ANSWER_SYSTEM},
        {"role": "user", "content": build_answer_prompt(query, context, None)},
    ]
    r = llm.chat(settings.large, messages, settings.max_tokens)
    answer, self_conf = split_confidence(r.text)
    steps.append({"node": "baseline", "role": "answer", "model": r.model, "input_tokens": r.input_tokens,
                  "output_tokens": r.output_tokens, "latency_ms": round(r.latency_ms, 1), "cost": r.cost})
    return {
        "query": query,
        "answer": answer,
        "path": ["baseline"],
        "final_level": "baseline",
        "escalations": 0,
        "confidence": self_conf,
        "sources": [c["source"] for c in context],
        "steps": steps,
        "llm_calls": 1,
        "input_tokens": r.input_tokens,
        "output_tokens": r.output_tokens,
        "cost": r.cost,
        "latency_ms": round((time.perf_counter() - start) * 1000, 1),
    }
