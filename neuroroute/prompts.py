"""Prompt templates for answering and verifying."""
from __future__ import annotations

_CONFIDENCE_LINE = "End your reply with a final line in the form: CONFIDENCE: <number between 0 and 1>"

ANSWER_SYSTEM = (
    "You are a precise assistant. Answer the question correctly and concisely. "
    "If context is provided, base your answer on it and do not invent facts that are not in it. "
    "If calculator results are provided, use them. " + _CONFIDENCE_LINE
)

HARD_SYSTEM = (
    "You are a careful expert assistant. Work through the question step by step, "
    "then state the final answer clearly. "
    "If context is provided, base your answer on it and do not invent facts that are not in it. "
    "If calculator results are provided, use them. " + _CONFIDENCE_LINE
)

VERIFY_SYSTEM = (
    "You review answers for correctness. You are given a question, optional context and a proposed answer. "
    "Judge whether the answer is correct, complete and, when context is given, supported by it. "
    "Check any arithmetic yourself. "
    'Reply with JSON only: {"score": <number from 0 to 1>, "issue": "<short reason, empty if none>"}'
)


def _context_block(context: list[dict]) -> str:
    return "Context:\n" + "\n\n".join(f"[{c['source']}] {c['text']}" for c in context)


def build_answer_prompt(
    query: str, context: list[dict], tool_result: str | None, feedback: str | None = None
) -> str:
    parts = []
    if context:
        parts.append(_context_block(context))
    if tool_result:
        parts.append(f"Calculator results:\n{tool_result}")
    if feedback:
        parts.append(f"A reviewer found a problem with a previous answer: {feedback}\nWrite a corrected answer.")
    parts.append(f"Question: {query}")
    return "\n\n".join(parts)


def build_verify_prompt(query: str, context: list[dict], answer: str) -> str:
    parts = []
    if context:
        parts.append(_context_block(context))
    parts.append(f"Question: {query}")
    parts.append(f"Proposed answer:\n{answer}")
    return "\n\n".join(parts)
