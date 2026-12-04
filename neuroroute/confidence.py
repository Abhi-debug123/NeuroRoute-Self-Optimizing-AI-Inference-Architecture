"""Confidence signals and how they are combined into one score."""
from __future__ import annotations

import json
import re

# How much each signal counts. Missing signals are skipped and the rest re-weighted.
WEIGHTS = {"verifier": 0.5, "self": 0.2, "hedge": 0.15, "retrieval": 0.15}

HEDGES = (
    "i don't know", "i do not know", "not sure", "cannot determine", "can't determine",
    "no information", "not provided", "not mentioned", "does not specify", "doesn't specify",
    "unable to", "insufficient information", "not enough information", "unclear",
)

_CONF_RE = re.compile(r"\**\s*CONFIDENCE\s*\**\s*[:=]\s*\**\s*(\d*\.?\d+)\s*%?\s*\**", re.IGNORECASE)
_NUMBER_RE = re.compile(r"\d*\.?\d+")


def _clamp(x: float) -> float:
    return max(0.0, min(1.0, x))


def split_confidence(text: str) -> tuple[str, float | None]:
    """Remove the model's 'CONFIDENCE: x' line and return (answer, self_confidence)."""
    matches = list(_CONF_RE.finditer(text))
    if not matches:
        return text.strip(), None
    m = matches[-1]
    value = float(m.group(1))
    if value > 1:  # model answered as a percentage
        value /= 100
    return (text[: m.start()] + text[m.end():]).strip(), _clamp(value)


def hedge_score(answer: str) -> float:
    """1.0 for a direct answer, 0.2 if the model hedges, 0.0 if it said nothing."""
    if not answer.strip():
        return 0.0
    lower = answer.lower()
    return 0.2 if any(h in lower for h in HEDGES) else 1.0


def parse_verifier(text: str) -> tuple[float | None, str]:
    """Read the verifier's JSON reply. Falls back to the first number in the text."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            return _clamp(float(data.get("score"))), str(data.get("issue", "") or "")
        except (ValueError, TypeError):
            pass
    num = _NUMBER_RE.search(text)
    if num:
        value = float(num.group(0))
        return _clamp(value / 100 if value > 1 else value), ""
    return None, "verifier reply could not be parsed"


def retrieval_signal(top_score: float | None) -> float | None:
    """Map cosine similarity of the best document chunk onto 0..1."""
    if top_score is None:
        return None
    return round(_clamp((top_score - 0.2) / 0.5), 3)


def combine(signals: dict[str, float | None]) -> float:
    """Weighted mean of the available signals. A hedging answer is capped at 0.5 so it escalates."""
    present = {k: v for k, v in signals.items() if k in WEIGHTS and v is not None}
    if not present:
        return 0.0
    total = sum(WEIGHTS[k] for k in present)
    score = sum(WEIGHTS[k] * v for k, v in present.items()) / total
    if present.get("hedge", 1.0) < 0.5:
        score = min(score, 0.5)
    return round(score, 3)
