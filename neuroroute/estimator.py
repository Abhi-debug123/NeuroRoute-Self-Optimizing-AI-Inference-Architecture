"""Complexity estimator: decides which level a query starts at, and explains why."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

# (pattern, weight) — each label is counted at most once per query.
HARD_SIGNALS = {
    "asks why / how something works": (r"\b(why|explain how|explain why)\b", 2),
    "comparison or trade-off": (r"\b(compare|comparison|versus|vs\.?|better than|trade-?offs?|pros and cons)\b", 2),
    "multi-step reasoning": (r"\b(step[- ]by[- ]step|prove|derive|analy[sz]e|design|debug)\b", 2),
    "calculation needed": (r"\b(total|average|how much|calculate|percent|discount|credit|per year|yearly|annually)\b", 1),
}


@dataclass
class Estimate:
    level: str
    score: int
    needs_retrieval: bool
    retrieval_score: float | None
    reasons: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)


def estimate(query: str, retrieval_score: float | None = None, retrieval_threshold: float = 0.4) -> Estimate:
    q = query.lower()
    score = 0
    reasons: list[str] = []

    words = len(q.split())
    if words > 40:
        score += 2
        reasons.append(f"long query ({words} words)")
    elif words > 20:
        score += 1
        reasons.append(f"medium-length query ({words} words)")

    for label, (pattern, weight) in HARD_SIGNALS.items():
        if re.search(pattern, q):
            score += weight
            reasons.append(label)

    numbers = len(re.findall(r"\d+(?:[.,]\d+)?", q))
    if numbers >= 3:
        score += 1
        reasons.append(f"{numbers} numbers to combine")

    if q.count("?") > 1:
        score += 1
        reasons.append("several questions in one")

    needs_retrieval = retrieval_score is not None and retrieval_score >= retrieval_threshold
    if needs_retrieval:
        reasons.append(f"matches the knowledge base (similarity {retrieval_score:.2f})")

    if score >= 3:
        level = "hard"
    elif score >= 1 or needs_retrieval:
        level = "moderate"
    else:
        level = "simple"

    if not reasons:
        reasons.append("short factual question")
    return Estimate(level, score, needs_retrieval, retrieval_score, reasons)
